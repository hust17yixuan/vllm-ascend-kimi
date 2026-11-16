# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFAPCPDCPImpl
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import (
    _index_select_kv_blocks,
    build_sfa_dcp_compact_kv_metadata,
)


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("interleave", [128, 768])
def test_pcp_dcp_history_view_preserves_causal_topk_and_attention(world, interleave):
    torch.manual_seed(41)
    block_size, local_blocks, width = 128, 12, 8
    length = local_blocks * block_size * world
    order = [0, 1] if world == 2 else [0, 4, 1, 5, 2, 6, 3, 7]
    # Two requests share a prefix page. Payloads differ across KV owners;
    # the receiver's query rows are deliberately not in global request order.
    global_table = torch.tensor([list(range(12)), list(range(6)) + list(range(12, 18))], dtype=torch.int32)
    requests = [1, 0, 1]
    ids, table = build_sfa_dcp_compact_kv_metadata(
        global_table[requests],
        torch.arange(local_blocks * world, dtype=torch.int32),
        torch.tensor(order, dtype=torch.int32),
        block_size,
        interleave,
        global_dcp_block_table=global_table,
        global_dcp_num_blocks=torch.tensor([12, 12], dtype=torch.int32),
    )
    keys = torch.randn(world, 18, block_size, 1, width).to(torch.float8_e4m3fn)
    scales = torch.rand(world, 18, block_size, 1, 1) + 0.25
    # AllGather emits physical ProcessGroup order, not logical PCP-first order.
    gathered_key = torch.cat(
        [_index_select_kv_blocks(keys[order.index(rank)], ids).view(torch.uint8) for rank in range(world)]
    ).view(keys.dtype)
    gathered_scale = torch.cat([scales[order.index(rank)].index_select(0, ids) for rank in range(world)])
    positions = [world * interleave + 17, 127, world * interleave + 20]
    for row, request in enumerate(requests):
        # Build the oracle by assigning each owner's contiguous local token
        # stream to its global positions, independently of compact addresses.
        dense = torch.empty(length, width)
        all_positions = torch.arange(length)
        for owner in range(world):
            mask = all_positions // interleave % world == owner
            local_key = _index_select_kv_blocks(keys[owner], global_table[request]).float().reshape(-1, width)
            local_scale = scales[owner].index_select(0, global_table[request]).reshape(-1, 1)
            dense[mask] = local_key * local_scale
        restored_key = _index_select_kv_blocks(gathered_key, table[row]).float().reshape(-1, width)
        restored_scale = gathered_scale.index_select(0, table[row]).reshape(-1, 1)
        restored = restored_key * restored_scale
        torch.testing.assert_close(restored, dense, rtol=0, atol=0)
        query = torch.randn(width)
        outputs = []
        selections = []
        for history in (dense, restored):
            scores = history @ query
            scores[positions[row] + 1 :] = -torch.inf
            selected = scores.topk(16).indices
            selections.append(selected)
            outputs.append(scores[selected].softmax(-1) @ history[selected])
        torch.testing.assert_close(selections[0], selections[1], rtol=0, atol=0)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def _make_impl(rank: int, interleave_size: int = 2) -> AscendSFADCPImpl:
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.dcp_size = 2
    impl.dcp_rank = rank
    impl._dcp_interleave_size = interleave_size
    impl._dcp_index_topk = 8
    return impl


@pytest.mark.parametrize("restore_perm", [None, (1, 0, 2)])
@pytest.mark.parametrize("force_tmajor", [False, True])
@pytest.mark.parametrize("is_a5,dtype", [(False, torch.int8), (True, torch.int8), (True, torch.float8_e4m3fn)])
def test_quantized_dcp_passes_packed_query_without_split(restore_perm, force_tmajor, is_a5, dtype):
    from vllm_ascend.attention.context_parallel import sfa_cp

    impl = _make_impl(0)
    impl.enable_sparse_sfa_turboquant = False
    impl._local_topk = True
    impl.dcp_group = object()
    query = torch.arange(3 * 96 * 6).reshape(3, 96, 6).float()
    storage = query.transpose(0, 1).contiguous() if restore_perm else query
    handle = Mock()
    gather = sfa_cp.DCPGatherContext(storage, handle, restore_perm, (4, 2))
    context = SimpleNamespace(gather_context=gather, kv_gather_block_ids=None, seq_lens=object(), block_table=object())
    metadata = SimpleNamespace(dcp_context=context)
    output = torch.ones(3, 96, 4)
    with (
        patch.object(impl, "_has_prefill", return_value=False),
        patch.object(sfa_cp, "enable_sfa_dcp_force_tmajor_restore", return_value=force_tmajor),
        patch.object(sfa_cp, "is_950", return_value=is_a5),
        patch.object(
            sfa_cp.DeviceOperator,
            "execute_sparse_flash_attention_process",
            return_value=(output, torch.zeros(1, 3, 96), torch.ones(1, 3, 96)),
        ) as execute,
        patch.object(impl, "_merge_dcp_outputs", return_value=output),
        patch("torch.split", side_effect=AssertionError("packed DCP query must not be split")),
    ):
        actual = impl._execute_sparse_flash_attention_process(
            None, None, (torch.empty(1, dtype=dtype),), None, metadata, None, None
        )
    assert actual is output
    handle.wait.assert_called_once()
    assert context.gather_context is None
    packed = execute.call_args.kwargs["packed_query"]
    torch.testing.assert_close(packed, query)
    if not force_tmajor:
        assert packed.data_ptr() == storage.data_ptr()
    assert packed.is_contiguous() == (force_tmajor or restore_perm is None)
    assert execute.call_args.kwargs["return_lse"] is True


@pytest.fixture(autouse=True)
def sparse_remap(monkeypatch):
    def reference(indices, world, rank, interleave):
        result = torch.full_like(indices, -1)
        for ids, out in zip(indices.reshape(-1, indices.shape[-1]), result.reshape(-1, indices.shape[-1])):
            owned = ids[(ids >= 0) & ((ids // interleave) % world == rank)]
            out[: owned.numel()] = owned // (world * interleave) * interleave + owned % interleave
        return result

    module = ModuleType("vllm_ascend.ops.triton.sparse_index_remap")
    module.remap_sparse_indices_triton = Mock(side_effect=reference)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.remap_sparse_indices_triton


@pytest.fixture
def query_prep(monkeypatch):
    module = ModuleType("vllm_ascend.ops.triton.query_gather_prep")
    module.prep_query_head_major = Mock(
        side_effect=lambda q, rope: torch.cat((q, rope), -1).transpose(0, 1).contiguous()
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.prep_query_head_major


def test_sfa_remap_propagates_triton_failure(sparse_remap):
    sparse_remap.side_effect = RuntimeError("remap failed")
    with pytest.raises(RuntimeError, match="remap failed"):
        _make_impl(0)._remap_sparse_indices(torch.zeros(1, 8, dtype=torch.int32))


def test_sfa_query_prep_propagates_triton_failure(query_prep):
    impl = _make_impl(0)
    impl.dcp_group = object()
    query_prep.side_effect = RuntimeError("query prep failed")
    with (
        patch.object(impl, "_parallel_query_gather_dim", return_value=1),
        pytest.raises(RuntimeError, match="query prep failed"),
    ):
        impl._start_dcp_query_gather(torch.zeros(1, 2, 4), torch.zeros(1, 2, 0))


def test_sfa_dcp_sparse_indices_are_compacted_per_owner_rank() -> None:
    replicated_indices = torch.tensor([[0, 2, 1, 3, 4, 6, -1, 5]], dtype=torch.int32)

    rank0 = _make_impl(0)._remap_sparse_indices(replicated_indices)
    rank1 = _make_impl(1)._remap_sparse_indices(replicated_indices)

    torch.testing.assert_close(
        rank0,
        torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        rank1,
        torch.tensor([[0, 1, 2, -1, -1, -1, -1, -1]], dtype=torch.int32),
    )


@pytest.mark.parametrize("local_output", [False, True])
def test_sfa_consumes_shared_local_topk_without_second_remap(local_output):
    from vllm_ascend.attention.context_parallel import sfa_cp

    impl = _make_impl(rank=0)
    impl._local_topk = local_output
    impl._sharded_indexer = True
    impl.enable_sparse_sfa_turboquant = False
    impl.dcp_group = SimpleNamespace()
    impl.topk_indices_buffer = torch.full((1, 8), -1, dtype=torch.int32)
    global_ids = torch.tensor([[[0, 2, 1, 3, 4, 6, -1, 5]]], dtype=torch.int32)
    expected = impl._remap_sparse_indices(global_ids)
    impl._update_indexcache_topk_indices(expected if local_output else global_ids)
    shared = impl._get_indexcache_topk_indices(1)
    metadata = SimpleNamespace(
        dcp_context=SimpleNamespace(gather_context=object(), seq_lens=None, block_table=None, kv_gather_block_ids=None)
    )
    output = torch.ones(1, 2, 4)
    with (
        patch.object(impl, "_has_prefill", return_value=False),
        patch.object(impl, "_finish_dcp_gather", return_value=(None, None)),
        patch.object(impl, "_remap_sparse_indices", wraps=impl._remap_sparse_indices) as remap,
        patch.object(
            sfa_cp.DeviceOperator,
            "execute_sparse_flash_attention_process",
            return_value=(output, torch.zeros(2, 1, 1), torch.ones(2, 1, 1)),
        ) as execute,
        patch.object(sfa_cp, "is_950", return_value=False),
        patch.object(sfa_cp, "enable_sfa_dcp_force_tmajor_restore", return_value=False),
        patch.object(impl, "_merge_dcp_outputs", return_value=output),
    ):
        actual = impl._execute_sparse_flash_attention_process(
            None, None, (torch.empty(1, dtype=torch.bfloat16),), shared, metadata, None, None
        )
    assert actual is output
    assert remap.call_count == int(not local_output)
    assert torch.equal(execute.call_args.args[4], expected)


@patch("torch.ops.vllm.dcp_a2a_fused")
def test_sfa_dcp_routes_native_output_merge_to_custom_op(fused_a2a) -> None:
    impl = _make_impl(rank=1)
    impl.dcp_group = SimpleNamespace(unique_name="dcp:0")
    output = torch.empty(3, 4, 8)
    lse = torch.empty(3, 4, 1, dtype=torch.float32)
    expected = torch.empty(3, 2, 8)
    fused_a2a.return_value = expected

    with patch(
        "vllm_ascend.attention.context_parallel.sfa_cp.get_pcp_group", return_value=SimpleNamespace(world_size=1)
    ):
        actual = impl._merge_dcp_outputs(output, lse)

    assert actual is expected
    fused_a2a.assert_called_once_with(output, lse, 2, 1, "dcp:0", softmax_sum=None)


@patch("torch.ops.vllm.dcp_a2a_fused")
def test_sfa_dsa_dcp_routes_token_scatter_to_custom_op(fused_a2a) -> None:
    impl = _make_impl(rank=1)
    impl.dcp_group = SimpleNamespace(unique_name="dcp:0")
    output = torch.empty(4, 2, 8)
    lse = torch.empty(4, 2, 1, dtype=torch.float32)
    expected = torch.empty(2, 2, 8)
    fused_a2a.return_value = expected
    dsa_cp_context = SimpleNamespace(
        num_tokens_pad=4,
        local_start=2,
        local_end_with_pad=4,
    )

    actual = impl._merge_dcp_outputs(output, lse, dsa_cp_context)

    assert actual is expected
    fused_a2a.assert_called_once_with(output, lse, 2, 0, "dcp:0", softmax_sum=None)


@pytest.mark.parametrize("scatter_dim", [0, 1])
@pytest.mark.parametrize(
    "dtype,return_lse",
    [
        (torch.float32, False),
        (torch.float32, True),
        (torch.float16, False),
        (torch.bfloat16, False),
    ],
)
def test_sfa_custom_op_optional_lse_fake_shape(scatter_dim, dtype, return_lse):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        output = torch.empty(48, 96, 512, dtype=dtype)
        lse = torch.empty(48, 96, 1, dtype=torch.float32)
        merged = torch.ops.vllm.dcp_a2a_fused(output, lse, 16, scatter_dim, "fake-dcp", return_lse=return_lse)
        expected = (3, 96, 512 + int(return_lse)) if scatter_dim == 0 else (48, 6, 512 + int(return_lse))
        assert merged.shape == expected
        assert merged.dtype == dtype
        assert merged.device == output.device


def test_sfa_custom_op_passes_optional_lse_to_combine():
    import vllm_ascend.ops.triton.dcp.dcp_a2a as kernels

    output = torch.randn(2, 3, 4)
    lse = torch.randn(2, 3, 1)
    expected = torch.randn(2, 3, 5)
    with patch.object(kernels, "dcp_a2a_fused_combine", return_value=expected) as combine:
        actual = kernels.dcp_a2a_fused(output, lse, 1, 1, "", return_lse=True)
    assert actual is expected
    combine.assert_called_once_with(
        output, lse, 1, 1, scatter_group=None, pcp_group=None, return_lse=True, defer_combine=False, softmax_sum=None
    )


@pytest.mark.parametrize("impl_type", [AscendSFADCPImpl, AscendSFAPCPDCPImpl])
@pytest.mark.parametrize("dcp_size", [4, 16])
@pytest.mark.parametrize("total_heads", [64, 128])
def test_replicated_pcp_query_heads_and_output_merge(impl_type, dcp_size, total_heads, query_prep):
    # The base class is also used by the MTP draft with logical PCP=1.
    # Physical PCP=4 must not duplicate its TP-local query heads.
    from vllm_ascend.attention.context_parallel import sfa_cp

    impl = impl_type.__new__(impl_type)
    impl.dcp_size = dcp_size
    impl.dcp_group = SimpleNamespace(world_size=dcp_size, unique_name="dcp:0")
    pcp = SimpleNamespace(world_size=4, unique_name="pcp:0")
    tp = SimpleNamespace(world_size=4, unique_name="tp:0")
    q = torch.arange(2 * total_heads // 4 * 8).reshape(2, total_heads // 4, 8).float()
    rope = q[..., :2] + 1000
    packed = torch.cat((q, rope), dim=-1).transpose(0, 1).contiguous()
    tp_shards = [packed + rank * 10000 for rank in range(4)]
    gathered = torch.cat(tp_shards, dim=0)
    with (
        patch.object(sfa_cp, "get_pcp_group", return_value=pcp),
        patch.object(sfa_cp, "get_tp_group", return_value=tp),
        patch.object(sfa_cp, "all_gather_async", return_value=(gathered, None)) as gather,
        patch("torch.ops.vllm.dcp_a2a_fused") as merge,
    ):
        context = impl._start_dcp_query_gather(q, rope)
        restored = context.gathered.permute(context.restore_perm)
        if dcp_size == 4:
            gather.assert_not_called()
            torch.testing.assert_close(restored, torch.cat((q, rope), dim=-1))
        else:
            assert gather.call_count == 1
            assert gather.call_args.args[1] is tp
            torch.testing.assert_close(gather.call_args.args[0], packed)
            torch.testing.assert_close(restored, gathered.transpose(0, 1))
        assert restored.shape[1] == (total_heads if dcp_size == 16 else total_heads // 4)
        assert context.split_sizes == (8, 2)
        output = restored[..., :8]
        lse = torch.zeros(*output.shape[:-1], 1)
        expected = torch.empty_like(q)
        merge.return_value = expected
        assert impl._merge_dcp_outputs(output, lse) is expected
        merge.assert_called_once_with(output, lse, 4 if dcp_size == 16 else 1, 1, "tp:0", "pcp:0", softmax_sum=None)


@pytest.mark.parametrize("gather_dim,pcp_size", [(1, 1), (0, 1), (0, 4)])
def test_dcp_query_gather_preserves_distinct_head_or_token_shards(gather_dim, pcp_size, query_prep):
    from vllm_ascend.attention.context_parallel import sfa_cp

    impl = _make_impl(rank=0)
    impl.dcp_group = SimpleNamespace(unique_name="dcp:0")
    q = torch.arange(24).reshape(2, 3, 4).float()
    rope = q[..., :2] + 100
    packed = torch.cat((q, rope), dim=-1)
    send = packed.transpose(0, 1).contiguous() if gather_dim == 1 else packed
    gathered = torch.cat((send, send + 1000), dim=0)
    with (
        patch.object(impl, "_parallel_query_gather_dim", return_value=gather_dim),
        patch.object(sfa_cp, "get_pcp_group", return_value=SimpleNamespace(world_size=pcp_size)),
        patch.object(sfa_cp, "all_gather_async", return_value=(gathered, None)) as gather,
    ):
        context = impl._start_dcp_query_gather(q, rope)
        result_q, result_rope = impl._finish_dcp_gather(context)
    assert gather.call_args.args[1] is impl.dcp_group
    torch.testing.assert_close(gather.call_args.args[0], send)
    torch.testing.assert_close(result_q, torch.cat((q, q + 1000), dim=gather_dim))
    torch.testing.assert_close(result_rope, torch.cat((rope, rope + 1000), dim=gather_dim))
