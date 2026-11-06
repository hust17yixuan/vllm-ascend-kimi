# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3/A5 QSFA native heads, statistics, and graph replay (requires PR #54)."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import get_device_adaptor
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires A2/A3/A5 and the custom QSFA kernel from PR #54.",
)


def _make_case(heads, rope_dim, query_tokens, count):
    generator = torch.Generator().manual_seed(20261029)
    page_size, nope_dim, tile_size = 128, 512, 128
    length = 4096 if count == 2048 else 128
    query = torch.randn(query_tokens, heads, nope_dim + rope_dim, generator=generator).to(torch.bfloat16)
    kv_dtype = torch.float8_e4m3fn if get_ascend_device_type() == AscendDeviceType.A5 else torch.int8
    key_nope = (torch.randn(length, 1, nope_dim, generator=generator) * 2).to(kv_dtype)
    key_rope = torch.randn(length, 1, rope_dim, generator=generator).to(torch.bfloat16)
    scales = torch.rand(length, 1, nope_dim // tile_size, generator=generator) * 0.1 + 0.05
    cache = (
        torch.cat((key_nope.view(torch.uint8), key_rope.view(torch.uint8), scales.view(torch.uint8)), -1)
        .reshape(length // page_size, page_size, 1, -1)
        .view(kv_dtype)
    )
    indices = torch.full((query_tokens, 1, 2048), -1, dtype=torch.int32)
    # All selected tokens are visible to every query in this chunk.
    selected = torch.randperm(length - query_tokens + 1, generator=generator)[:count]
    indices[:, 0, :count] = selected.to(torch.int32)
    scale = (nope_dim + rope_dim) ** -0.5
    kv_npu = cache.npu()
    inputs = dict(
        query=query.npu(),
        key=kv_npu,
        value=kv_npu,
        sparse_indices=indices.npu(),
        scale_value=scale,
        sparse_block_size=1,
        block_table=torch.arange(length // page_size, dtype=torch.int32).view(1, -1).npu(),
        actual_seq_lengths_query=torch.tensor([query_tokens], dtype=torch.int32).npu(),
        actual_seq_lengths_kv=torch.tensor([length], dtype=torch.int32).npu(),
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=tile_size,
        key_quant_mode=2,
        value_quant_mode=2,
        rope_head_dim=rope_dim,
    )
    dequant = (key_nope.float() * scales.repeat_interleave(tile_size, -1)).to(torch.bfloat16)
    key = torch.cat((dequant, key_rope), -1)[selected, 0].float()
    return inputs, key, dequant[selected, 0].float()


def _check_reference(result, query, key, value, scale, return_lse):
    output, maximum, total = (tensor.cpu().float() for tensor in result)
    assert torch.isfinite(output).all()
    if value.shape[0] == 0:
        assert torch.count_nonzero(output) == 0
        if return_lse:
            assert torch.count_nonzero(total) == 0
            assert torch.isneginf(maximum + total.log()).all()
        return
    scores = query.float() @ key.T * scale
    expected = scores.softmax(-1) @ value
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-2)
    if return_lse:
        assert maximum.shape == total.shape == (1, query.shape[0], query.shape[1])
        torch.testing.assert_close(maximum + total.log(), scores.logsumexp(-1).unsqueeze(0), atol=1e-5, rtol=1e-5)


def _run_adaptor(inputs, return_lse, *, packed=False):
    rope_dim = inputs["rope_head_dim"]
    query = inputs["query"]
    nope, rope = query.split((512, rope_dim), dim=-1)
    return get_device_adaptor()._execute_kv_quant_sparse_flash_attention_vllm(
        SimpleNamespace(scale=inputs["scale_value"], qk_rope_head_dim=rope_dim),
        nope,
        rope,
        inputs["key"],
        inputs["block_table"],
        inputs["sparse_indices"],
        inputs["actual_seq_lengths_query"],
        inputs["actual_seq_lengths_kv"],
        sparse_mode=inputs["sparse_mode"],
        return_lse=return_lse,
        packed_query=query if packed else None,
    )


@pytest.mark.parametrize("heads", [12, 24, 65, 96, 97, 128])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("query_tokens,count,sparse_mode", [(1, 0, 0), (1, 32, 3), (4, 2048, 0)])
@pytest.mark.parametrize("return_lse", [False, True])
def test_native_heads(heads, rope_dim, query_tokens, count, sparse_mode, return_lse):
    inputs, key, value = _make_case(heads, rope_dim, query_tokens, count)
    inputs["sparse_mode"] = sparse_mode
    result = _run_adaptor(inputs, return_lse)
    _check_reference(result, inputs["query"].cpu(), key, value, inputs["scale_value"], return_lse)


@pytest.mark.parametrize("heads", [12, 24, 65, 96, 97, 128])
@pytest.mark.parametrize("return_lse", [False, True])
def test_mixed_empty_and_nonempty_rows(heads, return_lse):
    inputs, key, value = _make_case(heads, 64, 4, 2048)
    counts = (0, 32, 256, 2048)
    indices = inputs["sparse_indices"].cpu()
    for row, count in enumerate(counts):
        indices[row, :, count:] = -1
    inputs["sparse_indices"].copy_(indices)
    inputs["sparse_mode"] = 0
    output, maximum, total = _run_adaptor(inputs, return_lse, packed=True)
    for row, count in enumerate(counts):
        result = (
            output[row : row + 1],
            maximum[:, row : row + 1] if return_lse else maximum,
            total[:, row : row + 1] if return_lse else total,
        )
        _check_reference(
            result,
            inputs["query"][row : row + 1].cpu(),
            key[:count],
            value[:count],
            inputs["scale_value"],
            return_lse,
        )


@pytest.mark.parametrize("heads", [12, 24, 65, 96, 97, 128])
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_packed_query_changed_input_graph_replay(heads, rope_dim):
    inputs, key, value = _make_case(heads, rope_dim, 4, 32)
    inputs["sparse_mode"] = 0
    storage = inputs["query"].transpose(0, 1).contiguous()
    inputs["query"] = storage.transpose(0, 1)
    for _ in range(3):
        _run_adaptor(inputs, True, packed=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = _run_adaptor(inputs, True, packed=True)
    changed_query = inputs["query"].cpu().neg()
    inputs["query"].copy_(changed_query)
    graph.replay()
    torch.npu.synchronize()
    _check_reference(result, changed_query, key, value, inputs["scale_value"], True)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Native FP8 DCP QLI requires A5")
@torch.inference_mode()
def test_sfa_graph_refresh_replaced_metadata_storage():
    """One-card protocol test, not an eight-rank DCP/scheduler reproduction.

    Capture a native QLI plan producer and packed H96 QSFA consumer. Change
    external storage/lengths/page IDs, then compare replay with current eager
    inputs. Fixed indices isolate replay binding from distributed selection.
    """
    from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadata, DCPContext
    from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.compilation.sfa_graph import SFAReplayInputs
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.platform import NPUPlatform

    torch.npu.set_device(0)
    assert NPUPlatform.visible_device_id_to_physical_device_id(0) >= 0
    inputs, _, _ = _make_case(96, 64, 4, 2048)
    inputs["sparse_mode"] = 0
    cache_bytes = inputs["key"].view(torch.uint8).cpu()
    inputs["key"] = torch.cat((cache_bytes, cache_bytes.flip(1)), dim=0).npu().view(inputs["key"].dtype)
    inputs["value"] = inputs["key"]
    # Every index remains valid when the rank-local history shrinks to 64.
    indices = torch.full((4, 1, 2048), -1, dtype=torch.int32)
    indices[:, 0, :32] = torch.arange(32, dtype=torch.int32)
    inputs["sparse_indices"].copy_(indices)

    def make_metadata(local_length, global_length, physical_page):
        starts = torch.tensor([0, 4], dtype=torch.int32, device="npu")
        local = torch.tensor([local_length], dtype=torch.int32, device="npu")
        global_lens = torch.tensor([global_length], dtype=torch.int32, device="npu")
        table = (torch.arange(32, dtype=torch.int32, device="npu") + physical_page).view(1, -1)
        slots = torch.arange(4, dtype=torch.int32, device="npu")
        common = dict(
            num_actual_tokens=4,
            slot_mapping=slots,
            seq_lens=global_lens,
            cum_query_lens=starts[1:],
            block_table=table,
            sin=None,
            cos=None,
            query_start_loc=starts,
            block_size=128,
        )
        sfa = AscendSFADCPMetadata(
            **common, seq_lens_cpu=None, num_input_tokens=4, dcp_context=DCPContext(slots, table, local)
        )
        indexer = AscendSFAIndexerMetadata(
            **common,
            actual_seq_lengths_query=starts[1:],
            actual_seq_lengths_key=local,
            qli_dcp_args=dict(global_seq_lens=global_lens, cp_world=8, cp_rank=0, cp_interleave=128),
            qli_metadata_group_id=1,
        )
        return {"sfa": sfa, "indexer": indexer}

    def run(current):
        sfa, indexer = current["sfa"], current["indexer"]
        plan = DeviceOperator.build_indexer_local_metadata(
            indexer.query_start_loc,
            indexer.actual_seq_lengths_key,
            num_heads_q=32,
            head_dim=128,
            topk=2048,
            **indexer.qli_dcp_args,
        )
        call = dict(
            inputs,
            block_table=sfa.dcp_context.block_table,
            actual_seq_lengths_query=sfa.cum_query_lens,
            actual_seq_lengths_kv=sfa.dcp_context.seq_lens,
        )
        return plan, _run_adaptor(call, True, packed=True)

    main = torch.npu.Stream()
    main.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(main):
        old = make_metadata(4096, 32768, 0)
        for _ in range(3):
            run(old)
        bindings = SFAReplayInputs.capture(old)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=main):
            plan, outputs = run(old)
        bindings.finish_capture()
        pointers = [tensor.data_ptr() for tensor in outputs]
        snapshots = []
        # A no-op update must be observably wrong: cross the QLI split size
        # as well as changing the cache page read by QSFA.
        changed = make_metadata(64, 64, 32)
        changed_plan, changed_outputs = run(changed)
        graph.replay()
        stale_plan = plan[:864].clone()
        fresh_plan = changed_plan[:864].clone()
        stale_output = outputs[0].clone()
        fresh_output = changed_outputs[0].clone()
        for local_length, global_length, page in [(64, 64, 32), (4096, 32768, 0), (64, 64, 32)]:
            current = make_metadata(local_length, global_length, page)
            expected_plan, expected = run(current)
            AscendSFAImpl.update_graph_params(main, SimpleNamespace(attn_metadata=current), 4, graph_inputs=bindings)
            graph.replay()
            # Only the defined QLI plan payload is compared, excluding its
            # unused tail. Preserve each replay result before the next replay.
            snapshots.append(
                (
                    plan[:864].clone(),
                    expected_plan[:864].clone(),
                    [x.clone() for x in outputs],
                    [x.clone() for x in expected],
                )
            )
        assert pointers == [tensor.data_ptr() for tensor in outputs]
    main.synchronize()
    assert not torch.equal(stale_plan.cpu(), fresh_plan.cpu()), "QLI fixture must detect a missing refresh"
    assert not torch.allclose(stale_output.cpu(), fresh_output.cpu(), atol=1e-3, rtol=1e-2), (
        "QSFA fixture must detect a missing refresh"
    )
    for actual_plan, expected_plan, actual, expected in snapshots:
        torch.testing.assert_close(actual_plan.cpu(), expected_plan.cpu(), atol=0, rtol=0)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got.cpu(), want.cpu(), atol=1e-3, rtol=1e-2)
