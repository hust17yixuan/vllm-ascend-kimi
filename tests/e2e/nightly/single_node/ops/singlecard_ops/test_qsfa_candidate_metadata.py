# SPDX-License-Identifier: Apache-2.0
"""A3 final-merge metadata and raw QSFA output/MAX/SUM equivalence."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import uses_native_int8_sparse_adaptor
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates

pytestmark = pytest.mark.skipif(
    not uses_native_int8_sparse_adaptor(get_current_hardware_profile()), reason="A3-only metadata entry"
)


@pytest.mark.parametrize("rows", [1, 24, 128])
@pytest.mark.parametrize("return_lse", [False, True])
def test_candidate_metadata_meta_shapes(rows, return_lse):
    query = torch.empty(rows, 128, 576, dtype=torch.bfloat16, device="meta")
    kv = torch.empty(4098, 128, 1, 656, dtype=torch.int8, device="meta")
    result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_a3_metadata(
        query,
        kv,
        kv,
        torch.empty(rows, 1, 2048, dtype=torch.int32, device="meta"),
        torch.empty(rows, 2, dtype=torch.int32, device="meta"),
        576**-0.5,
        layout_query="TND",
        layout_kv="PA_BSND",
        return_softmax_lse=return_lse,
    )
    assert result[0].shape == (rows, 128, 512)
    assert result[0].dtype == torch.bfloat16
    for statistics in result[1:]:
        assert statistics.shape == ((1, rows, 128) if return_lse else (0,))
        assert statistics.dtype == torch.float32


def make_case(dtype, *, pages=128):
    rows, heads, topk, length = 24, 128, 2048, 8192
    query = torch.randn(rows, heads, 576, dtype=dtype, device="npu") * 0.1
    kv = torch.zeros(pages, 128, 1, 656, dtype=torch.int8, device="npu")
    kv[..., :512].random_(-16, 16)
    kv[..., -16:] = torch.full((*kv.shape[:-1], 4), 0.01, device="npu").view(torch.int8)
    indices = torch.full((rows, 1, topk), -1, dtype=torch.int32, device="npu")
    metadata = torch.empty((rows, 2), dtype=torch.int32, device="npu")
    counts = [0, 1, 31, 32, 33, 127, 128, 129, 2016, 2017, 2047, 2048] * 2
    # Shared pages are enough for operator equivalence; no extra model load.
    for row, count in enumerate(counts):
        indices[row, 0, :count] = torch.randperm(length, device="npu", dtype=torch.int32)[:count]
    metadata[:, 0] = torch.tensor(counts, dtype=torch.int32, device="npu")
    metadata[:, 1] = indices.amax(dim=(1, 2))
    kwargs = dict(
        query=query,
        key=kv,
        value=kv,
        sparse_indices=indices,
        block_table=torch.arange(64, dtype=torch.int32, device="npu").repeat(6, 1),
        actual_seq_lengths_query=torch.arange(4, rows + 1, 4, dtype=torch.int32, device="npu"),
        actual_seq_lengths_kv=torch.full((6,), length, dtype=torch.int32, device="npu"),
        scale_value=576**-0.5,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        return_softmax_lse=True,
    )
    return kwargs, metadata


def assert_within_ulps(actual, expected, max_ulps):
    actual, expected = actual.cpu(), expected.cpu()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.all(torch.isfinite(actual)) and torch.all(torch.isfinite(expected))
    assert expected.dtype in (torch.float16, torch.bfloat16, torch.float32)
    bit_type = torch.int32 if expected.dtype == torch.float32 else torch.int16

    def ordered_bits(value):
        bits = value.contiguous().view(bit_type).to(torch.int64)
        return torch.where(bits < 0, torch.iinfo(bit_type).min - bits, bits)

    distance = (ordered_bits(actual) - ordered_bits(expected)).abs()
    assert torch.all(distance <= max_ulps), distance.max()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_qsfa_metadata_output_and_raw_stats(dtype):
    torch.manual_seed(20261031)
    kwargs, metadata = make_case(dtype)
    old = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
    new = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_a3_metadata

    def check():
        expected = old(**kwargs)
        actual = new(**kwargs, candidate_metadata=metadata)
        # Mainline still processes the masked suffix. Removing it changes the
        # floating-point reduction order: bound this to one output ULP / two
        # FP32 SUM ULPs; MAX and unchanged extents must remain bit-identical.
        assert_within_ulps(actual[0], expected[0], 1)
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
        assert_within_ulps(actual[2], expected[2], 2)
        strict = (metadata[:, 0] <= 0) | (metadata[:, 0] >= 2017) | (metadata[:, 1] >= 8192)
        for index, (result, reference) in enumerate(zip(actual, expected)):
            if index == 0:
                torch.testing.assert_close(result[strict], reference[strict], atol=0, rtol=0)
            else:
                torch.testing.assert_close(result[:, strict], reference[:, strict], atol=0, rtol=0)
        return actual

    check()
    # Disabling metadata retains the original computation for every row.
    for result, reference in zip(new(**kwargs, candidate_metadata=torch.full_like(metadata, -1)), old(**kwargs)):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    # An uncertified row can contain holes: -1 requests the old behavior.
    kwargs["sparse_indices"][3, 0, 0] = -1
    metadata[3] = -1
    check()
    # Reject metadata inconsistent with the current local KV/causal bound.
    metadata[4, 1] = 8192
    check()
    kwargs["sparse_mode"] = 3
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = new(**kwargs, candidate_metadata=metadata)
    kwargs["sparse_indices"].fill_(-1)
    metadata[:, 0].zero_()
    metadata[:, 1].fill_(-1)
    expected = old(**kwargs)
    graph.replay()
    torch.npu.synchronize()
    for result, reference in zip(captured, expected):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    kwargs["actual_seq_lengths_kv"].zero_()
    check()


@pytest.mark.parametrize("presorted", [False, True])
@torch.inference_mode()
def test_merge_metadata_matches_final_indices_and_replays(presorted):
    rows, world, topk = 24, 16, 2048
    ids = torch.arange(topk, dtype=torch.int32).repeat(world, rows, 1)
    scores = torch.ones_like(ids, dtype=torch.float32)
    ids[0, 0] = -1
    scores[0, 0] = -torch.inf
    ids = ids * world + torch.arange(world, dtype=torch.int32)[:, None, None]
    # The sorted test uses identical score/global-ID ascending rows.
    packed = torch.stack((ids, scores.view(torch.int32)), -1).reshape(world * rows, topk, 2).npu()
    metadata = torch.empty((rows, 2), dtype=torch.int32, device="npu")

    def run():
        return merge_packed_candidates(
            packed, rows, world, topk, local_rank=0, presorted=presorted, candidate_metadata=metadata
        )

    actual = run()
    torch.testing.assert_close(metadata[:, 0], (actual >= 0).sum((1, 2)).int())
    torch.testing.assert_close(metadata[:, 1], actual.amax((1, 2)))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run()
    packed[..., 0].fill_(-1)
    graph.replay()
    torch.npu.synchronize()
    assert torch.all(captured == -1)
    assert torch.all(metadata[:, 0] == 0)
    assert torch.all(metadata[:, 1] == -1)
