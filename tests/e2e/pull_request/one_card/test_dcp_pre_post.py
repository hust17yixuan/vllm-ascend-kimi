# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 DCP transport/metadata against the stable PyTorch comparator."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.context_parallel.sharded_indexer import (
    local_to_global,
    local_visible_lengths,
    merge_topk_candidates,
    query_visible_lengths,
)
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine, pack_dcp_output_lse
from vllm_ascend.ops.triton.sharded_indexer import (
    build_local_lengths,
    merge_packed_candidates,
    pack_local_candidates,
)
from vllm_ascend.ops.triton.sparse_index_remap import remap_sparse_indices_triton


@pytest.fixture(autouse=True)
def a5_device():
    torch.npu.set_device(0)
    if not is_950():
        pytest.skip("A5 specialized DCP kernels")


@pytest.mark.parametrize(
    "rows,world,interleave,topk", [(1, 2, 1, 31), (7, 8, 128, 2048), (16, 2, 768, 2048), (64, 8, 1, 2048)]
)
@pytest.mark.parametrize("equal_scores", [False, True])
def test_candidate_transport(rows, world, interleave, topk, equal_scores):
    torch.manual_seed(17)
    packed, ids, values = [], [], []
    for rank in range(world):
        local = torch.randint(0, 131072, (rows, 1, topk), dtype=torch.int32)
        scores = torch.randn(rows, 1, topk).bfloat16().float()
        if equal_scores:
            scores.fill_(1)
        local[..., -3:] = -1
        scores[..., 0] = float("nan")
        scores[..., 1] = float("inf")
        scores[..., 2] = -float("inf")
        ids.append(local_to_global(local, world, rank, interleave))
        values.append(scores)
        # Non-contiguous views exercise the transport's independent strides.
        local_device = torch.stack((local, local), -1).npu()[..., 0]
        score_device = torch.stack((scores, scores), -1).npu()[..., 1]
        packed.append(pack_local_candidates(local_device, score_device, world, rank, interleave))
    expected = merge_topk_candidates(torch.cat(ids, -1), torch.cat(values, -1), topk)
    actual = merge_packed_candidates(torch.cat(packed, 0), rows, world, topk)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("world,interleave", [(2, 1), (8, 128), (8, 768)])
@pytest.mark.parametrize("requests", [4, 32, 33])
def test_local_lengths_changed_graph_inputs(world, interleave, requests):
    seq = torch.tensor([0, 7, 131072, 1048576] + [1048576] * (requests - 4), dtype=torch.int32).npu()
    ends = torch.tensor([0, 2, 6, 14] + [14] * (requests - 4), dtype=torch.int32).npu()
    keys = torch.empty_like(seq)
    visible = torch.empty((17, 1), dtype=torch.int32, device="npu")
    rank = world - 1
    for _ in range(3):
        build_local_lengths(seq, ends, keys, visible, world, rank, interleave)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build_local_lengths(seq, ends, keys, visible, world, rank, interleave)
    for new_ends in ([0, 2, 6, 14], [1, 1, 5, 12], [0, 0, 0, 0]):
        ends.copy_(torch.tensor(new_ends + [new_ends[-1]] * (requests - 4), dtype=torch.int32).npu())
        graph.replay()
        rows = torch.arange(17)
        request_ids = torch.searchsorted(ends.cpu(), rows, right=True).clamp(max=requests - 1)
        global_visible = query_visible_lengths(seq.cpu(), ends.cpu(), rows, request_ids)
        assert torch.equal(keys.cpu(), local_visible_lengths(seq.cpu(), world, rank, interleave))
        assert torch.equal(visible.cpu().flatten(), local_visible_lengths(global_visible, world, rank, interleave))
    graph.reset()


@pytest.mark.parametrize(
    "rows,topk,interleave", [(1, 1, 1), (7, 31, 128), (16, 2048, 768), (256, 2048, 1), (17, 4096, 128)]
)
def test_remap_repeated_and_empty(rows, topk, interleave):
    torch.manual_seed(23)
    source = torch.randint(-1, 1048576, (rows, 1, topk), dtype=torch.int32)
    source[0].fill_(-1)
    if rows > 1:
        source[1].fill_(7 * interleave)
    expected = torch.full_like(source, -1)
    for row in range(rows):
        idx = source[row, 0]
        valid = (idx >= 0) & ((idx // interleave) % 8 == 7)
        local = idx[valid] // (8 * interleave) * interleave + idx[valid] % interleave
        expected[row, 0, : local.numel()] = local
    data = source.npu()
    for _ in range(30):
        assert torch.equal(remap_sparse_indices_triton(data, 8, 7, interleave).cpu(), expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = remap_sparse_indices_triton(data, 8, 7, interleave)
    for _ in range(30):
        graph.replay()
    assert torch.equal(actual.cpu(), expected)
    graph.reset()


@pytest.mark.parametrize(
    "tokens,heads,world,scatter_dim,dtype",
    [
        (1, 96, 8, 1, torch.bfloat16),
        (16, 96, 8, 1, torch.bfloat16),
        (256, 96, 2, 1, torch.bfloat16),
        (8, 12, 2, 0, torch.float16),
        (17, 96, 2, 1, torch.float32),
    ],
)
def test_pack_from_softmax_statistics(tokens, heads, world, scatter_dim, dtype):
    torch.manual_seed(29)
    output = torch.randn(tokens, heads, 512, dtype=dtype, device="npu")
    maxima = torch.randn(heads, tokens, 1, device="npu").transpose(0, 1)
    totals = torch.rand(tokens, heads, 2, device="npu")[..., :1] + 0.01
    totals[0, 0] = 0
    maxima[0, 0] = -torch.inf
    expected = pack_dcp_output_lse(output, maxima + totals.log(), world, scatter_dim)
    actual = pack_dcp_output_lse(output, maxima, world, scatter_dim, softmax_sum=totals)
    # The encoded mantissa is not numerically ordered. Compare its decoded
    # result through the real merge, allowing only normal FP32 log rounding.
    expected_out = fused_dcp_lse_combine(expected, 512, scatter_dim)
    actual_out = fused_dcp_lse_combine(actual, 512, scatter_dim)
    torch.testing.assert_close(
        actual_out,
        expected_out,
        atol=2e-5 if dtype == torch.float32 else 0.008,
        rtol=2e-5 if dtype == torch.float32 else 0.008,
    )
