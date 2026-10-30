# SPDX-License-Identifier: Apache-2.0
"""Single-card A5 guard regression; no model weights or distributed launch.

This exercises real Triton and ACL replay with changing input contents. It is
not a reproduction of the production page fault or a multi-rank serving test.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.sharded_indexer import bound_dcp_candidates


def reference(indices, scores, starts, seqs, resident, rank, interleave, capacity):
    # Run the reference on CPU; keep device-side guard capture independent.
    rows = torch.arange(indices.shape[0])
    request = torch.searchsorted(starts[1:].contiguous(), rows, right=True)
    active = request < seqs.numel()
    safe = request.clamp_max(seqs.numel() - 1)
    visible = (seqs[safe] - starts[safe + 1] + rows + 1).clamp_min(0)
    local = visible // (8 * interleave) * interleave
    local += (visible % (8 * interleave) - rank * interleave).clamp(0, interleave)
    limit = torch.minimum(local, resident[safe]).clamp_max(capacity)
    valid = active[:, None, None] & (indices >= 0) & (indices < limit[:, None, None]) & torch.isfinite(scores)
    return torch.where(valid, indices, -1), torch.where(valid, scores, -torch.inf)


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("interleave", [1, 128])
@pytest.mark.parametrize("score_dtype", [torch.bfloat16, torch.float32])
def test_a5_dcp_guard_eager_and_graph_replay(rank, interleave, score_dtype):
    torch.npu.set_device(0)
    if not is_950():
        pytest.skip("A5 Triton candidate guard")
    rows, requests, topk = 128, 32, 2048
    indices = torch.zeros((rows, 1, topk), dtype=torch.int32, device="npu")
    scores = torch.zeros_like(indices, dtype=score_dtype)
    starts = torch.zeros(requests + 1, dtype=torch.int32, device="npu")
    seqs = torch.zeros(requests, dtype=torch.int32, device="npu")
    resident = torch.zeros_like(seqs)
    capacity = 137 * 128
    pointers = [x.data_ptr() for x in (indices, scores, starts, seqs, resident)]

    def run():
        return bound_dcp_candidates(
            indices,
            scores,
            starts,
            seqs,
            resident,
            world_size=8,
            rank=rank,
            interleave=interleave,
            table_token_capacity=capacity,
        )

    def inputs(step, batch):
        seq = torch.arange(requests, dtype=torch.int32) * 4096 + 4
        seq = torch.roll(seq, step)
        seq[0] = 4
        seq[batch:] = 0
        start = torch.arange(requests + 1, dtype=torch.int32).clamp_max(batch) * 4
        # Insert an empty request between nonempty rows as well as tail padding.
        start[2:] -= 4
        seq[1] = 0
        local = seq // (8 * interleave) * interleave
        local += (seq % (8 * interleave) - rank * interleave).clamp(0, interleave)
        ids = torch.arange(topk, dtype=torch.int32).expand(rows, 1, topk).clone()
        ids[:, :, 0] = -1
        ids[:, :, -1] = 2**31 - 1
        values = (torch.arange(topk, dtype=torch.float32) % 17).to(score_dtype).expand_as(ids).clone()
        values[:, :, 1] = torch.nan
        values[:, :, 2] = torch.inf
        return ids, values, start, seq, local

    def update(data):
        for dst, src in zip((indices, scores, starts, seqs, resident), data):
            dst.copy_(src)

    data = inputs(0, 32)
    update(data)
    # Compile and warm up before capturing the guard on a side stream.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()

    for step, batch in enumerate((32, 30, 31, 30, 32)):
        data = inputs(step, batch)
        wanted = reference(*data, rank, interleave, capacity)
        for graph_mode in (False, True):
            update(data)
            if graph_mode:
                graph.replay()
            else:
                run()
            torch.npu.synchronize()
            torch.testing.assert_close(indices.cpu(), wanted[0], rtol=0, atol=0)
            torch.testing.assert_close(scores.cpu(), wanted[1], rtol=0, atol=0)
    assert pointers == [x.data_ptr() for x in (indices, scores, starts, seqs, resident)]
