# SPDX-License-Identifier: Apache-2.0
"""Eager/graph validation of candidate transport and exact merge."""

import pytest
import torch

from vllm_ascend.attention.context_parallel.sharded_indexer import local_to_global, merge_topk_candidates
from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates, pack_local_candidates


@pytest.mark.parametrize("return_local", [False, True])
@torch.inference_mode()
def test_dcp128_uses_one_pack_one_collective_one_merge(monkeypatch, return_local):
    from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk
    from vllm_ascend.ops.triton import sharded_indexer as kernels

    calls = []

    class LaunchRecorder:
        def __init__(self, kernel, name):
            self.kernel, self.name = kernel, name

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def run(*args, **kwargs):
                calls.append(self.name)
                return launch(*args, **kwargs)

            return run

    class RepeatedCandidates:
        world_size, rank_in_group = 8, 7

        def all_gather(self, tensor, dim):
            calls.append("all_gather")
            return torch.cat([tensor] * self.world_size, dim=dim)

    rows, topk, interleave = 128, 2048, 768
    ids = torch.arange(topk, dtype=torch.int32).repeat(rows, 1, 1)
    scores = torch.ones(ids.shape, dtype=torch.bfloat16)
    global_ids = local_to_global(ids, 8, 7, interleave)
    expected = merge_topk_candidates(torch.cat([global_ids] * 8, -1), torch.cat([scores.float()] * 8, -1), topk)
    if return_local:
        expected = expected // (8 * interleave) * interleave + expected % interleave
    ids, scores = ids.npu(), scores.npu()
    monkeypatch.setattr(kernels, "_pack_candidates", LaunchRecorder(kernels._pack_candidates, "pack"))
    monkeypatch.setattr(kernels, "_merge_candidates", LaunchRecorder(kernels._merge_candidates, "merge"))

    def reject_extra_compute(*args, **kwargs):
        pytest.fail("Fused DCP128 path launched an extra torch sort/gather")

    with monkeypatch.context() as context:
        context.setattr(torch, "sort", reject_extra_compute)
        context.setattr(torch, "gather", reject_extra_compute)
        actual = distributed_topk(ids, scores, RepeatedCandidates(), topk, interleave, return_local=return_local)
    assert calls == ["pack", "all_gather", "merge"]
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("rows,world,topk", [(1, 1, 7), (65, 2, 31), (128, 8, 2048), (256, 8, 2048)])
@pytest.mark.parametrize("interleave", [128, 768])
@pytest.mark.parametrize("local_rank", [None, 0, 7])
@pytest.mark.parametrize("presorted", [False, True])
@torch.inference_mode()
def test_merge_matches_cpu_reference_and_graph(rows, world, topk, interleave, local_rank, presorted):
    torch.manual_seed(20261028)
    ids = torch.randint(0, 16384, (world, rows, 1, topk), dtype=torch.int32)
    scores = torch.randint(-2, 3, ids.shape).bfloat16()
    scores[..., :3] = torch.tensor([torch.nan, torch.inf, -torch.inf]).bfloat16()
    if rows > 1:
        ids[:, 0] = -1
    global_ids = torch.cat([local_to_global(ids[r], world, r, interleave) for r in range(world)], -1)
    expected = merge_topk_candidates(global_ids, torch.cat(list(scores.float()), -1), topk)
    if local_rank is not None:
        selected = expected.clone()
        expected.fill_(-1)
        for source, target in zip(selected[:, 0], expected[:, 0]):
            keep = source[(source >= 0) & ((source // interleave) % world == local_rank)]
            target[: keep.numel()] = keep // (world * interleave) * interleave + keep % interleave
    packed = torch.cat(
        [
            pack_local_candidates(ids[r].npu(), scores[r].npu(), world, r, interleave, sort_candidates=presorted)
            for r in range(world)
        ],
        0,
    )

    def run():
        return merge_packed_candidates(
            packed, rows, world, topk, local_rank=local_rank, interleave=interleave, presorted=presorted
        )

    actual = run()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = run()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(captured.cpu(), expected, atol=0, rtol=0)
    # Replay an empty batch, preserving pack's (-1, -inf) invalid pair.
    packed[..., 0].fill_(-1)
    packed[..., 1].fill_(torch.tensor(-torch.inf).view(torch.int32).item())
    graph.replay()
    torch.npu.synchronize()
    assert (captured == -1).all().item()


@pytest.mark.parametrize("near_ties", [False, True])
@pytest.mark.parametrize("presorted", [False, True])
@pytest.mark.parametrize("local_k,topk", [(33, 31), (2048, 2048)])
@torch.inference_mode()
def test_merge_preserves_fp32_scores_and_full_id_bits(near_ties, presorted, local_k, topk):
    world = 8
    ids = ((1 << 24) - torch.arange(world * local_k)).int().reshape(world, 1, local_k)
    scores = torch.ones(ids.shape)
    if near_ties:
        scores[0, 0, 0] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
        scores[0, 0, 1:3] = torch.tensor([-0.0, 0.0])
    packed = torch.stack((ids, scores.view(torch.int32)), -1).reshape(world, local_k, 2).npu()
    if presorted:
        packed = pack_local_candidates(ids.npu(), scores.npu(), 1, 0, 1, sort_candidates=True)
    expected = merge_topk_candidates(ids.reshape(1, 1, -1), scores.reshape(1, 1, -1), topk)
    actual = merge_packed_candidates(packed, 1, world, topk, presorted=presorted)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("algorithm", ["grouped", "merge_path"])
@pytest.mark.parametrize("world,rows", [(3, 1), (8, 48), (16, 48)])
@pytest.mark.parametrize("local_rank", [None, 0])
@torch.inference_mode()
def test_experimental_merge_matches_exact_topk(algorithm, world, rows, local_rank):
    """Exercise the 2048-token path, partial groups, ties and invalid tails."""
    topk, interleave = 2048, 768
    rank = torch.arange(world, dtype=torch.int32)[:, None, None]
    column = torch.arange(topk, dtype=torch.int32)[None, None, :]
    ids = (rank * 100_000 + column).expand(world, rows, topk).clone()
    scores = (topk - column // 2).float().expand(world, rows, topk).clone()
    # A representable FP32 difference around a tie catches accidental BF16 casts.
    scores[0, :, 0] = torch.nextafter(scores[0, :, 0], torch.full_like(scores[0, :, 0], float("inf")))
    ids[:, 0, -16:] = -1
    scores[:, 0, -16:] = -torch.inf
    packed = torch.stack((ids, scores.view(torch.int32)), -1).reshape(world * rows, topk, 2).npu()
    expected = merge_topk_candidates(
        ids.permute(1, 0, 2).reshape(rows, 1, -1),
        scores.permute(1, 0, 2).reshape(rows, 1, -1),
        topk,
    )
    if local_rank is not None:
        selected = expected.clone()
        expected.fill_(-1)
        for source, target in zip(selected[:, 0], expected[:, 0]):
            keep = source[(source >= 0) & ((source // interleave) % world == local_rank)]
            target[: keep.numel()] = keep // (world * interleave) * interleave + keep % interleave
    actual = merge_packed_candidates(
        packed, rows, world, topk, local_rank=local_rank, interleave=interleave,
        presorted=True, algorithm=algorithm,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("algorithm", ["grouped", "merge_path"])
@torch.inference_mode()
def test_experimental_merge_graph_replay(algorithm):
    rows, world, topk = 48, 16, 2048
    ids = torch.arange(world * topk, dtype=torch.int32).reshape(world, 1, topk).expand(world, rows, topk)
    scores = torch.arange(topk, 0, -1, dtype=torch.float32).reshape(1, 1, topk).expand(world, rows, topk)
    packed = torch.stack((ids, scores.view(torch.int32)), -1).reshape(world * rows, topk, 2).npu()

    def run():
        return merge_packed_candidates(packed, rows, world, topk, presorted=True, algorithm=algorithm)

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = run()
    graph.replay()
    torch.npu.synchronize()
    expected = merge_topk_candidates(
        ids.permute(1, 0, 2).reshape(rows, 1, -1),
        scores.permute(1, 0, 2).reshape(rows, 1, -1),
        topk,
    )
    torch.testing.assert_close(captured.cpu(), expected, atol=0, rtol=0)
    packed[..., 0].fill_(-1)
    packed[..., 1].fill_(torch.tensor(-torch.inf).view(torch.int32).item())
    graph.replay()
    torch.npu.synchronize()
    assert (captured == -1).all().item()
