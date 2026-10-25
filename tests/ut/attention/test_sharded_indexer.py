# SPDX-License-Identifier: Apache-2.0
"""Global Top-K is exact under the native comparator without KV replication."""

import pytest
import torch

from vllm_ascend.attention.context_parallel.sharded_indexer import (
    local_to_global,
    local_visible_lengths,
    merge_topk_candidates,
    query_visible_lengths,
)


@pytest.mark.parametrize("interleave", [1, 128, 768])
@pytest.mark.parametrize("length", [0, 1, 767, 768, 1536, 6143, 6144, 12345])
def test_local_visibility_and_interleaved_indices(interleave, length):
    world = 8
    total = 0
    for rank in range(world):
        visible = local_visible_lengths(torch.tensor([length]), world, rank, interleave).item()
        ids = local_to_global(torch.arange(visible), world, rank, interleave)
        expected = [i for i in range(length) if (i // interleave) % world == rank]
        assert ids.tolist() == expected
        assert local_to_global(torch.tensor([-1]), world, rank, interleave).item() == -1
        total += visible
    assert total == length


@pytest.mark.parametrize("equal_scores", [False, True])
@pytest.mark.parametrize("length", [0, 1, 767, 2048, 6144, 17000])
def test_local_k_union_matches_full_history(equal_scores, length):
    torch.manual_seed(7)
    topk, world, interleave = 2048, 8, 768
    scores = torch.randn(length).bfloat16().float()
    if equal_scores:
        scores.fill_(1)
    candidates, candidate_scores = [], []
    for rank in range(world):
        local_count = local_visible_lengths(torch.tensor([length]), world, rank, interleave).item()
        global_ids = local_to_global(torch.arange(local_count), world, rank, interleave)
        local_scores = scores[global_ids.long()]
        # Native QLI uses the same score comparator and ascending local IDs.
        chosen = torch.argsort(local_scores, descending=True, stable=True)[:topk]
        ids = torch.full((topk,), -1, dtype=torch.int32)
        vals = torch.full((topk,), -torch.inf)
        ids[: len(chosen)] = global_ids[chosen]
        vals[: len(chosen)] = local_scores[chosen]
        candidates.append(ids)
        candidate_scores.append(vals)
    merged = merge_topk_candidates(torch.cat(candidates), torch.cat(candidate_scores), topk)
    expected = torch.argsort(scores, descending=True, stable=True)[:topk].to(torch.int32)
    assert torch.equal(merged[: len(expected)], expected)
    assert (merged[len(expected) :] == -1).all()


def test_all_global_winners_can_belong_to_one_rank():
    topk = 16
    ids = torch.arange(8 * topk, dtype=torch.int32).reshape(8, topk)
    scores = torch.zeros((8, topk))
    scores[5] = 10
    result = merge_topk_candidates(ids.flatten(), scores.flatten(), topk)
    assert torch.equal(result, ids[5])


def test_varlen_global_causality_and_graph_padding_without_positions():
    visible = query_visible_lengths(
        torch.tensor([10, 20]), torch.tensor([2, 5]), torch.arange(8), torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])
    )
    assert visible.tolist() == [9, 10, 18, 19, 20, 0, 0, 0]
