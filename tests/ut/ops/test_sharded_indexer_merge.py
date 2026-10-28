# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused candidate merge: byte-budget tiling and the FP32 comparator.

The pure-logic tests (byte-budget tiling and the FP32 id-key equivalence) run
on CPU. The fused Triton merge and ``distributed_topk`` paths require an Ascend
NPU and are skipped elsewhere.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.context_parallel.sharded_indexer import (
    MAX_GATHERED_CANDIDATE_BYTES,
    MIN_SINGLE_TILE_ROWS,
    PACKED_PAIR_BYTES,
    distributed_topk,
    gathered_candidate_row_tile,
    local_to_global,
    merge_topk_candidates,
)

try:
    import torch_npu  # noqa: F401

    NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    NPU_AVAILABLE = False

npu_only = pytest.mark.skipif(not NPU_AVAILABLE, reason="requires an Ascend NPU")

MAX_EXACT_FLOAT32_INTEGER = 1 << 24


# --------------------------------------------------------------------------- #
# Pure-logic tests (CPU).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rows", [0, 1, 63, 64, 65, 4096])
@pytest.mark.parametrize("world_size,local_k", [(1, 2048), (2, 7), (8, 2048), (4, 128)])
def test_row_tile_respects_byte_budget(rows, world_size, local_k):
    tile = gathered_candidate_row_tile(rows, world_size, local_k)
    if rows == 0:
        assert tile == 0
        return
    assert tile >= MIN_SINGLE_TILE_ROWS
    # Above the guaranteed single-tile ceiling the gathered buffer stays within
    # budget; at or below it the floor guarantees one tile regardless of budget.
    assert (
        tile * world_size * local_k * PACKED_PAIR_BYTES <= MAX_GATHERED_CANDIDATE_BYTES
        or tile == MIN_SINGLE_TILE_ROWS
    )


def test_row_tile_is_single_iteration_for_decode_shapes():
    # DeepSeek-class decode: a handful of rows, K=2048, world up to 8.
    for rows in (1, 8, 64, 256, 1024):
        assert gathered_candidate_row_tile(rows, 8, 2048) >= rows


def test_row_tile_guarantees_single_tile_up_to_ceiling():
    # 32-way concurrency x 4 DSpark draft tokens -> 128 query rows, with headroom
    # to 256. Both must run in a single all_gather + merge for every DCP size,
    # even if the gathered workspace nominally exceeds the byte budget.
    for world_size in (1, 2, 4, 8):
        for rows in (1, 128, MIN_SINGLE_TILE_ROWS):
            assert gathered_candidate_row_tile(rows, world_size, 2048) >= rows
    # The floor binds (overrides the budget) only under extreme world * K.
    assert gathered_candidate_row_tile(MIN_SINGLE_TILE_ROWS, 8, MAX_GATHERED_CANDIDATE_BYTES) == MIN_SINGLE_TILE_ROWS


def test_fp32_id_key_is_exact_and_order_preserving():
    # Token ids below 2**24 round-trip exactly through the FP32 sort key, so the
    # FP32 comparator (the AiCPU-avoiding path) matches an INT comparator.
    ids = torch.cat(
        [
            torch.arange(0, 4096, dtype=torch.int32),
            torch.tensor([MAX_EXACT_FLOAT32_INTEGER - 1, MAX_EXACT_FLOAT32_INTEGER - 2], dtype=torch.int32),
        ]
    )
    as_fp32 = ids.to(torch.float32)
    assert torch.equal(as_fp32.to(torch.int32), ids)
    assert torch.equal(torch.argsort(as_fp32, stable=True), torch.argsort(ids, stable=True))


@pytest.mark.parametrize("equal_scores", [False, True])
def test_reference_comparator_matches_global_topk(equal_scores):
    torch.manual_seed(5)
    topk, world, interleave, length = 48, 4, 8, 900
    scores = torch.ones(length) if equal_scores else torch.randn(length)
    candidates, candidate_scores = [], []
    for rank in range(world):
        owned = [i for i in range(length) if (i // interleave) % world == rank]
        ordered = sorted(owned, key=lambda i: (-scores[i].item(), i))[:topk]
        ids = torch.full((topk,), -1, dtype=torch.int32)
        vals = torch.full((topk,), -torch.inf)
        ids[: len(ordered)] = torch.tensor(ordered, dtype=torch.int32)
        vals[: len(ordered)] = scores[torch.tensor(ordered, dtype=torch.long)]
        candidates.append(ids)
        candidate_scores.append(vals)
    merged = merge_topk_candidates(torch.cat(candidates), torch.cat(candidate_scores), topk)
    expected = torch.argsort(scores, descending=True, stable=True)[:topk].to(torch.int32)
    assert torch.equal(merged[: len(expected)], expected)


# --------------------------------------------------------------------------- #
# Fused Triton merge tests (NPU).
# --------------------------------------------------------------------------- #
def _make_candidates(rows, world, local_k, interleave, seed):
    """Distinct per-rank candidates with ties, invalid ids and +-inf / NaN."""
    from vllm_ascend.ops.triton.sharded_indexer import pack_local_candidates

    torch.manual_seed(seed)
    globals_, scores, packed = [], [], []
    for rank in range(world):
        local = torch.randint(0, 131072, (rows, 1, local_k), dtype=torch.int32)
        value = torch.randn(rows, 1, local_k).bfloat16().float()
        if rows:
            local[..., -3:] = -1  # negative (invalid) ids
            value[..., 0] = float("nan")
            value[..., 1] = float("inf")
            value[..., 2] = -float("inf")
            if rows > 1:
                local[-1] = -1  # an entirely invalid row
            if rows > 2:
                value[1] = 1.0  # a full row of tied scores -> id-ascending order
        globals_.append(local_to_global(local, world, rank, interleave))
        scores.append(value)
        packed.append(pack_local_candidates(local.npu(), value.npu(), world, rank, interleave))
    return torch.cat(globals_, -1), torch.cat(scores, -1), torch.cat(packed, 0)


def _require_a5():
    from vllm_ascend.device.device_config import is_950

    torch.npu.set_device(0)
    if not is_950():
        pytest.skip("A5 specialized DCP kernels")


@npu_only
@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 4])
@pytest.mark.parametrize("rows", [1, 63, 64, 65])
@pytest.mark.parametrize("topk_mode", ["lt_world_k", "eq_local_k"])
def test_fused_merge_matches_reference(world, interleave, rows, topk_mode):
    from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates

    _require_a5()
    local_k = 128
    topk = local_k if topk_mode == "eq_local_k" else max(1, (world * local_k) // 3)
    global_ids, scores, packed = _make_candidates(rows, world, local_k, interleave, 11)
    expected = merge_topk_candidates(global_ids.npu(), scores.npu(), topk)
    actual = merge_packed_candidates(packed, rows, world, topk)
    assert torch.equal(actual.cpu(), expected.cpu())
    for rank in range(world):
        expected_local = merge_topk_candidates(
            global_ids.npu(), scores.npu(), topk, local_rank=rank, world_size=world, interleave=interleave
        )
        actual_local = merge_packed_candidates(packed, rows, world, topk, local_rank=rank, interleave=interleave)
        assert torch.equal(actual_local.cpu(), expected_local.cpu())


@npu_only
def test_fused_merge_handles_zero_rows():
    from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates

    _require_a5()
    packed = torch.empty((0, 2048, 2), dtype=torch.int32, device="npu")
    out = merge_packed_candidates(packed, 0, 8, 2048)
    assert out.shape == (0, 1, 2048)


def _fake_group(local, scores, world, interleave, rank_in_group, gather_calls):
    """Fake process group whose all_gather concatenates every rank's packed tile.

    All ranks share the same local candidates here; ``all_gather`` tracks the
    running row offset to reconstruct the tile range distributed_topk packed.
    """
    from vllm_ascend.ops.triton.sharded_indexer import pack_local_candidates

    offset = 0

    def all_gather(tensor, dim):
        nonlocal offset
        assert dim == 0
        start, offset = offset, offset + tensor.shape[0]
        gather_calls.append(tensor.shape[0])
        return torch.cat(
            [
                pack_local_candidates(local[start:offset], scores[start:offset], world, r, interleave)
                for r in range(world)
            ],
            0,
        )

    return SimpleNamespace(world_size=world, rank_in_group=rank_in_group, all_gather=all_gather)


@npu_only
@pytest.mark.parametrize("return_local", [False, True])
def test_distributed_topk_single_gather_within_budget(return_local):
    _require_a5()
    rows, world, topk, interleave = 64, 8, 2048, 768
    local = torch.randint(0, 131072, (rows, 1, topk), dtype=torch.int32).npu()
    scores = torch.randn(rows, 1, topk).float().npu()
    reference_ids = torch.cat([local_to_global(local, world, r, interleave) for r in range(world)], -1)
    reference_scores = scores.repeat(1, 1, world)
    for rank in range(world):
        gather_calls = []
        group = _fake_group(local, scores, world, interleave, rank, gather_calls)
        actual = distributed_topk(local, scores, group, topk, interleave, return_local=return_local)
        assert len(gather_calls) == 1
        expected = merge_topk_candidates(
            reference_ids,
            reference_scores,
            topk,
            local_rank=(rank if return_local else None),
            world_size=world,
            interleave=interleave,
        )
        assert torch.equal(actual.cpu(), expected.cpu())


@npu_only
def test_distributed_topk_tiles_across_budget_boundary(monkeypatch):
    import vllm_ascend.attention.context_parallel.sharded_indexer as module

    _require_a5()
    rows, world, topk, interleave = 70, 2, 64, 1
    monkeypatch.setattr(module, "MAX_GATHERED_CANDIDATE_BYTES", 32 * world * topk * module.PACKED_PAIR_BYTES)
    local = torch.randint(0, 4096, (rows, 1, topk), dtype=torch.int32).npu()
    scores = torch.randn(rows, 1, topk).float().npu()
    gather_calls = []
    group = _fake_group(local, scores, world, interleave, 0, gather_calls)
    out = distributed_topk(local, scores, group, topk, interleave)
    reference_ids = torch.cat([local_to_global(local, world, r, interleave) for r in range(world)], -1)
    expected = merge_topk_candidates(reference_ids, scores.repeat(1, 1, world), topk)
    assert len(gather_calls) > 1
    assert torch.equal(out.cpu(), expected.cpu())
