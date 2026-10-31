# SPDX-License-Identifier: Apache-2.0
"""Execute experimental merge kernel bodies with NumPy pointer semantics."""

import numpy as np
import pytest

from test_dcp_kernels_cpu import Pointer, load_kernels


@pytest.mark.parametrize("world", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("rows,k", [(1, 8), (3, 16), (1, 2048)])
def test_grouped_and_merge_path_match_exact_topk(world, rows, k):
    tl, kernels = load_kernels(
        "vllm_ascend/ops/triton/sharded_indexer.py",
        (
            "_sort_candidate_pairs",
            "_finalize_candidates",
            "_merge_candidates",
            "_merge_candidate_groups",
            "_load_packed_candidate",
            "_merge_sorted_pairs",
        ),
    )
    rng = np.random.default_rng(20261031)
    packed = np.empty((world * rows, k, 2), dtype=np.int32)
    expected = np.full((rows, k), -1, dtype=np.int32)
    for row in range(rows):
        candidates = []
        for rank in range(world):
            items = []
            for col in range(k):
                idx = rank * 1000 + row * k + col
                score = np.float32(rng.integers(-2, 3))
                if (rank + row + col) % 7 != 0:
                    items.append((idx, score))
                    candidates.append((idx, score))
            items.sort(key=lambda item: (-item[1], item[0]))
            for col in range(k):
                idx, score = items[col] if col < len(items) else (-1, np.float32(-np.inf))
                packed[rank * rows + row, col] = (idx, np.asarray(score).view(np.int32))
        candidates.sort(key=lambda item: (-item[1], item[0]))
        expected[row, : min(k, len(candidates))] = [idx for idx, _ in candidates[:k]]

    log_k = k.bit_length() - 1
    groups = (world + 3) // 4
    grouped = np.empty((groups * rows, k, 2), dtype=np.int32)
    tl.grid = (rows, groups)
    for group in range(groups):
        for row in range(rows):
            tl.pid = (row, group)
            kernels["_merge_candidate_groups"](
                Pointer(packed), Pointer(grouped), rows, k, k, world, 4, log_k, True
            )
    grouped_output = np.empty((rows, k), dtype=np.int32)
    tl.grid = (rows,)
    for row in range(rows):
        tl.pid = (row,)
        kernels["_merge_candidates"](
            Pointer(grouped), Pointer(grouped_output), rows, k, k, groups, -1, 1, log_k, True, world
        )
    np.testing.assert_array_equal(grouped_output, expected)

    current = packed
    remaining = world
    while remaining > 1:
        pairs = (remaining + 1) // 2
        final = pairs == 1
        result = np.empty((rows, k), dtype=np.int32) if final else np.empty((pairs * rows, k, 2), dtype=np.int32)
        tl.grid = (rows, pairs)
        for pair in range(pairs):
            for row in range(rows):
                tl.pid = (row, pair)
                kernels["_merge_sorted_pairs"](
                    Pointer(current), Pointer(result), rows, k, remaining, world, -1, 1, log_k, final
                )
        current, remaining = result, pairs
    if world > 1:
        np.testing.assert_array_equal(current, expected)
