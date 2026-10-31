# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate transport and causal metadata for a token-sharded indexer."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sparse_index_remap import _a5_sort
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Bound the paired-sort live set to the Kimi Top-K shape.
MAX_FUSED_TOPK = 2048
MERGE_GROUP_RANKS = 4
PACK_ROWS_PER_PROGRAM = 8
PACK_COL_BLOCK = 256


@triton.jit(do_not_specialize=["ROWS"])
def _pack_candidates(
    indices,
    scores,
    packed,
    ROWS,
    index_row_stride: tl.constexpr,
    score_row_stride: tl.constexpr,
    index_col_stride: tl.constexpr,
    score_col_stride: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    SORT_LOG2: tl.constexpr = 0,
    query_start_loc=None,
    REQUESTS: tl.constexpr = 0,
    ROW_OFFSET: tl.constexpr = 0,
    MASK_PADDED: tl.constexpr = False,
):
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :]
    lanes = tl.program_id(1) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)[None, :]
    row = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    mask = (col < K) & (row < ROWS)
    if MASK_PADDED:
        mask = mask & (row + ROW_OFFSET < tl.load(query_start_loc + REQUESTS))
    local = tl.load(indices + row * index_row_stride + col * index_col_stride, mask, -1)
    # A5 exposes its native BF16 comparator; A3 already produces FP32.
    score = tl.load(scores + row * score_row_stride + col * score_col_stride, mask, -float("inf")).to(tl.float32)
    valid = (local >= 0) & (tl.abs(score) < float("inf"))
    local = tl.where(valid, local, 0).to(tl.int32)
    # Recover the remainder algebraically so mapping needs only one division.
    local_block = local // INTERLEAVE
    global_id = local + (local_block * (WORLD - 1) + RANK) * INTERLEAVE
    global_id = tl.where(valid, global_id, -1)
    score = tl.where(valid, score, -float("inf"))
    if SORT_LOG2:
        # Sorting before the exchange distributes this work across DCP ranks.
        # Invalid IDs must follow every valid ID when comparator scores tie.
        score, ordered_ids = _sort_candidate_pairs(
            tl.reshape(score, (BLOCK,)),
            tl.reshape(tl.where(valid, global_id.to(tl.float32), float("inf")), (BLOCK,)),
            SORT_LOG2,
        )
        global_id = tl.reshape(tl.where(tl.abs(score) < float("inf"), ordered_ids, -1).to(tl.int32), (1, BLOCK))
        score = tl.reshape(score, (1, BLOCK))
    pair = tl.reshape(tl.join(global_id, score.to(tl.int32, bitcast=True)), (ROWS_PER_PROGRAM, 2 * BLOCK))
    tl.store(packed + row * K * 2 + lanes, pair, (lanes < 2 * K) & (row < ROWS))


@triton.jit
def _unpack_candidates(
    packed, id_keys, scores, ROWS: tl.constexpr, K: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    tiles = tl.cdiv(K, BLOCK)
    rank = tl.program_id(1) // tiles
    tile = tl.program_id(1) - rank * tiles
    col = tile * BLOCK + tl.arange(0, BLOCK)
    lanes = tile * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    source = (rank * ROWS + row) * (2 * K) + lanes
    pair = tl.load(packed + source, lanes < K * 2, 0)
    idx, bits = tl.split(tl.reshape(pair, (BLOCK, 2)))
    score = bits.to(tl.float32, bitcast=True)
    # Model length is guarded at 2**24 by AscendSFAIndexer. Every valid ID
    # is therefore exact in the FP32 sort key; invalid entries sort last.
    key = tl.where(idx.to(tl.float32) >= 0, idx.to(tl.float32), float("inf"))
    tl.store(id_keys + row * WORLD * K + rank * K + col, key, col < K)
    tl.store(scores + row * WORLD * K + rank * K + col, score, col < K)


@triton.jit
def _finalize_candidates(
    idx,
    score,
    col,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = -1,
    INTERLEAVE: tl.constexpr = 1,
):
    valid = (col < K) & (tl.abs(score) < float("inf"))
    # Avoid converting the invalid +inf sentinel to an integer.
    result = tl.where(valid, idx, -1).to(tl.int32)
    if RANK >= 0:
        # Global score/ID selection is already complete. Sort unique position
        # keys only to compact this owner's winners without reordering ties.
        block = result // INTERLEAVE
        cycle = block // WORLD
        owner = block - cycle * WORLD
        keep = (col < K) & valid & (result >= 0) & (owner == RANK)
        local = cycle * INTERLEAVE + (result - block * INTERLEAVE)
        order = _a5_sort(tl.where(keep, col.to(tl.float32), float("inf")), descending=False)
        lookup = tl.minimum(order, BLOCK - 1).to(tl.int32)
        selected = tl.gather(local.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
        result = tl.where(order < float("inf"), selected, -1)
    return result


@triton.jit
def _select_candidates(
    selected_keys,
    sorted_scores,
    output,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = -1,
    INTERLEAVE: tl.constexpr = 1,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(sorted_scores + row * N + col, col < K, -float("inf"))
    idx = tl.load(selected_keys + row * K + col, col < K, 0)
    result = _finalize_candidates(idx, score, col, K, BLOCK, WORLD, RANK, INTERLEAVE)
    tl.store(output + row * K + col, result, col < K)


@triton.jit
def _sort_candidate_pairs(scores, ids, LOG_BLOCK: tl.constexpr, FIRST_STAGE: tl.constexpr = 1):
    """Exact score-desc/ID-asc order; the value-only A5 sort loses ID ties."""
    col = tl.arange(0, 1 << LOG_BLOCK)
    # Keep compare/exchange buffers loop-carried. Fully unrolling the sorting
    # network makes the A5 compiler retain >1 MiB of stage temporaries.
    for stage in tl.range(FIRST_STAGE, LOG_BLOCK + 1, loop_unroll_factor=1):
        for step in tl.range(stage - 1, -1, -1, loop_unroll_factor=1):
            partner = col ^ (1 << step)
            other_scores = tl.gather(scores, partner, 0)
            other_ids = tl.gather(ids, partner, 0)
            other_better = (other_scores > scores) | ((other_scores == scores) & (other_ids < ids))
            keep_better = ((col & (1 << stage)) == 0) == ((col & (1 << step)) == 0)
            # Equal score/ID pairs are interchangeable, including signed zero.
            swap = other_better == keep_better
            scores = tl.where(swap, other_scores, scores)
            ids = tl.where(swap, other_ids, ids)
    return scores, ids


@triton.jit(do_not_specialize=["ROWS"])
def _merge_candidates(
    packed,
    output,
    ROWS,
    LOCAL_K: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    PRESORTED: tl.constexpr = False,
    OWNER_WORLD: tl.constexpr = 0,
):
    # A program owns each complete row. TopK state stays in UB; no program
    # reads another program's intermediate values or needs a global barrier.
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, BLOCK)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        best_ids = tl.full((BLOCK,), float("inf"), tl.float32)
        best_scores = tl.full((BLOCK,), -float("inf"), tl.float32)
        for rank in range(WORLD):
            for start in range(0, LOCAL_K, BLOCK):
                source = (rank * ROWS + row) * (2 * LOCAL_K) + (start + col) * 2
                ids = tl.load(packed + source, start + col < LOCAL_K, -1).to(tl.float32)
                bits = tl.load(packed + source + 1, start + col < LOCAL_K, 0)
                scores = bits.to(tl.float32, bitcast=True)
                valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
                ids = tl.where(valid, ids, float("inf"))
                scores = tl.where(valid, scores, -float("inf"))
                if not PRESORTED:
                    scores, ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK)
                if rank == 0 and start == 0:
                    # The first sorted tile already is the exact current Top-K.
                    best_scores, best_ids = scores, ids
                else:
                    # The first bitonic compare discards the losing half. Its
                    # K winners remain bitonic; sorting the discarded K is wasted.
                    reverse = BLOCK - 1 - col
                    incoming_scores = tl.gather(scores, reverse, 0)
                    incoming_ids = tl.gather(ids, reverse, 0)
                    take = (incoming_scores > best_scores) | (
                        (incoming_scores == best_scores) & (incoming_ids < best_ids)
                    )
                    scores = tl.where(take, incoming_scores, best_scores)
                    ids = tl.where(take, incoming_ids, best_ids)
                    best_scores, best_ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK, LOG_BLOCK)
        result = _finalize_candidates(
            best_ids, best_scores, col, K, BLOCK, OWNER_WORLD if OWNER_WORLD else WORLD, RANK, INTERLEAVE
        )
        tl.store(output + row * K + col, result, col < K)


@triton.jit(do_not_specialize=["ROWS"])
def _merge_candidate_groups(
    packed,
    grouped,
    ROWS,
    LOCAL_K: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    GROUP_RANKS: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    PRESORTED: tl.constexpr,
):
    """Merge disjoint rank groups in parallel; emit sorted packed Top-K rows."""
    block: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, block)
    group = tl.program_id(1)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        best_ids = tl.full((block,), float("inf"), tl.float32)
        best_scores = tl.full((block,), -float("inf"), tl.float32)
        for offset in range(GROUP_RANKS):
            rank = group * GROUP_RANKS + offset
            if rank < WORLD:
                for start in range(0, LOCAL_K, block):
                    source = (rank * ROWS + row) * (2 * LOCAL_K) + (start + col) * 2
                    ids = tl.load(packed + source, start + col < LOCAL_K, -1).to(tl.float32)
                    bits = tl.load(packed + source + 1, start + col < LOCAL_K, 0)
                    scores = bits.to(tl.float32, bitcast=True)
                    valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
                    ids = tl.where(valid, ids, float("inf"))
                    scores = tl.where(valid, scores, -float("inf"))
                    if not PRESORTED:
                        scores, ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK)
                    if offset == 0 and start == 0:
                        best_scores, best_ids = scores, ids
                    else:
                        reverse = block - 1 - col
                        incoming_scores = tl.gather(scores, reverse, 0)
                        incoming_ids = tl.gather(ids, reverse, 0)
                        take = (incoming_scores > best_scores) | (
                            (incoming_scores == best_scores) & (incoming_ids < best_ids)
                        )
                        scores = tl.where(take, incoming_scores, best_scores)
                        ids = tl.where(take, incoming_ids, best_ids)
                        best_scores, best_ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK, LOG_BLOCK)
        destination = (group * ROWS + row) * (2 * K) + col * 2
        valid = tl.abs(best_scores) < float("inf")
        tl.store(grouped + destination, tl.where(valid, best_ids, -1).to(tl.int32))
        tl.store(grouped + destination + 1, best_scores.to(tl.int32, bitcast=True))


@triton.jit
def _load_packed_candidate(packed, address, mask):
    idx = tl.load(packed + address, mask, -1).to(tl.float32)
    bits = tl.load(packed + address + 1, mask, 0)
    score = bits.to(tl.float32, bitcast=True)
    valid = (idx >= 0) & (tl.abs(score) < float("inf"))
    return tl.where(valid, idx, float("inf")), tl.where(valid, score, -float("inf"))


@triton.jit(do_not_specialize=["ROWS"])
def _merge_sorted_pairs(
    packed,
    result,
    ROWS,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    OWNER_WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    FINAL: tl.constexpr,
):
    """Find each output position in two presorted lists by parallel partition."""
    block: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, block)
    pair = tl.program_id(1)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        left = (2 * pair * ROWS + row) * (2 * K)
        right = ((2 * pair + 1) * ROWS + row) * (2 * K)
        right_exists = 2 * pair + 1 < WORLD
        needed = col + 1
        low = tl.maximum(needed - K, 0)
        high = tl.minimum(needed, K)
        # Largest number of left-list entries that can occupy the prefix.
        # Ties use global ID, matching _sort_candidate_pairs exactly.
        for _ in range(LOG_BLOCK + 1):
            middle = (low + high + 1) // 2
            from_right = needed - middle
            left_id, left_score = _load_packed_candidate(packed, left + (middle - 1) * 2, middle > 0)
            right_id, right_score = _load_packed_candidate(
                packed, right + from_right * 2, right_exists & (from_right < K)
            )
            left_before_right = (left_score > right_score) | (
                (left_score == right_score) & (left_id <= right_id)
            )
            accepted = (middle == 0) | (from_right == K) | left_before_right
            searching = low < high
            low = tl.where(searching & accepted, middle, low)
            high = tl.where(searching & ~accepted, middle - 1, high)
        from_left = low
        from_right = needed - from_left
        left_id, left_score = _load_packed_candidate(packed, left + (from_left - 1) * 2, from_left > 0)
        right_id, right_score = _load_packed_candidate(
            packed, right + (from_right - 1) * 2, right_exists & (from_right > 0)
        )
        left_before_right = (left_score > right_score) | (
            (left_score == right_score) & (left_id <= right_id)
        )
        choose_left = (from_right == 0) | ((from_left > 0) & ~left_before_right)
        selected_id = tl.where(choose_left, left_id, right_id)
        selected_score = tl.where(choose_left, left_score, right_score)
        if FINAL:
            selected = _finalize_candidates(
                selected_id, selected_score, col, K, block, OWNER_WORLD, RANK, INTERLEAVE
            )
            tl.store(result + row * K + col, selected, col < K)
        else:
            destination = (pair * ROWS + row) * (2 * K) + col * 2
            valid = tl.abs(selected_score) < float("inf")
            tl.store(result + destination, tl.where(valid, selected_id, -1).to(tl.int32), col < K)
            tl.store(result + destination + 1, selected_score.to(tl.int32, bitcast=True), col < K)


def select_local_candidates(indices, scores, world_size: int, rank: int, interleave: int, *, out=None):
    """Fuse final score masking, local remap and stable compaction on A5."""
    output = torch.empty_like(indices, dtype=torch.int32) if out is None else out
    if indices.numel() == 0:
        return output
    topk = indices.shape[-1]
    rows = indices.numel() // topk
    _select_candidates[(rows, 1)](
        indices,
        scores,
        output,
        scores.numel() // rows,
        topk,
        triton.next_power_of_2(topk),
        WORLD=world_size,
        RANK=rank,
        INTERLEAVE=interleave,
    )
    return output


@triton.jit
def _prepare_dcp_sort_inputs(
    indices,
    scores,
    query_start_loc,
    keys,
    values,
    REQUESTS: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    active = (row + ROW_OFFSET < tl.load(query_start_loc + REQUESTS)) & (col < K)
    idx = tl.load(indices + row * K + col, active, -1)
    score = tl.load(scores + row * K + col, active, -float("inf")).to(tl.float32)
    valid = active & (idx >= 0) & (tl.abs(score) < float("inf"))
    tl.store(keys + row * K + col, tl.where(valid, idx.to(tl.float32), float("inf")), col < K)
    tl.store(values + row * K + col, tl.where(valid, score, -float("inf")), col < K)


def _sort_local_candidates(indices, scores, query_start_loc=None, row_offset=0):
    """Return exact FP32 ID keys and scores in score-desc/ID-asc order."""
    if query_start_loc is None:
        valid = (indices >= 0) & torch.isfinite(scores)
        keys = torch.where(valid, indices.to(torch.float32), float("inf"))
        values = torch.where(valid, scores, -torch.inf).float()
    else:
        keys = torch.empty(indices.shape, dtype=torch.float32, device=indices.device)
        values = torch.empty_like(keys)
        rows, _, k = indices.shape
        _prepare_dcp_sort_inputs[(rows, triton.cdiv(k, 256))](
            indices, scores, query_start_loc, keys, values, query_start_loc.numel() - 1, row_offset, k, 256
        )
    # For one owner the local-to-global mapping is strictly increasing.
    # The backend's 2**24 length bound makes these FP32 ID keys exact.
    sorted_keys, id_order = torch.sort(keys, dim=-1, stable=True)
    values = torch.gather(values, -1, id_order)
    ordered_scores, score_order = torch.sort(values, dim=-1, descending=True, stable=True)
    # Reuse sort values instead of gathering INT64 permutations. Pack restores
    # INT32 IDs and masks the +inf keys belonging to invalid scores.
    return torch.gather(sorted_keys, -1, score_order), ordered_scores


def pack_local_candidates(
    indices,
    scores,
    world_size: int,
    rank: int,
    interleave: int,
    *,
    sort_candidates=False,
    query_start_loc=None,
    row_offset=0,
):
    """Transport exact ID/score bits, optionally establishing local sort order."""
    if query_start_loc is not None and scores.dtype != torch.float32:
        raise TypeError("A3 DCP QLI requires native FP32 scores; rebuild the extension and PR48 OPP together")
    rows, _, topk = indices.shape
    packed = torch.empty((rows, topk, 2), dtype=torch.int32, device=indices.device)
    if rows:
        if sort_candidates:
            indices, scores = _sort_local_candidates(indices, scores, query_start_loc, row_offset)
        block = PACK_COL_BLOCK
        rows_per_program = PACK_ROWS_PER_PROGRAM
        _pack_candidates[(triton.cdiv(rows, rows_per_program), triton.cdiv(topk, block))](
            indices,
            scores,
            packed,
            rows,
            indices.stride(0),
            scores.stride(0),
            indices.stride(-1),
            scores.stride(-1),
            topk,
            world_size,
            rank,
            interleave,
            block,
            rows_per_program,
            0,
            query_start_loc if query_start_loc is not None else indices,
            query_start_loc.numel() - 1 if query_start_loc is not None else 0,
            row_offset,
            query_start_loc is not None and not sort_candidates,
        )
    return packed


def merge_packed_candidates(
    packed,
    rows: int,
    world_size: int,
    topk: int,
    *,
    local_rank: int | None = None,
    interleave: int = 1,
    out=None,
    presorted=False,
    algorithm=None,
):
    """Fuse exact Top-K and owner compaction; presorted refers to each rank's row."""
    if algorithm is None:
        from vllm_ascend import envs

        algorithm = envs.VLLM_ASCEND_DCP_MERGE_ALGORITHM
    if algorithm not in {"baseline", "grouped", "merge_path"}:
        raise ValueError(f"Unknown DCP merge algorithm: {algorithm}")
    local_k = packed.shape[1]
    owner_world = world_size
    output = torch.empty((rows, 1, topk), dtype=torch.int32, device=packed.device) if out is None else out
    if rows == 0:
        return output
    # Smaller K can trigger consolidateToTail in the A5 VF compiler.
    # Keep the existing fallback outside the validated Kimi Top-K shape.
    if topk == MAX_FUSED_TOPK:
        init_device_properties_triton()
        programs = min(rows, get_vectorcore_num())
        block = triton.next_power_of_2(topk)
        if algorithm == "merge_path" and presorted and local_k == topk and world_size > 1:
            remaining = world_size
            while remaining > 1:
                pairs = triton.cdiv(remaining, 2)
                final = pairs == 1
                merged = (
                    output
                    if final
                    else torch.empty((pairs * rows, topk, 2), dtype=torch.int32, device=packed.device)
                )
                _merge_sorted_pairs[(programs, pairs)](
                    packed,
                    merged,
                    rows,
                    topk,
                    remaining,
                    owner_world,
                    -1 if local_rank is None else local_rank,
                    interleave,
                    block.bit_length() - 1,
                    final,
                )
                packed, remaining = merged, pairs
            return output
        if algorithm == "grouped" and world_size > MERGE_GROUP_RANKS:
            groups = triton.cdiv(world_size, MERGE_GROUP_RANKS)
            grouped = torch.empty((groups * rows, topk, 2), dtype=torch.int32, device=packed.device)
            _merge_candidate_groups[(programs, groups)](
                packed,
                grouped,
                rows,
                local_k,
                topk,
                world_size,
                MERGE_GROUP_RANKS,
                block.bit_length() - 1,
                presorted,
                multibuffer=False,
            )
            packed, local_k, world_size, presorted = grouped, topk, groups, True
        _merge_candidates[(programs,)](
            packed,
            output,
            rows,
            local_k,
            topk,
            world_size,
            -1 if local_rank is None else local_rank,
            interleave,
            block.bit_length() - 1,
            presorted,
            owner_world,
            multibuffer=False,
        )
        return output
    count = world_size * local_k
    keys = torch.empty((rows, count), dtype=torch.float32, device=packed.device)
    values = torch.empty_like(keys)
    block = min(2048, triton.next_power_of_2(local_k))
    _unpack_candidates[(rows, world_size * triton.cdiv(local_k, block))](
        packed, keys, values, rows, local_k, world_size, block
    )
    sorted_keys, id_order = torch.sort(keys, dim=-1, stable=True)
    sorted_scores = torch.gather(values, -1, id_order)
    ordered_scores, score_order = torch.sort(sorted_scores, dim=-1, descending=True, stable=True)
    # Reuse both sorts' values instead of following two dependent random GM
    # indices in Triton. The native gather vectorizes the remaining lookup;
    # the final kernel only reads contiguous IDs and comparator scores.
    selected_keys = torch.gather(sorted_keys, -1, score_order[:, :topk])
    if local_rank is not None:
        select_local_candidates(
            selected_keys, ordered_scores, world_size, local_rank, interleave, out=output.view(rows, topk)
        )
        return output
    _select_candidates[(rows, triton.cdiv(topk, 256))](
        selected_keys,
        ordered_scores,
        output,
        count,
        topk,
        256,
    )
    return output


@triton.jit
def _local_lengths_small_batch(
    seq_lens,
    query_ends,
    key_lengths,
    visible_lengths,
    REQUESTS: tl.constexpr,
    ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    request = tl.arange(0, BLOCK_REQUESTS)
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    seq = tl.load(seq_lens + request, request < REQUESTS, 0).to(tl.int32)
    end = tl.load(query_ends + request, request < REQUESTS, 0).to(tl.int32)
    start = tl.load(query_ends + request - 1, (request > 0) & (request < REQUESTS), 0).to(tl.int32)
    if tl.program_id(0) == 0:
        local = seq // (WORLD * INTERLEAVE) * INTERLEAVE
        local += tl.minimum(tl.maximum(seq % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
        tl.store(key_lengths + request, local, request < REQUESTS)
    # All request bounds fit in UB for the common decode batches. A bounded
    # row/request mask avoids dependent random GM loads during binary search.
    own = (row[:, None] >= start[None, :]) & (row[:, None] < end[None, :])
    own &= request[None, :] < REQUESTS
    visible = tl.maximum(seq[None, :] - end[None, :] + row[:, None] + 1, 0)
    visible = tl.sum(tl.where(own, visible, 0), 1)
    local = visible // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(visible % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(visible_lengths + row, local, row < ROWS)


@triton.jit
def _local_lengths(
    seq_lens,
    query_ends,
    key_lengths,
    visible_lengths,
    REQUESTS: tl.constexpr,
    ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(seq_lens + offsets, offsets < REQUESTS, 0)
    local = length // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(length % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(key_lengths + offsets, local, offsets < REQUESTS)
    # Upper_bound on device query ends also handles empty requests. Values
    # change on graph replay without rebuilding or copying a CPU row map.
    lower = tl.full((BLOCK,), 0, tl.int32)
    upper = tl.full((BLOCK,), REQUESTS, tl.int32)
    for _ in range(STEPS):
        mid = (lower + upper) // 2
        end = tl.load(query_ends + mid, mid < REQUESTS, 2147483647)
        right = (mid < REQUESTS) & (end <= offsets)
        lower = tl.where(right, mid + 1, lower)
        upper = tl.where(right, upper, mid)
    request = tl.minimum(lower, REQUESTS - 1)
    seq = tl.load(seq_lens + request)
    end = tl.load(query_ends + request)
    total = tl.load(query_ends + REQUESTS - 1)
    visible = tl.maximum(seq - end + offsets + 1, 0)
    visible = tl.where(offsets < total, visible, 0)
    local = visible // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(visible % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(visible_lengths + offsets, local, offsets < ROWS)


@triton.jit
def _zero_visible_lengths(visible_lengths, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(visible_lengths + row, 0, row < ROWS)


def build_local_lengths(
    seq_lens, query_ends, key_lengths, visible_lengths, world_size: int, rank: int, interleave: int
):
    """Write stable metadata buffers used by native causal local QLI."""
    requests, rows = seq_lens.numel(), visible_lengths.numel()
    if requests == 0:
        if rows:
            _zero_visible_lengths[(triton.cdiv(rows, 256),)](visible_lengths, rows, 256)
        return
    if requests <= 32 and rows:
        _local_lengths_small_batch[(triton.cdiv(rows, 32),)](
            seq_lens,
            query_ends,
            key_lengths,
            visible_lengths,
            requests,
            rows,
            world_size,
            rank,
            interleave,
            triton.next_power_of_2(requests),
            32,
        )
        return
    _local_lengths[(triton.cdiv(max(requests, rows), 128),)](
        seq_lens,
        query_ends,
        key_lengths,
        visible_lengths,
        requests,
        rows,
        world_size,
        rank,
        interleave,
        128,
        requests.bit_length(),
    )


@triton.jit
def _local_key_lengths(
    seq_lens,
    key_lengths,
    REQUESTS: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    seq = tl.load(seq_lens + request, request < REQUESTS, 0).to(tl.int32)
    cycle = WORLD * INTERLEAVE
    local = seq // cycle * INTERLEAVE
    local += tl.minimum(tl.maximum(seq % cycle - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(key_lengths + request, local, request < REQUESTS)


def build_local_key_lengths(seq_lens, key_lengths, world_size: int, rank: int, interleave: int) -> None:
    """Build local cache lengths when QLI computes causal rows internally."""
    requests = seq_lens.numel()
    if requests:
        _local_key_lengths[(triton.cdiv(requests, 128),)](
            seq_lens, key_lengths, requests, world_size, rank, interleave, 128
        )
