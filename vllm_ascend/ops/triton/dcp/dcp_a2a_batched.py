# SPDX-License-Identifier: Apache-2.0
"""Batch independent DCP rows while keeping DCP rank accumulation sequential.

Eight D=512 rows use 16 KiB for the FP32 accumulator. The rank dimension
is streamed, so it does not multiply the accumulator size.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def _encode_dcp_lse_kernel(
    maxima,
    sums,
    encoded,
    MAX_T: tl.constexpr,
    MAX_H: tl.constexpr,
    SUM_T: tl.constexpr,
    SUM_H: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    FROM_STATS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks = tl.cdiv(ROWS, BLOCK)
    per_core = tl.cdiv(blocks, tl.num_programs(0))
    begin = tl.program_id(0) * per_core
    for tile in range(begin, tl.minimum(begin + per_core, blocks)):
        row = tile * BLOCK + tl.arange(0, BLOCK)
        token = row // HEADS
        head = row - token * HEADS
        lse = tl.load(maxima + token * MAX_T + head * MAX_H, row < ROWS, 0).to(tl.float32)
        if FROM_STATS:
            total = tl.load(sums + token * SUM_T + head * SUM_H, row < ROWS, 1).to(tl.float32)
            lse += tl.log(total)
        finite = tl.abs(lse) < float("inf")
        nonzero = lse != 0.0
        magnitude = tl.abs(lse)
        safe = tl.where(finite & nonzero, magnitude, 1.0)
        exponent = tl.minimum(tl.maximum(tl.floor(tl.log2(safe)), -126.0), 127.0)
        exponent = tl.where(nonzero, exponent, 0.0)
        significand = tl.where(finite & nonzero, magnitude * tl.exp2(23.0 - exponent), 0.0)
        hi = tl.floor(significand / 65536.0)
        remainder = significand - hi * 65536.0
        mid = tl.floor(remainder / 256.0)
        lo = remainder - mid * 256.0
        code = tl.where(lse < 0.0, -(exponent + 128.0), exponent + 128.0)
        code = tl.where(finite, code, 0.0)
        values = tl.reshape(tl.join(tl.join(code, mid), tl.join(hi, lo)), (4 * BLOCK,))
        offsets = tile * (4 * BLOCK) + tl.arange(0, 4 * BLOCK)
        tl.store(encoded + offsets, values, offsets < 4 * ROWS)


@triton.jit
def _pack_dcp_output_lse_batched_kernel(
    output_ptr,
    lse_ptr,
    sum_ptr,
    send_ptr,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    lse_stride_t,
    lse_stride_h,
    sum_stride_t,
    sum_stride_h,
    send_stride_rank,
    send_stride_scatter,
    send_stride_replicated,
    send_stride_d,
    local_scatter_size,
    head_dim,
    num_heads,
    total_rows,
    SCATTER_TOKENS: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    FROM_STATS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    OUTPUT_HEAD_MAJOR: tl.constexpr = False,
):
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)[None, :]

    if OUTPUT_HEAD_MAJOR:
        num_tokens = total_rows // num_heads
        token_tiles = tl.cdiv(num_tokens, BLOCK_ROWS)
        tiles = token_tiles * num_heads
    else:
        tiles = tl.cdiv(total_rows, BLOCK_ROWS)
    for tile in range(program_idx, tiles, num_programs):
        if OUTPUT_HEAD_MAJOR:
            # Keep each tile inside one head so both copies have affine strides.
            head_idx = (tile // token_tiles).to(tl.int64)
            token_idx = (tile % token_tiles) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
            row_mask = token_idx < num_tokens
            token_idx = token_idx.to(tl.int64)
        else:
            linear_idx = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
            row_mask = linear_idx < total_rows
            token_idx = (linear_idx // num_heads).to(tl.int64)
            head_idx = (linear_idx % num_heads).to(tl.int64)

        if OUTPUT_HEAD_MAJOR:
            send_base = (head_idx * num_tokens + token_idx) * send_stride_replicated
        else:
            if SCATTER_TOKENS:
                rank_idx = token_idx // local_scatter_size
                scatter_idx = token_idx % local_scatter_size
                replicated_idx = head_idx
            else:
                rank_idx = head_idx // local_scatter_size
                scatter_idx = head_idx % local_scatter_size
                replicated_idx = token_idx
            send_base = (
                rank_idx * send_stride_rank
                + scatter_idx * send_stride_scatter
                + replicated_idx * send_stride_replicated
            )
        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        d_mask = (d_offsets < head_dim) & row_mask
        output = tl.load(output_ptr + output_offsets, mask=d_mask, other=0.0)
        tl.store(send_ptr + send_base + d_offsets * send_stride_d, output, mask=d_mask)

        lse = tl.load(lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h, mask=row_mask, other=0.0).to(
            tl.float32
        )
        if FROM_STATS:
            total = tl.load(sum_ptr + token_idx * sum_stride_t + head_idx * sum_stride_h, mask=row_mask, other=1.0).to(
                tl.float32
            )
            lse = lse + tl.log(total)
        if LSE_PACK_DIM == 1:
            tl.store(send_ptr + send_base + head_dim * send_stride_d, lse.to(send_ptr.dtype.element_ty), mask=row_mask)
        else:
            # Store a finite FP32 LSE as a signed exponent code plus three
            # base-256 significand digits. Every stored value is an integer in
            # [-255, 255], so FP16 and BF16 preserve it exactly.
            finite_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            abs_lse = tl.abs(lse)
            nonzero_lse = abs_lse != 0.0
            safe_abs_lse = tl.where(finite_lse & nonzero_lse, abs_lse, 1.0)
            lse_exponent = tl.floor(tl.log2(safe_abs_lse))
            lse_exponent = tl.maximum(-126.0, tl.minimum(lse_exponent, 127.0))
            lse_exponent = tl.where(nonzero_lse, lse_exponent, 0.0)
            significand = tl.where(
                finite_lse & nonzero_lse,
                abs_lse * tl.exp2(23.0 - lse_exponent),
                0.0,
            )
            significand_hi = tl.floor(significand / 65536.0)
            significand_remainder = significand - significand_hi * 65536.0
            significand_mid = tl.floor(significand_remainder / 256.0)
            significand_lo = significand_remainder - significand_mid * 256.0
            exponent_code = lse_exponent + 128.0
            exponent_code = tl.where(lse < 0.0, -exponent_code, exponent_code)
            exponent_code = tl.where(finite_lse, exponent_code, 0.0)
            tl.store(
                send_ptr + send_base + head_dim * send_stride_d,
                exponent_code.to(send_ptr.dtype.element_ty),
                mask=row_mask,
            )
            tl.store(
                send_ptr + send_base + (head_dim + 1) * send_stride_d,
                significand_hi.to(send_ptr.dtype.element_ty),
                mask=row_mask,
            )
            tl.store(
                send_ptr + send_base + (head_dim + 2) * send_stride_d,
                significand_mid.to(send_ptr.dtype.element_ty),
                mask=row_mask,
            )
            tl.store(
                send_ptr + send_base + (head_dim + 3) * send_stride_d,
                significand_lo.to(send_ptr.dtype.element_ty),
                mask=row_mask,
            )


@triton.jit
def _fused_dcp_lse_combine_batched_kernel(
    recv_ptr,
    output_ptr,
    local_output_ptr,
    local_lse_ptr,
    local_output_stride_t,
    local_output_stride_h,
    local_output_stride_d,
    local_lse_stride_t,
    local_lse_stride_h,
    recv_stride_rank,
    recv_stride_scatter,
    recv_stride_replicated,
    recv_stride_d,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    head_dim,
    num_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    BLOCK_RANKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HAS_LOCAL: tl.constexpr = True,
):
    # The caller selects BF16, scatter-head, no-return-LSE cases.
    # Each received row therefore ends with four packed LSE values.
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)[None, :]
    ranks = tl.arange(0, BLOCK_RANKS)[:, None]

    for row_start in range(program_idx * BLOCK_ROWS, total_rows, num_programs * BLOCK_ROWS):
        linear_idx = row_start + tl.arange(0, BLOCK_ROWS)[:, None]
        row_mask = linear_idx < total_rows
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)

        # Decode each rank's four BF16 LSE fields once. Only the small
        # [BLOCK_RANKS, BLOCK_ROWS] LSE tile stays live across the output loop.
        recv_lse_base = (
            ranks * recv_stride_rank
            + tl.trans(head_idx) * recv_stride_scatter
            + tl.trans(token_idx) * recv_stride_replicated
            + head_dim * recv_stride_d
        )
        lse_mask = (ranks < DCP_SIZE) & tl.trans(row_mask)
        exponent_code = tl.load(recv_ptr + recv_lse_base, lse_mask, 0.0).to(tl.float32)
        significand_hi = tl.load(recv_ptr + recv_lse_base + recv_stride_d, lse_mask, 0.0).to(tl.float32)
        significand_mid = tl.load(recv_ptr + recv_lse_base + 2 * recv_stride_d, lse_mask, 0.0).to(tl.float32)
        significand_lo = tl.load(recv_ptr + recv_lse_base + 3 * recv_stride_d, lse_mask, 0.0).to(tl.float32)
        sign = tl.where(exponent_code < 0.0, -1.0, 1.0)
        exponent = tl.abs(exponent_code) - 128.0
        significand = significand_hi * 65536.0 + significand_mid * 256.0 + significand_lo
        decoded_lses = sign * significand * tl.exp2(exponent - 23.0)
        valid_lses = lse_mask & (exponent_code != 0.0) & (tl.abs(decoded_lses) < float("inf"))
        rank_lses = tl.where(valid_lses, decoded_lses, -float("inf"))
        lse_max = tl.max(rank_lses, 0)[:, None]
        if HAS_LOCAL:
            local_lse = tl.load(
                local_lse_ptr + token_idx * local_lse_stride_t + head_idx * local_lse_stride_h, mask=row_mask, other=0.0
            ).to(tl.float32)
            local_valid = (local_lse == local_lse) & (local_lse != float("inf")) & (local_lse != -float("inf"))
            lse_max = tl.maximum(lse_max, tl.where(local_valid, local_lse, -float("inf")))

        any_valid_lse = lse_max != -float("inf")
        safe_lse_max = tl.where(any_valid_lse, lse_max, 0.0)
        # Normalize the small rank/row tile before applying it to D features.
        # This avoids dividing the much wider output accumulator afterwards.
        rank_weights = tl.exp(rank_lses - tl.trans(safe_lse_max))
        weight_sum = tl.sum(rank_weights, 0)[:, None]
        if HAS_LOCAL:
            local_weight = tl.where(local_valid, tl.exp(local_lse - safe_lse_max), 0.0)
            weight_sum += local_weight
        denominator = tl.where(weight_sum > 0.0, weight_sum, 1.0)
        rank_weights /= tl.trans(denominator)
        if HAS_LOCAL:
            local_weight /= denominator
        merged = tl.zeros([BLOCK_ROWS, BLOCK_D], dtype=tl.float32)
        d_mask = (d_offsets < head_dim) & row_mask
        for rank_idx in tl.range(0, DCP_SIZE, loop_unroll_factor=DCP_SIZE if HAS_LOCAL else 1):
            recv_base = (
                rank_idx * recv_stride_rank + head_idx * recv_stride_scatter + token_idx * recv_stride_replicated
            )
            rank_index = tl.full((1, BLOCK_ROWS), rank_idx, tl.int32)
            lse = tl.trans(tl.gather(rank_lses, rank_index, 0))
            valid_lse = tl.abs(lse) < float("inf")
            weight = tl.trans(tl.gather(rank_weights, rank_index, 0))
            partial_output = tl.load(
                recv_ptr + recv_base + d_offsets * recv_stride_d,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            # Select before multiplication: multiplying a zero weight by a
            # NaN from an invalid rank would otherwise contaminate the result.
            partial_output = tl.where(valid_lse, partial_output, 0.0)
            merged += partial_output * weight

        if HAS_LOCAL:
            local_offsets = (
                token_idx * local_output_stride_t + head_idx * local_output_stride_h + d_offsets * local_output_stride_d
            )
            local_output = tl.load(local_output_ptr + local_offsets, mask=d_mask, other=0.0).to(tl.float32)
            merged += tl.where(local_valid, local_output, 0.0) * local_weight
        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        tl.store(output_ptr + output_offsets, merged, mask=d_mask)


@triton.jit
def _fused_dcp_lse_combine_a3_small_kernel(
    recv_ptr,
    output_ptr,
    recv_stride_rank,
    recv_stride_scatter,
    recv_stride_replicated,
    recv_stride_d,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    head_dim,
    num_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    BLOCK_RANKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """Decode LSE once per row pair, preserving rank-order FP32 accumulation."""
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    d = tl.arange(0, BLOCK_D)[None, :]
    ranks = tl.arange(0, BLOCK_RANKS)[:, None]
    for start in range(pid * BLOCK_ROWS, total_rows, programs * BLOCK_ROWS):
        row = start + tl.arange(0, BLOCK_ROWS)[:, None]
        row_mask = row < total_rows
        token = (row // num_heads).to(tl.int64)
        head = (row % num_heads).to(tl.int64)
        base = (
            ranks * recv_stride_rank
            + tl.trans(head) * recv_stride_scatter
            + tl.trans(token) * recv_stride_replicated
            + head_dim * recv_stride_d
        )
        mask = (ranks < DCP_SIZE) & tl.trans(row_mask)
        code = tl.load(recv_ptr + base, mask, 0.0).to(tl.float32)
        hi = tl.load(recv_ptr + base + recv_stride_d, mask, 0.0).to(tl.float32)
        mid = tl.load(recv_ptr + base + 2 * recv_stride_d, mask, 0.0).to(tl.float32)
        lo = tl.load(recv_ptr + base + 3 * recv_stride_d, mask, 0.0).to(tl.float32)
        sign = tl.where(code < 0.0, -1.0, 1.0)
        lses = sign * (hi * 65536.0 + mid * 256.0 + lo) * tl.exp2(tl.abs(code) - 128.0 - 23.0)
        valid = mask & (code != 0.0) & (tl.abs(lses) < float("inf"))
        lses = tl.where(valid, lses, -float("inf"))
        maximum = tl.max(lses, 0)[:, None]
        maximum = tl.where(maximum != -float("inf"), maximum, 0.0)
        weights = tl.exp(lses - tl.trans(maximum))
        merged = tl.zeros((BLOCK_ROWS, BLOCK_D), tl.float32)
        denominator = tl.zeros((BLOCK_ROWS, 1), tl.float32)
        d_mask = row_mask & (d < head_dim)
        for rank in tl.range(0, DCP_SIZE, loop_unroll_factor=1):
            index = tl.full((1, BLOCK_ROWS), rank, tl.int32)
            weight = tl.trans(tl.gather(weights, index, 0))
            rank_valid = tl.trans(tl.gather(valid, index, 0))
            output_base = rank * recv_stride_rank + head * recv_stride_scatter + token * recv_stride_replicated
            value = tl.load(recv_ptr + output_base + d * recv_stride_d, d_mask, 0.0).to(tl.float32)
            # Mask before multiplying: zero weight must not propagate NaN.
            merged += tl.where(rank_valid, value, 0.0) * weight
            denominator += weight
        merged /= tl.where(denominator > 0.0, denominator, 1.0)
        offsets = token * output_stride_t + head * output_stride_h + d * output_stride_d
        tl.store(output_ptr + offsets, merged, d_mask)
