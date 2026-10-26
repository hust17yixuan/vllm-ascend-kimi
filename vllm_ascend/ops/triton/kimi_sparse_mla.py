# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Experimental A5 sparse MLA over the unchanged Kimi C8 cache.

This is an independent Triton implementation, not the CANN MixedQuantSparseFlashMla
ABI. No cache repacking, head padding, host tensor reads or computation fallback.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _sparse_mla(
    Q,
    KV8,
    KV16,
    KV32,
    Indices,
    Table,
    QEnds,
    KLens,
    Partial,
    Max,
    Sum,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    KV0: tl.constexpr,
    KV1: tl.constexpr,
    I0: tl.constexpr,
    I2: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    SPLITS: tl.constexpr,
    PER_SPLIT: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    # Four output tiles bound the UB live set. This first candidate recomputes
    # scores per output tile rather than holding a full 512-wide accumulator.
    split = tl.program_id(2) // 4
    value_tile = tl.program_id(2) % 4
    req = tl.full((), 0, tl.int32)
    for r in range(R):
        req += (row >= tl.load(QEnds + r)).to(tl.int32)
    active = req < R
    end = tl.load(QEnds + req, active, other=0)
    start = tl.load(QEnds + req - 1, active & (req > 0), other=0)
    length = tl.load(KLens + req, active, other=0)
    limit = length
    if CAUSAL:
        limit = tl.minimum(length, length - (end - start) + row - start + 1)
    d = tl.arange(0, 128)
    vd = value_tile * 128 + d
    rd = tl.arange(0, 64)
    qr = tl.load(Q + row * Q0 + heads[:, None] * Q1 + 512 + rd[None, :], (heads[:, None] < H) & active, other=0)
    m = tl.full((BH,), -float("inf"), tl.float32)
    normalizer = tl.full((BH,), 0, tl.float32)
    acc = tl.full((BH, 128), 0, tl.float32)
    for off in range(split * PER_SPLIT, (split + 1) * PER_SPLIT, BK):
        ki = off + tl.arange(0, BK)
        pos = tl.load(Indices + row * I0 + ki * I2, (ki < K) & active, other=-1)
        valid = (ki < K) & (pos >= 0) & (pos < limit) & active
        page_idx = pos // PAGE
        valid = valid & (page_idx < WIDTH)
        page = tl.load(Table + req * B0 + page_idx * B1, valid, other=-1)
        valid = valid & (page >= 0) & (page < PAGES)
        byte = page.to(tl.int64) * KV0 + (pos % PAGE).to(tl.int64) * KV1
        rope = tl.load(KV16 + byte[:, None] // 2 + 256 + rd[None, :], valid[:, None], other=0)
        scores = tl.dot(qr, tl.trans(rope))
        for content_tile in range(4):
            cd = content_tile * 128 + d
            q = tl.load(Q + row * Q0 + heads[:, None] * Q1 + cd[None, :], (heads[:, None] < H) & active, other=0)
            raw = tl.load(KV8 + byte[:, None] + cd[None, :], valid[:, None], other=0)
            values = raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16).to(tl.float32)
            scales = tl.load(KV32 + byte // 4 + 160 + content_tile, valid, other=0)
            values = (values * scales[:, None]).to(tl.bfloat16)
            scores += tl.dot(q, tl.trans(values))
        scores *= SCALE
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_m = tl.maximum(m, tl.max(scores, 1))
        anchor = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.exp(m - anchor)
        p = tl.exp(scores - anchor[:, None])
        raw_v = tl.load(KV8 + byte[:, None] + vd[None, :], valid[:, None], other=0)
        values = raw_v.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16).to(tl.float32)
        scales = tl.load(KV32 + byte // 4 + 160 + value_tile, valid, other=0)
        values = (values * scales[:, None]).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), values)
        normalizer = normalizer * alpha + tl.sum(p, 1)
        m = next_m
    base = (row * H + heads) * SPLITS + split
    tl.store(Partial + base[:, None] * 512 + vd[None, :], acc, heads[:, None] < H)
    tl.store(Max + base, m, (heads < H) & (value_tile == 0))
    tl.store(Sum + base, normalizer, (heads < H) & (value_tile == 0))


@triton.jit
def _merge(Partial, Max, Sum, Out, OutMax, OutSum, H: tl.constexpr, T: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, S)
    d = tl.arange(0, 512)
    ms = tl.load(Max + row * S + s)
    ls = tl.load(Sum + row * S + s)
    m = tl.max(ms, 0)
    anchor = tl.where(m == -float("inf"), 0.0, m)
    weights = tl.exp(ms - anchor)
    total = tl.sum(weights * ls, 0)
    partial = tl.load(Partial + (row * S + s[:, None]) * 512 + d[None, :])
    out = tl.sum(partial * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(Out + row * 512 + d, out)
    # Match SFA's [KV_heads=1, T, Q_heads] statistics layout.
    tl.store(OutMax + row, m)
    tl.store(OutSum + row, total)


def kimi_sparse_mla(query, cache, indices, block_table, query_ends, kv_lengths, *, scale, sparse_mode=0):
    """Return output, max and sum; query_ends excludes the leading zero.

    Invalid indices are masked; duplicate valid indices retain multiplicity.
    Empty rows return zero output, max=-inf and sum=0. All buffers are per-call,
    with PyTorch's graph allocator owning captured allocations.
    """
    if query.dtype != torch.bfloat16 or query.ndim != 3 or query.shape[-1] != 576:
        raise ValueError("Kimi SMLA requires BF16 [T,H,576] query")
    if not 1 <= query.shape[1] <= 128 or query.stride(-1) != 1:
        raise ValueError("Kimi SMLA requires 1..128 heads and contiguous query features")
    if cache.dtype != torch.float8_e4m3fn or cache.ndim != 4 or cache.shape[2:] != (1, 656):
        raise ValueError("Kimi SMLA requires FP8 E4M3 [pages,page_size,1,656] cache")
    if cache.stride(-1) != 1 or any(s % 4 for s in cache.stride()[:-1]) or cache.storage_offset() % 4:
        raise ValueError("Kimi SMLA requires four-byte-aligned packed KV rows")
    if not 1 <= cache.shape[1] <= 1024:
        raise ValueError("Kimi SMLA requires a page size in 1..1024")
    if indices.ndim != 3 or indices.shape[:2] != (query.shape[0], 1):
        raise ValueError("Kimi SMLA requires [T,1,K] indices")
    if block_table.ndim != 2 or query_ends.ndim != 1 or kv_lengths.ndim != 1:
        raise ValueError("Kimi SMLA requires a 2D page table and 1D lengths")
    if not query_ends.is_contiguous() or not kv_lengths.is_contiguous():
        raise ValueError("Kimi SMLA requires contiguous sequence lengths")
    if query_ends.numel() != kv_lengths.numel() or block_table.shape[0] < kv_lengths.numel():
        raise ValueError("Kimi SMLA request metadata sizes disagree")
    if sparse_mode not in (0, 3):
        raise ValueError("Kimi SMLA supports sparse_mode 0 and 3")
    tensors = (cache, indices, block_table, query_ends, kv_lengths)
    if query.device.type != "npu" or any(x.device != query.device for x in tensors):
        raise ValueError("Kimi SMLA inputs must share one NPU device")
    if any(x.dtype not in (torch.int32, torch.int64) for x in tensors[1:]):
        raise ValueError("Kimi SMLA metadata must be integer tensors")
    tokens, heads, _ = query.shape
    topk = indices.shape[-1]
    # Split decode work across cores without multiplying prefill workspace.
    splits = 4 if tokens <= 16 and topk >= 128 else 1
    per_split = triton.cdiv(topk, splits * 16) * 16
    partial = torch.empty((tokens, heads, splits, 512), device=query.device, dtype=torch.float32)
    maxima = torch.empty((tokens, heads, splits), device=query.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    output = torch.empty((tokens, heads, 512), device=query.device, dtype=query.dtype)
    out_max = torch.empty((1, tokens, heads), device=query.device, dtype=torch.float32)
    out_sum = torch.empty_like(out_max)
    if tokens:
        _sparse_mla[(tokens, triton.cdiv(heads, 16), splits * 4)](
            query,
            cache.view(torch.uint8),
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            indices,
            block_table,
            query_ends,
            kv_lengths,
            partial,
            maxima,
            sums,
            tokens,
            heads,
            topk,
            kv_lengths.numel(),
            query.stride(0),
            query.stride(1),
            cache.stride(0),
            cache.stride(1),
            indices.stride(0),
            indices.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            cache.shape[1],
            cache.shape[0],
            block_table.shape[1],
            float(scale),
            sparse_mode == 3,
            splits,
            per_split,
            16,
            16,
            num_stages=1,
            enable_preload=False,
        )
        _merge[(tokens * heads,)](partial, maxima, sums, output, out_max, out_sum, heads, tokens, splits)
    return output, out_max, out_sum
