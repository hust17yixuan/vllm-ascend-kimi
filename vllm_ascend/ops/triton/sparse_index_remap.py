#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# Triton-Ascend implementation of AscendSFADCPImpl._remap_sparse_indices.

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.triton_utils import get_element


@triton.jit
def _remap_sparse_indices_a5(
    indices,
    output,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    idx = tl.load(indices + row * K + offsets, offsets < K, -1)
    valid = (offsets < K) & (idx >= 0) & ((idx // INTERLEAVE) % WORLD == RANK)
    local = idx // (WORLD * INTERLEAVE) * INTERLEAVE + idx % INTERLEAVE
    positions = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # The two stores address disjoint regions: compacted values [0,count)
    # and the invalid tail [count,K). No scratch or inter-program barrier.
    tl.store(output + row * K + positions, local, valid)
    tl.store(output + row * K + offsets, -1, (offsets >= count) & (offsets < K))


@triton.jit
def _remap_chunks_a5(
    indices,
    chunks,
    counts,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    chunk, row = tl.program_id(0), tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(indices + row * K + offsets, offsets < K, -1)
    valid = (offsets < K) & (idx >= 0) & ((idx // INTERLEAVE) % WORLD == RANK)
    local = idx // (WORLD * INTERLEAVE) * INTERLEAVE + idx % INTERLEAVE
    positions = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(chunks + (row * CHUNKS + chunk) * BLOCK + positions, local, valid)
    tl.store(counts + row * CHUNKS + chunk, count)


@triton.jit
def _gather_chunks_a5(
    chunks, counts, output, K: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, COUNT_BLOCK: tl.constexpr
):
    chunk, row = tl.program_id(0), tl.program_id(1)
    chunk_ids = tl.arange(0, COUNT_BLOCK)
    sizes = tl.load(counts + row * CHUNKS + chunk_ids, chunk_ids < CHUNKS, 0)
    start = tl.sum(tl.where(chunk_ids < chunk, sizes, 0), 0)
    total = tl.sum(sizes, 0)
    count = tl.load(counts + row * CHUNKS + chunk)
    offsets = tl.arange(0, BLOCK)
    value = tl.load(chunks + (row * CHUNKS + chunk) * BLOCK + offsets, offsets < count, 0)
    tl.store(output + row * K + start + offsets, value, offsets < count)
    tail = total + chunk * BLOCK + offsets
    tl.store(output + row * K + tail, -1, tail < K)


@triton.jit(do_not_specialize=["topk_count", "dcp_size", "interleave_size", "dcp_rank"])
def remap_sparse_indices_fused_kernel(
    indices_ptr,  # [rows, topk_count] int32, replicated-view topk indices
    chunk_out_ptr,  # [rows * num_chunks, BLOCK] int32 (output)
    chunk_count_ptr,  # [rows, num_chunks] int32 (output)
    out_ptr,  # [rows, topk_count] int32 (output): tail pre-filled with -1 here
    topk_count,
    dcp_size,
    interleave_size,
    dcp_rank,
    INTERLEAVE_ONE: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """Fused remap + per-chunk compaction + output tail pre-fill.

    One program per (chunk, row). The vectorized remap computes the
    DCP-local index and the owner-validity mask for this chunk; then the
    chunk's valid entries are compacted to the front of its ``chunk_out``
    slot in order via scalar ``get_element`` operations, the chunk's valid
    count is written to ``chunk_count``, and the chunk's region of ``out``
    is pre-filled with -1 (the gather kernel later overwrites the compacted
    front).
    """
    chunk = tl.program_id(0)
    row = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offsets < topk_count

    idx = tl.load(indices_ptr + row * topk_count + offsets, mask=in_bounds, other=-1)
    # Integer remap math: matches the fp32 torch fallback bit-exactly
    # (indices are far below 2^24), and the int32/fp32 variants measured
    # identically on NPU.
    block_idx = idx // interleave_size
    owner = block_idx - (block_idx // dcp_size) * dcp_size
    valid = (idx >= 0) & (owner == dcp_rank)

    if INTERLEAVE_ONE:
        remapped = idx // dcp_size
    else:
        local_offsets = idx - block_idx * interleave_size
        remapped = (idx // (dcp_size * interleave_size)) * interleave_size + local_offsets

    valid_i32 = valid.to(tl.int32)
    chunk_out = chunk_out_ptr + (row * NUM_CHUNKS + chunk) * BLOCK
    # Pre-fill this chunk's output region with -1 first; the serial stores
    # below overwrite the compacted front in program order.
    tl.store(out_ptr + row * topk_count + offsets, -1, mask=in_bounds)
    cnt = 0
    for i in range(BLOCK):
        if get_element(valid_i32, (i,)) == 1:
            tl.store(chunk_out + cnt, get_element(remapped, (i,)))
            cnt += 1
    tl.store(chunk_count_ptr + row * NUM_CHUNKS + chunk, cnt)


@triton.jit(do_not_specialize=["topk_count"])
def remap_sparse_indices_compact_gather_kernel(
    chunk_out_ptr,  # [rows * num_chunks, BLOCK] int32
    chunk_count_ptr,  # [rows, num_chunks] int32
    out_ptr,  # [rows, topk_count] int32 (output): tail pre-filled with -1
    topk_count,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """Gather chunks to the row front in chunk order.

    One program per row. The per-chunk copy is vectorized (masked load +
    masked contiguous store); serial iteration count is num_chunks only.
    """
    row = tl.program_id(0)
    write_pos = 0
    for chunk in range(NUM_CHUNKS):
        cnt = tl.load(chunk_count_ptr + row * NUM_CHUNKS + chunk)
        offs = tl.arange(0, BLOCK)
        m = offs < cnt
        x = tl.load(chunk_out_ptr + (row * NUM_CHUNKS + chunk) * BLOCK + offs, mask=m, other=0)
        tl.store(out_ptr + row * topk_count + write_pos + offs, x, mask=m)
        write_pos += cnt


def remap_sparse_indices_triton(
    topk_indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int,
) -> torch.Tensor:
    """Triton replacement for the torch implementation in
    ``AscendSFADCPImpl._remap_sparse_indices``.

    Args:
        topk_indices: [..., topk_count] int32 replicated-view topk indices.
        dcp_size: Number of DCP ranks.
        dcp_rank: This rank's index in the DCP group.
        interleave_size: KV cache interleave size of the replicated view.

    Returns:
        Tensor with the same shape and dtype as ``topk_indices``: indices
        owned by this rank remapped to DCP-local KV positions and compacted
        to the front of the last dim in top-k order, padded with -1.

    Design notes (verified on triton-ascend 3.2.0 / CANN 9.1):
    - Do not use a ``tl.cumsum`` prefix-sum compaction: on a2 it produces
      nondeterministic garbage values, and on a3 it traps the vector core
      under repeated launches (single-shot results are correct). ``tl.cumsum``
      alone carries a large per-program fixed cost that makes row-parallel
      layouts very slow.
    - Do not fill the output tail inside the gather kernel after its copy
      loop with a scalar-comparison mask: it writes wrong values. The tail
      is pre-filled in the fused kernel with a plain ``in_bounds`` mask
      instead, so this path has only two device ops (fused + gather).
    """
    orig_dtype = topk_indices.dtype
    orig_shape = topk_indices.shape
    if not topk_indices.is_contiguous():
        topk_indices = topk_indices.contiguous()
    indices = topk_indices if topk_indices.dtype == torch.int32 else topk_indices.to(torch.int32)
    topk_count = indices.shape[-1]
    rows = indices.numel() // topk_count
    if rows == 0 or topk_count == 0:
        return topk_indices
    # The torch implementation operates per-row on the last dim, so arbitrary
    # leading dims (e.g. [dcp_size, 1, topk_count] from the DCP all_gather) can
    # be flattened to a 2D view and restored afterwards.
    indices = indices.view(rows, topk_count)

    # Prefix compaction is restricted to Ascend 950. The existing two-pass
    # implementation remains in use on A2/A3, where scans have known issues.
    if is_950() and topk_count <= 4096:
        out = torch.empty_like(indices)
        if topk_count <= 128:
            _remap_sparse_indices_a5[(rows,)](
                indices,
                out,
                topk_count,
                dcp_size,
                dcp_rank,
                interleave_size,
                next_power_of_2(topk_count),
            )
        else:
            # A full-row scan serializes on current A5 compilers. Short scans
            # run in parallel; the second pass uses bounded vector reductions
            # over chunk counts, with disjoint compacted and padding stores.
            block = 128
            num_chunks = triton.cdiv(topk_count, block)
            chunks = torch.empty((rows, num_chunks, block), dtype=indices.dtype, device=indices.device)
            counts = torch.empty((rows, num_chunks), dtype=torch.int32, device=indices.device)
            _remap_chunks_a5[(num_chunks, rows)](
                indices,
                chunks,
                counts,
                topk_count,
                dcp_size,
                dcp_rank,
                interleave_size,
                num_chunks,
                block,
            )
            _gather_chunks_a5[(num_chunks, rows)](
                chunks,
                counts,
                out,
                topk_count,
                num_chunks,
                block,
                next_power_of_2(num_chunks),
            )
        out = out.view(orig_shape)
        return out if orig_dtype == torch.int32 else out.to(orig_dtype)

    block = min(128, next_power_of_2(topk_count))
    num_chunks = triton.cdiv(topk_count, block)
    chunk_out = torch.empty((rows * num_chunks, block), dtype=indices.dtype, device=indices.device)
    chunk_count = torch.empty((rows, num_chunks), dtype=torch.int32, device=indices.device)
    out = torch.empty_like(indices)

    remap_sparse_indices_fused_kernel[(num_chunks, rows)](
        indices,
        chunk_out,
        chunk_count,
        out,
        topk_count,
        dcp_size,
        interleave_size,
        dcp_rank,
        INTERLEAVE_ONE=interleave_size == 1,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        multibuffer=False,
    )
    remap_sparse_indices_compact_gather_kernel[(rows,)](
        chunk_out,
        chunk_count,
        out,
        topk_count,
        BLOCK=block,
        NUM_CHUNKS=num_chunks,
        multibuffer=False,
    )
    out = out.view(orig_shape)
    return out if orig_dtype == torch.int32 else out.to(orig_dtype)
