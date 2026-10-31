# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse native INT8 indexer K quantization and paged K/FP16-scale writes."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

HEAD_DIM = 128
DMA_BLOCK_BYTES = 32
SCALES_PER_DMA_BLOCK = DMA_BLOCK_BYTES // 2
# The ownership scheme scans the small decode batch on each participating core.
# Leave large prefill batches on the existing path rather than scaling that scan.
MAX_FUSED_TOKENS = 128


def supports_indexer_quant_cache_int8(key: torch.Tensor, scale: torch.Tensor, num_tokens: int) -> bool:
    """Metadata-only eligibility check; never read device tensor contents."""
    return (
        0 < num_tokens <= MAX_FUSED_TOKENS
        and key.dtype == torch.int8
        and scale.dtype == torch.float16
        and key.ndim == scale.ndim == 4
        and key.shape[:3] == scale.shape[:3]
        and key.shape[2:] == (1, HEAD_DIM)
        and scale.shape[2:] == (1, 1)
        and key.shape[0] > 0
        and key.shape[1] > 0
        and key.stride(-1) == scale.stride(-1) == 1
        and key.stride(1) == HEAD_DIM
        and scale.stride(1) == 1
        and key.stride(0) >= key.shape[1] * HEAD_DIM
        and scale.stride(0) >= scale.shape[1]
        and key.stride(0) % DMA_BLOCK_BYTES == 0
        and key.data_ptr() % DMA_BLOCK_BYTES == 0
        and scale.data_ptr() % DMA_BLOCK_BYTES == 0
    )


@triton.jit
def _indexer_quant_cache_int8_kernel(
    key_ptr,
    scale_ptr,
    x_ptr,
    slots_ptr,
    NUM_TOKENS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    KEY_PAGE_STRIDE: tl.constexpr,
    SCALE_PAGE_STRIDE: tl.constexpr,
    X_ROW_STRIDE: tl.constexpr,
    X_COL_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    SCALES_PER_BLOCK: tl.constexpr,
    QUANT_MAX: tl.constexpr,
):
    columns = tl.arange(0, HEAD_SIZE)
    for start in range(tl.cdiv(NUM_TOKENS, BLOCK_ROWS)):
        rows = start * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        slots = tl.load(slots_ptr + rows * SLOT_STRIDE, rows < NUM_TOKENS, other=-1).to(tl.int64)
        valid = (rows < NUM_TOKENS) & (slots >= 0) & (slots < NUM_SLOTS)
        safe_slots = tl.maximum(slots, 0)
        pages = safe_slots // PAGE_SIZE
        positions = safe_slots % PAGE_SIZE
        scale_offsets = pages * SCALE_PAGE_STRIDE + positions
        # A3 writes sub-32-byte FP16 values. Ownership by destination DMA block
        # (not input row) prevents two cores updating the same partial block.
        # The scale view starts on a 32-byte boundary, including hybrid pages.
        owner = (scale_offsets // SCALES_PER_BLOCK) % tl.num_programs(0)
        active = valid & (owner == tl.program_id(0))
        x = tl.load(
            x_ptr + rows[:, None] * X_ROW_STRIDE + columns[None, :] * X_COL_STRIDE,
            active[:, None],
            other=0,
        ).to(tl.float32)
        abs_max = tl.max(tl.abs(x), axis=1)
        scale = tl.div_rn(abs_max, QUANT_MAX)
        # Quantize using the FP32 scale. Rounding it to FP16 before division
        # changes INT8 values and does not match the split DynamicQuant path.
        divisor = tl.where(scale > 0, scale, 1.0)
        normalized = tl.div_rn(x, divisor[:, None])
        quantized = tl.extra.cann.libdevice.nearbyint(normalized)
        quantized = tl.minimum(tl.maximum(quantized, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        key_offsets = pages * KEY_PAGE_STRIDE + positions * HEAD_SIZE
        tl.store(key_ptr + key_offsets[:, None] + columns[None, :], quantized, active[:, None])
        tl.store(scale_ptr + scale_offsets, scale.to(tl.float16), active)


def indexer_quant_cache_int8(
    key_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    x: torch.Tensor,
    slots: torch.Tensor,
    *,
    quant_mode: str = "int8",
    round_scale: bool = False,
) -> None:
    """Write BF16 [tokens, 128] K to INT8/FP16 paged cache in one launch.

    Cache views may share a padded hybrid allocation. All strides are in the
    corresponding tensor's elements; pointers already include storage offsets.
    Slots are flat INT32/INT64 device indices, with negative padding ignored.
    Valid slots must be unique, as with the original scatter-cache operation.
    No contiguous copies, intermediate tensors or host/device sync are needed.
    """
    assert quant_mode == "int8" and not round_scale
    assert x.ndim == 2 and x.shape[1] == HEAD_DIM and x.dtype == torch.bfloat16
    assert slots.ndim == 1 and slots.numel() == x.shape[0]
    assert slots.dtype in (torch.int32, torch.int64)
    assert x.device == slots.device == key_cache.device == scale_cache.device
    if x.shape[0] == 0:
        return
    assert supports_indexer_quant_cache_int8(key_cache, scale_cache, x.shape[0])
    block_rows = SCALES_PER_DMA_BLOCK
    grid = min(triton.cdiv(x.shape[0], block_rows), get_vectorcore_num())
    _indexer_quant_cache_int8_kernel[(grid,)](
        key_cache,
        scale_cache,
        x,
        slots,
        NUM_TOKENS=x.shape[0],
        NUM_SLOTS=key_cache.shape[0] * key_cache.shape[1],
        PAGE_SIZE=key_cache.shape[1],
        KEY_PAGE_STRIDE=key_cache.stride(0),
        SCALE_PAGE_STRIDE=scale_cache.stride(0),
        X_ROW_STRIDE=x.stride(0),
        X_COL_STRIDE=x.stride(1),
        SLOT_STRIDE=slots.stride(0),
        BLOCK_ROWS=block_rows,
        HEAD_SIZE=HEAD_DIM,
        SCALES_PER_BLOCK=SCALES_PER_DMA_BLOCK,
        QUANT_MAX=127.0,
    )
