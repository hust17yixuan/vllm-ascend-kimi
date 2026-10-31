# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental ND BF16 router projection with FP32 logits, for small token batches.

The caller owns hardware/layout/dtype dispatch. This inference-only wrapper does
not convert inputs or silently fall back. GateLinear keeps its torch.mm fallback.
"""

import torch
from vllm.triton_utils import tl, triton

TOKENS_PER_PROGRAM = 4
EXPERTS_PER_PROGRAM = 8
REDUCTION_BLOCK = 256


@triton.jit(do_not_specialize=["M", "N", "K"])
def _small_m_router_projection(
    X,
    W,
    Y,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    experts = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    logits = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(0, tl.cdiv(K, BLOCK_K)):
        features = start * BLOCK_K + lanes
        x = tl.load(
            X + rows[:, None] * stride_xm + features[None, :],
            (rows[:, None] < M) & (features[None, :] < K),
            other=0,
        ).to(tl.float32)
        w = tl.load(
            W + experts[:, None] * stride_wn + features[None, :],
            (experts[:, None] < N) & (features[None, :] < K),
            other=0,
        ).to(tl.float32)
        # One weight tile serves several query rows; no split-K workspace or atomics.
        products = x[:, None, :] * w[None, :, :]
        products = tl.where(features[None, None, :] < K, products, 0.0)
        logits += tl.sum(products, axis=2)
    tl.store(Y + rows[:, None] * N + experts[None, :], logits, (rows[:, None] < M) & (experts[None, :] < N))


def small_m_router_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project ND BF16 x[M,K] against weight[N,K]; return fresh FP32 [M,N].

    Requires positive, non-overlapping row strides and inner stride 1. The model
    dispatcher checks these and physical NPU format before calling. Reduction
    order differs from Cube GEMM; exact routing must be validated before rollout.
    """
    tokens, hidden = x.shape
    experts = weight.shape[0]
    output = torch.empty((tokens, experts), dtype=torch.float32, device=x.device)
    if tokens == 0:
        return output
    _small_m_router_projection[(triton.cdiv(experts, EXPERTS_PER_PROGRAM), triton.cdiv(tokens, TOKENS_PER_PROGRAM))](
        x,
        weight,
        output,
        tokens,
        experts,
        hidden,
        x.stride(0),
        weight.stride(0),
        TOKENS_PER_PROGRAM,
        EXPERTS_PER_PROGRAM,
        REDUCTION_BLOCK,
    )
    return output
