// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_fused_transpose_gated_rmsnorm_legacy_bs12(
    void* stream,
    uint32_t blockDim,
    void* x,
    void* receivedGate,
    void* weight,
    void* sendBuf,
    int32_t tpSize,
    int32_t capacity,
    int32_t numActualTokens,
    int32_t rankHeads,
    int32_t chunksPerRank,
    int32_t tokPerChunk,
    float eps);
