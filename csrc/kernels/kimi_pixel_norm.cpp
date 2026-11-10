// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t PIXELS_PER_CHANNEL = 196;
constexpr uint32_t RGB_TABLE_ELEMENTS = 768;

template <typename T, bool SHARED_RGB, uint32_t TILE>
class PixelNormLut {
public:
    __aicore__ inline void Run(GM_ADDR pixels, GM_ADDR lut, GM_ADDR output, uint32_t count)
    {
        GlobalTensor<uint8_t> x;
        GlobalTensor<T> tableGm, y;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(pixels));
        tableGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lut));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        TPipe pipe;
        TQue<QuePosition::VECIN, 2> inputQueue;
        TQue<QuePosition::VECOUT, 2> outputQueue;
        TBuf<QuePosition::VECCALC> tableBuffer, indexBuffer, scratchBuffer, channelBuffer;
        constexpr uint32_t TABLE_SIZE = SHARED_RGB ? 256 : RGB_TABLE_ELEMENTS;
        pipe.InitBuffer(inputQueue, 2, TILE);
        pipe.InitBuffer(outputQueue, 2, TILE * sizeof(T));
        pipe.InitBuffer(tableBuffer, TABLE_SIZE * sizeof(T));
        pipe.InitBuffer(indexBuffer, TILE * sizeof(int32_t));
        pipe.InitBuffer(scratchBuffer, TILE * (SHARED_RGB ? sizeof(half) : sizeof(float)));
        if constexpr (!SHARED_RGB) {
            pipe.InitBuffer(channelBuffer, TILE * sizeof(int32_t));
        }
        auto table = tableBuffer.Get<T>();
        DataCopy(table, tableGm, TABLE_SIZE);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        auto indices = indexBuffer.Get<int32_t>();
        LocalTensor<int32_t> channels;
        if constexpr (!SHARED_RGB) {
            // TILE is a multiple of 588, so every tile begins at the R plane.
            // These small integer-address calculations never touch pixel values.
            channels = channelBuffer.Get<int32_t>();
            auto positions = scratchBuffer.Get<float>();
            CreateVecIndex(positions, 0.0f, TILE);
            PipeBarrier<PIPE_V>();
            Muls(positions, positions, 1.0f / PIXELS_PER_CHANNEL, TILE);
            PipeBarrier<PIPE_V>();
            Cast(channels, positions, RoundMode::CAST_FLOOR, TILE);
            PipeBarrier<PIPE_V>();
            Cast(positions, channels, RoundMode::CAST_NONE, TILE);
            PipeBarrier<PIPE_V>();
            Muls(positions, positions, 1.0f / 3.0f, TILE);
            PipeBarrier<PIPE_V>();
            Cast(indices, positions, RoundMode::CAST_FLOOR, TILE);
            PipeBarrier<PIPE_V>();
            Muls(indices, indices, int32_t(3), TILE);
            PipeBarrier<PIPE_V>();
            Sub(channels, channels, indices, TILE);
            PipeBarrier<PIPE_V>();
            Muls(channels, channels, int32_t(sizeof(T)), TILE);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t step = GetBlockNum() * TILE;
        for (uint32_t start = GetBlockIdx() * TILE; start < count; start += step) {
            const uint32_t valid = count - start < TILE ? count - start : TILE;
            auto input = inputQueue.AllocTensor<uint8_t>();
            DataCopyPad(input, x[start], DataCopyExtParams{1, valid, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            inputQueue.EnQue(input);
            input = inputQueue.DeQue<uint8_t>();
            auto widened = scratchBuffer.Get<half>();
            Cast(widened, input, RoundMode::CAST_NONE, valid);
            PipeBarrier<PIPE_V>();
            Cast(indices, widened, RoundMode::CAST_RINT, valid);
            PipeBarrier<PIPE_V>();
            Muls(indices, indices, int32_t((SHARED_RGB ? 1 : 3) * sizeof(T)), valid);
            PipeBarrier<PIPE_V>();
            if constexpr (!SHARED_RGB) {
                Add(indices, indices, channels, valid);
                PipeBarrier<PIPE_V>();
            }
            auto result = outputQueue.AllocTensor<T>();
            Gather(result, table, indices.ReinterpretCast<uint32_t>(), 0, valid);
            PipeBarrier<PIPE_V>();
            outputQueue.EnQue(result);
            inputQueue.FreeTensor(input);
            result = outputQueue.DeQue<T>();
            DataCopyPad(y[start], result, DataCopyExtParams{1, valid * sizeof(T), 0, 0, 0});
            outputQueue.FreeTensor(result);
        }
    }
};
} // namespace

#define DEFINE_PIXEL_NORM(NAME, TYPE, SHARED, TILE) \
extern "C" __global__ __aicore__ void NAME(GM_ADDR x, GM_ADDR lut, GM_ADDR y, uint32_t n) \
{ PixelNormLut<TYPE, SHARED, TILE> kernel; kernel.Run(x, lut, y, n); }

DEFINE_PIXEL_NORM(kimi_pixel_norm_rgb16, uint16_t, false, 4704)
DEFINE_PIXEL_NORM(kimi_pixel_norm_rgb32, uint32_t, false, 4704)
DEFINE_PIXEL_NORM(kimi_pixel_norm_shared16_small, uint16_t, true, 1024)
DEFINE_PIXEL_NORM(kimi_pixel_norm_shared16_medium, uint16_t, true, 4096)
DEFINE_PIXEL_NORM(kimi_pixel_norm_shared16_large, uint16_t, true, 12288)
DEFINE_PIXEL_NORM(kimi_pixel_norm_shared32, uint32_t, true, 8192)

namespace vllm_ascend {
void kimi_pixel_norm_lut_impl(void* stream, void* x, void* lut, void* y, uint32_t n,
                             uint32_t elementBytes, bool sharedRgb, uint32_t cores)
{
#define LAUNCH_PIXEL_NORM(NAME, TILE) \
    do { uint32_t blocks = (n + TILE - 1) / TILE; blocks = blocks < cores ? blocks : cores; \
         NAME<<<blocks, nullptr, stream>>>((uint8_t*)x, (uint8_t*)lut, (uint8_t*)y, n); } while (0)
    if (!sharedRgb) {
        if (elementBytes == 2) { LAUNCH_PIXEL_NORM(kimi_pixel_norm_rgb16, 4704); }
        else { LAUNCH_PIXEL_NORM(kimi_pixel_norm_rgb32, 4704); }
    } else if (elementBytes == 4) {
        LAUNCH_PIXEL_NORM(kimi_pixel_norm_shared32, 8192);
    } else if (n <= 196608) {
        LAUNCH_PIXEL_NORM(kimi_pixel_norm_shared16_small, 1024);
    } else if (n <= 2408448) {
        LAUNCH_PIXEL_NORM(kimi_pixel_norm_shared16_medium, 4096);
    } else {
        LAUNCH_PIXEL_NORM(kimi_pixel_norm_shared16_large, 12288);
    }
#undef LAUNCH_PIXEL_NORM
}
} // namespace vllm_ascend
