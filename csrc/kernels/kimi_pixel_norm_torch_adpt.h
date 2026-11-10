// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#pragma once
#include <climits>

namespace vllm_ascend {
void kimi_pixel_norm_lut_impl(void*, void*, void*, void*, uint32_t, uint32_t, bool, uint32_t);

at::Tensor kimi_pixel_norm_lut_meta(const at::Tensor& pixels, const at::Tensor& lut, int64_t vectorCores)
{
    return at::empty_symint(pixels.sym_sizes(), pixels.options().dtype(lut.scalar_type()));
}

at::Tensor kimi_pixel_norm_lut(const at::Tensor& pixels, const at::Tensor& lut, int64_t vectorCores)
{
    TORCH_CHECK(pixels.device().type() == c10::DeviceType::PrivateUse1 && pixels.scalar_type() == at::kByte,
                "kimi_pixel_norm_lut requires uint8 NPU pixels");
    bool validShape = (pixels.dim() == 2 && pixels.size(1) == 588) ||
                      (pixels.dim() == 4 && pixels.size(1) == 3 && pixels.size(2) == 14 && pixels.size(3) == 14);
    TORCH_CHECK(validShape && pixels.is_contiguous(), "expected contiguous [P,588] or [P,3,14,14] patches");
    bool sharedRgb = lut.dim() == 1 && lut.size(0) == 256;
    TORCH_CHECK(sharedRgb || (lut.dim() == 2 && lut.size(0) == 256 && lut.size(1) == 3),
                "expected a [256] shared-channel or [256,3] RGB lookup table");
    TORCH_CHECK(lut.device() == pixels.device() && lut.is_contiguous(), "lut must be contiguous on the pixels device");
    auto dtype = lut.scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat,
                "lut must be BF16, FP16 or FP32");
    TORCH_CHECK(pixels.numel() < INT32_MAX && vectorCores > 0 && vectorCores <= 128,
                "invalid pixel count or vector core count");
    const c10_npu::NPUGuard guard(pixels.device());
    auto output = at::empty(pixels.sizes(), pixels.options().dtype(dtype));
    if (pixels.numel() == 0) { return output; }
    uint32_t count = pixels.numel(), elementBytes = lut.element_size(), cores = vectorCores;
    void* stream = c10_npu::getCurrentNPUStream().stream();
    void* x = pixels.data_ptr();
    void* table = lut.data_ptr();
    void* y = output.data_ptr();
    at_npu::native::OpCommand command;
    command.Name("kimi_pixel_norm_lut");
    command.SetCustomHandler([stream, x, table, y, count, elementBytes, sharedRgb, cores]() -> int {
        kimi_pixel_norm_lut_impl(stream, x, table, y, count, elementBytes, sharedRgb, cores);
        return 0;
    });
    command.Run();
    return output;
}
} // namespace vllm_ascend
