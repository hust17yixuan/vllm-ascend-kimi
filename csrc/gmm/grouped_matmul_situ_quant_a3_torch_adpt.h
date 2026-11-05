// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#pragma once

#include <cmath>
#include <cstring>

namespace vllm_ascend::situ_a3 {

// The in-tree A5 operator exports the SAME symbol with a different ABI.
// Never use the generic resolver for these two external-package entry points.
inline void* TransformerLibrary()
{
    static void* handle = []() -> void* {
        std::vector<std::string> paths = g_custom_lib_path;
        if (const char* opp = std::getenv("ASCEND_OPP_PATH")) {
            paths.emplace_back(std::string(opp) + "/vendors/custom_transformer/op_api/lib/");
        }
        for (const auto& path : paths) {
            const std::string library = real_path(path + "/libcust_opapi.so");
            const std::string suffix = "/custom_transformer/op_api/lib/libcust_opapi.so";
            if (library.size() < suffix.size() ||
                library.compare(library.size() - suffix.size(), suffix.size(), suffix) != 0) {
                continue;
            }
            void* candidate = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (candidate == nullptr) {
                continue;
            }
            if (dlsym(candidate, "aclnnGroupedMatmulSituQuantGetWorkspaceSize") != nullptr &&
                dlsym(candidate, "aclnnGroupedMatmulSituQuant") != nullptr) {
                return candidate;  // Keep alive for executor/function-pointer lifetime.
            }
            dlclose(candidate);
        }
        return nullptr;
    }();
    return handle;
}

inline bool Available()
{
    return TransformerLibrary() != nullptr;
}

// EXEC_NPU_CMD resolves these names in the enclosing namespace. All ancillary
// ACL helpers retain the existing project resolver and stream/executor handling.
inline void* GetOpApiFuncAddr(const char* name)
{
    if (std::strcmp(name, "aclnnGroupedMatmulSituQuant") == 0 ||
        std::strcmp(name, "aclnnGroupedMatmulSituQuantGetWorkspaceSize") == 0) {
        void* handle = TransformerLibrary();
        return handle == nullptr ? nullptr : dlsym(handle, name);
    }
    return ::GetOpApiFuncAddr(name);
}

inline std::tuple<at::Tensor, at::Tensor> Run(
    const at::Tensor& x, const at::TensorList& weight, const at::TensorList& weight_scale,
    const at::Tensor& x_scale, const at::Tensor& group_list,
    const at::TensorList& weight_assist_matrix, int64_t group_list_type,
    double beta, double linear_beta)
{
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kChar, "A3 GMM-SiTU requires INT8 x[M,K]");
    TORCH_CHECK(!weight.empty() && weight.size() == weight_scale.size() &&
                weight.size() == weight_assist_matrix.size(), "A3 GMM-SiTU requires matching nonempty tensor lists");
    TORCH_CHECK(group_list.scalar_type() == at::kLong && group_list.dim() == 1 &&
                (group_list_type == 0 || group_list_type == 1), "A3 GMM-SiTU requires INT64 group_list, type 0 or 1");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat && x_scale.numel() == x.size(0),
                "A3 GMM-SiTU requires FP32 per-token x_scale");
    TORCH_CHECK(std::isfinite(beta) && beta > 0 && std::isfinite(linear_beta), "Invalid SiTU parameters");
    TORCH_CHECK(weight_scale[0].dim() > 0, "weight_scale must have an output-channel dimension");
    const int64_t n = weight_scale[0].sizes().back();
    TORCH_CHECK(n > 0 && n % 2 == 0, "GMM output width must be positive and even");
    for (size_t i = 0; i < weight.size(); ++i) {
        TORCH_CHECK(weight[i].scalar_type() == at::kInt && weight_scale[i].scalar_type() == at::kLong &&
                    weight_assist_matrix[i].scalar_type() == at::kFloat,
                    "Expected packed INT32 weight, INT64 encoded scale and FP32 MSD compensation");
    }
    at::Tensor output = at::empty({x.size(0), n / 2}, x.options().dtype(at::kChar));
    at::Tensor output_scale = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
    if (x.size(0) == 0) {
        return {output, output_scale};
    }
    TORCH_CHECK(Available(), "custom_transformer GMM-SiTU package is unavailable; disable "
                "VLLM_ASCEND_ENABLE_GMM_SITU_QUANT to use the original path");
    at::Tensor bias, smooth_scale;
    int64_t dequant_mode = 0, dequant_dtype = 0, quant_mode = 0;
    at::IntArrayRef tuning_config;
    // This package's ACLNN ABI uses float, unlike the in-tree A5 ABI's double.
    float beta_f = static_cast<float>(beta);
    float linear_beta_f = static_cast<float>(linear_beta);
    bool activate_left = true;
    EXEC_NPU_CMD(aclnnGroupedMatmulSituQuant, x, weight, weight_scale,
                 weight_assist_matrix, bias, x_scale, smooth_scale, group_list,
                 dequant_mode, dequant_dtype, quant_mode, group_list_type,
                 tuning_config, beta_f, linear_beta_f, activate_left, output, output_scale);
    return {output, output_scale};
}

} // namespace vllm_ascend::situ_a3
