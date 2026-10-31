// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kv_quant_sparse_flash_attention_vllm/kv_quant_sparse_flash_attention_vllm_torch_adpt.h"
namespace vllm_ascend {
std::tuple<at::Tensor, at::Tensor, at::Tensor>
npu_kv_quant_sparse_flash_attention_a3_metadata(
    const at::Tensor &query,
    const at::Tensor &key,
    const at::Tensor &value,
    const at::Tensor &sparse_indices,
    const at::Tensor &candidate_metadata,
    double scale_value,
    int64_t key_quant_mode,
    int64_t value_quant_mode,
    const c10::optional<at::Tensor> &key_dequant_scale,
    const c10::optional<at::Tensor> &value_dequant_scale,
    const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query,
    const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    int64_t sparse_block_size,
    c10::string_view layout_query,
    c10::string_view layout_kv,
    int64_t sparse_mode,
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t attention_mode,
    int64_t quant_scale_repo_mode,
    int64_t tile_size,
    int64_t rope_head_dim,
    bool return_softmax_lse)
{
    TORCH_CHECK(candidate_metadata.scalar_type() == at::kInt && candidate_metadata.is_contiguous() &&
        candidate_metadata.device() == query.device() && candidate_metadata.dim() == 2 &&
        candidate_metadata.size(0) == query.size(0) && candidate_metadata.size(1) == 2,
        "candidate_metadata must be contiguous INT32 [query rows, 2] on query device");
    TORCH_CHECK(layout_query == "TND", "Candidate metadata requires TND queries");
    TORCH_CHECK(query.numel() > 0, "Tensor query is empty.");
    TORCH_CHECK(key.numel() > 0, "Tensor key is empty.");
    TORCH_CHECK(value.numel() > 0, "Tensor value is empty.");
    TORCH_CHECK(sparse_indices.numel() > 0, "Tensor sparse_indices is empty.");

    std::string layout_query_str = std::string(layout_query);
    std::string layout_kv_str = std::string(layout_kv);

    auto output = construct_kv_quant_sparse_flash_attention_vllm_output_tensor(
        query, key, layout_query_str, layout_kv_str, rope_head_dim,
        return_softmax_lse);
    at::Tensor attention_output = std::get<0>(output);
    at::Tensor softmax_max = std::get<1>(output);
    at::Tensor softmax_sum = std::get<2>(output);

    char *layout_query_ptr = const_cast<char *>(layout_query_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());

    EXEC_NPU_CMD(
        aclnnKvQuantSparseFlashAttentionA3Metadata,
        query,
        key,
        value,
        sparse_indices,
        key_dequant_scale,
        value_dequant_scale,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        candidate_metadata,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        sparse_block_size,
        layout_query_ptr,
        layout_kv_ptr,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        quant_scale_repo_mode,
        tile_size,
        rope_head_dim,
        return_softmax_lse,
        attention_output,
        softmax_max,
        softmax_sum);
    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(
        attention_output, softmax_max, softmax_sum);
}
}
