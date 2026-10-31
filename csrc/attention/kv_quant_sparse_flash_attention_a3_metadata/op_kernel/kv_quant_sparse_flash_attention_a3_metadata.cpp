// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "kv_quant_sparse_flash_attention_a3_metadata_template_tiling_key.h"
#if __has_include("../../kv_quant_sparse_flash_attention_vllm/op_kernel/kv_quant_sparse_flash_attention_vllm_kernel_mla.h")
#include "../../kv_quant_sparse_flash_attention_vllm/op_kernel/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#else
#include "../kv_quant_sparse_flash_attention_vllm/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#endif
using namespace AscendC;

template<int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__global__ __aicore__ void kv_quant_sparse_flash_attention_a3_metadata(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR sparseIndices,
    GM_ADDR keyScale, GM_ADDR valueScale, GM_ADDR blocktable,
    GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKV, GM_ADDR candidateMetadata,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, data, tiling);
    using QueryT = typename std::conditional<ORIG_DTYPE_QUERY == DT_FLOAT16, half, bfloat16_t>::type;
    using Type = QSFAType<QueryT, int8_t, QueryT, FLASH_DECODE,
        static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), TEMPLATE_MODE, true>;
    KvQuantSparseFlashAttentionVllmMla<Type> op;
    op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
        actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum,
        GetUserWorkspace(workspace), &data, tiling, &pipe);
    op.SetCandidateMetadata(candidateMetadata);
    op.Process();
}
