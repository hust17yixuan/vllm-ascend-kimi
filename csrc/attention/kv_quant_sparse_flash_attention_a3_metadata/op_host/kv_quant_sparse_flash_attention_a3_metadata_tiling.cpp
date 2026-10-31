// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../op_kernel/kv_quant_sparse_flash_attention_a3_metadata_template_tiling_key.h"
namespace optiling {
ge::graphStatus TilingKvQuantSparseFlashAttentionVllm(gert::TilingContext *context);
struct QsfaCandidateMetadataCompileInfo {};
static ge::graphStatus TilingA3CandidateMetadata(gert::TilingContext *context)
{
    const auto *metadata = context->GetInputShape(9);
    const auto *query = context->GetInputShape(0);
    const auto *desc = context->GetInputDesc(9);
    if (metadata == nullptr || query == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = metadata->GetStorageShape();
    const auto &q = query->GetStorageShape();
    if (shape.GetDimNum() != 2 || q.GetDimNum() != 3 || shape.GetDim(0) != q.GetDim(0) || shape.GetDim(1) != 2) {
        return ge::GRAPH_FAILED;
    }
    return TilingKvQuantSparseFlashAttentionVllm(context);
}
IMPL_OP_OPTILING(KvQuantSparseFlashAttentionA3Metadata).Tiling(TilingA3CandidateMetadata);
}
