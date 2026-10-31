// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
namespace ops {
ge::graphStatus InferShapeKvQuantSparseFlashAttentionVllm(gert::InferShapeContext *context);
ge::graphStatus InferDataTypeKvQuantSparseFlashAttentionVllm(gert::InferDataTypeContext *context);
IMPL_OP_INFERSHAPE(KvQuantSparseFlashAttentionA3Metadata)
    .InferShape(InferShapeKvQuantSparseFlashAttentionVllm)
    .InferDataType(InferDataTypeKvQuantSparseFlashAttentionVllm);
}
