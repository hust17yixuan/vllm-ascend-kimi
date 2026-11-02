# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()
add_op_to_compiled_list()
set(kv_quant_sparse_flash_attention_a3_metadata_depends
    attention/kv_quant_sparse_flash_attention_vllm attention/common attention/sparse_flash_attention
    CACHE INTERNAL "Shared QSFA implementation")
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kv_quant_sparse_flash_attention_a3_metadata_def.cpp)
endif()
add_ops_compile_options(OP_NAME KvQuantSparseFlashAttentionA3Metadata
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
    -mllvm -cce-vf-remove-membar=false -mllvm -cce-aicore-hoist-movemask=false)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE kv_quant_sparse_flash_attention_a3_metadata ACLNNTYPE aclnn)
    target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE QSFA_BUILD_CANDIDATE_METADATA)
endif()
