# SPDX-License-Identifier: Apache-2.0
set(kda_gn_legacy_src "${CMAKE_CURRENT_LIST_DIR}/fused_transpose_gated_rmsnorm.asc")
set(kda_gn_legacy_obj "${CMAKE_CURRENT_BINARY_DIR}/fused_transpose_gated_rmsnorm_legacy_bs12.o")
# Compile the BF16 BS12 fast path separately from the ACLNN package.
add_custom_command(
  OUTPUT "${kda_gn_legacy_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kda_gn_legacy_src}" -o "${kda_gn_legacy_obj}"
  DEPENDS "${kda_gn_legacy_src}" "${CMAKE_CURRENT_LIST_DIR}/fused_transpose_gated_rmsnorm.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_gn_legacy_obj}")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
