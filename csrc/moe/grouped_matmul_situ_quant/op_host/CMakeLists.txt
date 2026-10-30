add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        grouped_matmul_situ_quant_def.cpp
    )
endif()

if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME GroupedMatmulSituQuant
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Werror
                -DENABLE_CV_COMM_VIA_SSBUF=1
    )
else()
    # A2/A3 的 A8W4 MSD 通路（arch32）沿用 ops-transformer 侧的编译选项。
    add_ops_compile_options(
        OP_NAME GroupedMatmulSituQuant
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OPTYPE grouped_matmul_situ_quant
        ACLNNTYPE aclnn
    )
    # 生效的 add_modules_sources_with_soc（cmake/obj_func.cmake）只收集
    # op_host/*_tiling*.cpp 和 op_host/${ARCH_DIRECTORY}/*_tiling*.cpp，不递归 op_tiling/，
    # 这里显式补上 A2/A3 的 A8W4 MSD tiling 实现，否则 BaseTiling 的 vtable 会缺失。
    if(TARGET ${OPHOST_NAME}_tiling_obj)
        target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_tiling/grouped_matmul_situ_quant_a8w4_base_tiling.cpp
        )
    endif()
endif()
