/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_situ_quant.cpp
 * \brief GroupedMatmul(A8W4 MSD) + dequant + SiTU-GLU + per-token quant 的 kernel 入口。
 *
 * 只实现 Atlas A2 / A3 的 A8W4 MSD 路径（x=INT8, weight=INT4），tiling key = 2。
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "arch32/grouped_matmul_situ_quant_a8w4_msd_pipeline.h"
#include "arch32/grouped_matmul_situ_quant_utils_kernel.h"

using namespace AscendC;
using namespace matmul;
using namespace GroupedMatmulDequantSituQuant;

extern "C" __global__ __aicore__ void grouped_matmul_situ_quant(GM_ADDR x, GM_ADDR xScale, GM_ADDR weight,
                                                                GM_ADDR weightScale, GM_ADDR groupList,
                                                                GM_ADDR weightAssistanceMatrix, GM_ADDR bias,
                                                                GM_ADDR smoothScale, GM_ADDR y, GM_ADDR yScale,
                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe tPipe;
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);

#if defined(GMM_SITU_QUANT_A8W4_MSD)
    if (TILING_KEY_IS(2) || TILING_KEY_IS(3) || TILING_KEY_IS(4)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIC_1_2);
        KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, gmmSituQuantBaseParams, gmmSituQuantBaseParams_, tiling);
        GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, mmTilingData, mmTilingData_, tiling);
        GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, mmTilingDataAlt, mmTilingDataAlt_, tiling);
        GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, mmTilingDataWide, mmTilingDataWide_, tiling);
        GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, gmmSituQuant, gmmSituQuant_, tiling);
        using xType = MatmulType<TPosition::GM, CubeFormat::ND, int4b_t, false>;
        using weightType = MatmulType<TPosition::GM, wFormat, int4b_t, false>;
        using yType = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
        using matmulType = MMImplTypeCustom<xType, weightType, yType>;
        matmulType::MT mm;
        GMMSituQuantBaseParams baseParams = gmmSituQuantBaseParams_;
        GMMSituQuantPipelineSchedule<matmulType> op(mm, &baseParams, &gmmSituQuant_, &tPipe);
        op.Init(x, weight, weightScale, xScale, weightAssistanceMatrix, groupList, y, yScale, userWorkspace);
        if ASCEND_IS_AIC {
            if (TILING_KEY_IS(4) && op.GetLiveRows() == 1) {
                GET_TILING_DATA_MEMBER(GMMSituQuantTilingData, mmTilingDataSingleToken, singleTokenTiling, tiling);
                baseParams.baseM = singleTokenTiling.baseM;
                baseParams.baseN = singleTokenTiling.baseN;
                mm.SetSubBlockIdx(0);
                mm.Init(&singleTokenTiling);
                op.ProcessSingleToken();
                return;
            }
            const auto* cubeTiling = &mmTilingData_;
            if constexpr (wFormat == CubeFormat::NZ) {
                const int64_t altLimit = baseParams.altRowsPerExpertLimit;
                const int64_t groupNum = gmmSituQuant_.groupListLen;
                if (altLimit > 0 && groupNum > 0 && op.GetLiveRows() <= altLimit * groupNum) {
                    cubeTiling = &mmTilingDataAlt_;
                } else if (mmTilingDataWide_.baseM > 0 &&
                           op.FitsWideTile(mmTilingData_.baseM, mmTilingDataWide_.baseM)) {
                    cubeTiling = &mmTilingDataWide_;
                }
            }
            baseParams.baseM = cubeTiling->baseM;
            baseParams.baseN = cubeTiling->baseN;
            mm.SetSubBlockIdx(0);
            mm.Init(cubeTiling);
        }
        if ASCEND_IS_AIV {
            if (TILING_KEY_IS(4) && op.GetLiveRows() == 1) {
                op.ProcessSingleToken();
                return;
            }
        }
        if (TILING_KEY_IS(3)) {
            op.ProcessDecode();
        } else {
            op.Process();
        }
    }
#endif
}
