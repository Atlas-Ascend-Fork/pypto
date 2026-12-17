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
 * \file codegen_op_fusenpu.h
 * \brief Operator-level codegen for the fuse NPU architecture.
 *
 * Generates the TileOp instruction stream for a single Operation, adapting
 * GM parameter addressing to the static-kernel parameter layout of the fuse
 * architecture (see CodeGenFuseNpu::GenFuncHeader).
 */

#ifndef CODEGEN_OP_FUSENPU_H
#define CODEGEN_OP_FUSENPU_H

#include <map>
#include <string>

#include "codegen/npu/codegen_op_npu.h"

namespace npu::tile_fwk {

// GM_PARAM_TYPE_FOR_STATIC is the element type of the `param` formal argument
// in a STATIC kernel signature (CodeGenFuseNpu::GenFuncHeader). It must stay
// in sync with the cast used by GenGmParamVar below and with the entry calls
// in PlanCceSplit (cce_split.cpp); do not use it for DYNAMIC kernels.
const std::string GM_PARAM_TYPE_FOR_STATIC = "__gm__ GMTensorInfo";

class CodeGenOpFuseNpu : public CodeGenOpNPU {
public:
    CodeGenOpFuseNpu(const CodeGenOpNPUCtx& ctx, const std::map<int, int>& locToOffsetMap);
    ~CodeGenOpFuseNpu() override = default;

protected:
    std::string GenGmParamVar(unsigned gmParamIdx) const override;

private:
    void UpdateGmParamIdx(const Operation& oper);

    // Maps paramLocation -> paramList offset, built once per subFunc by
    // CodeGenFuseNpu::GenRealizeIdMap and shared by every op of that subFunc.
    // Key is the operand's paramLocation value, value is its index in the
    // kernel parameter list (see SubfuncParam / GenRealizeIdMap).
    // Stored by value: callers may pass a temporary, and the map is small.
    std::map<int, int> locToOffsetMap_;
};

} // namespace npu::tile_fwk

#endif // CODEGEN_OP_FUSENPU_H
