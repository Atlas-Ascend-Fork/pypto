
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
 * \file codegen_op_fusenpu.cpp
 * \brief
 */

#include <algorithm>

#include "codegen_op_fusenpu.h"

namespace npu::tile_fwk {

CodeGenOpFuseNpu::CodeGenOpFuseNpu(const CodeGenOpNPUCtx& ctx, const std::map<int, int>& locToOffsetMap)
    : CodeGenOpNPU(ctx), locToOffsetMap_(locToOffsetMap)
{
    InitOpsGenMap();
    forBlkMgr_ = ctx.forBlockManager;
    CodeGenOp::Init(ctx.operation);
    UpdateGmParamIdx(ctx.operation);
    UpdateTileTensorInfo();
    UpdateLoopInfo();
}

void CodeGenOpFuseNpu::UpdateGmParamIdx(const Operation& oper)
{
    auto inParamLocSize = oper.inParamLocation_.size();
    auto outParamLocSize = oper.outParamLocation_.size();

    // Ops like UB_ALLOC have output operands, but does not have output
    // param locs, so here we should not assert 'outParamLocSize == outputTensors.size()' !
    ASSERT(OperErr::OPERAND_COUNT_NOT_MATCHED, inParamLocSize <= oper.iOperand.size())
        << "size of Op.inParamLocation_ is larger than input operands, Op is " << oper.Dump();
    ASSERT(OperErr::OPERAND_COUNT_NOT_MATCHED, outParamLocSize <= oper.oOperand.size())
        << "size of Op.outParamLocation_ is larger than output operands, Op is " << oper.Dump();

    // outParamLocation_/inParamLocation_ only record the locs of boundary DDR operands (see
    // ProcessInputOperands/ProcessOutputOperands in subgraph_to_function.cpp), so their count may be
    // smaller than the operand count and they do not map one-to-one to operand indexes. Fill
    // paramLocation by operand index and consume the locs in pass order only for DDR operands,
    // otherwise indexes get misaligned when multiple outputs share memory.
    size_t outEntry = 0;
    for (size_t i = 0; i < oper.oOperand.size(); ++i) {
        if (outEntry >= outParamLocSize) {
            break;
        }
        if (oper.GetOOperands()[i]->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR) {
            paramLocation[i] = oper.outParamLocation_[outEntry++];
        }
    }
    size_t iOffset = oper.oOperand.size() == 0 ? 1 : oper.oOperand.size();
    size_t inEntry = 0;
    for (size_t i = 0; i < oper.iOperand.size(); ++i) {
        if (inEntry >= inParamLocSize) {
            break;
        }
        if (oper.GetInputOperand(i)->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR) {
            paramLocation[i + iOffset] = oper.inParamLocation_[inEntry++];
        }
    }
}

std::string CodeGenOpFuseNpu::GenGmParamVar(unsigned gmParamIdx) const
{
    if (isDynamicFunction) {
        return CodeGenOpNPU::GenGmParamVar(gmParamIdx);
    }

    auto paramLoc = paramLocation[gmParamIdx];
    auto iter = locToOffsetMap_.find(paramLoc);
    ASSERT(OperErr::OPERAND_COUNT_NOT_MATCHED, iter != locToOffsetMap_.end())
        << "paramLoc " << paramLoc << " can not be found in locToOffsetMap";
    return "((" + GM_PARAM_TYPE_FOR_STATIC + "*)(param) + " + std::to_string(iter->second) + ")->Addr";
}

} // namespace npu::tile_fwk
