/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file codegen_op_cloudnpu.cpp
 * \brief
 */

#include "codegen_op_cloudnpu.h"

#include "interface/operation/call_simd_vf_op_attribute.h"

namespace npu::tile_fwk {

// OP_CALL_SIMD_VF call site: forwards the fused group's boundary tiles as __ubuf__ pointers (+ dynamic valid
// dims) and the promoted free symbolic scalars by name, matching the standalone callee emitted at file
// scope. CodeGenOp lays the live operands out oOperands first (and an op without outputs still starts its
// inputs at index 1), so an INPUT binding's index shifts by that base; OUTPUT bindings index oOperands.
std::string CodeGenOpCloudNPU::GenSimdVfCall() const
{
    auto attr = std::dynamic_pointer_cast<CallSimdVfOpAttribute>(originalOp.GetOpAttribute());
    ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, attr != nullptr)
        << "OP_CALL_SIMD_VF op[" << originalOp.GetOpMagic() << "] carries no CallSimdVfOpAttribute";
    const auto& vfFunc = attr->GetVfFunc();
    const auto& bindings = attr->GetParams();
    const size_t oOperandCnt = originalOp.GetOOperands().size();
    const size_t iOperandBase = oOperandCnt == 0 ? 1 : oOperandCnt; // same rule as GetGmParamIdx
    ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, bindings.size() <= vfFunc->params_.size())
        << "callee '" << attr->GetCalleeName() << "' has " << vfFunc->params_.size() << " parameters but only "
        << bindings.size() << " tile bindings";
    for (size_t i = 0; i < bindings.size(); ++i) {
        const auto& paramType = vfFunc->params_[i]->GetType();
        ASSERT(GenCodeErr::GEN_OP_CODE_FAILED,
               std::dynamic_pointer_cast<const pypto::ir::TileType>(paramType) != nullptr)
            << "callee '" << attr->GetCalleeName() << "' parameter " << i
            << " is expected to be a tile binding but carries type "
            << (paramType != nullptr ? paramType->TypeName() : std::string("none"));
    }

    std::vector<std::string> args;
    for (size_t i = 0; i < vfFunc->params_.size(); ++i) {
        if (i < bindings.size()) {
            const auto& binding = bindings[i];
            const bool isInput = binding.kind == CallSimdVfOpAttribute::ParamKind::INPUT;
            const size_t flatIdx = isInput ? iOperandBase + static_cast<size_t>(binding.operandIndex) :
                                             static_cast<size_t>(binding.operandIndex);
            const size_t flatCnt = isInput ? iOperandBase + static_cast<size_t>(operandCnt) - oOperandCnt : oOperandCnt;
            ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, binding.operandIndex >= 0 && flatIdx < flatCnt)
                << "VF binding " << i << " of callee '" << attr->GetCalleeName() << "' resolves to operand " << flatIdx
                << " outside the " << operandCnt << " live operands of op[" << originalOp.GetOpMagic() << "]";
            const TileTensor tileTensor = QueryTileTensorByIdx(flatIdx);
            args.emplace_back("(__ubuf__ " + std::string(DataType2CCEStr(tileTensor.dtype)) + "*)" +
                              tileTensor.tensorName + ".GetAddr()");
            for (int axis : binding.dynamicValidAxes) {
                ASSERT(GenCodeErr::TENSOR_SHAPE_INVALID, static_cast<size_t>(axis) < tileTensor.shape.size())
                    << "VF binding axis " << axis << " has no valid-shape expression";
                args.emplace_back("(uint32_t)(" + tileTensor.shape[axis] + ")");
            }
            continue;
        }
        ASSERT(GenCodeErr::GEN_OP_CODE_FAILED,
               std::dynamic_pointer_cast<const pypto::ir::ScalarType>(vfFunc->params_[i]->GetType()) != nullptr)
            << "callee '" << attr->GetCalleeName() << "' trailing parameter " << vfFunc->params_[i]->name_
            << " is not a promoted scalar";
        const std::string& name = vfFunc->params_[i]->name_;
        ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, subFunc_.GetDynParamTable().count(name) > 0)
            << "promoted scalar param '" << name << "' of callee '" << attr->GetCalleeName()
            << "' is not a dynamic parameter of function " << subFunc_.GetMagicName();
        args.emplace_back(name);
    }

    std::ostringstream oss;
    oss << attr->GetCalleeName() << WrapParamByParentheses(args) << STMT_END;
    return oss.str();
}

CceSplitRegion CodeGenOpCloudNPU::GetSplitRegion()
{
    CceSplitRegion region;
    region.allowCutAfter = GetLoopAxes().empty() && (forBlkMgr_ == nullptr || !forBlkMgr_->IsInLoop());

    // Collect operands for every TileTensor operation, including temporary buffers.
    // Loop code also refers to the full-dimensional descriptors when computing addresses.
    if (isSupportTileTensor) {
        for (int i = 0; i < operandCnt; ++i) {
            const auto* full = sm->QueryTileTensorByMagic(operandWithMagic[i], originalOp.GetOpMagic());
            ASSERT(GenCodeErr::TENSOR_NOT_FOUND, full != nullptr) << "Missing split operand " << i;
            region.declarations.emplace_back(full->tensorName, full->ToString());
            const auto* inner = sm->QueryTileTensorInLoopByMagic(operandWithMagic[i], originalOp.GetOpMagic());
            if (inner != nullptr && inner->tensorName != full->tensorName) {
                region.declarations.emplace_back(inner->tensorName, inner->ToString());
            }
        }
    }

    // Operations use the default NON_SYNC_OP effect. Explicit synchronization and
    // nonlocal state are classified separately for boundary analysis.
    switch (opCode) {
        case Opcode::OP_SYNC_SRC:
        case Opcode::OP_SYNC_DST:
            // These generators emit local set_flag/wait_flag, regardless of core annotations.
            region.effect = opCode == Opcode::OP_SYNC_SRC ? CceSplitEffect::SET : CceSplitEffect::WAIT;
            break;
        case Opcode::OP_BAR_V:
        case Opcode::OP_BAR_M:
        case Opcode::OP_BAR_ALL:
            // All three opcodes use GenBarrier(), whose scope comes from pipeId_.
            region.effect = syncQueue.pipeId_ == PipeType::PIPE_ALL ? CceSplitEffect::FULL_BARRIER :
                                                                      CceSplitEffect::BARRIER;
            break;
        case Opcode::OP_CV_SYNC_SRC:
        case Opcode::OP_CV_SYNC_DST:
        case Opcode::OP_FFTS_CROSS_CORE_SYNC:
        case Opcode::OP_WAIT_FLAG_DEV:
            region.effect = CceSplitEffect::CROSS_CORE_SYNC;
            break;
        case Opcode::OP_AICPU_CALL_AIC:
        case Opcode::OP_AICPU_CALL_AIV:
            region.effect = CceSplitEffect::EXTERNAL_STATE;
            break;
        default:
            if (OpcodeManager::Inst().IsSharedMemory(opCode)) {
                region.effect = CceSplitEffect::EXTERNAL_STATE;
            }
            break;
    }
    return region;
}

CodeGenOpCloudNPU::CodeGenOpCloudNPU(const CodeGenOpNPUCtx& ctx) : CodeGenOpNPU(ctx), subFunc_(ctx.subFunc)
{
    InitOpsGenMap();
    opsGenMap_[Opcode::OP_CALL_SIMD_VF] = [this]() { return GenSimdVfCall(); };
    forBlkMgr_ = ctx.forBlockManager;
    CodeGenOp::Init(ctx.operation);
    GetGmParamIdx(ctx.operation);
    UpdateTileTensorInfo();
    UpdateLoopInfo();
}

void CodeGenOpCloudNPU::GetGmParamIdx(const Operation& oper)
{
    if (oper.HasAttribute(OpAttributeKey::gmTensorParamIdxInCall)) {
        GmTensorParamIdxInCallFunc = oper.GetIntAttribute(OpAttributeKey::gmTensorParamIdxInCall);
    }

    for (size_t i = 0; i < oper.GetOOperands().size(); ++i) {
        if (oper.GetOOperands()[i]->GetMemoryTypeToBe() == MEM_DEVICE_DDR) {
            paramLocation[i] = oper.GetOOpAttrOffset(i);
        }
    }

    size_t iOffset = oper.GetOOperands().size() == 0 ? 1 : oper.GetOOperands().size();
    for (size_t i = 0; i < oper.GetIOperands().size(); ++i) {
        if (oper.GetIOperands()[i]->GetMemoryTypeToBe() == MEM_DEVICE_DDR) {
            paramLocation[i + iOffset] = oper.GetIOpAttrOffset(i);
        }
    }
}

} // namespace npu::tile_fwk
