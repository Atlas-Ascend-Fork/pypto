/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file insert_op_for_viewassemble.cpp
 * \brief
 */
#include <algorithm>

#include "insert_op_for_viewassemble.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/tensor/irbuilder.h"
#include "passes/pass_log/pass_log.h"
#include "passes/pass_utils/pass_operation_utils.h"
#include "tilefwk/platform.h"

#define MODULE_NAME "InsertOpForViewAssemble"

namespace npu {
namespace tile_fwk {
constexpr size_t kMaxCopyShapeDim = 5;

void InsertOpForViewAssemble::InsertViewAssemble(Function& function, Operation* viewOp, Operation* assembleOp)
{
    auto& moveOutTensorPtr = viewOp->GetOOperands()[0];
    auto shape = moveOutTensorPtr->GetShape();
    LogicalTensorPtr ddrTensorPtr = irBuilder_.CreateTensorVar(moveOutTensorPtr->Datatype(), shape,
                                                               std::vector<SymbolicScalar>{});
    ddrTensorPtr->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    ddrTensorPtr->UpdateDynValidShape(moveOutTensorPtr->GetDynValidShape());
    LogicalTensorPtr moveInTensorPtr = irBuilder_.CreateTensorVar(moveOutTensorPtr->Datatype(), shape,
                                                                  std::vector<SymbolicScalar>{});
    moveInTensorPtr->SetMemoryTypeBoth(moveOutTensorPtr->GetMemoryTypeOriginal(), true);
    moveInTensorPtr->UpdateDynValidShape(moveOutTensorPtr->GetDynValidShape());
    std::vector<int64_t> offset(moveOutTensorPtr->GetShape().size(), 0);
    std::vector<SymbolicScalar> dynOffset(moveOutTensorPtr->GetShape().size(), 0);
    Operation& assemble = irBuilder_.CreateTensorOpStmt(function, config::GetContractOpcode(), {moveOutTensorPtr},
                                                        {ddrTensorPtr});
    assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(moveOutTensorPtr->GetMemoryTypeOriginal(), offset,
                                                                  dynOffset, moveOutTensorPtr->GetDynValidShape()));
    Operation& view = irBuilder_.CreateTensorOpStmt(function, config::GetSliceOpcode(), {ddrTensorPtr},
                                                    {moveInTensorPtr});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset, moveOutTensorPtr->GetMemoryTypeOriginal(), dynOffset,
                                                          moveOutTensorPtr->GetDynValidShape()));
    assembleOp->ReplaceInput(moveInTensorPtr, moveOutTensorPtr);
}

Status InsertOpForViewAssemble::InsertCopy(Function& function, Operation* viewOp, Operation* assOp)
{
    if (assOp->GetIOperands()[0]->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR) {
        if (viewOp->GetOpcode() != config::GetSliceOpcode() || assOp->GetOpcode() != config::GetContractOpcode()) {
            return SUCCESS;
        }
        assOp->GetIOperands()[0]->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
        auto viewOpAttr = std::dynamic_pointer_cast<ViewOpAttribute>(viewOp->GetOpAttribute());
        if (viewOpAttr != nullptr) {
            viewOpAttr->SetToType(MemoryType::MEM_UB);
        }
        auto assembleOpAttr = std::dynamic_pointer_cast<AssembleOpAttribute>(assOp->GetOpAttribute());
        if (assembleOpAttr != nullptr) {
            assembleOpAttr->SetFromType(MemoryType::MEM_UB);
        }
        APASS_LOG_INFO_F(Elements::Operation, "Set Assemble Op[%d] iOperand MEM_DDR.", assOp->GetOpMagic());
    } else if (assOp->GetIOperands()[0]->GetMemoryTypeOriginal() == MemoryType::MEM_L1 ||
               assOp->GetIOperands()[0]->GetMemoryTypeOriginal() == MemoryType::MEM_UB) {
        APASS_LOG_INFO_F(Elements::Operation, "Insert Copy For View[%d], Assemble[%d].", viewOp->GetOpMagic(),
                         assOp->GetOpMagic());
        InsertViewAssemble(function, viewOp, assOp);
    } else {
        APASS_LOG_ERROR_F(Elements::Operation, "Assemble inTensor %d memory type is unexpected, InsertCopy failed.",
                          assOp->GetIOperands()[0]->GetMagic());
        return FAILED;
    }
    return SUCCESS;
}

void InsertOpForViewAssemble::InsertCopyForSharedInput(Function& function, Operation* assembleOp)
{
    auto input = assembleOp->GetIOperands()[0];
    if (input->GetMemoryTypeOriginal() != MemoryType::MEM_DEVICE_DDR) {
        return;
    }
    if (input->GetShape().size() > kMaxCopyShapeDim) {
        APASS_LOG_WARN_F(Elements::Tensor,
                         "Skip isolating shared assemble input [%d]: shape dim [%zu] exceeds pto-isa copy limit [%zu].",
                         input->GetMagic(), input->GetShape().size(), kMaxCopyShapeDim);
        return;
    }
    auto ubLimit = Platform::Instance().GetDie().GetMemoryLimit(MemoryType::MEM_UB);
    if (input->GetDataSize() > static_cast<int64_t>(ubLimit)) {
        APASS_LOG_INFO_F(Elements::Tensor,
                         "Skip isolating shared assemble input [%d]: tensor size [%ld] bytes exceeds UB size [%lu] "
                         "bytes.",
                         input->GetMagic(), input->GetDataSize(), ubLimit);
        return;
    }
    auto shape = input->GetShape();
    Offset zeroOffset(shape.size(), 0);
    auto rawShape = input->GetRawTensor()->GetDynRawShape();
    auto dynValidShape = input->GetDynValidShape();
    LogicalTensorPtr ubTensor = irBuilder_.CreateTensorVar(input->Datatype(), shape, std::vector<SymbolicScalar>{});
    ubTensor->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    ubTensor->UpdateDynValidShape(dynValidShape);
    Operation& copyIn = PassOperationUtils::AddOperation(
        function, Opcode::OP_COPY_IN, {input}, {ubTensor}, [&input, &shape, &rawShape, &dynValidShape](Operation& op) {
            op.SetOpAttribute(std::make_shared<CopyOpAttribute>(
                OpImmediate::Specified(input->GetOffset()), MemoryType::MEM_UB, OpImmediate::Specified(shape),
                OpImmediate::Specified(rawShape), OpImmediate::Specified(dynValidShape)));
        });
    (void)copyIn;

    LogicalTensorPtr ddrTensor = irBuilder_.CreateTensorVar(input->Datatype(), shape, std::vector<SymbolicScalar>{});
    ddrTensor->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    ddrTensor->UpdateDynValidShape(dynValidShape);
    Operation& copyOut = PassOperationUtils::AddOperation(
        function, Opcode::OP_COPY_OUT, {ubTensor}, {ddrTensor},
        [&zeroOffset, &shape, &rawShape, &dynValidShape](Operation& op) {
            op.SetOpAttribute(std::make_shared<CopyOpAttribute>(
                MemoryType::MEM_UB, OpImmediate::Specified(zeroOffset), OpImmediate::Specified(shape),
                OpImmediate::Specified(rawShape), OpImmediate::Specified(dynValidShape)));
        });
    (void)copyOut;
    assembleOp->ReplaceInput(ddrTensor, input);
}

void InsertOpForViewAssemble::InsertCopiesForSharedAssembleInputs(Function& function)
{
    std::unordered_set<Operation*> copiesNeeded;
    for (auto& op : function.Operations()) {
        if (op.GetOpcode() != Opcode::OP_ASSEMBLE || op.GetIOperands().empty()) {
            continue;
        }
        auto input = op.GetIOperands()[0];
        if (input->GetMemoryTypeOriginal() != MemoryType::MEM_DEVICE_DDR) {
            continue;
        }
        int outputRawMagic = op.GetOOperands()[0]->GetRawMagic();
        bool hasDifferentOutput = false;
        for (auto* consumer : input->GetConsumers()) {
            if (!consumer->GetOOperands().empty() && consumer->GetOOperands()[0]->GetRawMagic() != outputRawMagic) {
                hasDifferentOutput = true;
                break;
            }
        }
        if (!hasDifferentOutput) {
            continue;
        }
        for (auto* consumer : input->GetConsumers()) {
            if (consumer->GetOpcode() == Opcode::OP_ASSEMBLE) {
                copiesNeeded.insert(consumer);
            }
        }
    }
    std::vector<Operation*> sortedOps(copiesNeeded.begin(), copiesNeeded.end());
    std::sort(sortedOps.begin(), sortedOps.end(),
              [](const Operation* lhs, const Operation* rhs) { return lhs->GetOpMagic() < rhs->GetOpMagic(); });
    for (auto* op : sortedOps) {
        InsertCopyForSharedInput(function, op);
    }
}

bool InsertOpForViewAssemble::NeedInsertCopy(LogicalTensorPtr& assembleOut)
{
    bool isNeedInsert = false;
    for (auto& assOp : assembleOut->GetProducers()) {
        auto& prodOp = *assOp->GetIOperands()[0]->GetProducers().begin();
        recordOpPair_.push_back(std::make_pair(prodOp, assOp));
        if (!IsViewLike(prodOp->GetOpcode())) {
            isNeedInsert = true;
            APASS_LOG_INFO_F(Elements::Operation, "assOp[%d] producerOp %s[%d] is not viewOp.", assOp->GetOpMagic(),
                             prodOp->GetOpcodeStr().c_str(), prodOp->GetOpMagic());
            continue;
        }
        if (isNeedInsert)
            continue;
        auto assembleAttr = std::static_pointer_cast<AssembleOpAttribute>(assOp->GetOpAttribute());
        auto viewAttr = std::static_pointer_cast<ViewOpAttribute>(prodOp->GetOpAttribute());
        if (assembleAttr == nullptr || viewAttr == nullptr) {
            APASS_LOG_ERROR_F(Elements::Operation, "View or Assemble attribute is nullptr, NeedInsertCopy Failed.");
            return false;
        }
        if (assembleAttr->GetToOffset() != viewAttr->GetFromOffset()) {
            const auto& toOffset = assembleAttr->GetToOffset();
            const auto& fromOffset = viewAttr->GetFromOffset();
            std::string toStr;
            std::string fromStr;
            for (const auto& v : toOffset) {
                toStr += std::to_string(v) + " ";
            }
            for (const auto& v : fromOffset) {
                fromStr += std::to_string(v) + " ";
            }
            APASS_LOG_INFO_F(Elements::Operation,
                             "assOp[%d] GetToOffset [%s] is not equal to viewOp[%d] GetFromOffset [%s].",
                             assOp->GetOpMagic(), toStr.c_str(), prodOp->GetOpMagic(), fromStr.c_str());
            isNeedInsert = true;
            continue;
        }
        if (assembleAttr->GetToDynOffset().size() != viewAttr->GetFromDynOffset().size()) {
            APASS_LOG_INFO_F(Elements::Operation,
                             "assOp[%d] GetToDynOffset size %zu is not equal to viewOp[%d] GetFromDynOffset size %zu.",
                             assOp->GetOpMagic(), assembleAttr->GetToDynOffset().size(), prodOp->GetOpMagic(),
                             viewAttr->GetFromDynOffset().size());
            isNeedInsert = true;
            continue;
        }
        for (size_t i = 0; i < assembleAttr->GetToDynOffset().size(); i++) {
            if (assembleAttr->GetToDynOffset()[i].Dump() != viewAttr->GetFromDynOffset()[i].Dump()) {
                APASS_LOG_INFO_F(Elements::Operation,
                                 "assOp[%d] GetToDynOffset[%zu] %s is not equal to viewOp[%d] GetFromDynOffset[%zu] "
                                 "%s.",
                                 assOp->GetOpMagic(), i, assembleAttr->GetToDynOffset()[i].Dump().c_str(),
                                 prodOp->GetOpMagic(), i, viewAttr->GetFromDynOffset()[i].Dump().c_str());
                isNeedInsert = true;
                break;
            }
        }
        auto viewIn = prodOp->GetIOperands()[0];
        auto inShape = viewIn->GetShape();
        auto outShape = assembleOut->GetShape();
        if (inShape.size() != outShape.size()) {
            APASS_LOG_INFO_F(Elements::Operation,
                             "assOp[%d] GetShape size %zu is not equal to viewOp[%d] GetShape size %zu.",
                             assOp->GetOpMagic(), inShape.size(), prodOp->GetOpMagic(), outShape.size());
            isNeedInsert = true;
            continue;
        }
        for (size_t i = 0; i < inShape.size(); i++) {
            if (inShape[i] != outShape[i]) {
                APASS_LOG_INFO_F(Elements::Operation,
                                 "assOp[%d] GetShape[%zu] %ld is not equal to viewOp[%d] GetShape[%zu] %ld.",
                                 assOp->GetOpMagic(), i, static_cast<long>(inShape[i]), prodOp->GetOpMagic(), i,
                                 static_cast<long>(outShape[i]));
                isNeedInsert = true;
                break;
            }
        }
    }
    APASS_LOG_INFO_F(Elements::Operation, "isNeedInsert value is %d.", isNeedInsert);
    return isNeedInsert;
}

Status InsertOpForViewAssemble::JudgedViewAssemble(Function& function)
{
    for (auto& op : function.Operations()) {
        if (!IsAssembleLike(op.GetOpcode())) {
            continue;
        }
        auto& prodOp = *op.GetIOperands()[0]->GetProducers().begin();
        if (op.GetOOperands()[0]->GetMemoryTypeOriginal() != op.GetIOperands()[0]->GetMemoryTypeOriginal()) {
            if (notProcessOut_.find(op.GetOOperands()[0]) == notProcessOut_.end()) {
                notProcessOut_.insert(op.GetOOperands()[0]);
            }
            continue;
        }
        if (IsViewLike(prodOp->GetOpcode()) && assembleOutSet_.find(op.GetOOperands()[0]) == assembleOutSet_.end() &&
            prodOp->GetIOperands()[0]->GetMemoryTypeOriginal() == prodOp->GetOOperands()[0]->GetMemoryTypeOriginal() &&
            notProcessOut_.find(op.GetOOperands()[0]) == notProcessOut_.end()) {
            assembleOutSet_.insert(op.GetOOperands()[0]);
            APASS_LOG_INFO_F(Elements::Operation, "assembleOutSet_ insert oOperand %d",
                             op.GetOOperands()[0]->GetMagic());
        }
    }
    for (auto assembleOut : assembleOutSet_) {
        recordOpPair_.clear();
        if (NeedInsertCopy(assembleOut)) {
            for (auto& opPair : recordOpPair_) {
                auto viewOp = opPair.first;
                auto assOp = opPair.second;
                if (InsertCopy(function, viewOp, assOp) == FAILED) {
                    return FAILED;
                }
            }
        }
    }
    return SUCCESS;
}

Status InsertOpForViewAssemble::RunOnFunction(Function& function)
{
    APASS_LOG_INFO_F(Elements::Function, "===> Start InsertOpForViewAssemble");
    if (JudgedViewAssemble(function) == FAILED) {
        APASS_LOG_ERROR_F(Elements::Function, "JudgedViewAssemble Failed.");
        return FAILED;
    }
    InsertCopiesForSharedAssembleInputs(function);
    APASS_LOG_INFO_F(Elements::Function, "===> End InsertOpForViewAssemble");
    return SUCCESS;
}
} // namespace tile_fwk
} // namespace npu
