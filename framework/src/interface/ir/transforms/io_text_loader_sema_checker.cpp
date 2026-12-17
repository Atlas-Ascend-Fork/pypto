/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "io_text_loader_sema_checker.h"

#include "ir/kind_traits.h"

namespace pypto {
namespace ir {

SemaChecker::SemaChecker(const FunctionPtr& func)
{
    VisitFunction(func);
    for (const auto& use : uses_) {
        if (use != "none" && defs_.count(use) == 0) {
            errorMessage_ = "Unknown var name: " + use;
            break;
        }
    }
}

void SemaChecker::VisitFunction(const FunctionPtr& func)
{
    for (const auto& param : func->params_) {
        defs_.insert(param->name_);
        // A dynamic shape dimension or a tensor view pointer is declared by the type of a parameter.
        if (const auto tensor = As<TensorType>(param->GetType())) {
            for (const auto& dim : tensor->shape_) {
                AddVarName(dim, defs_);
            }
            if (tensor->tensor_view_.has_value() && tensor->tensor_view_->ptr.has_value()) {
                AddVarName(tensor->tensor_view_->ptr.value(), defs_);
            }
        }
    }
    IRVisitor::VisitFunction(func);
}

void SemaChecker::VisitStmt_(const AssignStmtPtr& op)
{
    for (const auto& target : op->targets_) {
        defs_.insert(target->name_);
    }
    IRVisitor::VisitStmt_(op);
}

void SemaChecker::VisitStmt_(const ForStmtPtr& op)
{
    defs_.insert(op->loopVar_->name_);
    AddIterArgs(op->iterArgs_);
    AddReturnVars(op->returnVars_);
    IRVisitor::VisitStmt_(op);
}

void SemaChecker::VisitStmt_(const IfStmtPtr& op)
{
    AddReturnVars(op->returnVars_);
    IRVisitor::VisitStmt_(op);
}

void SemaChecker::VisitStmt_(const WhileStmtPtr& op)
{
    AddIterArgs(op->iterArgs_);
    AddReturnVars(op->returnVars_);
    IRVisitor::VisitStmt_(op);
}

void SemaChecker::VisitExpr_(const VarPtr& op) { uses_.insert(op->name_); }

void SemaChecker::AddVarName(const ExprPtr& expr, std::set<std::string>& names)
{
    if (const auto var = As<Var>(expr)) {
        names.insert(var->name_);
    }
}

void SemaChecker::AddReturnVars(const std::vector<VarPtr>& returnVars)
{
    for (const auto& var : returnVars) {
        defs_.insert(var->name_);
    }
}

void SemaChecker::AddIterArgs(const std::vector<IterArgPtr>& iterArgs)
{
    for (const auto& arg : iterArgs) {
        defs_.insert(arg->iterVar_->name_);
    }
}

} // namespace ir
} // namespace pypto
