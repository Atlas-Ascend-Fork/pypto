/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ir/transforms/def_use.h"

#include <unordered_set>
#include <utility>

#include "ir/kind_traits.h"
#include "ir/transforms/base/visitor.h"
#include "ir/transforms/utils/stmt_utils.h"

namespace pypto::ir {

StmtPtr DefUseInfo::GetDef(const Var* var) const
{
    auto it = defs_.find(var);
    return it == defs_.end() ? nullptr : it->second;
}

const std::vector<StmtPtr>& DefUseInfo::GetUses(const Var* var) const
{
    static const std::vector<StmtPtr> empty;
    auto it = uses_.find(var);
    return it == uses_.end() ? empty : it->second;
}

namespace {

void CollectInputs(const std::vector<ExprPtr>& args, std::unordered_set<const Var*>& uses)
{
    for (const auto& arg : args) {
        uses.merge(utils::CollectVarUses(arg));
    }
}

void CollectInitialValues(const std::vector<IterArgPtr>& args, std::unordered_set<const Var*>& uses)
{
    for (const auto& arg : args) {
        uses.merge(utils::CollectVarUses(arg->initValue_));
    }
}

// Read only this statement's operands. Nested statements register their own uses.
[[nodiscard]] std::unordered_set<const Var*> CollectDirectUses(const StmtPtr& stmt)
{
    if (auto assign = As<AssignStmt>(stmt)) {
        return utils::CollectVarUses(assign->value_);
    }
    if (auto branch = As<IfStmt>(stmt)) {
        return utils::CollectVarUses(branch->condition_);
    }

    std::unordered_set<const Var*> uses;
    if (auto loop = As<ForStmt>(stmt)) {
        CollectInputs({loop->start_, loop->stop_, loop->step_}, uses);
        CollectInitialValues(loop->iterArgs_, uses);
    } else if (auto whileLoop = As<WhileStmt>(stmt)) {
        uses = utils::CollectVarUses(whileLoop->condition_);
        CollectInitialValues(whileLoop->iterArgs_, uses);
    } else if (As<YieldStmt>(stmt) || As<ReturnStmt>(stmt) || As<BreakStmt>(stmt) || As<ContinueStmt>(stmt)) {
        // Terminators have only inputs. Reuse the collector for carried shape references too.
        return utils::CollectStmtVarRefs(stmt);
    }
    return uses;
}

} // namespace

class DefUseAnalyzer final : public IRVisitor {
public:
    DefUseInfo Run(const FunctionPtr& function)
    {
        info_.function_ = function;
        if (function->body_) {
            VisitStmt(function->body_);
        }
        return std::move(info_);
    }

private:
    using IRVisitor::VisitStmt_;

    void VisitStmt(const StmtPtr& stmt) override
    {
        for (const auto* var : CollectDirectUses(stmt)) {
            info_.uses_[var].push_back(stmt);
        }
        IRVisitor::VisitStmt(stmt);
    }

    // CollectDirectUses already walked operands. The statement visitor only descends into bodies.
    void VisitExpr(const ExprPtr&) override {}

    void Define(const VarPtr& var, const StmtPtr& stmt) { info_.defs_.emplace(var.get(), stmt); }

    void Define(const std::vector<VarPtr>& vars, const StmtPtr& stmt)
    {
        for (const auto& var : vars) {
            Define(var, stmt);
        }
    }

    void Define(const std::vector<IterArgPtr>& args, const StmtPtr& stmt)
    {
        for (const auto& arg : args) {
            Define(arg->iterVar_, stmt);
        }
    }

    void VisitStmt_(const AssignStmtPtr& stmt) override { Define(stmt->targets_, stmt); }

    void VisitStmt_(const IfStmtPtr& stmt) override
    {
        Define(stmt->returnVars_, stmt);
        VisitStmt(stmt->thenBody_);
        if (stmt->elseBody_) {
            VisitStmt(*stmt->elseBody_);
        }
    }

    template <typename LoopStmt>
    void VisitLoop(const std::shared_ptr<const LoopStmt>& loop)
    {
        Define(loop->iterArgs_, loop);
        Define(loop->returnVars_, loop);
        VisitStmt(loop->body_);
    }

    void VisitStmt_(const ForStmtPtr& stmt) override
    {
        Define(stmt->loopVar_, stmt);
        VisitLoop(stmt);
    }

    void VisitStmt_(const WhileStmtPtr& stmt) override { VisitLoop(stmt); }

    DefUseInfo info_;
};

DefUseInfo AnalyzeDefUse(const FunctionPtr& function) { return DefUseAnalyzer().Run(function); }

} // namespace pypto::ir
