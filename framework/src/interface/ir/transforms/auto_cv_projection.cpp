/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/transforms/auto_cv_projection.h"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ir/kind_traits.h"
#include "ir/transforms/auto_cv_group_dependency.h"
#include "ir/transforms/auto_cv_mutable_dependency.h"
#include "ir/transforms/auto_cv_required.h"
#include "ir/transforms/base/mutator.h"

namespace pypto::ir {
namespace {
class AutoCVProjector final : public IRMutator {
public:
    AutoCVProjector(const DependencyGraph& graph, const RequiredInfo& live) : graph_(graph), live_(live) {}

private:
    using IRMutator::VisitStmt_;
    using Slots = std::vector<std::size_t>;

    // Projection keeps the original variables and expressions of each retained assignment.
    StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override { return stmt; }

    StmtPtr VisitStmt_(const SeqStmtsPtr& seq) override
    {
        std::vector<StmtPtr> body;
        body.reserve(seq->stmts_.size());

        for (const auto& child : seq->stmts_) {
            if (auto section = As<SectionStmt>(child)) {
                // The parser has already selected this target and flattened same-core nesting.
                const auto& stmts = section->body_->stmts_;
                body.insert(body.end(), stmts.begin(), stmts.end());
                continue;
            }

            const auto id = graph_.stmtNodes.at(child.get());
            if (live_.required.at(id))
                body.push_back(VisitStmt(child));
        }

        if (body == seq->stmts_)
            return seq;
        return std::make_shared<SeqStmts>(std::move(body), seq->span_, seq->StmtAttrsGet());
    }

    // Install the same selection on the owner and its actual exits. In a nested if,
    // a break targets the enclosing loop, while a return has no slot owner at all.
    template <typename Owner>
    std::optional<Slots> PrepareSlotSelection(const Owner& owner)
    {
        Slots keep;
        const auto& vars = owner->returnVars_;
        for (std::size_t i = 0; i < vars.size(); ++i) {
            if (live_.required[graph_.valueNodes.at(vars[i].get())])
                keep.push_back(i);
        }
        if (keep.size() == vars.size())
            return std::nullopt;

        const auto ownerId = graph_.stmtNodes.at(owner.get());
        for (auto id : graph_.GetExits(ownerId))
            exitSlots_.emplace(graph_.nodes[id].stmt.get(), keep);
        return keep;
    }

    template <typename T>
    static std::vector<T> Select(const std::vector<T>& values, const Slots& keep)
    {
        std::vector<T> selected;
        selected.reserve(keep.size());
        for (auto i : keep)
            selected.push_back(values.at(i));
        return selected;
    }

    template <typename T>
    static std::vector<T> Select(const std::vector<T>& values, const std::optional<Slots>& keep)
    {
        return keep ? Select(values, *keep) : values;
    }

    StmtPtr VisitStmt_(const IfStmtPtr& ifStmt) override
    {
        const auto keep = PrepareSlotSelection(ifStmt);
        auto thenBody = VisitStmt(ifStmt->thenBody_);
        auto elseBody = VisitStmt(*ifStmt->elseBody_);
        if (!keep && thenBody == ifStmt->thenBody_ && elseBody == *ifStmt->elseBody_)
            return ifStmt;

        auto returnVars = Select(ifStmt->returnVars_, keep);
        return std::make_shared<IfStmt>(ifStmt->condition_, thenBody, elseBody, std::move(returnVars), ifStmt->span_,
                                        ifStmt->StmtAttrsGet());
    }

    StmtPtr VisitStmt_(const ForStmtPtr& loop) override
    {
        const auto keep = PrepareSlotSelection(loop);
        auto body = VisitStmt(loop->body_);
        if (!keep && body == loop->body_)
            return loop;

        auto iterArgs = Select(loop->iterArgs_, keep);
        auto returnVars = Select(loop->returnVars_, keep);

        return std::make_shared<ForStmt>(loop->loopVar_, loop->start_, loop->stop_, loop->step_, std::move(iterArgs),
                                         std::move(body), std::move(returnVars), loop->span_, loop->StmtAttrsGet());
    }

    StmtPtr VisitStmt_(const WhileStmtPtr& loop) override
    {
        const auto keep = PrepareSlotSelection(loop);
        auto body = VisitStmt(loop->body_);
        if (!keep && body == loop->body_)
            return loop;

        auto iterArgs = Select(loop->iterArgs_, keep);
        auto returnVars = Select(loop->returnVars_, keep);

        return std::make_shared<WhileStmt>(loop->condition_, std::move(iterArgs), std::move(body),
                                           std::move(returnVars), loop->span_, loop->StmtAttrsGet());
    }

    template <typename Exit>
    StmtPtr RewriteExit(const std::shared_ptr<const Exit>& exit) const
    {
        auto it = exitSlots_.find(exit.get());
        if (it == exitSlots_.end())
            return exit;
        return std::make_shared<Exit>(Select(exit->value_, it->second), exit->span_, exit->StmtAttrsGet());
    }

    StmtPtr VisitStmt_(const YieldStmtPtr& stmt) override { return RewriteExit(stmt); }
    StmtPtr VisitStmt_(const ContinueStmtPtr& stmt) override { return RewriteExit(stmt); }
    StmtPtr VisitStmt_(const BreakStmtPtr& stmt) override { return RewriteExit(stmt); }

    const DependencyGraph& graph_;
    const RequiredInfo& live_;
    std::unordered_map<const Stmt*, Slots> exitSlots_;
};

FunctionPtr ProjectAutoCVKernel(const FunctionPtr& function, CoreMask target, const IRDebugInfo* debugInfo)
{
    auto defUse = AnalyzeDefUse(function);
    auto graph = BuildSsaDependencies(defUse);
    BuildMutableDependencies(defUse, graph);
    BuildGroupDependencies(defUse, graph, debugInfo);
    const auto roots = CollectOperationRoots(graph, target);
    if (roots.empty())
        return nullptr;

    auto required = ComputeRequired(graph, roots);
    return AutoCVProjector(graph, required).VisitFunction(function);
}
} // namespace

ProgramPtr ProjectAutoCVProgram(const ProgramPtr& program, SectionKind target)
{
    // The DSL names each candidate program after its kernel.
    auto kernel = program->GetFunction(program->name_);
    const bool isCube = target == SectionKind::Cube;
    auto core = isCube ? CoreMask::Cube : CoreMask::Vector;
    auto projected = ProjectAutoCVKernel(kernel, core, program->GetDebugInfo());
    if (!projected)
        return nullptr;

    // The DSL emits only VF definitions and their callees alongside the kernel.
    // CCE rejects these definitions on Cube even after their calls are removed.
    const bool dropVF = isCube && program->functions_.size() > 1;
    if (projected == kernel && !dropVF)
        return program;

    std::map<std::string, FunctionPtr> functions;
    if (!isCube)
        functions = program->functions_;
    functions[program->name_] = projected;

    return std::make_shared<Program>(std::move(functions), program->name_, program->span_, program->debugInfo_);
}

} // namespace pypto::ir
