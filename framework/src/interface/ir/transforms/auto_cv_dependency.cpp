/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/transforms/auto_cv_dependency.h"

#include <algorithm>
#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include "core/logging.h"
#include "ir/scalar_expr.h"
#include "ir/transforms/base/visitor.h"
#include "ir/transforms/utils/stmt_utils.h"

namespace pypto::ir {
namespace {

using NodeId = DependencyGraph::NodeId;

class SsaDependencyBuilder final : public IRVisitor {
public:
    explicit SsaDependencyBuilder(const DefUseInfo& defUse) : defUse_(defUse) {}

    DependencyGraph Build()
    {
        if (const auto& body = defUse_.GetFunction()->body_) {
            VisitStmt(body);
        }
        RegisterValues();
        for (const auto& ifStmt : splitIfs_) {
            const auto owner = graph_.stmtNodes.at(ifStmt.get());
            for (auto id : graph_.GetExits(owner)) {
                ConnectExit(ifStmt->returnVars_, As<YieldStmt>(graph_.nodes[id].stmt));
            }
        }
        for (const auto& loop : splitFors_) {
            ConnectLoop(loop);
        }
        for (const auto& loop : splitWhiles_) {
            ConnectLoop(loop);
        }
        ConnectUses();
        return std::move(graph_);
    }

private:
    // A statement such as a barrier or an empty return can be absent from both tables.
    void VisitStmt(const StmtPtr& stmt) override
    {
        if (As<SeqStmts>(stmt)) {
            IRVisitor::VisitStmt(stmt);
            return;
        }
        if (auto section = As<SectionStmt>(stmt)) {
            // Parse leaves only matching C/V sections. Keep the enclosing control parent.
            const bool previous = inExplicitSection_;
            inExplicitSection_ = true;
            VisitStmt(section->body_);
            inExplicitSection_ = previous;
            return;
        }

        // Each statement in the parsed body has a single position in the traversal.
        const auto id = graph_.nodes.size();
        graph_.stmtNodes.emplace(stmt.get(), id);
        graph_.nodes.push_back({stmt, {}, inExplicitSection_});
        if (parent_) {
            graph_.AddDependency(id, *parent_);
        }
        if (IsA<AssignStmt>(stmt)) {
            return; // Def-use already covers the operands.
        }

        // Link only the nearest enclosing structure. Its own edge leads to the next outer scope.
        const auto previous = parent_;
        if (IsA<IfStmt>(stmt) || IsA<ForStmt>(stmt) || IsA<WhileStmt>(stmt)) {
            parent_ = id;
            if (inExplicitSection_)
                protectedOwners_.insert(id);
        }
        if (!inExplicitSection_ && IsA<ReturnStmt>(stmt)) {
            graph_.functionReturns.push_back(id);
        }
        IRVisitor::VisitStmt(stmt);
        parent_ = previous;
    }

    void VisitExpr(const ExprPtr&) override {}

    using IRVisitor::VisitStmt_;

    void VisitStmt_(const IfStmtPtr& ifStmt) override
    {
        if (!ifStmt->returnVars_.empty()) {
            splitIfs_.push_back(ifStmt);
        }

        IRVisitor::VisitStmt_(ifStmt);
    }

    template <typename LoopPtr>
    void VisitLoop(const LoopPtr& loop, std::vector<LoopPtr>& splitLoops)
    {
        const auto previous = currentLoop_;
        currentLoop_ = parent_;
        VisitStmt(loop->body_);
        currentLoop_ = previous;

        if (!loop->iterArgs_.empty()) {
            splitLoops.push_back(loop);
        }
    }

    void VisitStmt_(const ForStmtPtr& loop) override { VisitLoop(loop, splitFors_); }

    void VisitStmt_(const WhileStmtPtr& loop) override { VisitLoop(loop, splitWhiles_); }

    void RecordExit(NodeId owner, const StmtPtr& jump)
    {
        const auto id = graph_.stmtNodes.at(jump.get());
        graph_.exits[owner].push_back(id);
        // Keep the jump itself. ConnectExit handles its operands by slot.
        graph_.AddDependency(owner, id);
        if (inExplicitSection_)
            protectedOwners_.insert(owner);
    }

    void VisitStmt_(const BreakStmtPtr& jump) override
    {
        if (currentLoop_)
            RecordExit(*currentLoop_, jump);
    }

    void VisitStmt_(const ContinueStmtPtr& jump) override
    {
        if (currentLoop_)
            RecordExit(*currentLoop_, jump);
    }

    void VisitStmt_(const YieldStmtPtr& yield) override
    {
        INTERNAL_CHECK_SPAN(parent_ && As<IfStmt>(graph_.nodes[*parent_].stmt), yield->span_)
            << "AutoCV expects YieldStmt to belong to an IfStmt.";
        RecordExit(*parent_, yield);
    }

    NodeId RegisterValue(NodeId ownerId, const VarPtr& var)
    {
        const auto id = graph_.nodes.size();
        graph_.valueNodes.emplace(var.get(), id);
        graph_.nodes.push_back({nullptr, {ownerId}});
        if (protectedOwners_.count(ownerId))
            graph_.AddDependency(ownerId, id);
        return id;
    }

    template <typename LoopPtr>
    void RegisterLoopValues(const LoopPtr& loop)
    {
        const auto ownerId = graph_.stmtNodes.at(loop.get());
        for (size_t i = 0; i < loop->iterArgs_.size(); ++i) {
            // Projection always keeps or drops both SSA variables of a loop slot together.
            const auto slot = RegisterValue(ownerId, loop->iterArgs_[i]->iterVar_);
            graph_.valueNodes.emplace(loop->returnVars_[i].get(), slot);
        }
    }

    // IfStmt and loop results can depend on each other.
    // Register all value nodes before connecting their inputs.
    void RegisterValues()
    {
        for (const auto& ifStmt : splitIfs_) {
            const auto ownerId = graph_.stmtNodes.at(ifStmt.get());
            for (const auto& var : ifStmt->returnVars_) {
                RegisterValue(ownerId, var);
            }
        }
        for (const auto& loop : splitFors_) {
            RegisterLoopValues(loop);
        }
        for (const auto& loop : splitWhiles_) {
            RegisterLoopValues(loop);
        }
    }

    std::optional<NodeId> ResolveProducer(const Var* var) const
    {
        auto value = graph_.valueNodes.find(var);
        if (value != graph_.valueNodes.end()) {
            return value->second;
        }
        if (auto def = defUse_.GetDef(var)) {
            return graph_.stmtNodes.at(def.get());
        }
        return std::nullopt;
    }

    void ConnectInput(NodeId consumer, const ExprPtr& input)
    {
        if (IsA<ConstInt>(input) || IsA<ConstFloat>(input) || IsA<ConstBool>(input)) {
            return;
        }

        auto connectVar = [&](const Var* var) {
            if (auto producer = ResolveProducer(var)) {
                graph_.AddDependency(consumer, *producer);
            }
        };

        // A scalar Var has no nested operands or carried shape references.
        if (auto var = As<Var>(input); var && IsA<ScalarType>(var->GetType())) {
            connectVar(var.get());
            return;
        }

        for (const auto* var : utils::CollectVarUses(input)) {
            connectVar(var);
        }
    }

    template <typename ExitPtr>
    void ConnectExit(const std::vector<VarPtr>& results, const ExitPtr& exit)
    {
        if constexpr (std::is_same_v<ExitPtr, YieldStmtPtr>) {
            INTERNAL_CHECK_SPAN(exit->value_.size() == results.size(), exit->span_)
                << "IfStmt has " << results.size() << " results but branch yields " << exit->value_.size();
        }
        splitInputStmts_.insert(exit.get());
        for (size_t i = 0; i < results.size(); ++i) {
            const auto slot = graph_.valueNodes.at(results[i].get());
            ConnectInput(slot, exit->value_[i]);
        }
    }

    template <typename LoopPtr>
    void ConnectLoop(const LoopPtr& loop)
    {
        splitInputStmts_.insert(loop.get());
        const auto loopNode = graph_.stmtNodes.at(loop.get());

        // Only for loops have variable bounds. The parser lowers while loops to while true.
        if constexpr (std::is_same_v<LoopPtr, ForStmtPtr>) {
            ConnectInput(loopNode, loop->start_);
            ConnectInput(loopNode, loop->stop_);
            ConnectInput(loopNode, loop->step_);
        }

        for (const auto& arg : loop->iterArgs_) {
            const auto slot = graph_.valueNodes.at(arg->iterVar_.get());
            ConnectInput(slot, arg->initValue_);
        }

        for (auto id : graph_.GetExits(loopNode)) {
            const auto& jump = graph_.nodes[id].stmt;
            if (auto stmt = As<ContinueStmt>(jump)) {
                ConnectExit(loop->returnVars_, stmt);
            } else {
                ConnectExit(loop->returnVars_, As<BreakStmt>(jump));
            }
        }
    }

    void ConnectUses()
    {
        for (const auto& [var, uses] : defUse_.GetUseTable()) {
            const auto producer = ResolveProducer(var);
            if (!producer) {
                continue;
            }
            for (const auto& use : uses) {
                if (!splitInputStmts_.count(use.get())) {
                    graph_.AddDependency(graph_.stmtNodes.at(use.get()), *producer);
                }
            }
        }
    }

    const DefUseInfo& defUse_;
    DependencyGraph graph_;
    std::optional<NodeId> parent_;
    // An enclosing IfStmt or SectionStmt does not change the target loop of a break or continue.
    std::optional<NodeId> currentLoop_;
    bool inExplicitSection_ = false;
    // Projection leaves explicit sections intact, so an explicit owner or exit fixes all its slots.
    std::unordered_set<NodeId> protectedOwners_;
    std::vector<IfStmtPtr> splitIfs_;
    std::vector<ForStmtPtr> splitFors_;
    std::vector<WhileStmtPtr> splitWhiles_;
    // Inputs are already connected per slot. ConnectUses skips these statements
    // so that retaining one slot does not pull in the inputs of other slots.
    std::unordered_set<const Stmt*> splitInputStmts_;
};

} // namespace

void DependencyGraph::AddDependency(NodeId consumer, NodeId producer)
{
    if (consumer == producer) {
        return;
    }
    auto& deps = nodes[consumer].dependencies;
    if (std::find(deps.begin(), deps.end(), producer) == deps.end()) {
        deps.push_back(producer);
    }
}

void DependencyGraph::TrackStore(NodeId owner, NodeId store)
{
    AddDependency(owner, store);
    nodes[store].trackedStore = true;
}

const std::vector<DependencyGraph::NodeId>& DependencyGraph::GetExits(NodeId owner) const
{
    static const std::vector<NodeId> empty;
    auto it = exits.find(owner);
    return it == exits.end() ? empty : it->second;
}

DependencyGraph BuildSsaDependencies(const DefUseInfo& defUse) { return SsaDependencyBuilder(defUse).Build(); }

} // namespace pypto::ir
