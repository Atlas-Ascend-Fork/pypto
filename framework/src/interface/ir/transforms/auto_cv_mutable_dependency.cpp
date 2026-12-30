/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/transforms/auto_cv_mutable_dependency.h"

#include <optional>
#include <string>
#include <vector>

#include "ir/expr.h"
#include "ir/kind_traits.h"

namespace pypto::ir {
namespace {

using NodeId = DependencyGraph::NodeId;

class MutableDependencyBuilder {
public:
    MutableDependencyBuilder(const DefUseInfo& defUse, DependencyGraph& graph) : defUse_(defUse), graph_(graph) {}

    void Build()
    {
        for (NodeId id = 0; id < graph_.stmtNodes.size(); ++id) {
            auto stmt = As<AssignStmt>(graph_.nodes[id].stmt);
            auto call = stmt ? As<Call>(stmt->value_) : nullptr;
            if (!call)
                continue;

            // SSA already connects reads to the object and writes to their inputs and control flow.
            // The reverse edge keeps every write whenever the object is required on this target.
            if (call->name_ == "ptr.store" || call->name_ == "ptr.copy" || call->name_ == "struct.set") {
                if (auto object = ResolveObject(call->args_[0]))
                    graph_.TrackStore(*object, id);
            } else if (call->name_ == "block.set_validshape") {
                for (auto owner : ResolveTileDescriptors(call->args_[0]))
                    graph_.TrackStore(owner, id);
            }
        }
    }

private:
    struct Binding {
        ExprPtr value;
        std::optional<NodeId> node; // Inline expressions have no defining node.
    };

    // The DSL binds each unpacked value separately. Stop at parameters and control-flow results.
    Binding ResolveBinding(ExprPtr value) const
    {
        std::optional<NodeId> node;
        while (auto var = As<Var>(value)) {
            auto def = As<AssignStmt>(defUse_.GetDef(var));
            if (!def)
                return {};
            node = graph_.stmtNodes.at(def.get());
            value = def->value_;
        }
        return {value, node};
    }

    // Only writes to local allocations and private group cursors follow their owners.
    std::optional<NodeId> ResolveObject(const ExprPtr& destination) const
    {
        auto [value, node] = ResolveBinding(destination);
        auto call = As<Call>(value);
        if (!call)
            return std::nullopt;

        if (call->name_ == "local.alloc")
            return node;
        if (call->name_ == "ptr.field" || call->name_ == "ptr.index")
            return ResolveObject(call->args_[0]);
        if (call->name_ == "struct.create") {
            // next() and direct assignments both update the same cursor, including through a reinterpreted group.
            auto name = call->GetKwarg<std::string>("name");
            if (name == "_TileGroupCursor" || name == "_TensorGroupCursor")
                return node;
        }

        return std::nullopt;
    }

    // Descriptors that share storage still have independent valid shapes.
    std::vector<NodeId> ResolveTileDescriptors(const ExprPtr& tile) const
    {
        auto binding = ResolveBinding(tile);
        if (auto id = GetDescriptorId(binding))
            return {*id};

        auto item = As<GetItemExpr>(binding.value);
        if (!item)
            return {};
        auto slots = As<MakeTuple>(ResolveBinding(item->value_).value);
        if (!slots)
            return {};

        // Any member keeps the indexed write, even for a constant index.
        // The original getitem still selects the only descriptor modified at runtime.
        std::vector<NodeId> owners;
        owners.reserve(slots->elements_.size());
        for (const auto& slot : slots->elements_) {
            auto id = GetDescriptorId(ResolveBinding(slot));
            if (!id)
                return {}; // Never suppress a write with an unresolved possible destination.
            owners.push_back(*id);
        }
        return owners;
    }

    std::optional<NodeId> GetDescriptorId(const Binding& binding) const
    {
        auto call = As<Call>(binding.value);
        if (!call)
            return std::nullopt;

        if (call->name_ == "block.make_mutex_tile" || call->name_ == "block.reinterpret")
            return binding.node;
        return std::nullopt;
    }

    const DefUseInfo& defUse_;
    DependencyGraph& graph_;
};

} // namespace

void BuildMutableDependencies(const DefUseInfo& defUse, DependencyGraph& graph)
{
    MutableDependencyBuilder(defUse, graph).Build();
}

} // namespace pypto::ir
