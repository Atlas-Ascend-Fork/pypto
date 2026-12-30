/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/transforms/auto_cv_required.h"

#include <string_view>
#include <unordered_set>

#include "ir/kind_traits.h"
#include "ir/transforms/base/visitor.h"

namespace pypto::ir {
namespace {

using NodeId = DependencyGraph::NodeId;

constexpr bool HasCore(CoreMask allowed, CoreMask target)
{
    return (static_cast<unsigned>(allowed) & static_cast<unsigned>(target)) != 0;
}

// Whether a call must execute even if its result is unused.
[[nodiscard]] bool RequiresExecution(const CallPtr& call)
{
    // Some statement operations, including synchronization and debug calls, use UnknownType.
    const auto& type = call->GetType();
    if (As<NoneType>(type) || As<UnknownType>(type))
        return true;

    // List value-producing operations whose effects must survive an unused result.
    static const std::unordered_set<std::string_view> actionsWithResults{
        "block.store",
        "struct.set",
        "block.atomic_rmw",
        "block.atomic_cas",
        "block.atomic_load",
        "channel.submit",
        "channel.submit_positioned",
        "channel.try_drain",
        "buffer_channel.try_drain",
        // Address resolution can perform runtime checks.
        "dist.channel_at",
        "dist.remote_ptr",
        "channel.remote_ptr",
    };
    return actionsWithResults.count(call->name_) != 0;
}

class OperationRootCollector final : public IRVisitor {
public:
    OperationRootCollector(const DependencyGraph& graph, CoreMask target) : graph_(graph), target_(target) {}

    std::vector<NodeId> Run()
    {
        std::vector<NodeId> roots;
        for (NodeId id = 0; id < graph_.stmtNodes.size(); ++id) {
            const auto& node = graph_.nodes[id];
            if (node.inExplicitSection) {
                roots.push_back(id);
                continue;
            }
            if (node.trackedStore)
                continue;

            // The DSL binds calls in conditions, bounds and store operands before their use.
            if (auto assign = As<AssignStmt>(node.stmt)) {
                hasRequiredCall_ = false;
                VisitExpr(assign->value_);
                if (hasRequiredCall_)
                    roots.push_back(id);
            }
        }
        return roots;
    }

private:
    using IRVisitor::VisitExpr_;

    void VisitExpr_(const CallPtr& call) override
    {
        if (RequiresExecution(call) && HasCore(GetAllowedCores(call), target_))
            hasRequiredCall_ = true;

        // For example, ptr.make_tensor can wrap a required dist.remote_ptr call.
        IRVisitor::VisitExpr_(call);
    }

    const DependencyGraph& graph_;
    CoreMask target_;
    bool hasRequiredCall_ = false;
};

} // namespace

std::vector<DependencyGraph::NodeId> CollectOperationRoots(const DependencyGraph& graph, CoreMask target)
{
    return OperationRootCollector(graph, target).Run();
}

} // namespace pypto::ir
