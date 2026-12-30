/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include "ir/transforms/def_use.h"

namespace pypto::ir {

/// Statement nodes follow traversal order, followed by nodes for if results and loop slots.
/// SeqStmts and explicit Cube/Vector sections are transparent containers.
struct DependencyGraph {
    using NodeId = std::size_t;

    struct Node {
        StmtPtr stmt; // Only set on statement nodes.
        std::vector<NodeId> dependencies;
        bool inExplicitSection = false; // Every statement in a matching section is a root.
        bool trackedStore = false;      // Outside explicit sections, the owner retains this write on demand.
    };

    /// Ignore self-dependencies and duplicate edges. Neighbor order is unspecified.
    void AddDependency(NodeId consumer, NodeId producer);

    /// Keep this write with its owner. The DSL emits effectful operands as separate assignments.
    void TrackStore(NodeId owner, NodeId store);

    [[nodiscard]] const std::vector<NodeId>& GetExits(NodeId owner) const;

    std::vector<Node> nodes;
    std::unordered_map<const Stmt*, NodeId> stmtNodes;
    // A loop's iteration variable and result at the same index share one slot node.
    std::unordered_map<const Var*, NodeId> valueNodes;

    /// Exits in traversal order. An if owns its yields, and the innermost loop owns its breaks and continues.
    /// Each owner depends on its exits, even when they carry no values.
    std::unordered_map<NodeId, std::vector<NodeId>> exits;

    /// Early and final returns outside explicit sections. Returns inside sections are already roots.
    std::vector<NodeId> functionReturns;
};

/// Build SSA dependencies for a parsed AutoCV candidate. All sections must match its C/V target.
/// Each statement also depends on its nearest enclosing IfStmt, ForStmt or WhileStmt, if any.
/// Each if result depends on its owner and the corresponding inputs of normal branch exits.
/// Only IfStmt owns YieldStmt exits. The parser lowers while conditions to explicit break guards.
/// Each loop slot depends on its initial value and the corresponding continue and break operands.
/// A loop body may terminate with a return alone.
/// Dynamic indexing and tuple transfers use the same SSA bindings as other operands.
/// Inputs without a local definition have no producer node.
[[nodiscard]] DependencyGraph BuildSsaDependencies(const DefUseInfo& defUse);

} // namespace pypto::ir
