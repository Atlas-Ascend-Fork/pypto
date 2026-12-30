/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/transforms/auto_cv_group_dependency.h"

#include "ir/kind_traits.h"

namespace pypto::ir {

void BuildGroupDependencies(const DefUseInfo& defUse, DependencyGraph& graph, const IRDebugInfo* debugInfo)
{
    if (!debugInfo)
        return;

    for (DependencyGraph::NodeId id = 0; id < graph.stmtNodes.size(); ++id) {
        auto stmt = As<AssignStmt>(graph.nodes[id].stmt);
        auto group = stmt && stmt->targets_.size() == 1 ? As<MakeTuple>(stmt->value_) : nullptr;
        if (!group)
            continue;
        const auto* info = debugInfo->GetTupleTypeInfo(As<TupleType>(group->GetType()).get());
        const bool isTileGroup = info && info->kind == TupleTypeKind::NAMED_TUPLE && info->name == "tile_group";
        if (!isTileGroup)
            continue;

        auto tilesVar = As<Var>(group->elements_[0]);
        auto tiles = tilesVar ? As<AssignStmt>(defUse.GetDef(tilesVar)) : nullptr;
        if (!tiles)
            continue;

        // Slot selections bypass the group binding needed by mutex allocation.
        graph.AddDependency(graph.stmtNodes.at(tiles.get()), id);
    }
}

} // namespace pypto::ir
