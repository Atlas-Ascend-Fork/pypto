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

#include <queue>

namespace pypto::ir {

RequiredInfo ComputeRequired(const DependencyGraph& graph, const std::vector<DependencyGraph::NodeId>& roots)
{
    using NodeId = DependencyGraph::NodeId;
    RequiredInfo info;
    info.required.resize(graph.nodes.size(), false);
    std::queue<NodeId> pending;

    // Mark on enqueue so shared dependencies and loop backedges never queue a node twice.
    auto require = [&](NodeId id) {
        if (info.required.at(id)) {
            return;
        }
        info.required[id] = true;
        pending.push(id);
    };

    for (auto root : roots) {
        require(root);
    }
    for (auto id : graph.functionReturns) {
        require(id);
    }
    while (!pending.empty()) {
        const auto id = pending.front();
        pending.pop();
        for (auto dep : graph.nodes[id].dependencies) {
            require(dep);
        }
    }
    return info;
}

} // namespace pypto::ir
