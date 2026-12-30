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

#include <vector>

#include "ir/transforms/auto_cv_dependency.h"
#include "ir/transforms/core_placement.h"

namespace pypto::ir {

/// One flag per statement, if result or loop slot in the analyzed graph.
struct RequiredInfo {
    std::vector<bool> required;
};

/// Collect explicit statements and required common operations in graph order for one target.
/// An empty result means the target is inactive.
/// Without mutable analysis all local writes retain their conservative execution policy.
[[nodiscard]] std::vector<DependencyGraph::NodeId> CollectOperationRoots(const DependencyGraph& graph, CoreMask target);

/// For an active target, follow dependencies from operation roots and common returns.
[[nodiscard]] RequiredInfo ComputeRequired(const DependencyGraph& graph,
                                           const std::vector<DependencyGraph::NodeId>& roots);

} // namespace pypto::ir
