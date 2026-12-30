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

#include "ir/transforms/auto_cv_dependency.h"

namespace pypto::ir {

/// Each required local allocation retains all stores and copies into it, including writes through
/// aliases, fields and array elements. SSA supplies the source, index and control dependencies.
/// A required TileGroup or TensorGroup cursor retains every write to it, including next().
/// A tile retains its own valid-shape updates. For a getitem destination, any tuple member
/// retains the update regardless of the index.
/// GM writes, unresolved destinations and explicit execution roots retain their normal policy.
void BuildMutableDependencies(const DefUseInfo& defUse, DependencyGraph& graph);

} // namespace pypto::ir
