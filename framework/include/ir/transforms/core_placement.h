/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstdint>

#include "ir/expr.h"

namespace pypto::ir {
enum class CoreMask : uint8_t {
    None = 0b000,
    Cube = 0b001,
    Vector = 0b010,
    CV = 0b011,    // both AI cores (Cube + Vector)
    Aicpu = 0b100, // the control CPU alone
    All = 0b111,   // any execution unit: both AI cores and the control CPU
};

// Unclassified calls allow both cores. None means no core satisfies the constraints.
CoreMask GetAllowedCores(const CallPtr& call);
void ValidateCorePlacement(const CallPtr& call, CoreMask allowed, CoreMask required);
} // namespace pypto::ir
