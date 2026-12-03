/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file operation_impl.h
 * \brief
 */

#pragma once
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "interface/configs/config_manager.h"
#include "interface/operation/attribute.h"
#include "opcode.h"
#include "tilefwk/tensor.h"
#include "tilefwk/tile_shape.h"

#include "cube_operation_impl.h"
#include "conv_operation_impl.h"
#include "convbp_operation_impl.h"

namespace npu::tile_fwk {
class Function;
class Operation;
using LogicalTensorPtr = std::shared_ptr<LogicalTensor>;

void ExpandOperationInto(Function& function, const TileShape& tileShape, Opcode opCode,
                         const std::vector<std::shared_ptr<LogicalTensor>>& iOperand,
                         const std::vector<std::shared_ptr<LogicalTensor>>& oOperand, const Operation& op);

void TiledAssemble(Function& function, const TileShape& tileShape, const LogicalTensorPtr& operand,
                   const LogicalTensorPtr& result, std::shared_ptr<AssembleOpAttribute> attr);

void TiledViewOperation(Function& function, const TileShape& tileShape, const LogicalTensorPtr& operand,
                        const LogicalTensorPtr& result, const Operation& op);
} // namespace npu::tile_fwk
