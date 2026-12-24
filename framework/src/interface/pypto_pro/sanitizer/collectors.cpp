/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/collectors.h"

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>

#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"
#include "pypto_pro/error.h"
#include "pypto_pro/sanitizer/checks.h"
#include "pypto_pro/sanitizer/record_upgrade.h"

namespace pypto {
namespace ir {

namespace collectors {

ExprPtr ReadArgument(const CallPtr& call, size_t index, const char* requiredName)
{
    if (index < call->args_.size()) {
        return call->args_[index];
    }
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, requiredName == nullptr)
        << "sanitizer: " << call->name_ << " requires the " << requiredName << " argument";
    return nullptr;
}

bool IsConvTile(const ExprPtr& tile)
{
    auto type = As<TileType>(tile->GetType());
    return type != nullptr && type->hardwareInfo_.has_value() && type->hardwareInfo_->convLayout >= 0;
}

// Keep the tile expression intact so each access observes its current valid shape
ExprPtr TileDim(const ExprPtr& tile, int axis)
{
    return OpRegistry::GetInstance().Create("block.tile_valid_shape", {tile}, {{"axis", static_cast<int64_t>(axis)}},
                                            tile->span_);
}

ExprPtr TensorAxis(const ExprPtr& tensor, size_t axis, bool stride)
{
    auto type = As<TensorType>(tensor->GetType());
    const auto& dim = stride ? type->tensor_view_.stride[axis] : type->shape_[axis];
    if (As<ConstInt>(dim)->value_ != kDynamicDim) {
        return dim;
    }
    return OpRegistry::GetInstance().Create(stride ? "tensor.stride" : "tensor.shape", {tensor},
                                            {{"axis", static_cast<int>(axis)}}, tensor->span_);
}

ExprPtr Int64Const(int64_t v) { return std::make_shared<ConstInt>(v, DataType::INT64, Span::Unknown()); }

ExprPtr RuntimeTileAddr(const ExprPtr& tile)
{
    auto tileType = As<TileType>(tile->GetType());
    if (tileType == nullptr || !tileType->memref_.has_value() || *tileType->memref_ == nullptr) {
        return nullptr;
    }
    // The backend evaluates the intact tile expression after TileGroup lowering and calls data() on it
    return OpRegistry::GetInstance().Create("block.tile_addr", {tile}, tile->span_);
}

std::pair<int64_t, int64_t> TileDims(const ExprPtr& tile)
{
    auto tileType = As<TileType>(tile->GetType());
    if (tileType == nullptr)
        return {-1, -1};
    auto dim0 = As<ConstInt>(tileType->shape_[0]);
    auto dim1 = As<ConstInt>(tileType->shape_[1]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, dim0 != nullptr && dim1 != nullptr)
        << "sanitizer: tile shape dim " << (dim0 == nullptr ? 0 : 1) << " must be a static constant in TileDims";
    return {dim0->value_, dim1->value_};
}

ExprPtr ShapeProduct(const ExprPtr& tensor, const Span& span)
{
    ExprPtr numel = Int64Const(1);
    const auto rank = As<TensorType>(tensor->GetType())->shape_.size();
    for (size_t axis = 0; axis < rank; ++axis) {
        numel = MakeMul(numel, TensorAxis(tensor, axis), span);
    }
    return numel;
}

void AppendPaddedDims(std::vector<ExprPtr>& fields, const std::vector<ExprPtr>& dims)
{
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i) {
        fields.push_back(i < dims.size() ? dims[i] : Int64Const(0));
    }
}

} // namespace collectors

StmtPtr CollectorContext::MakeLogStmt(uint32_t detId, std::vector<ExprPtr> fields, const CallPtr& op) const
{
    const auto missing = std::find(fields.begin(), fields.end(), nullptr);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, missing == fields.end())
        << "sanitizer: " << op->name_ << " field " << std::distance(fields.begin(), missing) << " of " << fields.size()
        << " is missing for record " << detId;
    detId = sanitizer::SelectRecordLayout<SanitizerRegistry>(detId, op, fields);

    const auto& span = op->span_;
    std::vector<ExprPtr> args;
    // Record head: magic in the high 16 bits, detection id in the low 16
    args.push_back(collectors::Int64Const(SanitizerRecordHead(detId)));
    args.insert(args.end(), std::make_move_iterator(fields.begin()), std::make_move_iterator(fields.end()));
    args.push_back(region_);
    args.push_back(capacity_);
    // Line 0 is the replay's unknown location; an unknown span reports -1 here
    args.push_back(collectors::Int64Const(std::max(0, span.BeginLine())));
    auto call = OpRegistry::GetInstance().Create("block.sanitizer_log", args, span);
    return std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, Span::Unknown());
}

} // namespace ir
} // namespace pypto
