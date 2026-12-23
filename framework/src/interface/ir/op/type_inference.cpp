/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/type_inference.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "core/logging.h"
#include "ir/kind_traits.h"
#include "ir/op/op_common.h"
#include "ir/scalar_expr.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

BroadcastResult BroadcastShapes(const std::vector<ExprPtr>& shape1, const std::vector<ExprPtr>& shape2)
{
    // Handle empty shapes
    if (shape1.empty() && shape2.empty()) {
        return BroadcastResult::Success({});
    }
    if (shape1.empty()) {
        return BroadcastResult::Success(shape2);
    }
    if (shape2.empty()) {
        return BroadcastResult::Success(shape1);
    }

    // Broadcast from right to left
    size_t maxNdim = std::max(shape1.size(), shape2.size());
    std::vector<ExprPtr> resultShape;
    resultShape.reserve(maxNdim);

    for (size_t i = 0; i < maxNdim; ++i) {
        // Get dimensions from right to left
        int64_t idx1 = static_cast<int64_t>(shape1.size()) - 1 - i; // NOLINT
        int64_t idx2 = static_cast<int64_t>(shape2.size()) - 1 - i; // NOLINT

        ExprPtr dim1 = (idx1 >= 0) ? shape1[idx1] : nullptr;
        ExprPtr dim2 = (idx2 >= 0) ? shape2[idx2] : nullptr;

        // If one dimension is missing, use the other
        if (!dim1) {
            resultShape.push_back(dim2);
            continue;
        }
        if (!dim2) {
            resultShape.push_back(dim1);
            continue;
        }

        // Check if dimensions are equal
        if (DimensionsEqual(dim1, dim2)) {
            resultShape.push_back(dim1);
            continue;
        }

        // Check if either dimension is 1 (broadcastable)
        auto constDim1 = GetConstantDimension(dim1);
        auto constDim2 = GetConstantDimension(dim2);

        if (constDim1 && *constDim1 == 1) {
            resultShape.push_back(dim2);
            continue;
        }
        if (constDim2 && *constDim2 == 1) {
            resultShape.push_back(dim1);
            continue;
        }

        // Dimensions are incompatible for broadcasting
        std::ostringstream oss;
        oss << "Cannot broadcast shapes: dimension " << i << " mismatch";
        return BroadcastResult::Failure(oss.str());
    }

    // Reverse result since we built it from right to left
    std::reverse(resultShape.begin(), resultShape.end());
    return BroadcastResult::Success(std::move(resultShape));
}

std::optional<DataType> PromoteDataTypes(DataType dtype1, DataType dtype2)
{
    // If types are the same, return that type
    if (dtype1 == dtype2) {
        return dtype1;
    }

    // Float types take precedence
    bool isFloat1 = dtype1.IsFloat();
    bool isFloat2 = dtype2.IsFloat();
    if (isFloat1 && !isFloat2) {
        return dtype1;
    }
    if (isFloat2 && !isFloat1) {
        return dtype2;
    }

    // Both are floats or both are integers
    // Return the larger type
    size_t bits1 = dtype1.GetBit();
    size_t bits2 = dtype2.GetBit();
    if (bits1 > bits2) {
        return dtype1;
    }
    if (bits2 > bits1) {
        return dtype2;
    }

    // Same size - prefer signed over unsigned for integers
    if (!isFloat1 && dtype1.IsSignedInt()) {
        return dtype1;
    }
    if (!isFloat2 && dtype2.IsSignedInt()) {
        return dtype2;
    }

    // Default to first type
    return dtype1;
}

bool CheckTypeCompatibility(const TypePtr& type1, const TypePtr& type2)
{
    // Check if both are scalar types
    auto scalar1 = As<ScalarType>(type1);
    auto scalar2 = As<ScalarType>(type2);
    if (scalar1 && scalar2) {
        return true;
    }

    // Check if both are tensor types
    auto tensor1 = As<TensorType>(type1);
    auto tensor2 = As<TensorType>(type2);
    if (tensor1 && tensor2) {
        return true;
    }

    // Check if both are tile types
    auto tile1 = As<TileType>(type1);
    auto tile2 = As<TileType>(type2);
    if (tile1 && tile2) {
        return true;
    }

    // Types are not compatible
    return false;
}

DataType ExtractPtrElemDataType(const PtrTypePtr& ptr)
{
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptr != nullptr) << "Pointer type is null";
    auto scalar = As<ScalarType>(ptr->type_);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalar != nullptr)
        << "Pointer element type must be a ScalarType, but got " << ptr->type_->TypeName();
    return scalar->dtype_;
}

std::optional<DataType> ExtractDataType(const TypePtr& type)
{
    // Try ScalarType
    if (auto scalar = As<ScalarType>(type)) {
        return scalar->dtype_;
    }

    // Try TensorType
    if (auto tensor = As<TensorType>(type)) {
        return tensor->dtype_;
    }

    // Try TileType
    if (auto tile = As<TileType>(type)) {
        return tile->dtype_;
    }

    return std::nullopt;
}

std::vector<ExprPtr> ExtractShape(const TypePtr& type)
{
    // Try TensorType
    if (auto tensor = As<TensorType>(type)) {
        return tensor->shape_;
    }

    // Try TileType
    if (auto tile = As<TileType>(type)) {
        return tile->shape_;
    }

    // Not a shaped type
    return {};
}

TileScalarTypes RequireTileScalarArgs(const std::vector<ExprPtr>& args, const std::string& opName, size_t expectedArgs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == expectedArgs)
        << "The operator " << opName << " requires exactly " << expectedArgs << " arguments, but got " << args.size();

    auto tileType = As<TileType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, tileType)
        << "The operator " << opName << " requires first argument to be a TileType, but got "
        << args[0]->GetType()->TypeName();

    auto scalarType = As<ScalarType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalarType)
        << "The operator " << opName << " requires second argument to be a ScalarType, but got "
        << args[1]->GetType()->TypeName();

    return {tileType, scalarType};
}

TypePtr DeduceBlockOutType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const std::string& opName,
                           size_t expectedArgs)
{
    ValidateAlgoKwarg(kwargs);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == expectedArgs)
        << "The operator " << opName << " requires exactly " << expectedArgs << " arguments, but got " << args.size();
    auto outType = As<TileType>(args.front()->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, outType)
        << "The operator " << opName << " requires first argument (out) to be TileType, but got "
        << args.front()->GetType()->TypeName();
    return GetNoneType();
}

std::optional<int64_t> GetConstantDimension(const ExprPtr& dim)
{
    // Try to cast to ConstInt
    if (auto constInt = As<ConstInt>(dim)) {
        return constInt->value_;
    }

    // Not a constant
    return std::nullopt;
}

int64_t ComputeStaticShapeProduct(const std::vector<ExprPtr>& shape)
{
    int64_t product = 1;
    for (const auto& dim : shape) {
        auto constDim = GetConstantDimension(dim);
        if (!constDim) {
            return -1;
        }
        product *= *constDim;
    }
    return product;
}

bool DimensionsEqual(const ExprPtr& dim1, const ExprPtr& dim2)
{
    // Pointer equality (same object)
    if (dim1 == dim2) {
        return true;
    }

    // Try constant comparison
    auto const1 = GetConstantDimension(dim1);
    auto const2 = GetConstantDimension(dim2);
    if (const1 && const2) {
        return *const1 == *const2;
    }

    // For symbolic dimensions, use pointer equality
    return false;
}

bool IsBroadcastable(const ExprPtr& sourceDim, const ExprPtr& targetDim)
{
    // If dimensions are equal, they're broadcastable
    if (DimensionsEqual(sourceDim, targetDim)) {
        return true;
    }

    // Check if source is constant 1
    auto constSource = GetConstantDimension(sourceDim);
    if (constSource && *constSource == 1) {
        return true;
    }

    // Check if target is constant 1
    auto constTarget = GetConstantDimension(targetDim);
    if (constTarget && *constTarget == 1) {
        return true;
    }

    return false;
}

std::string FormatShape(const std::vector<ExprPtr>& shape)
{
    if (shape.empty()) {
        return "[]";
    }

    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        auto constDim = GetConstantDimension(shape[i]);
        if (constDim) {
            oss << *constDim;
        } else {
            oss << "?";
        }
    }
    oss << "]";
    return oss.str();
}

} // namespace ir
} // namespace pypto
