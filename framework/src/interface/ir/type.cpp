/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/type.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/dtype.h"
#include "ir/identifier.h"
#include "ir/scalar_expr.h"
#include "ir/span.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {

namespace {
TileView NormalizeTileView(std::optional<TileView> tileView, size_t rank)
{
    TileView result = tileView ? std::move(*tileView) : TileView{};
    if (result.validShape.empty()) {
        result.validShape.reserve(rank);
        for (size_t i = 0; i < rank; ++i) {
            result.validShape.push_back(std::make_shared<ConstInt>(kDynamicDim, DataType::INT64, Span::Unknown()));
        }
    }
    return result;
}

} // namespace

ShapedType::ShapedType(DataType dtype, const std::vector<int64_t>& shape, std::optional<MemRefPtr> memref)
    : dtype_(dtype), memref_(std::move(memref))
{
    for (int64_t dim : shape) {
        shape_.push_back(std::make_shared<ConstInt>(dim, DataType::INT64, Span::Unknown()));
    }
}

TileType::TileType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref,
                   std::optional<TileView> tileView, std::optional<HardwareInfo> hardwareInfo)
    : ShapedType(dtype, shape, std::move(memref)),
      tileView_(NormalizeTileView(std::move(tileView), shape_.size())),
      hardwareInfo_(std::move(hardwareInfo))
{}

TileType::TileType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
                   std::optional<TileView> tileView, std::optional<HardwareInfo> hardwareInfo)
    : ShapedType(dtype, std::move(shape), std::move(memref)),
      tileView_(NormalizeTileView(std::move(tileView), shape_.size())),
      hardwareInfo_(std::move(hardwareInfo))
{}

TupleType::TupleType(std::vector<TypePtr> types) : types_(std::move(types)) {}

StructType::StructType(std::string name, std::vector<StructField> fields, Span span)
    : name_(std::move(name)), fields_(std::move(fields)), span_(std::move(span))
{
    using npu::tile_fwk::ExternalError;
    PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, IsValidIdentifier(name_)) << "Invalid StructType name: " << name_;
    std::set<std::string> fieldNames;
    for (const auto& field : fields_) {
        PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, IsValidIdentifier(field.name))
            << "Invalid StructType field name: " << field.name;
        PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, fieldNames.insert(field.name).second)
            << "Duplicate StructType field name: " << field.name;
        PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, field.type != nullptr)
            << "Null StructType field type for: " << field.name;
    }
}

std::optional<TypePtr> StructType::GetFieldType(const std::string& name) const
{
    for (const auto& field : fields_) {
        if (field.name == name) {
            return field.type;
        }
    }
    return std::nullopt;
}

bool StructType::HasField(const std::string& name) const { return GetFieldType(name).has_value(); }

SimtGroupType::SimtGroupType(SimtGroupKind kind) : kind_(kind)
{
    using npu::tile_fwk::ExternalError;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                 kind >= SimtGroupKind::ThreadBlock && kind <= SimtGroupKind::GridGroup)
        << "Invalid SIMT group kind, got " << static_cast<int>(kind) << ", expected in [ThreadBlock, GridGroup]";
}

} // namespace ir
} // namespace pypto
