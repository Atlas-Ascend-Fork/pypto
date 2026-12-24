/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file tile_ops.cpp
 * \brief Tile creation, views, and metadata.
 */

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/dtype.h"
#include "core/ir_error.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/span.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

TypePtr DeduceBlockCreateMutexTileType([[maybe_unused]] const std::vector<ExprPtr>& args,
                                       [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                       const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == NUM_VALUE_3)
        << "The operator " << opName << " requires shape, valid_shape and mutex_ids, but got " << args.size();
    auto mutexIds = As<MakeTuple>(args[2]);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, mutexIds != nullptr)
        << "make_mutex_tile mutex_ids must be a fixed-size tuple";

    // Extract dtype attribute
    DataType dtype = GetOpKwarg<DataType>(kwargs, "dtype");

    // First argument must be MakeTuple with static ConstInt elements
    auto shapeTuple = As<MakeTuple>(args[0]);
    PRO_IR_CHECK(ExternalError::DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED, shapeTuple)
        << "The operator " << opName
        << " requires first argument to be a MakeTuple expression with static shape values, but got "
        << args[0]->TypeName();
    // Conv data layout (Layout ordinal) for a multi-dim pto::ConvTile; -1 = not a conv tile.
    int conv_layout = GetOpKwarg<int>(kwargs, "conv_layout", -1);
    if (conv_layout < 0) {
        // Every non-conv tile is rank-2.
        PRO_IR_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, shapeTuple->elements_.size() == 0x2)
            << "TileType only supports rank-2 shape, but got rank " << shapeTuple->elements_.size() << "; "
            << "for a 1-D tensor with shape [N], use TileType shape [N, 1] or [1, N], "
            << "and keep the same convention for all tile shapes of that tensor";
    }

    // Validate all elements are ConstInt (static compile-time constants)
    std::vector<ExprPtr> tileShape;
    tileShape.reserve(shapeTuple->elements_.size());

    for (size_t i = 0; i < shapeTuple->elements_.size(); ++i) {
        auto constInt = As<ConstInt>(shapeTuple->elements_[i]);
        PRO_IR_CHECK(ExternalError::DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED, constInt)
            << "The operator " << opName << " shape element " << i
            << " must be a compile-time constant (ConstInt), but got " << shapeTuple->elements_[i]->TypeName();
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, constInt->value_ > 0)
            << "The operator " << opName << " shape element " << i << " must be positive, got " << constInt->value_;
        tileShape.push_back(shapeTuple->elements_[i]);
    }

    TileView tileView;

    auto validShapeTuple = As<MakeTuple>(args[1]);
    if (validShapeTuple)
        tileView.validShape = validShapeTuple->elements_;

    HardwareInfo hwInfo;

    int blayout = GetOpKwarg<int>(kwargs, "blayout", -1);
    if (blayout >= 0) {
        hwInfo.blayout = static_cast<TileLayout>(blayout);
    }

    int slayout = GetOpKwarg<int>(kwargs, "slayout", -1);
    if (slayout >= 0) {
        hwInfo.slayout = static_cast<TileLayout>(slayout);
    }

    int fractal = GetOpKwarg<int>(kwargs, "fractal", -1);
    if (fractal >= 0) {
        hwInfo.fractal = static_cast<uint64_t>(fractal);
    }

    int pad = GetOpKwarg<int>(kwargs, "pad", -1);
    if (pad >= 0) {
        hwInfo.pad = static_cast<TilePad>(pad);
    }

    int compact = GetOpKwarg<int>(kwargs, "compact", -1);
    if (compact >= 0) {
        hwInfo.compact = static_cast<CompactMode>(compact);
    }

    if (conv_layout >= 0) {
        hwInfo.convLayout = conv_layout;
    }

    int strideH = GetOpKwarg<int>(kwargs, "stride_h", 1);
    int strideW = GetOpKwarg<int>(kwargs, "stride_w", 1);
    PRO_IR_CHECK(ExternalError::OUT_OF_RANGE, strideH >= 1 && strideH <= 255 && strideW >= 1 && strideW <= 255)
        << "The operator " << opName << " requires stride_h and stride_w in [1, 255], but got [" << strideH << ", "
        << strideW << "]";
    hwInfo.strideH = static_cast<uint32_t>(strideH);
    hwInfo.strideW = static_cast<uint32_t>(strideW);
    // If explicit memref kwargs are provided (addr + size + id), attach a MemRef to the TileType.
    // This allows the PTO codegen to emit pto.alloc_tile with base_addr directly from the IR,
    // without requiring the init_memref pass.
    MemorySpace targetMemory = GetOpKwarg<MemorySpace>(kwargs, "target_memory",
                                                       std::optional<MemorySpace>(MemorySpace::Vec));

    bool hasMemref = false;
    for (const auto& kwarg : kwargs) {
        if (kwarg.first == "memref_id") {
            hasMemref = true;
            break;
        }
    }
    if (hasMemref) {
        int64_t addrVal = GetOpKwarg<int>(kwargs, "memref_addr");
        int64_t sizeVal = GetOpKwarg<int>(kwargs, "memref_size");
        uint64_t idVal = static_cast<uint64_t>(GetOpKwarg<int>(kwargs, "memref_id"));
        auto addrExpr = std::make_shared<ConstInt>(addrVal, DataType::INT64, Span::Unknown());
        MemRefPtr memref = std::make_shared<MemRef>(targetMemory, addrExpr, static_cast<uint64_t>(sizeVal), idVal);
        return std::make_shared<MutexTileType>(
            TileType(tileShape, dtype, std::optional<MemRefPtr>(memref), tileView, hwInfo),
            static_cast<uint32_t>(mutexIds->elements_.size()));
    }

    return std::make_shared<MutexTileType>(TileType(tileShape, dtype, std::nullopt, tileView, hwInfo),
                                           static_cast<uint32_t>(mutexIds->elements_.size()));
}

REGISTER_OP("block.make_mutex_tile")
    .set_op_category("BlockOp")
    .set_description("Create a tile with a fixed-size mutex ID binding")
    .add_argument("shape", "Shape dimensions (TupleType of ScalarType(INT64))")
    .add_argument("valid_shape", "Valid shape dimensions (optional, TupleType)")
    .add_argument("mutex_ids", "Fixed-size tuple of bound mutex IDs")
    .set_attr<DataType>("dtype")
    .set_attr<MemorySpace>("target_memory")
    .set_attr<int>("memref_addr")
    .set_attr<int>("memref_size")
    .set_attr<int>("memref_id")
    .set_attr<int>("blayout")
    .set_attr<int>("slayout")
    .set_attr<int>("fractal")
    .set_attr<int>("pad")
    .set_attr<int>("compact")
    .set_attr<int>("conv_layout")
    .set_attr<int>("stride_h")
    .set_attr<int>("stride_w")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockCreateMutexTileType(args, kwargs, "block.make_mutex_tile");
    });

TypePtr DeduceTileValidShapeType(const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    const auto tile = args.size() == 1 ? As<TileType>(args[0]->GetType()) : nullptr;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, tile != nullptr)
        << "block.tile_valid_shape requires one Tile argument";
    const int axis = GetOpKwarg<int>(kwargs, "axis", 0);
    const bool isConv = tile->hardwareInfo_.has_value() && tile->hardwareInfo_->convLayout >= 0;
    const auto rank = isConv ? tile->shape_.size() : std::min<size_t>(tile->shape_.size(), NUM_VALUE_2);
    PRO_IR_CHECK(ExternalError::INVALID_SHAPE, axis >= 0 && static_cast<size_t>(axis) < rank)
        << "block.tile_valid_shape axis must be in [0, " << rank << "), got axis=" << axis;
    return std::make_shared<ScalarType>(DataType::INT64);
}

TypePtr DeduceTileAddrType(const std::vector<ExprPtr>& args,
                           [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1)
        << "block.tile_addr requires exactly one argument (tile), but got " << args.size();
    auto tileType = As<TileType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, tileType)
        << "block.tile_addr requires a TileType argument, but got " << args[0]->GetType()->TypeName();
    return std::make_shared<ScalarType>(DataType::INT64);
}

REGISTER_OP("block.tile_valid_shape")
    .set_op_category("BlockOp")
    .set_description("Read one runtime valid-shape dimension of a Tile")
    .add_argument("tile", "Input tile")
    .set_attr<int>("axis")
    .f_deduce_type(DeduceTileValidShapeType);

REGISTER_OP("block.tile_addr")
    .set_op_category("BlockOp")
    .set_description("Return the runtime base address of a Tile")
    .add_argument("tile", "Input tile (TileType or MutexTileType)")
    .f_deduce_type(DeduceTileAddrType);

// ============================================================================
// block.subview — Tile/Tensor sub-view with offset and new shape
// ============================================================================

TypePtr DeduceSubViewType([[maybe_unused]] const std::vector<ExprPtr>& args,
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    // args: [container, offset, valid_shape]
    // Type deduction uses the container's original shape (preserving row_stride).
    // The valid_shape argument is consumed by codegen to auto-emit SetValidShape.
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << "block.subview requires exactly 3 arguments (container, offset, valid_shape), but got " << args.size();
    auto containerType = args[0]->GetType();
    if (auto tileType = As<TileType>(containerType)) {
        // Linear pointer offsets preserve the source Tile's type and valid shape.
        if (As<ScalarType>(args[1]->GetType())) {
            return containerType;
        }
        // A subview keeps the source Tile's physical storage description, but its
        // runtime SetValidShape must not be overridden by a source tile_view.
        auto result = std::make_shared<TileType>(tileType->shape_, tileType->dtype_, tileType->memref_, std::nullopt,
                                                 tileType->hardwareInfo_);
        if (auto mutexType = As<MutexTileType>(containerType))
            return std::make_shared<MutexTileType>(*result, mutexType->mutexCount_);
        return result;
    }

    PRO_IR_CHECK(ExternalError::INVALID_TYPE, false)
        << "block.subview requires first argument to be TileType, but got " << containerType->TypeName();
    return nullptr;
}

REGISTER_OP("block.subview")
    .set_op_category("BlockOp")
    .set_description("Create a sub-view of a tile with offset and valid_shape")
    .add_argument("container", "Input tile (TileType)")
    .add_argument("offset", "Two-element coordinate tuple or VF integer scalar offset")
    .add_argument("valid_shape", "Two-element sub-window dimensions for coordinate offsets")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceSubViewType(args, kwargs);
    });

REGISTER_OP("block.tile_mutex_id")
    .set_op_category("BlockOp")
    .set_description("Read one runtime mutex ID from a tile")
    .add_argument("tile", "Bound tile")
    .add_argument("index", "Compile-time mutex slot index")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>&) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2) << "tile_mutex_id requires tile and index";
        auto index = As<ConstInt>(args[1]);
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(args[0]->GetType()) && index && index->value_ >= 0)
            << "tile_mutex_id requires a tile and a non-negative constant index";
        auto type = As<MutexTileType>(args[0]->GetType());
        PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, type)
            << "tile_mutex_id requires a tile with a mutex binding, but got " << args[0]->GetType()->TypeName();
        PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, index->value_ < type->mutexCount_)
            << "tile_mutex_id index is outside the tile's mutex binding, got index " << index->value_
            << ", mutex count " << type->mutexCount_;
        return std::make_shared<ScalarType>(DataType::INT64);
    });

REGISTER_OP("block.reinterpret")
    .set_op_category("BlockOp")
    .set_description("Create an independent descriptor of a source tile's runtime storage")
    .add_argument("source", "Source tile, including its mutex binding")
    .add_argument("shape", "Target static shape")
    .set_attr<DataType>("dtype")
    .set_attr<int>("blayout")
    .set_attr<int>("slayout")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) -> TypePtr {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2) << "reinterpret requires source and shape";
        auto source = As<TileType>(args[0]->GetType());
        auto shape = As<MakeTuple>(args[1]);
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, source && source->memref_ && shape)
            << "reinterpret requires a placed tile and static shape";
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, shape->elements_.size() == 2)
            << "reinterpret requires a rank-2 shape";
        for (const auto& dim : shape->elements_) {
            auto constant = As<ConstInt>(dim);
            PRO_IR_CHECK(ExternalError::INVALID_SHAPE, constant && constant->value_ > 0)
                << "reinterpret shape must contain positive compile-time integers";
        }
        auto hw = source->hardwareInfo_.value_or(HardwareInfo{});
        hw.blayout = static_cast<TileLayout>(GetOpKwarg<int>(kwargs, "blayout"));
        hw.slayout = static_cast<TileLayout>(GetOpKwarg<int>(kwargs, "slayout"));
        auto result = std::make_shared<TileType>(shape->elements_, GetOpKwarg<DataType>(kwargs, "dtype"),
                                                 source->memref_, std::nullopt, hw);
        if (auto mutexType = As<MutexTileType>(source))
            return std::make_shared<MutexTileType>(*result, mutexType->mutexCount_);
        return result;
    });

// block.set_validshape: (tile, d0, ..., dN) -> NoneType
REGISTER_OP("block.set_validshape")
    .set_op_category("BlockOp")
    .set_description("Update valid-shape metadata on a dynamic tile in place. "
                     "Emits a pto.set_validshape instruction to set one runtime valid extent per shape dim.")
    .add_argument("tile", "Dynamic tile buffer to update (TileType)")
    .add_argument("...", "Runtime valid extents, one per shape dim (ScalarType or constant)")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        // The tile passes one value per shape dim, so the expected arity is the tile plus
        // exactly rank-many values.
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, !args.empty())
            << "The operator block.set_validshape requires the tile plus one value per shape dim";
        auto tileType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, tileType)
            << "The operator block.set_validshape requires first argument (out) to be TileType";
        return DeduceBlockOutType(args, kwargs, "block.set_validshape", 1 + tileType->shape_.size());
    });

} // namespace ir
} // namespace pypto
