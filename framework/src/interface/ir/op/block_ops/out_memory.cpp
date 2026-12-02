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
 * @file block_ops/out_memory.cpp
 * \brief Block memory operations with explicit output tiles: load, store, move, ub_copy, full, fillpad,
 *
 * fillpad_inplace, fillpad_expand.
 *
 * Each block explicit-output op receives the pre-allocated output buffer as its first argument.
 * Operations that write to existing tiles return NoneType.
 * This mirrors the hardware semantics where the programmer explicitly manages
 * tile buffers.
 */

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op/op_common.h"
#include "ir/op_attr_types.h"
#include "ir/op_registry.h"
#include "ir/transforms/structural_comparison.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

// ---------------------------------------------------------------------------
// Common helpers
// ---------------------------------------------------------------------------

static TypePtr DeduceBlockOutFillPadType([[maybe_unused]] const std::vector<ExprPtr>& args,
                                         [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                         const std::string& opName, FillPadMode mode)
{
    auto resultType = DeduceBlockOutType(args, kwargs, opName, 2);
    CheckTileArg(args, 0, opName, {MemorySpace::Vec, MemorySpace::Mat});
    CheckTileArg(args, 1, opName, {MemorySpace::Vec, MemorySpace::Mat});

    auto outType = As<TileType>(args[0]->GetType());
    auto srcType = As<TileType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_VAL, outType->hardwareInfo_.has_value())
        << opName << ": out tile must carry hardware_info metadata";

    MemorySpace outSpace = (*outType->memref_)->memorySpace_;
    MemorySpace srcSpace = (*srcType->memref_)->memorySpace_;
    PRO_IR_CHECK(ExternalError::INVALID_OPERATION, outSpace == srcSpace)
        << opName << ": src must live in the same memory space as out, but got src=" << MemorySpaceToString(srcSpace)
        << ", out=" << MemorySpaceToString(outSpace);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, outSpace != MemorySpace::Mat || mode == FillPadMode::NORMAL)
        << opName << ": Mat (L1) tiles only support NORMAL mode";

    HardwareInfo hw = outType->hardwareInfo_.value();
    int padValue = static_cast<int>(hw.pad);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                 padValue >= static_cast<int>(TilePad::null) && padValue <= static_cast<int>(TilePad::min))
        << opName << ": out.hardware_info.pad must be one of TilePad.null/zero/max/min, but got " << padValue;
    if (outSpace == MemorySpace::Mat) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                     hw.convLayout < 0 && hw.blayout == TileLayout::col_major && hw.slayout == TileLayout::row_major)
            << opName << ": Mat (L1) tiles must use NZ layout, but got conv_layout=" << hw.convLayout
            << ", blayout=" << static_cast<int>(hw.blayout) << ", slayout=" << static_cast<int>(hw.slayout);
        // The L1 path fills zero for both TilePad.null and TilePad.zero and has
        // no way to express max/min.
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, hw.pad == TilePad::null || hw.pad == TilePad::zero)
            << opName << ": out.hardware_info.pad must be TilePad.null or TilePad.zero for a Mat (L1) tile"
            << ", but got " << padValue;
    } else {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, padValue != static_cast<int>(TilePad::null))
            << opName << ": out.hardware_info.pad must not be TilePad.null";
    }

    if (mode == FillPadMode::INPLACE) {
        PRO_IR_CHECK(ExternalError::INVALID_OPERATION,
                     structural_equal((*srcType->memref_)->addr_, (*outType->memref_)->addr_))
            << opName << ": src and out must share backing storage";
    }

    if (outSpace == MemorySpace::Vec && mode != FillPadMode::EXPAND) {
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, srcType->shape_.size() == 0x2 && outType->shape_.size() == 0x2)
            << opName << ": src/out tile shapes must be rank-2";
        auto srcRows = As<ConstInt>(srcType->shape_[0]);
        auto srcCols = As<ConstInt>(srcType->shape_[1]);
        auto outRows = As<ConstInt>(outType->shape_[0]);
        auto outCols = As<ConstInt>(outType->shape_[1]);
        PRO_IR_CHECK(ExternalError::DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED, srcRows && srcCols && outRows && outCols)
            << opName << ": src/out tile shapes must be static";
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE,
                     outRows->value_ == srcRows->value_ && outCols->value_ == srcCols->value_)
            << opName << ": src and out tile rows/cols must match, but got out=(" << outRows->value_ << ", "
            << outCols->value_ << "), src=(" << srcRows->value_ << ", " << srcCols->value_ << ")";
    }

    if (mode == FillPadMode::EXPAND) {
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, srcType->shape_.size() == 0x2 && outType->shape_.size() == 0x2)
            << opName << ": src/out tile shapes must be rank-2";

        auto srcRows = As<ConstInt>(srcType->shape_[0]);
        auto srcCols = As<ConstInt>(srcType->shape_[1]);
        auto outRows = As<ConstInt>(outType->shape_[0]);
        auto outCols = As<ConstInt>(outType->shape_[1]);
        PRO_IR_CHECK(ExternalError::DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED, srcRows && srcCols && outRows && outCols)
            << opName << ": src/out tile shapes must be static";
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE,
                     outRows->value_ >= srcRows->value_ && outCols->value_ >= srcCols->value_)
            << opName << ": out tile rows/cols must be >= src tile rows/cols, but got out=(" << outRows->value_ << ", "
            << outCols->value_ << "), src=(" << srcRows->value_ << ", " << srcCols->value_ << ")";
    }
    return resultType;
}

// ---------------------------------------------------------------------------
// Op registration
// ---------------------------------------------------------------------------

// block.load: (out, tensor, offsets) -> NoneType
REGISTER_OP("block.load")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output load: copy data from a global tensor into a pre-allocated tile. "
                     "The output tile (first arg) defines the destination buffer. "
                     "Partition view sizes are derived from the tile type's shape/valid_shape.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("tensor", "Source tensor (TensorType)")
    .add_argument("offsets", "Offset tuple per dimension (MakeTuple)")
    .set_attr<bool>("is_transpose")
    .set_attr<std::vector<int>>("tile_dims")
    .set_attr<int>("l2_cache_mode")
    // Merged-row load: rows per ND matrix when `tile_dims` names 3 tensor axes and the Tile's
    // row index is the flattening of the first two. -1 reads the extent from the source type
    // for dynamic values or constants exceeding int. TLOAD lowering bounds it to a supported matrix extent.
    .set_attr<int>("nd_inner")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3)
            << "block.load requires 3 arguments, got " << args.size();
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(args[0]->GetType()))
            << "block.load: arg 0 must be TileType";
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TensorType>(args[1]->GetType()))
            << "block.load: arg 1 must be TensorType";
        auto offsets = As<MakeTuple>(args[2]);
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, offsets) << "block.load: arg 2 must be MakeTuple (offsets)";
        return GetNoneType();
    });

// block.store: (output_tensor, tile, offsets, [scale]) -> TensorType
REGISTER_OP("block.store")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output store: copy data from a pre-allocated tile to a global tensor.")
    .add_argument("output_tensor", "Destination tensor (TensorType)")
    .add_argument("tile", "Source tile (TileType)")
    .add_argument("offsets", "Offset tuple per dimension (MakeTuple)")
    .add_argument("scale", "Optional fixpipe quant scale (ScalarType or Scaling Tile)")
    .set_attr<std::vector<int>>("tile_dims")
    .set_attr<int>("relu_pre_mode")
    .set_attr<int>("atomic")
    .set_attr<int>("phase")
    .set_attr<int>("l2_cache_mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3 || args.size() == 4)
            << "block.store requires 3 or 4 arguments, got " << args.size();
        auto outType = As<TensorType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, outType) << "block.store: arg 0 must be TensorType";
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(args[1]->GetType()))
            << "block.store: arg 1 must be TileType";
        auto offsets = As<MakeTuple>(args[2]);
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, offsets) << "block.store: arg 2 must be MakeTuple (offsets)";
        if (args.size() == 4) {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE,
                         As<ScalarType>(args[3]->GetType()) || As<TileType>(args[3]->GetType()))
                << "block.store: arg 3 (scale) must be ScalarType or TileType";
        }
        return outType;
    });

// block.move: (out, src_tile, [offset], [scale]) -> NoneType
REGISTER_OP("block.move")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output move: transfer a tile between memory levels into a pre-allocated buffer. "
                     "The TMOV variant is determined by the output tile's memory space.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .add_argument("offset", "Optional 2D offset [offset_m, offset_k] for sub-tile extraction (TupleType)")
    .add_argument("scale", "Optional fixpipe quant scale (ScalarType or Scaling Tile)")
    .set_attr<int>("acc_to_vec_mode")
    .set_attr<int>("relu_pre_mode")
    .set_attr<int>("phase")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() >= 2 && args.size() <= 4)
            << "The operator block.move requires 2 to 4 arguments, but got " << args.size();
        auto outType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, outType) << "block.move: first argument (out) must be TileType";
        // Optional trailing operands are distinguished by type: TupleType is the 2D offset,
        // ScalarType is a scalar scale, and TileType is a Scaling Tile.
        for (size_t i = 2; i < args.size(); ++i) {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TupleType>(args[i]->GetType()) ||
                                                          As<ScalarType>(args[i]->GetType()) ||
                                                          As<TileType>(args[i]->GetType()))
                << "block.move: optional arg " << i << " must be TupleType (offset), ScalarType, or TileType (scale)";
        }
        return GetNoneType();
    });

// block.img2col: (dst, src, pos_m, pos_k, pad_top, pad_bottom, pad_left, pad_right) + geometry attrs -> NoneType
REGISTER_OP("block.img2col")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output img2col: expand one NC1HWC0/NDC1HWC0 feature-map window into an FM matrix.")
    .add_argument("dst", "Destination tile (TileType, Left memory)")
    .add_argument("src", "Source tile (conv-layout TileType, Mat memory, one NC1HWC0/NDC1HWC0 window)")
    .add_argument("pos_m", "Element offset of the first generated row in the M enumeration")
    .add_argument("pos_k", "Element offset of the first generated column in the K enumeration")
    .add_argument("pad_top", "Top border fill, a constant or runtime integer scalar")
    .add_argument("pad_bottom", "Bottom border fill, a constant or runtime integer scalar")
    .add_argument("pad_left", "Left border fill, a constant or runtime integer scalar")
    .add_argument("pad_right", "Right border fill, a constant or runtime integer scalar")
    .set_attr<int>("kernel_h")
    .set_attr<int>("kernel_w")
    .set_attr<int>("stride_h")
    .set_attr<int>("stride_w")
    .set_attr<int>("dilation_h")
    .set_attr<int>("dilation_w")
    .set_attr<int>("pad_value")
    .set_attr<int>("fmap_h")
    .set_attr<int>("fmap_w")
    .set_attr<int>("channel_size")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 8)
            << "The operator block.img2col requires 8 arguments "
               "(dst, src, pos_m, pos_k, pad_top, pad_bottom, pad_left, pad_right), but got "
            << args.size();
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(args[0]->GetType()))
            << "block.img2col: first argument (dst) must be TileType";
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(args[1]->GetType()))
            << "block.img2col: second argument (src) must be TileType";
        return GetNoneType();
    });

// block.insert: (out, src, row, col, [scale]) -> NoneType
REGISTER_OP("block.insert")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output insert: insert a Vec or Acc source sub-tile into a Mat tile at a 2-D "
                     "offset using the pto-isa TINSERT instruction.")
    .add_argument("out", "Destination tile (TileType, Mat memory)")
    .add_argument("src", "Source sub-tile (TileType, Vec or Acc memory)")
    .add_argument("row", "Row offset where insertion begins")
    .add_argument("col", "Column offset where insertion begins")
    .add_argument("scale", "Optional scalar or Scaling Tile for Acc-to-Mat FixPipe quantization")
    .set_attr<int>("relu_pre_mode")
    .set_attr<int>("phase")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 4 || args.size() == 5)
            << "The operator block.insert requires 4 or 5 arguments, but got " << args.size();
        auto outType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, outType) << "block.insert: first argument (out) must be TileType";
        return GetNoneType();
    });

// block.ub_copy: (out, src_tile) -> NoneType
REGISTER_OP("block.ub_copy")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output UB-to-UB copy: copy a tile within unified buffer into a pre-allocated buffer.")
    .add_argument("out", "Pre-allocated destination UB tile (TileType)")
    .add_argument("src", "Source UB tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.ub_copy", 2);
    });

// block.ssbuf_store: (struct_var, offset) -> void
// Copies raw bytes of a named C++ struct into SSBUF at byte address offset.
// args[0] is the named-tuple IR Var bound to the struct value; args[1] is the offset.
REGISTER_OP("block.ssbuf_store")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output SSBUF store: copy a named struct into SSBUF at a byte address offset.")
    .add_argument("struct_var", "Named-struct IR Var to copy from")
    .add_argument("offset", "SSBUF byte address offset")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "The operator block.ssbuf_store requires 2 arguments (struct_var, offset), but got " << args.size();
        return GetNoneType();
    });

// block.ssbuf_load: (struct_var, offset) -> void
// Copies raw bytes from SSBUF at byte address offset into a named C++ struct.
REGISTER_OP("block.ssbuf_load")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output SSBUF load: copy SSBUF bytes at a byte address offset into a named struct.")
    .add_argument("struct_var", "Named-struct IR Var to copy into")
    .add_argument("offset", "SSBUF byte address offset")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "The operator block.ssbuf_load requires 2 arguments (struct_var, offset), but got " << args.size();
        return GetNoneType();
    });

// block.full: (out, scalar) -> NoneType
// Fills the pre-allocated tile with a scalar value. Shape comes from out's TileType.
REGISTER_OP("block.full")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output fill: broadcast a scalar value across a pre-allocated tile (out = scalar).")
    .add_argument("out", "Pre-allocated tile to fill (TileType)")
    .add_argument("scalar", "Fill value (ScalarType or constant)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.full", 2);
    });

// block.fillpad: (out, src_tile) -> NoneType
REGISTER_OP("block.fillpad")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output fill-with-padding: Vec copies src data and pads out; "
                     "Mat only zero-pads out using its valid shape, without copying src data.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutFillPadType(args, kwargs, "block.fillpad", FillPadMode::NORMAL);
    });

// block.fillpad_inplace: (out, src_tile) -> NoneType
REGISTER_OP("block.fillpad_inplace")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output inplace fill-with-padding: src and out share backing storage while preserving distinct "
        "metadata.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutFillPadType(args, kwargs, "block.fillpad_inplace", FillPadMode::INPLACE);
    });

// block.fillpad_expand: (out, src_tile) -> NoneType
REGISTER_OP("block.fillpad_expand")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output fill-with-padding: copy src tile into a larger out tile and pad remaining elements.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutFillPadType(args, kwargs, "block.fillpad_expand", FillPadMode::EXPAND);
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

// block.init_output: (tensor, offset, size, value) -> void
// Initializes a region of a GM tensor with a scalar value. The framework
// allocates a temporary UB buffer, fills it via V (Duplicate), then copies
// to GM via MTE3 (DataCopyPad). Must be used before Tile buffer allocation.
REGISTER_OP("block.init_output")
    .set_op_category("BlockOp")
    .set_description("Initialize a region of a global tensor with a scalar value. "
                     "Internally allocates a temp UB buffer, fills it with the scalar (V pipe), "
                     "and copies to GM (MTE3 pipe) with automatic V->MTE3 sync.")
    .add_argument("tensor", "Destination global tensor (TensorType)")
    .add_argument("offset", "Element-level offset from tensor start (ScalarType or constant)")
    .add_argument("size", "Number of elements to initialize (ScalarType or constant)")
    .add_argument("value", "Fill value (ScalarType or constant)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 4)
            << "block.init_output requires 4 arguments, got " << args.size();
        auto tensorType = As<TensorType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, tensorType) << "block.init_output: arg 0 must be a TensorType";
        return GetNoneType();
    });

} // namespace ir
} // namespace pypto
