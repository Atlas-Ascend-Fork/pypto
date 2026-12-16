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
 * @file memory_ops.cpp
 * \brief Data movement and scalar memory access.
 */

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
#include "ir/op/op_common.h"
#include "ir/op_attr_types.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/span.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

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

// block.move_many: (dst_tuple, src_tuple) + count/src_stride/dst_stride attrs -> NoneType
// Internal batch form of block.move: one equidistant run of Tile pairs lowered to a
// single native L1->L0 instruction. Only produced by the pl.move(tuple, tuple) frontend.
REGISTER_OP("block.move_many")
    .set_op_category("BlockOp")
    .set_description("Block batch move: one equidistant run of Tile pairs, lowered to one native L1->L0 instruction.")
    .add_argument("dst", "Destination tiles (TupleType of TileType)")
    .add_argument("src", "Source tiles (TupleType of TileType)")
    .set_attr<int>("count")
    .set_attr<int>("src_stride")
    .set_attr<int>("dst_stride")
    .set_attr<int>("m_step")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x2)
            << "The operator block.move_many requires 2 arguments, but got " << args.size();
        auto dstTuple = As<MakeTuple>(args[0]);
        auto srcTuple = As<MakeTuple>(args[1]);
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, dstTuple && srcTuple)
            << "block.move_many: dst and src must be tuples of Tiles";
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, dstTuple->elements_.size() == srcTuple->elements_.size())
            << "block.move_many: dst and src tuple lengths differ (" << dstTuple->elements_.size() << " vs "
            << srcTuple->elements_.size() << ")";
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, !dstTuple->elements_.empty())
            << "block.move_many: dst/src tuples must not be empty";
        for (const auto& element : dstTuple->elements_)
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(element->GetType()))
                << "block.move_many: every dst element must be TileType";
        for (const auto& element : srcTuple->elements_)
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TileType>(element->GetType()))
                << "block.move_many: every src element must be TileType";
        const auto count = GetOpKwarg<int>(kwargs, "count");
        const auto srcStride = GetOpKwarg<int>(kwargs, "src_stride");
        const auto dstStride = GetOpKwarg<int>(kwargs, "dst_stride");
        const auto mStep = GetOpKwarg<int>(kwargs, "m_step");
        // The block shape is checked by the frontend: a sub-view element keeps its
        // parent's static shape, so the view extent cannot be read here.
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, mStep >= 1 && mStep <= 0xFF)
            << "block.move_many: m_step must be in [1, 255], got " << mStep;
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                     count >= 1 && count <= 0xFF && static_cast<size_t>(count) == dstTuple->elements_.size())
            << "block.move_many: count must equal the tuple length and be in [1, 255], got " << count;
        for (int stride : {srcStride, dstStride}) {
            PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                         stride >= 0 && stride % 0x200 == 0 && stride / 0x200 <= 0xFFFF)
                << "block.move_many: strides must be multiples of 512 bytes fitting the uint16 fractal stride, got "
                << stride;
        }
        return GetNoneType();
    });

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

// block.fillpad: (out, src_tile) + mode -> NoneType
REGISTER_OP("block.fillpad")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output fill-with-padding: copy a Vec src tile into out and pad remaining "
                     "elements, or zero-pad one Mat tile in place.")
    .add_argument("out", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .set_attr<int>("mode")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        auto resultType = DeduceBlockOutType(args, kwargs, "block.fillpad", 2);
        auto outType = As<TileType>(args[0]->GetType());
        auto srcType = As<TileType>(args[1]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, srcType) << "block.fillpad: src must be TileType";
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, outType->shape_.size() == 2 && srcType->shape_.size() == 2)
            << "block.fillpad: src and out tiles must be rank-2";
        auto mode = static_cast<FillPadMode>(GetOpKwarg<int>(kwargs, "mode"));
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, mode >= FillPadMode::NORMAL && mode <= FillPadMode::INPLACE)
            << "block.fillpad: mode must be NORMAL, EXPAND, or INPLACE, got " << static_cast<int>(mode);
        return resultType;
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

namespace {

DataType GetValResultDtype(const DataType& elementDtype, bool preserveDtype)
{
    if (preserveDtype || !elementDtype.IsInt()) {
        return elementDtype;
    }
    return elementDtype == DataType::UINT64 ? DataType::UINT64 : DataType::INT64;
}

} // namespace

TypePtr DeduceGetValType([[maybe_unused]] const std::vector<ExprPtr>& args,
                         [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x2)
        << "getval requires exactly 2 arguments, but got " << args.size();

    auto firstType = args[0]->GetType();
    ValidateScalarAccessIndex(args[0], args[1], "getval");

    // SIMT element reads preserve their storage dtype; SIMD scalar reads retain integer widening.
    const bool preserveDtype = GetOpKwarg<bool>(kwargs, "preserve_dtype", false);
    if (auto tileType = As<TileType>(firstType)) {
        return std::make_shared<ScalarType>(GetValResultDtype(tileType->dtype_, preserveDtype));
    }
    auto tensorType = As<TensorType>(firstType);
    return std::make_shared<ScalarType>(GetValResultDtype(tensorType->dtype_, preserveDtype));
}

TypePtr DeduceSetValType([[maybe_unused]] const std::vector<ExprPtr>& args,
                         [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << "setval requires exactly 3 arguments, but got " << args.size();

    ValidateScalarAccessIndex(args[0], args[1], "setval");
    auto valueType = As<ScalarType>(args[2]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, valueType)
        << "setval requires value to be ScalarType, but got " << args[2]->GetType()->TypeName();

    return GetNoneType();
}

REGISTER_OP("block.getval")
    .set_op_category("BlockOp")
    .set_description("Read a scalar value from a tile or tensor at offset")
    .add_argument("container", "Input tile (TileType) or tensor (TensorType)")
    .add_argument("offset", "Integer element offset or tuple of integer coordinates")
    .set_attr<bool>("preserve_dtype")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceGetValType(args, kwargs);
    });

REGISTER_OP("block.setval")
    .set_op_category("BlockOp")
    .set_description("Write a scalar value to a tile or tensor at offset")
    .add_argument("container", "Input tile (TileType) or tensor (TensorType)")
    .add_argument("offset", "Integer element offset or tuple of integer coordinates")
    .add_argument("value", "Scalar value to write (ScalarType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceSetValType(args, kwargs);
    });

TypePtr DeduceArrayCreateType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.empty())
        << "array.create takes no positional arguments, but got " << args.size();
    const int64_t size = GetOpKwarg<int64_t>(kwargs, "size");
    PRO_IR_CHECK(ExternalError::INVALID_SHAPE, size > 0)
        << "array.create size must be a positive compile-time integer, got " << size;
    const DataType dtype = GetOpKwarg<DataType>(kwargs, "dtype");
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, !dtype.IsStorageOnly() && dtype.ToCTypeString() != IR_KW_TYPE_UNKNOWN)
        << "array.create dtype " << dtype.ToString() << " is not a supported scalar dtype";
    return std::make_shared<ArrayType>(std::make_shared<ScalarType>(dtype), size);
}

void CheckArrayAccessOperands(const std::vector<ExprPtr>& args, const std::string& opName, ArrayTypePtr* arrayType)
{
    for (const auto& arg : args) {
        PRO_IR_CHECK(npu::tile_fwk::InternalError::COMMON_INNER_ERROR, arg) << opName << ": null argument";
    }
    *arrayType = As<ArrayType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, *arrayType != nullptr)
        << opName << " requires an ArrayType base, got " << args[0]->GetType()->TypeName();
    const TypePtr& elementType = (*arrayType)->type_;
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, elementType != nullptr && As<ScalarType>(elementType) != nullptr)
        << opName << " requires an array of scalars, got element type "
        << (elementType != nullptr ? elementType->TypeName() : "null");
    auto indexType = As<ScalarType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, indexType != nullptr && indexType->dtype_.IsInt())
        << opName << " index must be an integer scalar, got " << args[1]->GetType()->TypeName();
    if (auto index = As<ConstInt>(args[1])) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, index->value_ >= 0 && index->value_ < (*arrayType)->length_)
            << opName << " constant index " << index->value_ << " is out of bounds for " << (*arrayType)->length_
            << " elements";
    }
}

TypePtr DeduceArrayLoadType(const std::vector<ExprPtr>& args,
                            [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == NUM_VALUE_2)
        << "array.load requires (array, index), but got " << args.size() << " arguments";
    ArrayTypePtr arrayType;
    CheckArrayAccessOperands(args, "array.load", &arrayType);
    return arrayType->type_;
}

TypePtr DeduceArrayStoreType(const std::vector<ExprPtr>& args,
                             [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == NUM_VALUE_3)
        << "array.store requires (array, index, value), but got " << args.size() << " arguments";
    ArrayTypePtr arrayType;
    CheckArrayAccessOperands(args, "array.store", &arrayType);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<ScalarType>(args[2]->GetType()) != nullptr)
        << "array.store value must be a scalar, got " << args[2]->GetType()->TypeName();
    return GetNoneType();
}

REGISTER_OP("array.create")
    .set_op_category("BlockOp")
    .set_description("Declare an uninitialized fixed-length local array. Result type is "
                     "ArrayType(ScalarType(dtype), size); must be let-bound to a Var by the producer.")
    .no_argument()
    .set_attr<DataType>("dtype")
    .set_attr<int>("size")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceArrayCreateType(args, kwargs);
    });

REGISTER_OP("array.load")
    .set_op_category("BlockOp")
    .set_description("Read one element of an ArrayType as a scalar of its element type")
    .add_argument("array", "Array value (ArrayType)")
    .add_argument("index", "Integer element index")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceArrayLoadType(args, kwargs);
    });

REGISTER_OP("array.store")
    .set_op_category("BlockOp")
    .set_description("Write one element of an ArrayType. Returns NoneType and is emitted as an AssignStmt "
                     "with no targets.")
    .add_argument("array", "Array value (ArrayType)")
    .add_argument("index", "Integer element index")
    .add_argument("value", "Scalar value to write")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceArrayStoreType(args, kwargs);
    });

} // namespace ir
} // namespace pypto
