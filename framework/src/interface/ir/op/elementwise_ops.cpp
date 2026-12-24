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
 * @file elementwise_ops.cpp
 * \brief Elementwise, broadcast, layout, and conversion operations.
 */

#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "ir/kind_traits.h"
#include "ir/memory_space.h"
#include "ir/op/op_common.h"
#include "ir/op_registry.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

// ---------------------------------------------------------------------------
// Shared type deduction helpers
// ---------------------------------------------------------------------------

// Validate that args[idx] is ScalarType.
static void CheckScalarArg([[maybe_unused]] const std::vector<ExprPtr>& args, size_t idx, const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<ScalarType>(args[idx]->GetType()))
        << "The operator " << opName << " requires argument " << idx << " to be ScalarType, but got "
        << args[idx]->GetType()->TypeName();
}

// The elementwise families execute on the vector pipe over UB tiles: the ISA
// pins their tiles to TileType::Vec (implementation checks of TADDS/TABS/
// TRELU/TMAX/TCMP/TAXPY/TTRANS; no elementwise compute op accepts Mat), so
// every tile argument below is validated one by one with CheckTileArg and a
// Vec space list. TEXPANDS is the documented exception and passes a Vec-or-Mat
// space list instead.
static TypePtr DeduceBlockOutBinaryTile([[maybe_unused]] const std::vector<ExprPtr>& args,
                                        [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                        const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << opName << " requires 3 arguments (out, lhs, rhs)";
    CheckTileArg(args, 0, opName, {MemorySpace::Vec});
    CheckTileArg(args, 1, opName, {MemorySpace::Vec}); // NOLINT: lhs index
    CheckTileArg(args, 2, opName, {MemorySpace::Vec}); // NOLINT: rhs index
    return DeduceBlockOutType(args, kwargs, opName, 0x3);
}

// Type deduction for (out:TileType, TileType, ScalarType) -> NoneType.
static TypePtr DeduceBlockOutBinaryScalar([[maybe_unused]] const std::vector<ExprPtr>& args,
                                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                          const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << opName << " requires 3 arguments (out, tile, scalar)";
    CheckTileArg(args, 0, opName, {MemorySpace::Vec});
    CheckTileArg(args, 1, opName, {MemorySpace::Vec}); // NOLINT: lhs index
    CheckScalarArg(args, 2, opName);                   // NOLINT: rhs index
    return DeduceBlockOutType(args, kwargs, opName, 0x3);
}

// Type deduction for (out:TileType, TileType) -> NoneType  (unary).
static TypePtr DeduceBlockOutUnary([[maybe_unused]] const std::vector<ExprPtr>& args,
                                   [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                   const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x2) << opName << " requires 2 arguments (out, src)";
    CheckTileArg(args, 0, opName, {MemorySpace::Vec});
    CheckTileArg(args, 1, opName, {MemorySpace::Vec});
    return DeduceBlockOutType(args, kwargs, opName, 0x2);
}

// ---------------------------------------------------------------------------
// Tile x Tile binary operations
// ---------------------------------------------------------------------------

#define REGISTER_BLOCK_OUT_BINARY_TILE(name)                                                              \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output element-wise " #name ": out = lhs " #name " rhs")         \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("lhs", "Left tile (TileType)")                                                      \
        .add_argument("rhs", "Right tile (TileType)")                                                     \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutBinaryTile(args, kwargs, "block." #name);                                \
        })

// div is the only tile-tile binary op backed by a precision-selectable instruction
// (TDIV takes a DivAlgorithm template parameter).
#define REGISTER_BLOCK_OUT_BINARY_TILE_ALGO(name)                                                         \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output element-wise " #name ": out = lhs " #name " rhs")         \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("lhs", "Left tile (TileType)")                                                      \
        .add_argument("rhs", "Right tile (TileType)")                                                     \
        .set_attr<int>("algo")                                                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutBinaryTile(args, kwargs, "block." #name);                                \
        })

REGISTER_BLOCK_OUT_BINARY_TILE(add);
REGISTER_BLOCK_OUT_BINARY_TILE(sub);
REGISTER_BLOCK_OUT_BINARY_TILE(mul);
REGISTER_BLOCK_OUT_BINARY_TILE_ALGO(div);
REGISTER_BLOCK_OUT_BINARY_TILE(rem);
REGISTER_BLOCK_OUT_BINARY_TILE(maximum);
REGISTER_BLOCK_OUT_BINARY_TILE(minimum);

// Bitwise tile-tile ops (integer only; validated at the Python layer).
REGISTER_BLOCK_OUT_BINARY_TILE(and);
REGISTER_BLOCK_OUT_BINARY_TILE(or);
REGISTER_BLOCK_OUT_BINARY_TILE(shl);
REGISTER_BLOCK_OUT_BINARY_TILE(shr);
REGISTER_BLOCK_OUT_BINARY_TILE(add_relu);
REGISTER_BLOCK_OUT_BINARY_TILE(sub_relu);
REGISTER_BLOCK_OUT_BINARY_TILE(mul_add_dst);
REGISTER_BLOCK_OUT_BINARY_TILE(fused_mul_add);
REGISTER_BLOCK_OUT_BINARY_TILE(fused_mul_add_relu);
REGISTER_BLOCK_OUT_BINARY_TILE(partadd);
REGISTER_BLOCK_OUT_BINARY_TILE(partmax);
REGISTER_BLOCK_OUT_BINARY_TILE(partmin);
REGISTER_BLOCK_OUT_BINARY_TILE(partmul);

#undef REGISTER_BLOCK_OUT_BINARY_TILE_ALGO
#undef REGISTER_BLOCK_OUT_BINARY_TILE

// block.add_relu_cast: (out, lhs_tile, rhs_tile) -> NoneType; carries target_type, mode and satmode attrs.
REGISTER_OP("block.add_relu_cast")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output add-relu-cast: out = cast(max(0, lhs + rhs), target_dtype, rounding_mode[, "
                     "saturation_mode])")
    .add_argument("out", "Pre-allocated output tile with target dtype (TileType)")
    .add_argument("lhs", "Left tile (TileType)")
    .add_argument("rhs", "Right tile (TileType)")
    .set_attr<DataType>("target_type")
    .set_attr<int>("mode")
    .set_attr<int>("satmode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutBinaryTile(args, kwargs, "block.add_relu_cast");
    });

// block.sub_relu_cast: (out, lhs_tile, rhs_tile) -> NoneType; carries target_type, mode and satmode attrs.
REGISTER_OP("block.sub_relu_cast")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output sub-relu-cast: out = cast(max(0, lhs - rhs), target_dtype, rounding_mode[, "
                     "saturation_mode])")
    .add_argument("out", "Pre-allocated output tile with target dtype (TileType)")
    .add_argument("lhs", "Left tile (TileType)")
    .add_argument("rhs", "Right tile (TileType)")
    .set_attr<DataType>("target_type")
    .set_attr<int>("mode")
    .set_attr<int>("satmode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutBinaryTile(args, kwargs, "block.sub_relu_cast");
    });

// block.mul_cast: (out, lhs_tile, rhs_tile) -> NoneType; carries target_type, mode and satmode attrs.
REGISTER_OP("block.mul_cast")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output mul-cast: out = cast(lhs * rhs, target_dtype_dtype, rounding_mode[, saturation_mode])")
    .add_argument("out", "Pre-allocated output tile with target dtype (TileType)")
    .add_argument("lhs", "Left tile (TileType)")
    .add_argument("rhs", "Right tile (TileType)")
    .set_attr<DataType>("target_type")
    .set_attr<int>("mode")
    .set_attr<int>("satmode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutBinaryTile(args, kwargs, "block.mul_cast");
    });

// ---------------------------------------------------------------------------
// Tile x Scalar binary operations
// ---------------------------------------------------------------------------

#define REGISTER_BLOCK_OUT_BINARY_SCALAR(name)                                                            \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output tile-scalar " #name ": out = tile " #name " scalar")      \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("tile", "Input tile (TileType)")                                                    \
        .add_argument("scalar", "Scalar operand (ScalarType)")                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutBinaryScalar(args, kwargs, "block." #name);                              \
        })

// divs is the only tile-scalar binary op backed by a precision-selectable
// instruction (TDIVS takes a DivAlgorithm template parameter).
#define REGISTER_BLOCK_OUT_BINARY_SCALAR_ALGO(name)                                                       \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output tile-scalar " #name ": out = tile " #name " scalar")      \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("tile", "Input tile (TileType)")                                                    \
        .add_argument("scalar", "Scalar operand (ScalarType)")                                            \
        .set_attr<int>("algo")                                                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutBinaryScalar(args, kwargs, "block." #name);                              \
        })

REGISTER_BLOCK_OUT_BINARY_SCALAR(adds);
REGISTER_BLOCK_OUT_BINARY_SCALAR(subs);
REGISTER_BLOCK_OUT_BINARY_SCALAR(muls);
REGISTER_BLOCK_OUT_BINARY_SCALAR_ALGO(divs);
REGISTER_BLOCK_OUT_BINARY_SCALAR(rems);
REGISTER_BLOCK_OUT_BINARY_SCALAR(ands);
REGISTER_BLOCK_OUT_BINARY_SCALAR(ors);
REGISTER_BLOCK_OUT_BINARY_SCALAR(shls);
REGISTER_BLOCK_OUT_BINARY_SCALAR(shrs);
REGISTER_BLOCK_OUT_BINARY_SCALAR(maxs);
REGISTER_BLOCK_OUT_BINARY_SCALAR(mins);
REGISTER_BLOCK_OUT_BINARY_SCALAR(axpy);

#undef REGISTER_BLOCK_OUT_BINARY_SCALAR_ALGO
#undef REGISTER_BLOCK_OUT_BINARY_SCALAR

// ---------------------------------------------------------------------------
// Unary operations
// ---------------------------------------------------------------------------

#define REGISTER_BLOCK_OUT_UNARY(name)                                                                    \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output unary " #name ": out = " #name "(src)")                   \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("src", "Input tile (TileType)")                                                     \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutUnary(args, kwargs, "block." #name);                                     \
        })

// Unary math ops whose pto-isa instruction takes a precision-algorithm template
// parameter (ExpAlgorithm/LogAlgorithm/SqrtAlgorithm/RsqrtAlgorithm/RecipAlgorithm)
// carry an optional "algo" attr; the other unary ops keep the plain 2-arg form so a
// precision request cannot be silently dropped.
#define REGISTER_BLOCK_OUT_UNARY_ALGO(name)                                                               \
    REGISTER_OP("block." #name)                                                                           \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output unary " #name ": out = " #name "(src)")                   \
        .add_argument("out", "Pre-allocated output tile (TileType)")                                      \
        .add_argument("src", "Input tile (TileType)")                                                     \
        .set_attr<int>("algo")                                                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutUnary(args, kwargs, "block." #name);                                     \
        })

REGISTER_BLOCK_OUT_UNARY(neg);
REGISTER_BLOCK_OUT_UNARY_ALGO(exp);
REGISTER_BLOCK_OUT_UNARY_ALGO(sqrt);
REGISTER_BLOCK_OUT_UNARY_ALGO(rsqrt);
REGISTER_BLOCK_OUT_UNARY_ALGO(recip);
REGISTER_BLOCK_OUT_UNARY_ALGO(log);
REGISTER_BLOCK_OUT_UNARY(abs);
REGISTER_BLOCK_OUT_UNARY(relu);
REGISTER_BLOCK_OUT_UNARY(not );

#undef REGISTER_BLOCK_OUT_UNARY_ALGO
#undef REGISTER_BLOCK_OUT_UNARY

// block.cast: (out, src_tile) -> NoneType; carries target_type, mode and satmode attrs.
REGISTER_OP("block.cast")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output type-cast: out = cast(src, target_dtype, rounding_mode[, saturation_mode])")
    .add_argument("out", "Pre-allocated output tile with target dtype (TileType)")
    .add_argument("src", "Input tile (TileType)")
    .set_attr<DataType>("target_type")
    .set_attr<int>("mode")
    .set_attr<int>("satmode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutUnary(args, kwargs, "block.cast");
    });

// ---------------------------------------------------------------------------
// Ternary / multi-input operations
// ---------------------------------------------------------------------------

// XOR with tmp buffer (out, tile, tile, tmp): 4 args.
REGISTER_OP("block.xor")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output bitwise XOR: out = lhs ^ rhs (integer tiles; tmp is scratch buffer)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("lhs", "Left tile (TileType)")
    .add_argument("rhs", "Right tile (TileType)")
    .add_argument("tmp", "Scratch tile required by hardware (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x4)
            << "The operator block.xor requires 4 arguments (out, lhs, rhs, tmp)";
        CheckTileArg(args, 0, "block.xor", {MemorySpace::Vec});
        CheckTileArg(args, 1, "block.xor", {MemorySpace::Vec});
        CheckTileArg(args, 2, "block.xor", {MemorySpace::Vec});
        CheckTileArg(args, 3, "block.xor", {MemorySpace::Vec});
        return DeduceBlockOutType(args, kwargs, "block.xor", 4);
    });

// XOR-scalar with tmp buffer (out, tile, scalar, tmp): 4 args.
REGISTER_OP("block.xors")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output bitwise XOR with scalar: out = lhs ^ scalar (integer tiles)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("lhs", "Input tile (TileType)")
    .add_argument("scalar", "Scalar operand (ScalarType)")
    .add_argument("tmp", "Scratch tile required by hardware (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x4)
            << "The operator block.xors requires 4 arguments (out, lhs, scalar, tmp)";
        CheckTileArg(args, 0, "block.xors", {MemorySpace::Vec});
        CheckTileArg(args, 1, "block.xors", {MemorySpace::Vec});
        CheckTileArg(args, 3, "block.xors", {MemorySpace::Vec});
        return DeduceBlockOutType(args, kwargs, "block.xors", 4);
    });

// Selection (out, mask, lhs, rhs, tmp): 5 args.
REGISTER_OP("block.sel")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output per-element selection: out[i]=lhs[i] if mask[i] else rhs[i]; tmp is scratch buffer")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("mask", "Predicate mask tile (TileType)")
    .add_argument("lhs", "True-branch tile (TileType)")
    .add_argument("rhs", "False-branch tile (TileType)")
    .add_argument("tmp", "Scratch tile required by hardware (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x5)
            << "The operator block.sel requires 5 arguments (out, mask, lhs, rhs, tmp)";
        CheckTileArg(args, 0, "block.sel", {MemorySpace::Vec});
        CheckTileArg(args, 1, "block.sel", {MemorySpace::Vec});
        CheckTileArg(args, 2, "block.sel", {MemorySpace::Vec});
        CheckTileArg(args, 3, "block.sel", {MemorySpace::Vec});
        CheckTileArg(args, 4, "block.sel", {MemorySpace::Vec});
        return DeduceBlockOutType(args, kwargs, "block.sel", 5);
    });

// sels (out, mask, src, tmp, scalar): 5 args.
// pto-isa TSELS: out[i] = src[i] if mask_bit[i] else scalar.
REGISTER_OP("block.sels")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output mask selection between a source tile and a scalar: "
                     "out[i]=src[i] if mask[i] else scalar; tmp is scratch buffer")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("mask", "Predicate mask tile (TileType)")
    .add_argument("src", "Source tile selected where mask bit is 1 (TileType)")
    .add_argument("tmp", "Scratch tile required by hardware (TileType)")
    .add_argument("scalar", "Scalar value selected where mask bit is 0 (ScalarType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x5)
            << "The operator block.sels requires 5 arguments (out, mask, src, tmp, scalar)";
        CheckTileArg(args, 0, "block.sels", {MemorySpace::Vec});
        CheckTileArg(args, 1, "block.sels", {MemorySpace::Vec});
        CheckTileArg(args, 2, "block.sels", {MemorySpace::Vec});
        CheckTileArg(args, 3, "block.sels", {MemorySpace::Vec});
        return DeduceBlockOutType(args, kwargs, "block.sels", 5);
    });

// ---------------------------------------------------------------------------
// Comparison operations
// ---------------------------------------------------------------------------

REGISTER_OP("block.cmp")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output element-wise tile comparison: out = (lhs cmp_op rhs)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("lhs", "Left tile (TileType)")
    .add_argument("rhs", "Right tile (TileType)")
    .set_attr<int>("cmp_mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutBinaryTile(args, kwargs, "block.cmp");
    });

REGISTER_OP("block.cmps")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output element-wise tile-scalar comparison: out = (tile cmp_op scalar)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("tile", "Input tile (TileType)")
    .add_argument("scalar", "Scalar comparand (ScalarType)")
    .set_attr<int>("cmp_mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutBinaryScalar(args, kwargs, "block.cmps");
    });

// ---------------------------------------------------------------------------
// Scalar-to-tile broadcast
// ---------------------------------------------------------------------------

// TEXPANDS is the documented elementwise exception: the ISA accepts both Vec
// (UB) and Mat (L1) destinations on A2/A3 and 950 (TExpandS.hpp
// static_asserts), so it passes a Vec-or-Mat space list to CheckTileArg
// instead of the shared Vec-only one.
static TypePtr DeduceBlockOutExpands([[maybe_unused]] const std::vector<ExprPtr>& args,
                                     [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                     const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x2)
        << opName << " requires 2 arguments (out, scalar)";
    CheckTileArg(args, 0, opName, {MemorySpace::Vec, MemorySpace::Mat});
    return DeduceBlockOutType(args, kwargs, opName, 0x2);
}

REGISTER_OP("block.expands")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output scalar broadcast: fill out tile with scalar value (out[i,j] = scalar)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("scalar", "Fill value (ScalarType or constant)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutExpands(args, kwargs, "block.expands");
    });

// ---------------------------------------------------------------------------
// Layout operations
// ---------------------------------------------------------------------------

// block.reshape: (out, src_tile, shape_tuple) -> NoneType.
REGISTER_OP("block.reshape")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output reshape: reinterpret src tile layout into out's shape")
    .add_argument("out", "Pre-allocated output tile with target shape (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .add_argument("shape", "New shape dimensions (MakeTuple)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.reshape", 3);
    });

// block.transpose: (out, src_tile) -> NoneType; swaps the last two dimensions.
REGISTER_OP("block.transpose")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output transpose: swap the last two dimensions of src tile into out")
    .add_argument("out", "Pre-allocated output tile with transposed shape (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutUnary(args, kwargs, "block.transpose");
    });

// ---------------------------------------------------------------------------
// Quantize / Dequantize operations
// ---------------------------------------------------------------------------

// block.quant: (out, src, scale [, offset]) -> NoneType; mode kwarg ("sym" or "asym").
REGISTER_OP("block.quant")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output quantize: TQuant (FP32 -> INT8/UINT8)")
    .add_argument("out", "Pre-allocated output tile (TileType, INT8 or UINT8)")
    .add_argument("src", "Source tile (TileType, FP32)")
    .add_argument("scale", "Per-row scale tile (TileType, FP32)")
    .set_attr<int>("mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3 || args.size() == 4)
            << "block.quant requires 3 args (sym) or 4 args (asym), got " << args.size();
        auto outType = As<TileType>(args.front()->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, outType) << "block.quant: first argument (out) must be TileType";
        return GetNoneType();
    });

// block.dequant: (out, src, scale, offset) -> NoneType.
REGISTER_OP("block.dequant")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output dequantize: TDequant (INT8/INT16 -> FP32)")
    .add_argument("out", "Pre-allocated output tile (TileType, FP32)")
    .add_argument("src", "Source tile (TileType, INT8 or INT16)")
    .add_argument("scale", "Per-row scale tile (TileType, FP32)")
    .add_argument("offset", "Zero-point offset tile (TileType, FP32)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.dequant", 4);
    });

// ---------------------------------------------------------------------------
// Broadcast / expansion operations
// ---------------------------------------------------------------------------

// row_expand (out, src): unary broadcast.
REGISTER_OP("block.row_expand")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output row broadcast: out[i,j] = src[i,0] for all j")
    .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")
    .add_argument("src", "Source tile [M,1] (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.row_expand", 2);
    });

// col_expand (out, col_vec): unary broadcast.
REGISTER_OP("block.col_expand")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output column broadcast: out[i,j] = col_vec[0,j] for all i")
    .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")
    .add_argument("col_vec", "Source column vector [1,N] (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.col_expand", 2);
    });

// row_expand_* (out, tile, row_vec): binary broadcast-arithmetic.
#define REGISTER_BLOCK_OUT_ROW_EXPAND(opSuffix, description)                                              \
    REGISTER_OP("block.row_expand_" #opSuffix)                                                            \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output row broadcast " description)                              \
        .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")                                \
        .add_argument("tile", "Input tile [M,N] (TileType)")                                              \
        .add_argument("row_vec", "Row vector [M,1] (TileType)")                                           \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutType(args, kwargs, "block.row_expand_" #opSuffix, 3);                    \
        })

// row_expand_div is the only broadcast arithmetic op backed by a precision-selectable
// instruction (TROWEXPANDDIV takes a DivAlgorithm template parameter), so it carries an
// optional "algo" attr; the other suffixes keep the plain 3-arg form.
#define REGISTER_BLOCK_OUT_ROW_EXPAND_ALGO(opSuffix, description)                                         \
    REGISTER_OP("block.row_expand_" #opSuffix)                                                            \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output row broadcast " description)                              \
        .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")                                \
        .add_argument("tile", "Input tile [M,N] (TileType)")                                              \
        .add_argument("row_vec", "Row vector [M,1] (TileType)")                                           \
        .set_attr<int>("algo")                                                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutType(args, kwargs, "block.row_expand_" #opSuffix, 3);                    \
        })

REGISTER_BLOCK_OUT_ROW_EXPAND(add, "add: out = tile + broadcast(row_vec)");
REGISTER_BLOCK_OUT_ROW_EXPAND(sub, "sub: out = tile - broadcast(row_vec)");
REGISTER_BLOCK_OUT_ROW_EXPAND(mul, "mul: out = tile * broadcast(row_vec)");
REGISTER_BLOCK_OUT_ROW_EXPAND_ALGO(div, "div: out = tile / broadcast(row_vec)");
REGISTER_BLOCK_OUT_ROW_EXPAND(max, "max: out = max(tile, broadcast(row_vec))");
REGISTER_BLOCK_OUT_ROW_EXPAND(min, "min: out = min(tile, broadcast(row_vec))");
REGISTER_BLOCK_OUT_ROW_EXPAND(expdif, "expdif: out = exp(tile - broadcast(row_vec))");

#undef REGISTER_BLOCK_OUT_ROW_EXPAND_ALGO
#undef REGISTER_BLOCK_OUT_ROW_EXPAND

// row_expand_binop (out, tile, row_vec) + op_type kwarg: generic binary broadcast.
REGISTER_OP("block.row_expand_binop")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output row broadcast with parameterized binary op")
    .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")
    .add_argument("tile", "Input tile [M,N] (TileType)")
    .add_argument("row_vec", "Row vector [M,1] (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.row_expand_binop", 3);
    });

// col_expand_* (out, tile, col_vec): binary broadcast-arithmetic.
#define REGISTER_BLOCK_OUT_COL_EXPAND(opSuffix, description)                                              \
    REGISTER_OP("block.col_expand_" #opSuffix)                                                            \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output column broadcast " description)                           \
        .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")                                \
        .add_argument("tile", "Input tile [M,N] (TileType)")                                              \
        .add_argument("col_vec", "Column vector [1,N] (TileType)")                                        \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutType(args, kwargs, "block.col_expand_" #opSuffix, 3);                    \
        })

// col_expand_div mirrors row_expand_div: only the DivAlgorithm-selectable
// TCOLEXPANDDIV carries the optional "algo" attr.
#define REGISTER_BLOCK_OUT_COL_EXPAND_ALGO(opSuffix, description)                                         \
    REGISTER_OP("block.col_expand_" #opSuffix)                                                            \
        .set_op_category("BlockOp")                                                                       \
        .set_description("Block explicit-output column broadcast " description)                           \
        .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")                                \
        .add_argument("tile", "Input tile [M,N] (TileType)")                                              \
        .add_argument("col_vec", "Column vector [1,N] (TileType)")                                        \
        .set_attr<int>("algo")                                                                            \
        .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,                              \
                          [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) { \
            return DeduceBlockOutType(args, kwargs, "block.col_expand_" #opSuffix, 3);                    \
        })

REGISTER_BLOCK_OUT_COL_EXPAND(add, "add: out = tile + broadcast(col_vec)");
REGISTER_BLOCK_OUT_COL_EXPAND(mul, "mul: out = tile * broadcast(col_vec)");
REGISTER_BLOCK_OUT_COL_EXPAND_ALGO(div, "div: out = tile / broadcast(col_vec)");
REGISTER_BLOCK_OUT_COL_EXPAND(sub, "sub: out = tile - broadcast(col_vec)");
REGISTER_BLOCK_OUT_COL_EXPAND(max, "max: out = max(tile, broadcast(col_vec))");
REGISTER_BLOCK_OUT_COL_EXPAND(min, "min: out = min(tile, broadcast(col_vec))");
REGISTER_BLOCK_OUT_COL_EXPAND(expdif, "expdif: out = exp(tile - broadcast(col_vec))");

#undef REGISTER_BLOCK_OUT_COL_EXPAND_ALGO
#undef REGISTER_BLOCK_OUT_COL_EXPAND

// col_expand_binop (out, tile, col_vec) + op_type kwarg: generic binary broadcast.
REGISTER_OP("block.col_expand_binop")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output column broadcast with parameterized binary op")
    .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")
    .add_argument("tile", "Input tile [M,N] (TileType)")
    .add_argument("col_vec", "Column vector [1,N] (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.col_expand_binop", 3);
    });

#undef REGISTER_BLOCK_OUT_COL_EXPAND

} // namespace ir
} // namespace pypto
