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
 * @file vector_ops.cpp
 * \brief Vector indexing, sorting, and histogram operations.
 */

#include <any>
#include <string>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "ir/kind_traits.h"
#include "ir/op/op_common.h"
#include "ir/op_registry.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

// block.gather: Two forms:
//   Index form: (out, src_tile, indices_tile) or (out, src_tile, indices_tile, tmp) -> NoneType
//   Compare form: (out, src_tile, k_value_tile, cdst_tile, tmp_tile) + kwargs(cmp_mode, offset) -> NoneType
REGISTER_OP("block.gather")
    .set_op_category("BlockOp")
    .set_description(
        "Block explicit-output gather: index form (out[i] = src[indices[i]]) or compare form (indices where src > kth "
        "or src == kth)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .add_argument("indices_or_k_value", "Index tile (index form) or k-value tile (compare form) (TileType)")
    .add_argument("tmp_or_cdst", "Optional tmp tile (index form) or cdst tile (compare form) (TileType)")
    .add_argument("tmp", "Optional tmp tile for compare form (TileType)")
    .set_attr<int>("cmp_mode")
    .set_attr<int>("offset")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        // Index form: 3 or 4 args (out, src, indices) or (out, src, indices, tmp)
        if (args.size() == 3 || args.size() == 4) {
            bool hasCmpMode = false;
            for (const auto& [key, val] : kwargs) {
                (void)val;
                if (key == "cmp_mode")
                    hasCmpMode = true;
            }
            if (!hasCmpMode) {
                return DeduceBlockOutType(args, kwargs, "block.gather", args.size());
            }
        }
        // Compare form: 5 args (out, src, k_value, cdst, tmp) + cmp_mode + offset
        if (args.size() == 5) {
            return DeduceBlockOutType(args, kwargs, "block.gather", 5);
        }
        PRO_IR_THROW(std::runtime_error, ExternalError::INVALID_ARGUMENT)
            << "block.gather: expected index form (3-4 args) or compare form (5 args + cmp_mode)";
    });

// block.gatherb: (out, src_tile, offsets_tile) -> NoneType
REGISTER_OP("block.gatherb")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output gatherb: out[i] = src[byte_offsets[i]]")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .add_argument("offsets", "Byte offset tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.gatherb", 3);
    });

// block.gathermask: (out, src_tile) + kwargs(pattern_mode) -> NoneType
// Gathers elements where the corresponding bit in the pattern is 1.
REGISTER_OP("block.gathermask")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output gathermask: gather elements by built-in mask pattern (1-7)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("src", "Source tile (TileType, b16 or b32)")
    .set_attr<int>("pattern_mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.gathermask", 2);
    });

// block.scatter: (dst, src_tile, indices_tile) -> NoneType
// Semantics: dst[indices[i,j], j] = src[i, j]
REGISTER_OP("block.scatter")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output scatter: dst[indices[i,j], j] = src[i, j]")
    .add_argument("dst", "Pre-allocated destination tile (TileType)")
    .add_argument("src", "Source tile (TileType)")
    .add_argument("indices", "Index tile (TileType, INT32)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.scatter", 3);
    });

REGISTER_OP("block.fill_index")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output consecutive index fill: out[j] = start + j (calls TCI)")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("start", "Starting index value (ScalarType or constant)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockOutType(args, kwargs, "block.fill_index", 2);
    });

// ---------------------------------------------------------------------------
// sort32
// ---------------------------------------------------------------------------

REGISTER_OP("block.sort32")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output sort fixed-size 32-element blocks with index mapping. "
                     "Sorts each 32-element block and produces sorted values and permutation indices.")
    .add_argument("dst", "Output tile for sorted values (TileType)")
    .add_argument("src", "Input tile (TileType)")
    .add_argument("idx", "Input/output tile for permutation indices (TileType, UINT32)")
    .add_argument("tmp", "Optional scratch tile (TileType)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3 || args.size() == 4)
            << "block.sort32 requires 3 or 4 arguments (dst, src, idx[, tmp]), but got " << args.size();
        auto dstType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, dstType)
            << "block.sort32: dst must be TileType, but got " << args[0]->GetType()->TypeName();
        return GetNoneType();
    });

// ---------------------------------------------------------------------------
// mrgsort (format1): single tile, block-wise merge
// ---------------------------------------------------------------------------

REGISTER_OP("block.mrgsort")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output merge sort on sorted lists (format1). "
                     "Performs merge sort with specified block length.")
    .add_argument("dst", "Output tile (TileType)")
    .add_argument("src", "Input tile (TileType)")
    .set_attr<int>("block_len")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "block.mrgsort requires 2 arguments (dst, src) for format1, but got " << args.size();
        auto dstType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, dstType)
            << "block.mrgsort: dst must be TileType, but got " << args[0]->GetType()->TypeName();
        return GetNoneType();
    });

// ---------------------------------------------------------------------------
// mrgsort2 (format2): multi-list top-K merge (2, 3, or 4 sources)
// ---------------------------------------------------------------------------

REGISTER_OP("block.mrgsort2")
    .set_op_category("BlockOp")
    .set_description("Block explicit-output merge sort on multiple sorted lists (format2). "
                     "Merges 2, 3, or 4 pre-sorted source tiles into dst using tmp buffer.")
    .add_argument("dst", "Output tile (TileType)")
    .add_argument("src0", "First input tile (TileType)")
    .add_argument("tmp", "Temporary buffer tile (TileType, same shape as dst)")
    .add_argument("src1", "Second input tile (TileType)")
    .set_attr<bool>("exhausted")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() >= 4 && args.size() <= 6)
            << "block.mrgsort2 requires 4-6 arguments (dst, src0, tmp, src1, [src2, src3]), but got " << args.size();
        auto dstType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, dstType)
            << "block.mrgsort2: dst must be TileType, but got " << args[0]->GetType()->TypeName();
        return GetNoneType();
    });

REGISTER_OP("block.histogram")
    .set_op_category("BlockOp")
    .set_description("Radix sort histogram accumulation for 256-bin histograms. "
                     "Only supported on A5. Builds histogram for radix sort preprocessing.")
    .add_argument("dst", "Destination histogram tile (TileType, dtype=UINT32, cols=256)")
    .add_argument("src", "Source tile (TileType, dtype=UINT16 or UINT32)")
    .add_argument("idx", "Index tile for LSB filtering (TileType, dtype=UINT8)")
    .set_attr<bool>("is_msb")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3)
            << "block.histogram requires 3 arguments (dst, src, idx), but got " << args.size();
        auto dstType = As<TileType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, dstType)
            << "block.histogram: dst must be TileType, but got " << args[0]->GetType()->TypeName();
        return GetNoneType();
    });

} // namespace ir
} // namespace pypto
