/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/bounds/tile_bounds_check.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "backend/common/backend_utils.h"
#include "core/common.h"
#include "interface/utils/string_utils.h"
#include "ir/kind_traits.h"
#include "ir/memory_space.h"
#include "ir/memref.h"
#include "ir/op_attr_types.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto::sanitizer::checks::tile_bounds {

using ir::collectors::Int64Const;
using ir::collectors::IsConvTile;
using ir::collectors::RuntimeTileAddr;
using ir::collectors::TileDim;
using ir::collectors::TileDims;

namespace {

constexpr size_t kTileSliceMetadataFieldCount = 7;   // Layout, inner shape and address metadata
constexpr size_t kTileAddressMetadataFieldCount = 4; // Address, physical shape and dtype bits

// TensorLayout code (ir/op_attr_types.h) and fractal inner block of a tile type
struct TileLayoutDesc {
    ir::Layout layout = ir::Layout::ND;
    int64_t innerRows = 0;
    int64_t innerCols = 0;
};

// Mirrors the frontend slice contract: fractal 1024 uses (16, 16); otherwise NZ/ZN use 256/bits
TileLayoutDesc TileLayoutInfo(const ir::TypePtr& type)
{
    constexpr uint64_t kAccFractalBytes = 1024;
    TileLayoutDesc desc;
    auto tileType = ir::As<ir::TileType>(type);
    if (tileType == nullptr || !tileType->hardwareInfo_.has_value()) {
        return desc;
    }
    const auto& hw = *tileType->hardwareInfo_;
    desc.layout = backend::cce::GetTileTensorLayout(hw).value_or(ir::Layout::ND);
    if (desc.layout != ir::Layout::NZ && desc.layout != ir::Layout::ZN) {
        return desc;
    }
    desc.innerRows = NUM_VALUE_16;
    desc.innerCols = NUM_VALUE_16;
    const int64_t bits = static_cast<int64_t>(tileType->dtype_.GetBit());
    if (hw.fractal != kAccFractalBytes && bits > 0) {
        const int64_t innerSpan = 256 / bits;
        if (desc.layout == ir::Layout::NZ) {
            desc.innerCols = innerSpan;
        } else {
            desc.innerRows = innerSpan;
        }
    }
    return desc;
}

ir::StmtPtr CollectTileAccessFor(CollectorContext& ctx, const ir::ExprPtr& tile, const ir::ExprPtr& offRow,
                                 const ir::ExprPtr& offCol, const ir::ExprPtr& winRow, const ir::ExprPtr& winCol,
                                 const ir::CallPtr& call)
{
    // Dims come from the access-site tile type, the runtime truth of the transfer
    auto [dim0, dim1] = TileDims(tile);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, dim0 >= 0)
        << (call->name_ == "block.set_validshape" ? "sanitizer: set_validshape target must be a Tile" :
                                                    "sanitizer: tile operand must be a Tile");
    std::vector<ir::ExprPtr> fields;
    fields.push_back(Int64Const(dim0));
    fields.push_back(Int64Const(dim1));
    fields.push_back(offRow);
    fields.push_back(offCol);
    fields.push_back(winRow);
    fields.push_back(winCol);
    fields.insert(fields.end(), kTileSliceMetadataFieldCount, Int64Const(-1));
    return ctx.LogFields<ir::TileAccessRecord>(call, std::move(fields));
}

ir::StmtPtr CollectTileAccess(CollectorContext& ctx, const ir::CallPtr& call, uint32_t tileArgIdx,
                              const ir::ExprPtr& offRow, const ir::ExprPtr& offCol, const ir::ExprPtr& winRow,
                              const ir::ExprPtr& winCol)
{
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, tileArgIdx < call->args_.size())
        << "sanitizer: missing tile operand at " << tileArgIdx;
    return CollectTileAccessFor(ctx, call->args_[tileArgIdx], offRow, offCol, winRow, winCol, call);
}

} // namespace

ir::StmtPtr Detection::CollectMove(CollectorContext& ctx, const ir::CallPtr& call)
{
    // move (TEXTRACT): the offset is the SOURCE extraction start, the window the DESTINATION's valid shape
    ir::ExprPtr srcOffRow = Int64Const(0);
    ir::ExprPtr srcOffCol = Int64Const(0);
    for (size_t i = 2; i < call->args_.size(); ++i) {
        if (auto offTuple = ir::As<ir::MakeTuple>(call->args_[i])) {
            if (!offTuple->elements_.empty()) {
                srcOffRow = offTuple->elements_[0];
            }
            if (offTuple->elements_.size() > 1) {
                srcOffCol = offTuple->elements_[1];
            }
            break;
        }
    }
    ir::ExprPtr winRow = TileDim(call->args_[0], 0);
    ir::ExprPtr winCol = TileDim(call->args_[0], 1);
    auto dst = CollectTileAccess(ctx, call, 0, Int64Const(0), Int64Const(0), winRow, winCol);
    if (IsConvTile(call->args_[1])) {
        // TEXTRACT offsets address the folded weight matrix in (K, N) coordinates
        return dst;
    }
    auto src = CollectTileAccess(ctx, call, 1, srcOffRow, srcOffCol, winRow, winCol);
    return ir::SeqStmts::Flatten({src, dst}, call->span_);
}

// move_many has no per-pair offset; every pair copies the destination element's runtime window
ir::StmtPtr Detection::CollectMoveMany(CollectorContext& ctx, const ir::CallPtr& call)
{
    auto dstTuple = ir::As<ir::MakeTuple>(call->args_[0]);
    auto srcTuple = ir::As<ir::MakeTuple>(call->args_[1]);
    PRO_PASS_INTERNAL_CHECK(
        npu::tile_fwk::InternalError::PASS_INNER_ERROR,
        dstTuple != nullptr && srcTuple != nullptr && dstTuple->elements_.size() == srcTuple->elements_.size())
        << "sanitizer: block.move_many expects two equal-length tuples";
    std::vector<ir::StmtPtr> records;
    for (size_t i = 0; i < dstTuple->elements_.size(); ++i) {
        const auto& dst = dstTuple->elements_[i];
        const auto& src = srcTuple->elements_[i];
        ir::ExprPtr winRow = TileDim(dst, 0);
        ir::ExprPtr winCol = TileDim(dst, 1);
        records.push_back(CollectTileAccessFor(ctx, src, Int64Const(0), Int64Const(0), winRow, winCol, call));
        records.push_back(CollectTileAccessFor(ctx, dst, Int64Const(0), Int64Const(0), winRow, winCol, call));
    }
    return ir::SeqStmts::Flatten(std::move(records), call->span_);
}

ir::StmtPtr Detection::CollectInsert(CollectorContext& ctx, const ir::CallPtr& call)
{
    // insert (TINSERT): the offset is the DESTINATION write start, the window the SOURCE's valid shape
    ir::ExprPtr winRow = TileDim(call->args_[1], 0);
    ir::ExprPtr winCol = TileDim(call->args_[1], 1);
    auto src = CollectTileAccess(ctx, call, 1, Int64Const(0), Int64Const(0), winRow, winCol);
    auto dst = CollectTileAccess(ctx, call, 0, call->args_[2], call->args_[3], winRow, winCol);
    return ir::SeqStmts::Flatten({src, dst}, call->span_);
}

// set_validshape window against the declared dims; the replay judges constant windows too
ir::StmtPtr Detection::CollectValidShape(CollectorContext& ctx, const ir::CallPtr& call)
{
    if (call->args_.size() != 0x3) {
        return nullptr;
    }
    return CollectTileAccess(ctx, call, 0, Int64Const(0), Int64Const(0), call->args_[1], call->args_[2]);
}

// block.subview slice record: UB/L1/L0C; the scalar-offset VF form has no window and is skipped
ir::StmtPtr Detection::CollectSubview(CollectorContext& ctx, const ir::CallPtr& call)
{
    auto tileType = ir::As<ir::TileType>(call->args_[0]->GetType());
    if (tileType == nullptr || !tileType->memref_.has_value() || *tileType->memref_ == nullptr)
        return nullptr;
    const auto space = (*tileType->memref_)->GetMemorySpace();
    if (space != ir::MemorySpace::Vec && space != ir::MemorySpace::Mat && space != ir::MemorySpace::Acc)
        return nullptr;
    auto offTuple = ir::As<ir::MakeTuple>(call->args_[1]);
    auto winTuple = ir::As<ir::MakeTuple>(call->args_[2]);
    if (offTuple == nullptr || winTuple == nullptr)
        return nullptr;
    // Record the parent's runtime valid_shape as the window bound for replay
    const auto layoutDesc = TileLayoutInfo(call->args_[0]->GetType());
    std::vector<ir::ExprPtr> fields;
    fields.push_back(TileDim(call->args_[0], 0));
    fields.push_back(TileDim(call->args_[0], 1));
    fields.push_back(offTuple->elements_[0]);
    fields.push_back(offTuple->elements_[1]);
    fields.push_back(winTuple->elements_[0]);
    fields.push_back(winTuple->elements_[1]);
    fields.push_back(Int64Const(static_cast<int64_t>(layoutDesc.layout)));
    fields.push_back(Int64Const(layoutDesc.innerRows));
    fields.push_back(Int64Const(layoutDesc.innerCols));
    if (layoutDesc.layout == ir::Layout::ND || layoutDesc.layout == ir::Layout::DN) {
        fields.push_back(RuntimeTileAddr(call->args_[0]));
        fields.push_back(tileType->shape_[0]);
        fields.push_back(tileType->shape_[1]);
        fields.push_back(Int64Const(tileType->dtype_.GetBit()));
    } else {
        fields.insert(fields.end(), kTileAddressMetadataFieldCount, Int64Const(-1));
    }
    return ctx.LogFields<ir::TileAccessRecord>(call, std::move(fields));
}

namespace {

// The bit address of a slice can contain the product of three signed 32-bit fields
std::string BitAddressText(__int128_t address)
{
    if (address >= INT64_MIN && address <= INT64_MAX) {
        return std::to_string(static_cast<int64_t>(address));
    }
    std::string digits;
    for (auto value = address < 0 ? -address : address; value > 0; value /= 10) {
        digits += static_cast<char>('0' + value % 10);
    }
    if (address < 0) {
        digits += '-';
    }
    std::reverse(digits.begin(), digits.end());
    return digits;
}

// Nullopt when the slice start is aligned or the layout has no alignment contract
std::optional<Finding> SliceUnalignedIssue(const StampedRecord<ir::TileAccessRecord>& stamped, const ReplayContext& ctx)
{
    const auto& rec = stamped.record;
    const int32_t layout = rec.layout_kind;
    std::string detail;
    std::string hint;
    std::vector<std::string> identity;
    if (layout == static_cast<int32_t>(ir::Layout::ND) || layout == static_cast<int32_t>(ir::Layout::DN)) {
        if (rec.base_addr == -1) {
            return std::nullopt;
        }
        // Match ConvertPtoTileType: a single-column Tile uses column-major storage
        const bool row_major = layout == static_cast<int32_t>(ir::Layout::ND) && rec.shape_col != 1;
        const int64_t row_stride = row_major ? rec.shape_col : 1;
        const int64_t col_stride = row_major ? 1 : rec.shape_row;
        const int64_t offset = rec.off_row * row_stride + rec.off_col * col_stride;
        const __int128_t start_bits = static_cast<int64_t>(rec.base_addr) * 8 +
                                      static_cast<__int128_t>(offset) * rec.dtype_bits;
        if (start_bits % 256 == 0) {
            return std::nullopt;
        }
        const std::string address = BitAddressText(start_bits);
        detail = Format("bit address {} is not 32-byte (256-bit) aligned", address);
        hint = "Align the slice start address to 32 bytes, including sub-byte element offsets";
        identity = {Key(rec.off_row), Key(rec.off_col), address};
    } else if (layout == static_cast<int32_t>(ir::Layout::NZ) || layout == static_cast<int32_t>(ir::Layout::ZN)) {
        // Preserve the frontend's slice contract, with transposed axes for ZN
        if (rec.inner_rows <= 0 || rec.inner_cols <= 0) {
            return std::nullopt;
        }
        if (rec.off_row % rec.inner_rows == 0 && rec.off_col % rec.inner_cols == 0) {
            return std::nullopt;
        }
        detail = Format("is unaligned to the {} fractal inner block", PyList({rec.inner_rows, rec.inner_cols}));
        hint = "Start fractal slices at multiples of the inner block, as the static slice contract requires";
        identity = {Key(rec.off_row), Key(rec.off_col), Key(rec.inner_rows), Key(rec.inner_cols)};
    } else {
        return std::nullopt;
    }
    std::vector<std::string> key{Key(stamped.region), Key(layout)};
    key.insert(key.end(), identity.begin(), identity.end());
    return ctx.MakeFinding(
        stamped.line, "TILE_SLICE_UNALIGNED",
        Format("Tile {} slice start {} {}", LayoutName(layout), PyList({rec.off_row, rec.off_col}), detail), hint,
        GroupKey(key));
}

} // namespace

// A bound of -1 is unknown; zero is a real empty dimension
std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& rec = stamped.record;
        const bool is_slice = rec.layout_kind != -1;
        if (is_slice) {
            const std::optional<Finding> unaligned = SliceUnalignedIssue(stamped, ctx);
            if (unaligned.has_value()) {
                findings.push_back(*unaligned);
                continue;
            }
        }
        std::vector<std::string> violations;
        const int64_t offsets[] = {rec.off_row, rec.off_col};
        const int64_t windows[] = {rec.acc_row, rec.acc_col};
        const int64_t bounds[] = {rec.dim_row, rec.dim_col};
        for (int32_t axis = 0; axis < 2; ++axis) {
            const int64_t offset = offsets[axis];
            const int64_t window = windows[axis];
            const int64_t bound = bounds[axis];
            if (offset < 0) {
                violations.push_back(Format("dim{}: negative offset {}", axis, offset));
            }
            if (is_slice && bound != -1 && offset > bound) {
                violations.push_back(
                    Format("dim{}: slice start {} exceeds parent valid_shape {}", axis, offset, bound));
            } else if (window < 0) {
                violations.push_back(Format("dim{}: negative window size {}", axis, window));
            } else if (bound != -1 && offset + window > bound) {
                const int64_t end = offset + window;
                violations.push_back(Format("dim{}: offset {} + valid_shape {} = {} > {} (over by {})", axis, offset,
                                            window, end, bound, end - bound));
            }
        }
        if (violations.empty()) {
            continue;
        }
        const auto window = PyList({rec.acc_row, rec.acc_col});
        const auto start = PyList({rec.off_row, rec.off_col});
        const auto shape = PyList({rec.dim_row, rec.dim_col});
        std::string message;
        std::string hint;
        if (is_slice) {
            message = Format(
                "Tile slice window {} at offsets {} is invalid for the parent Tile's runtime valid_shape {}", window,
                start, shape);
            hint = "Keep the slice within the parent Tile's runtime valid_shape";
        } else {
            const bool negative = std::min(rec.acc_row, rec.acc_col) < 0;
            message = Format("offsets {} + valid_shape {} {} tile shape {}", start, window,
                             negative ? "are invalid for" : "exceed", shape);
            hint = "Keep the tile's valid shape within the declared TileType dims";
        }
        findings.push_back(
            ctx.MakeFinding(stamped.line, "TILE_OUT_OF_BOUNDS",
                            Format("{} — {}", message, npu::tile_fwk::StringUtils::Join(violations, "; ")), hint,
                            GroupKey({Key(stamped.region), Key(rec.off_row), Key(rec.off_col), Key(rec.acc_row),
                                      Key(rec.acc_col), Key(rec.dim_row), Key(rec.dim_col)})));
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::tile_bounds
