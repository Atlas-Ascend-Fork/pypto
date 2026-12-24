/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/bounds/gm_bounds_check.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "backend/common/backend_utils.h"
#include "core/common.h"
#include "interface/utils/string_utils.h"
#include "ir/kind_traits.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"
#include "pypto_pro/error.h"
#include "pypto_pro/sanitizer/checks.h"

namespace pypto::sanitizer {

ir::ExprPtr GmLoadFields::MergedInner(const ir::CallPtr& call)
{
    if (!call->HasKwarg("nd_inner")) {
        return nullptr;
    }
    const int inner = call->GetKwarg<int>("nd_inner");
    ir::ExprPtr rows;
    if (inner == -1) {
        const auto indices = backend::cce::ResolveAccessArgIndices(call->name_);
        const auto tensor = ir::As<ir::TensorType>(call->args_[indices.tensorArgIdx]->GetType());
        const auto axes = call->GetKwarg<std::vector<int>>("tile_dims");
        rows = tensor->shape_[axes[1]];
    } else {
        rows = ir::collectors::Int64Const(inner);
    }
    // TLOAD caps the middle extent before narrowing it to the 16-bit Tile row count
    return MakeMin(rows, ir::collectors::Int64Const(0xffff), call->span_);
}

} // namespace pypto::sanitizer

namespace pypto::sanitizer::checks::gm_bounds {

using ir::collectors::AppendPaddedDims;
using ir::collectors::Int64Const;
using ir::collectors::IsConvTile;
using ir::collectors::ShapeProduct;
using ir::collectors::TileDim;

ir::StmtPtr Detection::Collect(CollectorContext& ctx, const ir::CallPtr& call)
{
    // Operand positions follow the shared access-op contract; the offsets are always a MakeTuple
    auto indices = backend::cce::ResolveAccessArgIndices(call->name_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            indices.tensorArgIdx >= 0 && indices.tileArgIdx >= 0 && indices.offsetsArgIdx >= 0)
        << "sanitizer: no access-arg contract for op " << call->name_;
    ir::ExprPtr tensor = call->args_[indices.tensorArgIdx];
    ir::ExprPtr tile = call->args_[indices.tileArgIdx];
    auto tensorType = ir::As<ir::TensorType>(tensor->GetType());
    if (IsConvTile(tile) || (call->name_ == "block.store" && backend::cce::IsConvTensorType(tensorType))) {
        // The GM window of a convolution transfer depends on its layout
        return nullptr;
    }
    auto offTuple = ir::As<ir::MakeTuple>(call->args_[indices.offsetsArgIdx]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, offTuple != nullptr)
        << "sanitizer: " << call->name_ << " offsets must be a MakeTuple";

    // Fields: ndim, off[5], shape[5], acc_row, acc_col, win_ax0, win_ax1; dynamic dims travel as expressions
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, tensorType != nullptr)
        << "sanitizer: " << call->name_ << " tensor operand must be a Tensor";
    uint32_t ndim = std::min<uint32_t>(static_cast<uint32_t>(offTuple->elements_.size()), ir::kSanitizerMaxTensorDims);
    std::vector<ir::ExprPtr> fields;
    fields.push_back(Int64Const(ndim));
    AppendPaddedDims(fields, offTuple->elements_);
    // Shape dims aligned with the offsets; dynamic dims travel as expressions
    uint32_t rank = std::min<uint32_t>(static_cast<uint32_t>(tensorType->shape_.size()), ir::kSanitizerMaxTensorDims);
    for (uint32_t i = 0; i < ir::kSanitizerMaxTensorDims; ++i) {
        uint32_t dim = (rank <= ndim) ? i : (ndim - rank) + i; // leading dims dropped
        fields.push_back(dim < rank ? tensorType->shape_[dim] : Int64Const(0));
    }
    // The tile's two valid-shape windows land on the tensor axes named by win_ax0 and win_ax1, -1 for none
    ir::ExprPtr accRow = TileDim(tile, 0);
    ir::ExprPtr accCol = TileDim(tile, 1);
    int32_t winAx0 = -1;
    int32_t winAx1 = -1;
    const bool merged = call->HasKwarg("nd_inner");
    if (ndim == 1 && !merged) {
        // Rank-1: the valid-shape product is the access length and there is no second window
        winAx0 = 0;
        accRow = MakeMul(accRow, accCol, call->span_);
        accCol = Int64Const(1);
    } else {
        std::vector<int> tileDims;
        if (call->HasKwarg("tile_dims")) {
            tileDims = call->GetKwarg<std::vector<int>>("tile_dims");
        } else {
            tileDims = {static_cast<int>(ndim) - 2, static_cast<int>(ndim) - 1};
        }
        if (merged) {
            PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                                    tileDims.size() == 3 && tileDims[1] >= 0 &&
                                        static_cast<size_t>(tileDims[1]) < tensorType->shape_.size())
                << "sanitizer: merged load requires three tile axes and a valid middle axis";
            if (call->GetKwarg<bool>("is_transpose", false)) {
                std::swap(accRow, accCol);
            }
            winAx0 = tileDims[0];
            winAx1 = tileDims[2];
        } else {
            if (tileDims.size() != 0x2) {
                return nullptr;
            }
            winAx0 = tileDims[0];
            winAx1 = tileDims[1];
            if (call->GetKwarg<bool>("is_transpose", false)) {
                std::swap(winAx0, winAx1);
            }
            // MX scale tiles double one dim for a phase pair; the replay compares logical elements, so halve it here
            const auto layout = backend::cce::MXLoadLayoutName(call);
            if (layout.find("MX_A_") != std::string::npos) {
                accCol = MakeFloorDiv(accCol, Int64Const(NUM_VALUE_2), call->span_);
            } else if (layout.find("MX_B_") != std::string::npos) {
                accRow = MakeFloorDiv(accRow, Int64Const(NUM_VALUE_2), call->span_);
            }
        }
    }
    fields.push_back(std::move(accRow));
    fields.push_back(std::move(accCol));
    fields.push_back(Int64Const(winAx0));
    fields.push_back(Int64Const(winAx1));
    return ctx.LogFields<ir::GmAccessRecord>(call, std::move(fields));
}

ir::StmtPtr Detection::CollectScalar(CollectorContext& ctx, const ir::CallPtr& call)
{
    auto tensorType = ir::As<ir::TensorType>(call->args_[0]->GetType());
    if (tensorType == nullptr)
        return nullptr;
    // Linear bound in acc_row with ndim = 0, because one detection owns one record format
    ir::ExprPtr numel = ShapeProduct(tensorType, call->span_);
    std::vector<ir::ExprPtr> fields;
    fields.push_back(Int64Const(0)); // ndim = 0: linear-offset access
    AppendPaddedDims(fields, {call->args_[1]});
    AppendPaddedDims(fields, {});
    fields.push_back(numel);
    fields.push_back(Int64Const(1));
    fields.push_back(Int64Const(-1)); // win_ax0: unused by the linear branch
    fields.push_back(Int64Const(-1)); // win_ax1
    return ctx.LogFields<ir::GmAccessRecord>(call, std::move(fields));
}

// Only the axes win_ax0/win_ax1 name carry the tile's 2-D valid window; every other dimension is offset-only
template <typename Slot>
std::vector<Finding> Detection::Run(const Records<Slot>& records, const ReplayContext& ctx)
{
    constexpr uint32_t kMaxRank = ir::kSanitizerMaxTensorDims;
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto rec = ReadPrefix<ir::GmAccessRecord>(stamped.record);
        const int64_t acc_row = rec.acc_row;
        const int64_t acc_col = rec.acc_col;
        if (rec.ndim == 0) {
            // acc_row is the whole-tensor element count here; 0 is an unknown (dynamic) bound
            if (acc_row <= 0) {
                continue;
            }
            if (rec.off0 < 0 || static_cast<int64_t>(rec.off0) + 1 > acc_row) {
                findings.push_back(
                    ctx.MakeFinding(stamped.line, "GM_OUT_OF_BOUNDS",
                                    Format("scalar access at linear offset {} exceeds {} elements", rec.off0, acc_row),
                                    "getval/setval offsets must stay inside the tensor element count",
                                    GroupKey({Key(stamped.region)})));
            }
            continue;
        }
        const int64_t off[kMaxRank] = {rec.off0, rec.off1, rec.off2, rec.off3, rec.off4};
        const int64_t shape[kMaxRank] = {rec.dim0, rec.dim1, rec.dim2, rec.dim3, rec.dim4};
        // A rank beyond the wire's five axes cannot be inspected
        const uint32_t ndim = std::min(rec.ndim, kMaxRank);
        const auto* load = std::get_if<LatestRecord<GmAccessV2Record>>(&stamped.record);
        const int64_t inner = load ? load->nd_inner : GmLoadFields::kDefaults.front();
        // Each partial final matrix still consumes one outer-axis position
        const int64_t matrices = inner == 0 ? 0 : (acc_row + inner - 1) / inner;
        const bool merged = inner > 1;
        std::vector<std::string> details;
        for (uint32_t i = 0; i < ndim; ++i) {
            const int64_t dim_size = shape[i];
            if (dim_size <= 0) {
                continue; // unknown (dynamic) dim
            }
            const int64_t dim_off = off[i];
            int64_t dim_win = 1;
            if (static_cast<int64_t>(i) == rec.win_ax0) {
                dim_win = matrices;
            } else if (static_cast<int64_t>(i) == rec.win_ax1) {
                dim_win = acc_col;
            }
            if (dim_off < 0) {
                details.push_back(Format("dim{}: negative offset {}", i, dim_off));
            } else if (dim_off + dim_win > dim_size) {
                const int64_t over = dim_off + dim_win - dim_size;
                if (dim_win == 1) {
                    details.push_back(Format("dim{}: offset {} ≥ {} (over by {})", i, dim_off, dim_size, over));
                } else {
                    const char* unit = merged && static_cast<int64_t>(i) == rec.win_ax0 ? "matrices" : "valid_shape";
                    details.push_back(Format("dim{}: offset {} + {} {} = {} > {} (over by {})", i, dim_off, unit,
                                             dim_win, dim_off + dim_win, dim_size, over));
                }
            }
        }
        if (details.empty()) {
            continue;
        }
        const std::vector<int64_t> offsets(off, off + ndim);
        const std::vector<int64_t> dims(shape, shape + ndim);
        std::string window = Format("valid_shape {}", PyList({acc_row, acc_col}));
        // GM storage is global, so the same access on different cores shares a key
        std::vector<std::string> key{PyTuple(offsets), Key(acc_row),     Key(acc_col),
                                     PyTuple(dims),    Key(rec.win_ax0), Key(rec.win_ax1)};
        if (merged) {
            window = Format("{} ({} merged rows across {} matrices)", window, acc_row, matrices);
            key.push_back(Key(inner));
        }
        findings.push_back(ctx.MakeFinding(
            stamped.line, "GM_OUT_OF_BOUNDS",
            Format("offsets {} + {} exceed tensor shape {} — {}", PyList(offsets), window, PyTuple(dims),
                   npu::tile_fwk::StringUtils::Join(details, "; ")),
            "The tile valid_shape plus the loop offsets must stay inside the tensor logical shape on every "
            "dimension",
            GroupKey(key)));
    }
    return findings;
}

template std::vector<Finding> Detection::Run(const Records<DetectionRecord<Detection>>&, const ReplayContext&);

} // namespace pypto::sanitizer::checks::gm_bounds
