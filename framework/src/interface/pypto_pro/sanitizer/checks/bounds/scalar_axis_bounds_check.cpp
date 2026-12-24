/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/bounds/scalar_axis_bounds_check.h"

#include <string>
#include <utility>
#include <vector>

#include "ir/kind_traits.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto::sanitizer::checks::scalar_axis_bounds {

using ir::collectors::Int64Const;
using ir::collectors::TileDim;

ir::StmtPtr Detection::Collect(CollectorContext& ctx, const ir::CallPtr& call)
{
    const auto coordinates = ir::As<ir::MakeTuple>(call->args_[1]);
    if (coordinates == nullptr) {
        return nullptr;
    }
    const auto& container = call->args_[0];
    const bool is_tile = ir::As<ir::TileType>(container->GetType()) != nullptr;
    auto tensor_type = ir::As<ir::TensorType>(container->GetType());
    std::vector<ir::StmtPtr> records;
    for (size_t axis = 0; axis < coordinates->elements_.size(); ++axis) {
        const auto& index = coordinates->elements_[axis];
        ir::ExprPtr bound = is_tile ? TileDim(container, static_cast<int>(axis)) : tensor_type->shape_[axis];
        auto index_scalar = ir::As<ir::ScalarType>(index->GetType());
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, index_scalar != nullptr)
            << "sanitizer: scalar coordinate must be an integer scalar";
        std::vector<ir::ExprPtr> fields = {
            Int64Const(is_tile),
            Int64Const(axis),
            Int64Const(index_scalar->dtype_.IsUnsignedInt()),
        };
        for (const auto& value : {index, bound}) {
            auto bits = MakeCast(value, ir::DataType::UINT64, call->span_);
            auto mask = std::make_shared<ir::ConstInt>(0xFFFFFFFFLL, ir::DataType::UINT64, call->span_);
            auto shift = std::make_shared<ir::ConstInt>(32, ir::DataType::UINT64, call->span_);
            fields.push_back(MakeBitAnd(bits, mask, call->span_));
            fields.push_back(MakeBitShiftRight(bits, shift, call->span_));
        }
        records.push_back(ctx.LogFields<ir::ScalarAxisRecord>(call, std::move(fields)));
    }
    return ir::SeqStmts::Flatten(std::move(records), call->span_);
}

std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& rec = stamped.record;
        const uint64_t index_bits = static_cast<uint64_t>(rec.index_lo) | (static_cast<uint64_t>(rec.index_hi) << 32);
        const int64_t bound = static_cast<int64_t>(static_cast<uint64_t>(rec.bound_lo) |
                                                   (static_cast<uint64_t>(rec.bound_hi) << 32));
        // An unsigned index keeps its unsigned value even above INT64_MAX; the bound is always signed
        bool inside = false;
        std::string index;
        if (rec.is_unsigned != 0) {
            inside = bound > 0 && index_bits < static_cast<uint64_t>(bound);
            index = std::to_string(index_bits);
        } else {
            const int64_t signed_index = static_cast<int64_t>(index_bits);
            inside = signed_index >= 0 && signed_index < bound;
            index = std::to_string(signed_index);
        }
        if (inside) {
            continue;
        }
        const bool is_tile = rec.is_tile != 0;
        const char* kind = is_tile ? "TILE_OUT_OF_BOUNDS" : "GM_OUT_OF_BOUNDS";
        const char* region = is_tile ? "Tile runtime valid_shape" : "Tensor logical shape";
        // Values stay out of the key so per-lane noise folds within one region
        findings.push_back(ctx.MakeFinding(stamped.line, kind,
                                           Format("scalar access dim{}: index {} is outside [0, {}) of {}; "
                                                  "this is a logical bound, not the backing allocation size",
                                                  rec.axis, index, bound, region),
                                           Format("Keep scalar index for dim{} within the {}", rec.axis, region),
                                           GroupKey({Key(stamped.region)})));
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::scalar_axis_bounds
