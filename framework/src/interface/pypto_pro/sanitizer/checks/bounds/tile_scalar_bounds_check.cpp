/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/bounds/tile_scalar_bounds_check.h"

#include <string>
#include <utility>
#include <vector>

#include "pypto_pro/error.h"
#include "pypto_pro/sanitizer/checks/bounds/gm_bounds_check.h"
#include "pypto_pro/sanitizer/checks/bounds/scalar_axis_bounds_check.h"

namespace pypto::sanitizer::checks::tile_scalar_bounds {

using ir::collectors::Int64Const;
using ir::collectors::TileDims;

// Register scalar ops once and choose the record from the index and container types
ir::StmtPtr Detection::Collect(CollectorContext& ctx, const ir::CallPtr& call)
{
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, call->args_.size() >= 0x2)
        << "sanitizer: " << call->name_ << " requires (container, offset)";
    if (auto axes = scalar_axis_bounds::Detection::Collect(ctx, call)) {
        return axes;
    }
    auto [rows, cols] = TileDims(call->args_[0]);
    if (rows < 0) {
        return gm_bounds::Detection::CollectScalar(ctx, call);
    }
    return ctx.Log<ir::TileScalarRecord>(call, Int64Const(rows), Int64Const(cols), call->args_[1]);
}

std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& rec = stamped.record;
        // Both dims are unsigned: the exact product needs 64 unsigned bits, int64_t could overflow
        const uint64_t numel = static_cast<uint64_t>(rec.dim_row) * static_cast<uint64_t>(rec.dim_col);
        if (rec.offset < 0 || static_cast<uint64_t>(rec.offset) + 1 > numel) {
            // Dims ride in the key; offsets stay out so element-loop noise folds within one region
            findings.push_back(
                ctx.MakeFinding(stamped.line, "TILE_OUT_OF_BOUNDS",
                                Format("scalar tile access at linear offset {} exceeds {} elements (dims [{},{}])",
                                       rec.offset, numel, rec.dim_row, rec.dim_col),
                                "getval/setval offsets must stay inside the tile element count",
                                GroupKey({Key(stamped.region), Key(rec.dim_row), Key(rec.dim_col)})));
        }
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::tile_scalar_bounds
