/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/overlap/tile_overlap_check.h"

#include <string>
#include <vector>

#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/scalar_expr.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto::sanitizer::checks::tile_overlap {

using ir::collectors::Int64Const;

ir::StmtPtr Detection::Collect(CollectorContext& ctx, const ir::CallPtr& call)
{
    // make_tile: type from the assign target, address and size from the resolved MemRef; the replay dedups copies
    auto tileType = ir::As<ir::TileType>(ctx.TargetType());
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            tileType != nullptr && tileType->shape_.size() >= 0x2)
        << "sanitizer: make_tile value must be a 2-D TileType";
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            tileType->memref_.has_value() && *tileType->memref_ != nullptr)
        << "sanitizer: make_tile requires a resolved MemRef (frontend enforces addr)";
    const auto numel = ir::ComputeStaticShapeProduct(tileType->shape_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, numel != -1)
        << "sanitizer: make_tile tile shape dims must be static";
    auto memref = *tileType->memref_;
    auto addrConst = ir::As<ir::ConstInt>(memref->addr_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, addrConst != nullptr)
        << "sanitizer: make_tile memref address must be a constant integer";
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, memref->size_ > 0)
        << "sanitizer: make_tile memref size must be positive, got " << memref->size_;
    // Use the resolved MemRef footprint: it keeps explicit spans and layout padding
    return ctx.Log<ir::TileDeclRecord>(call, Int64Const(addrConst->value_),
                                       Int64Const(static_cast<int64_t>(memref->size_)),
                                       Int64Const(static_cast<int64_t>(memref->GetMemorySpace())), Int64Const(numel),
                                       Int64Const(ctx.NextTileDeclaration()));
}

// Identical re-registrations share (addr, size, space, decl_idx, line) and keep every region's existence
std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    struct Declaration {
        ir::TileDeclRecord record;
        uint32_t line = 0;
        std::vector<uint32_t> regions;
    };
    std::vector<Declaration> declarations;
    for (const auto& stamped : records) {
        const auto& record = stamped.record;
        if (record.addr < 0 || record.size <= 0) {
            continue;
        }
        auto same = [&](const Declaration& declaration) {
            const auto& other = declaration.record;
            return other.addr == record.addr && other.size == record.size && other.space == record.space &&
                   other.decl_idx == record.decl_idx && declaration.line == stamped.line;
        };
        auto found = std::find_if(declarations.begin(), declarations.end(), same);
        if (found == declarations.end()) {
            declarations.push_back({record, stamped.line, {stamped.region}});
        } else if (std::find(found->regions.begin(), found->regions.end(), stamped.region) == found->regions.end()) {
            found->regions.push_back(stamped.region);
        }
    }
    std::vector<Finding> findings;
    for (size_t i = 0; i < declarations.size(); ++i) {
        for (size_t j = i + 1; j < declarations.size(); ++j) {
            const auto& tile_a = declarations[i];
            const auto& tile_b = declarations[j];
            const auto shares_region = [&]() {
                return std::any_of(tile_a.regions.begin(), tile_a.regions.end(), [&](uint32_t region) {
                    return std::find(tile_b.regions.begin(), tile_b.regions.end(), region) != tile_b.regions.end();
                });
            };
            if (tile_a.record.space != tile_b.record.space || !shares_region()) {
                continue;
            }
            const int64_t a0 = tile_a.record.addr;
            const int64_t size_a = tile_a.record.size;
            const int64_t b0 = tile_b.record.addr;
            const int64_t size_b = tile_b.record.size;
            if (a0 + size_a <= b0 || b0 + size_b <= a0) {
                continue;
            }
            const std::string space = MemorySpaceName(tile_a.record.space);
            findings.push_back(
                ctx.MakeFinding(tile_a.line, "TILE_OVERLAP",
                                Format("tile range [{} 0x{}, 0x{}) overlaps another tile [{} 0x{}, 0x{})", space,
                                       Hex(a0), Hex(a0 + size_a), space, Hex(b0), Hex(b0 + size_b)),
                                "Two tiles must not share on-chip address space",
                                GroupKey({Key(tile_a.record.space), Key(a0), Key(size_a), Key(b0), Key(size_b)})));
        }
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::tile_overlap
