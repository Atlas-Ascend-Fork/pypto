/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_BOUNDS_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_BOUNDS_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::tile_bounds {

struct Detection : Check {
    using Record = ir::TileAccessRecord;
    static constexpr const char* kName = "check_tile_bounds";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 2;

    static ir::StmtPtr CollectMove(CollectorContext& ctx, const ir::CallPtr& call);
    static ir::StmtPtr CollectMoveMany(CollectorContext& ctx, const ir::CallPtr& call);
    static ir::StmtPtr CollectInsert(CollectorContext& ctx, const ir::CallPtr& call);
    static ir::StmtPtr CollectSubview(CollectorContext& ctx, const ir::CallPtr& call);
    static ir::StmtPtr CollectValidShape(CollectorContext& ctx, const ir::CallPtr& call);

    static constexpr std::array kCollectors = {
        Collector{"block.move", &CollectMove, 1},
        Collector{"block.move_many", &CollectMoveMany, 1},
        Collector{"block.insert", &CollectInsert, 1},
        Collector{"block.subview", &CollectSubview, 1},
        Collector{"block.set_validshape", &CollectValidShape, 1},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::tile_bounds

#endif // PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_BOUNDS_CHECK_H_
