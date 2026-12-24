/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_OVERLAP_TILE_OVERLAP_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_OVERLAP_TILE_OVERLAP_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::tile_overlap {

struct Detection : Check {
    using Record = ir::TileDeclRecord;
    static constexpr const char* kName = "check_tile_overlap";
    static constexpr Level kLevel = Level::Warning;
    static constexpr uint32_t kOrder = 7;

    static ir::StmtPtr Collect(CollectorContext& ctx, const ir::CallPtr& call);

    static constexpr std::array kCollectors = {
        Collector{"block.make_mutex_tile", &Collect, 1},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::tile_overlap

#endif // PYPTO_PRO_SANITIZER_CHECKS_OVERLAP_TILE_OVERLAP_CHECK_H_
