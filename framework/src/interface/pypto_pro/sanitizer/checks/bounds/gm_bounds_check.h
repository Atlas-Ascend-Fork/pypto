/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_GM_BOUNDS_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_GM_BOUNDS_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer {

#define PYPTO_GM_ACCESS_V2_FIELDS(FIELD) \
    PYPTO_GM_ACCESS_FIELDS(FIELD)        \
    FIELD(uint32_t, nd_inner)
PYPTO_SANITIZER_RECORD(GmAccessV2, 10, PYPTO_GM_ACCESS_V2_FIELDS);

struct GmLoadFields : AppendFields<GmAccessV2Record, 1U> {
    using Base = ir::GmAccessRecord;
    static ir::ExprPtr MergedInner(const ir::CallPtr& call);
    static constexpr std::array kOps = {"block.load"};
    static constexpr auto kSources = std::make_tuple(&MergedInner);
};

namespace checks::gm_bounds {

struct Detection : Check {
    using Record = ir::GmAccessRecord;
    using Upgrades = std::tuple<GmLoadFields>;
    static constexpr bool kReadFamily = true;
    static constexpr const char* kName = "check_gm_bounds";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 1;

    static ir::StmtPtr Collect(CollectorContext& ctx, const ir::CallPtr& call);
    static ir::StmtPtr CollectScalar(CollectorContext& ctx, const ir::CallPtr& call);

    static constexpr std::array kCollectors = {
        Collector{"block.load", &Collect, 1},
        Collector{"block.store", &Collect, 1},
    };

    template <typename Slot>
    static std::vector<Finding> Run(const Records<Slot>& records, const ReplayContext& ctx);
};

} // namespace checks::gm_bounds
} // namespace pypto::sanitizer

#endif // PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_GM_BOUNDS_CHECK_H_
