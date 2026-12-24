/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_SCALAR_BOUNDS_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_SCALAR_BOUNDS_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::tile_scalar_bounds {

struct Detection : Check {
    using Record = ir::TileScalarRecord;
    static constexpr const char* kName = "check_tile_scalar_bounds";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 3;

    static ir::StmtPtr Collect(CollectorContext& ctx, const ir::CallPtr& call);

    static constexpr std::array kCollectors = {
        Collector{"block.getval", &Collect, 1},      Collector{"block.setval", &Collect, 1},
        Collector{"block.atomic_rmw", &Collect, 1},  Collector{"block.atomic_cas", &Collect, 1},
        Collector{"block.atomic_load", &Collect, 1}, Collector{"block.atomic_store", &Collect, 1},
        Collector{"simt.atomic_add", &Collect, 1},   Collector{"simt.atomic_sub", &Collect, 1},
        Collector{"simt.atomic_exch", &Collect, 1},  Collector{"simt.atomic_max", &Collect, 1},
        Collector{"simt.atomic_min", &Collect, 1},   Collector{"simt.atomic_inc", &Collect, 1},
        Collector{"simt.atomic_dec", &Collect, 1},   Collector{"simt.atomic_cas", &Collect, 1},
        Collector{"simt.atomic_and", &Collect, 1},   Collector{"simt.atomic_or", &Collect, 1},
        Collector{"simt.atomic_xor", &Collect, 1},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::tile_scalar_bounds

#endif // PYPTO_PRO_SANITIZER_CHECKS_BOUNDS_TILE_SCALAR_BOUNDS_CHECK_H_
