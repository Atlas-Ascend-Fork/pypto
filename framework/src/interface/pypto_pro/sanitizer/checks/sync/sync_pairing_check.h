/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_SYNC_SYNC_PAIRING_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_SYNC_SYNC_PAIRING_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::sync_pairing {

struct Detection : Check {
    using Record = ir::SyncAccessRecord;
    static constexpr const char* kName = "check_sync_pairing";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 9;

    static constexpr auto kFields = std::make_tuple(Argument(0, "event_id"), Attribute("set_pipe", 0),
                                                    Attribute("wait_pipe", 0), IsOp("system.sync_src_dyn"));
    static constexpr std::array kCollectors = {
        Collector{"system.sync_src_dyn", &CollectFields<ir::SyncAccessRecord, kFields>, 1},
        Collector{"system.sync_dst_dyn", &CollectFields<ir::SyncAccessRecord, kFields>, 1},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::sync_pairing

#endif // PYPTO_PRO_SANITIZER_CHECKS_SYNC_SYNC_PAIRING_CHECK_H_
