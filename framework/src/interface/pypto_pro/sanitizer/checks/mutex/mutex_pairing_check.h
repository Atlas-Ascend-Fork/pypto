/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_MUTEX_MUTEX_PAIRING_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_MUTEX_MUTEX_PAIRING_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::mutex_pairing {

struct Detection : Check {
    using Record = ir::MutexAccessRecord;
    static constexpr const char* kName = "check_mutex_pairing";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 6;

    static constexpr auto kFields = std::make_tuple(Argument(0, "mutex_id"), Attribute("pipe", 0),
                                                    IsOp("system.mutex_lock_dyn"));
    static constexpr std::array kCollectors = {
        Collector{"system.mutex_lock_dyn", &CollectFields<ir::MutexAccessRecord, kFields>, 1},
        Collector{"system.mutex_unlock_dyn", &CollectFields<ir::MutexAccessRecord, kFields>, 1},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::mutex_pairing

#endif // PYPTO_PRO_SANITIZER_CHECKS_MUTEX_MUTEX_PAIRING_CHECK_H_
