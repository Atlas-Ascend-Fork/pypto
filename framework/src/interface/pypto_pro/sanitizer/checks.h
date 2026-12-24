/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_H_
#define PYPTO_PRO_SANITIZER_CHECKS_H_

#include <tuple>
#include <type_traits>

#include "pypto_pro/sanitizer/record_upgrade.h"

namespace pypto::sanitizer {
using SanitizerDetectionList = std::tuple<PYPTO_SANITIZER_DETECTIONS>;
} // namespace pypto::sanitizer

namespace pypto {
namespace ir {

template <typename Tuple>
struct SanitizerRecordsOf;

template <typename... Checks>
struct SanitizerRecordsOf<std::tuple<Checks...>>
    : sanitizer::RecordSet<decltype(std::tuple_cat(BuiltinSanitizerRecords{}, typename Checks::NewRecords{}...)),
                           decltype(std::tuple_cat(typename Checks::Upgrades{}...))> {};

using SanitizerRegistry = SanitizerRecordsOf<sanitizer::SanitizerDetectionList>;
using SanitizerRecords = SanitizerRegistry::Layouts;

} // namespace ir

namespace sanitizer {

template <typename Detection, typename Registry = ir::SanitizerRegistry>
using DetectionRecord = std::conditional_t<Detection::kReadFamily,
                                           typename Registry::template Family<typename Detection::Record>::Replay,
                                           typename Detection::Record>;

} // namespace sanitizer
} // namespace pypto

#endif // PYPTO_PRO_SANITIZER_CHECKS_H_
