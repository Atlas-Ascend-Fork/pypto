/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

namespace pypto {
namespace ir {

// Sanitizer log wire constants shared by the device writer (pypto_sanitizer.h) and the host decoder

// Record head: the magic in the high 16 bits and the det_id in the low 16 bits
constexpr uint32_t kSanitizerRecordMagic = 0x5A5AU;

// A region is an eight-word header followed by reservation-ordered records
constexpr uint32_t kSanitizerRegionMagic = 0x5A5A0002U;
constexpr uint32_t kSanitizerRegionHeaderWords = 8U;
constexpr uint32_t kSanitizerCommitMarkerWords = 3U;
// Sticky overflow flag: it stays set when the dropped counter wraps, and other bits are reserved
constexpr uint32_t kSanitizerRegionOverflow = 1U;

enum class SanitizerRegionHeaderField : uint32_t {
    Magic = 0,
    CapacityWords = 1,
    AttemptedRecords = 2,
    CommittedRecords = 3,
    CommittedWords = 4,
    DroppedRecords = 5,
    State = 6,
    ReservedWords = 7,
};

constexpr uint32_t SanitizerRecordHead(uint32_t detId) { return (kSanitizerRecordMagic << 16U) | detId; }

} // namespace ir
} // namespace pypto
