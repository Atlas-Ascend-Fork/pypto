/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_SANITIZER_SANITIZER_REPLAY_H_
#define PYPTO_SANITIZER_SANITIZER_REPLAY_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pypto {
namespace sanitizer {

// groupKey is the text form of the identity tuple that keeps distinct defects apart when repeats fold
struct Finding {
    std::string kind;
    std::string message;
    std::string location = "<unknown>";
    std::string hint;
    std::string level = "ERROR";
    int64_t hits = 1;
    std::string group_key;
    std::string stop_kind = {};
};

// What one region's committed prefix proves: VALID, OVERFLOW, INVALID_TAIL or UNAVAILABLE
struct RegionEvidence {
    uint32_t region = 0;
    std::string status;
    uint32_t valid_records = 0;
    uint32_t attempted_records = 0;
    uint32_t dropped_records = 0;
    std::string reason;
    uint32_t valid_words = 0;
};

struct RegionHeader {
    uint32_t attempted = 0;
    uint32_t committed = 0;
    uint32_t committed_words = 0;
    uint32_t dropped = 0;
    uint32_t state = 0;
    uint32_t reserved_words = 0;
};

struct ReplayResult {
    std::vector<Finding> findings;
    std::vector<RegionEvidence> evidence;
};

// The trace itself cannot be trusted. findings are the verified ones when the report is merely incomplete
struct ReportError {
    std::string message;
    std::vector<Finding> findings;
    // True only for an incomplete committed report, whose findings are the verified prefix of the log
    bool verified = false;
};

using Bytes = std::string;

// Conclusions that need the end of execution are suppressed for regions that are not complete
ReplayResult ReplayRegions(const std::vector<Bytes>& region_chunks, const std::string& source_file,
                           bool execution_complete, std::optional<uint32_t> max_records);

RegionHeader ReadRegionHeader(const Bytes& chunk, std::optional<uint32_t> expected_capacity);

// One record of a region's validated prefix: its region, its detection id and its words (head first)
struct DecodedRecord {
    uint32_t region = 0;
    uint32_t det = 0;
    std::vector<uint32_t> words;
};

// The raw records the replay analyses, for tests and offline tools that inspect what the device wrote
std::vector<DecodedRecord> DecodeRecords(const std::vector<Bytes>& region_chunks, std::optional<uint32_t> max_records);

// Returns false (with errno set) when the file cannot be written; the caller maps that to its own error
bool BuildReportFile(const std::vector<Bytes>& region_chunks, const std::string& path, bool execution_complete);

struct ScanResult {
    std::vector<Finding> findings;
    bool overflow = false;
};

// Scan the bytes of a committed report or of an archived counter-prefixed report from older writers
ScanResult ScanReport(const Bytes& data, const std::string& source_file);

} // namespace sanitizer
} // namespace pypto

#endif // PYPTO_SANITIZER_SANITIZER_REPLAY_H_
