/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/replay_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <type_traits>
#include <unordered_map>

#include "core/ir_error.h"
#include "ir/memory_space.h"
#include "ir/op_attr_types.h"
#include "ir/pipe.h"

namespace pypto {
namespace sanitizer {

namespace {

constexpr uint32_t kWordBytes = sizeof(uint32_t);
constexpr uint32_t kCommittedReportMagic = 0x535A5231U;

uint32_t ReadWord(const Bytes& bytes, size_t offset)
{
    uint32_t word = 0;
    std::memcpy(&word, bytes.data() + offset, kWordBytes);
    return word;
}

// Decoded prefix of one region plus the reason it ended early (empty when it reached the committed end)
struct Prefix {
    uint32_t valid_words = 0;
    std::string reason;
};

template <typename Output>
Prefix DecodeRegionPrefix(const Bytes& chunk, uint32_t committed_words, uint32_t region,
                          std::optional<uint32_t> max_records, Output& output, uint32_t& record_count)
{
    const size_t header = ir::kSanitizerRegionHeaderWords * kWordBytes;
    const size_t end = static_cast<size_t>(committed_words) * kWordBytes;
    const size_t available = std::min(end, chunk.size() - header);
    size_t pos = 0;
    const uint32_t marker = ir::kSanitizerCommitMarkerWords;
    while (pos < available) {
        if (max_records.has_value() && record_count >= *max_records) {
            return {static_cast<uint32_t>(pos / kWordBytes), ""};
        }
        const size_t body = pos + marker * kWordBytes;
        if (body + kWordBytes > available) {
            return {static_cast<uint32_t>(pos / kWordBytes), "truncated commit marker or record head"};
        }
        const uint32_t sequence = ReadWord(chunk, header + pos);
        const uint32_t body_words = ReadWord(chunk, header + pos + kWordBytes);
        const uint32_t checksum = ReadWord(chunk, header + pos + 2 * kWordBytes);
        if (sequence != pos / kWordBytes + 1) {
            return {static_cast<uint32_t>(pos / kWordBytes), "invalid commit sequence " + std::to_string(sequence) +
                                                                 " at payload word " +
                                                                 std::to_string(pos / kWordBytes)};
        }
        const uint32_t head = ReadWord(chunk, header + body);
        const uint32_t det = head & 0xFFFFU;
        const uint32_t record_words = ir::SanitizerRecordWordCount(det);
        if ((head >> 16U) != ir::kSanitizerRecordMagic || record_words == 0) {
            return {static_cast<uint32_t>(pos / kWordBytes), "invalid sanitizer record head " + HeadHex(head)};
        }
        if (body_words != 1U + record_words) { // the head word leads the fields
            return {static_cast<uint32_t>(pos / kWordBytes),
                    "invalid record length " + std::to_string(body_words) + " at sequence " + std::to_string(sequence)};
        }
        const size_t record_end = body + static_cast<size_t>(body_words) * kWordBytes;
        if (record_end > available) {
            return {static_cast<uint32_t>(pos / kWordBytes),
                    "truncated record at sequence " + std::to_string(sequence)};
        }
        uint32_t sum = 0;
        for (size_t offset = body; offset < record_end; offset += kWordBytes) {
            sum += ReadWord(chunk, header + offset);
        }
        if (sum != checksum) {
            return {static_cast<uint32_t>(pos / kWordBytes),
                    "checksum mismatch at sequence " + std::to_string(sequence)};
        }
        std::vector<uint32_t> words(body_words);
        std::memcpy(words.data(), chunk.data() + header + body, body_words * kWordBytes);
        if constexpr (std::is_same_v<Output, std::vector<DecodedRecord>>) {
            output.push_back(DecodedRecord{region, det, std::move(words)});
        } else {
            AppendRecord(output, region, words.data(), body_words);
        }
        ++record_count;
        pos = record_end;
    }
    const bool capped = max_records.has_value() && record_count >= *max_records;
    if (!capped && pos != end) {
        return {static_cast<uint32_t>(pos / kWordBytes), "committed payload is truncated"};
    }
    return {static_cast<uint32_t>(pos / kWordBytes), ""};
}

} // namespace

std::vector<DecodedRecord> DecodeRecords(const std::vector<Bytes>& region_chunks, std::optional<uint32_t> max_records)
{
    std::vector<DecodedRecord> records;
    for (uint32_t region = 0; region < region_chunks.size(); ++region) {
        const RegionHeader header = ReadRegionHeader(region_chunks[region], std::nullopt);
        uint32_t record_count = 0;
        const Prefix prefix = DecodeRegionPrefix(region_chunks[region], header.committed_words, region, max_records,
                                                 records, record_count);
        if (!prefix.reason.empty()) {
            throw ReportError{prefix.reason, {}};
        }
        // The same counters the replay insists on, so a tampered header cannot pass as a clean region
        const bool capped = max_records.has_value() && record_count == *max_records;
        const bool unknown_state = (header.state & ~ir::kSanitizerRegionOverflow) != 0;
        if (!capped &&
            (unknown_state || header.committed != record_count || header.reserved_words != header.committed_words ||
             header.attempted != header.committed + header.dropped)) {
            throw ReportError{"region " + std::to_string(region) + ": committed prefix disagrees with its header", {}};
        }
    }
    return records;
}

std::string HeadHex(uint32_t head)
{
    char buffer[16] = {0};
    std::snprintf(buffer, sizeof(buffer), "0x%08x", head);
    return buffer;
}

namespace {

// Fills a record of this type when the head names it and the length matches; other types do nothing
template <typename Record>
void AppendRecordOfType(RecordTable& table, uint32_t region, const uint32_t* words, uint32_t count)
{
    const uint32_t det = words[0] & 0xFFFFU;
    if (ir::SanitizerRecordTraits<Record>::kDet != det) {
        return;
    }
    const uint32_t fields = sizeof(Record) / kWordBytes;
    if (count != 1U + ir::SanitizerRecordWordCount<Record>()) {
        return;
    }
    Record record;
    std::memcpy(&record, words + 1, sizeof(record));
    StoreRecord(table, record, region, words[1U + fields]);
}

} // namespace

void AppendRecord(RecordTable& table, uint32_t region, const uint32_t* words, uint32_t count)
{
    std::apply([&](auto... records) { (AppendRecordOfType<decltype(records)>(table, region, words, count), ...); },
               ir::SanitizerRecords{});
}

std::vector<Finding> RunReplay(const RecordTable& table, const ReplayContext& ctx,
                               const std::vector<SanitizerDetectionRow>& detections)
{
    // The message stays out of the fold key so dynamic addresses do not split one defect
    std::vector<Finding> ordered;
    std::unordered_map<std::string, size_t> index;
    for (const auto& detection : detections) {
        for (auto& finding : detection.run(table, ctx)) {
            finding.level = detection.level;
            const std::string key = finding.kind + '\n' + finding.location + '\n' + finding.hint + '\n' +
                                    finding.group_key;
            auto found = index.find(key);
            if (found != index.end()) {
                ++ordered[found->second].hits;
                continue;
            }
            finding.hits = 1;
            index.emplace(key, ordered.size());
            ordered.push_back(std::move(finding));
        }
    }
    for (auto& finding : ordered) {
        if (finding.hits > 1) {
            finding.message += "  (same defect hit " + std::to_string(finding.hits) + " times at this location)";
        }
    }
    return ordered;
}

RegionHeader ReadRegionHeader(const Bytes& chunk, std::optional<uint32_t> expected_capacity)
{
    if (chunk.size() < ir::kSanitizerRegionHeaderWords * kWordBytes) {
        throw ReportError{"region header is unavailable or truncated", {}};
    }
    using Field = ir::SanitizerRegionHeaderField;
    const auto read = [&](Field field) { return ReadWord(chunk, static_cast<uint32_t>(field) * kWordBytes); };
    const uint32_t magic = read(Field::Magic);
    const uint32_t capacity = read(Field::CapacityWords);
    const uint32_t committed_words = read(Field::CommittedWords);
    const uint32_t reserved_words = read(Field::ReservedWords);
    if (magic != ir::kSanitizerRegionMagic) {
        throw ReportError{"invalid sanitizer region version or magic", {}};
    }
    if (capacity == 0 || (expected_capacity.has_value() && capacity != *expected_capacity)) {
        throw ReportError{"invalid region capacity " + std::to_string(capacity), {}};
    }
    if (committed_words > capacity) {
        throw ReportError{
            "committed_words=" + std::to_string(committed_words) + " exceeds capacity " + std::to_string(capacity), {}};
    }
    if (!(committed_words <= reserved_words && reserved_words <= capacity)) {
        throw ReportError{"invalid reserved_words=" + std::to_string(reserved_words) + " for committed prefix", {}};
    }
    return RegionHeader{read(Field::AttemptedRecords),
                        read(Field::CommittedRecords),
                        committed_words,
                        read(Field::DroppedRecords),
                        read(Field::State),
                        reserved_words};
}

ReplayResult ReplayRegions(const std::vector<Bytes>& region_chunks, const std::string& source_file,
                           bool execution_complete, std::optional<uint32_t> max_records)
{
    RecordTable table;
    ReplayResult result;
    for (size_t index = 0; index < region_chunks.size(); ++index) {
        RegionEvidence evidence;
        evidence.region = static_cast<uint32_t>(index);
        try {
            const RegionHeader header = ReadRegionHeader(region_chunks[index], std::nullopt);
            uint32_t record_count = 0;
            const Prefix prefix = DecodeRegionPrefix(region_chunks[index], header.committed_words, evidence.region,
                                                     max_records, table, record_count);
            std::string reason = prefix.reason;
            // A region cut at max_records was inspected on purpose: its counters are not expected to balance
            const bool capped = max_records.has_value() && record_count == *max_records;
            if (reason.empty() && !capped && header.committed != record_count) {
                reason = "committed_records=" + std::to_string(header.committed) +
                         ", validated=" + std::to_string(record_count);
            }
            if (reason.empty() && !capped &&
                (header.reserved_words != header.committed_words ||
                 header.attempted != header.committed + header.dropped)) {
                reason = "uncommitted reservation or incomplete counters";
            }
            if (header.state & ~ir::kSanitizerRegionOverflow) {
                char buffer[48] = {0};
                std::snprintf(buffer, sizeof(buffer), "unknown sanitizer region state 0x%x", header.state);
                reason = buffer;
            }
            const bool overflow = (header.state & ir::kSanitizerRegionOverflow) != 0 || header.dropped != 0;
            evidence.status = !reason.empty() ? "INVALID_TAIL" : overflow ? "OVERFLOW" : "VALID";
            evidence.valid_records = record_count;
            evidence.attempted_records = header.attempted;
            evidence.dropped_records = header.dropped;
            evidence.reason = std::move(reason);
            evidence.valid_words = prefix.valid_words;
        } catch (const ReportError& error) {
            evidence = RegionEvidence{};
            evidence.region = static_cast<uint32_t>(index);
            evidence.status = "UNAVAILABLE";
            evidence.reason = error.message;
        }
        result.evidence.push_back(std::move(evidence));
    }
    ReplayContext ctx;
    ctx.source_file = source_file;
    // Only regions of a finished execution are complete; pending ones keep end conclusions suppressed
    std::vector<uint32_t> complete;
    if (execution_complete) {
        for (const auto& evidence : result.evidence) {
            if (evidence.status == "VALID") {
                complete.push_back(evidence.region);
            }
        }
    }
    ctx.complete_regions = std::move(complete);
    result.findings = RunReplay(table, ctx);
    return result;
}

bool BuildReportFile(const std::vector<Bytes>& region_chunks, const std::string& path, bool execution_complete)
{
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    const uint32_t header[] = {kCommittedReportMagic, execution_complete ? 1U : 0U,
                               static_cast<uint32_t>(region_chunks.size())};
    errno = 0;
    file.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const auto& chunk : region_chunks) {
        const uint32_t length = static_cast<uint32_t>(chunk.size());
        file.write(reinterpret_cast<const char*>(&length), kWordBytes);
        file.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    }
    file.close();
    if (!file) {
        if (errno == 0) {
            errno = EIO;
        }
        return false;
    }
    return true;
}

namespace {

// Archived counter-prefixed reports from older writers: every record is head plus its words, no commit marker
void DecodeArchivedRegion(const Bytes& chunk, uint32_t region, RecordTable& table)
{
    if (chunk.size() < kWordBytes) {
        throw ReportError{"region " + std::to_string(region) + ": missing 4-byte counter", {}};
    }
    const uint32_t counter = ReadWord(chunk, 0);
    const uint32_t available = static_cast<uint32_t>((chunk.size() - kWordBytes) / kWordBytes);
    if (counter > available) {
        throw ReportError{"region " + std::to_string(region) + ": counter claims " + std::to_string(counter) +
                              " words, but only " + std::to_string(available) + " words were received",
                          {}};
    }
    size_t pos = kWordBytes;
    const size_t end = kWordBytes + static_cast<size_t>(counter) * kWordBytes;
    while (pos < end) {
        const uint32_t word = ReadWord(chunk, pos);
        const uint32_t det = word & 0xFFFFU;
        const uint32_t fields = ir::SanitizerRecordWordCount(det);
        const uint32_t count = 1U + fields; // the head word leads the fields
        if ((word >> 16U) != ir::kSanitizerRecordMagic) {
            throw ReportError{
                "region " + std::to_string(region) + ": invalid record magic at byte " + std::to_string(pos), {}};
        }
        if (fields == 0) {
            throw ReportError{
                "region " + std::to_string(region) + ": unknown sanitizer record id " + std::to_string(det), {}};
        }
        if (pos + count * kWordBytes > end) {
            throw ReportError{"region " + std::to_string(region) + ": truncated record id " + std::to_string(det), {}};
        }
        std::vector<uint32_t> words(count);
        std::memcpy(words.data(), chunk.data() + pos, count * kWordBytes);
        AppendRecord(table, region, words.data(), count);
        pos += count * kWordBytes;
    }
}

} // namespace

ScanResult ScanReport(const Bytes& data, const std::string& source_file)
{
    std::optional<bool> execution_complete;
    size_t pos = 0;
    if (data.size() >= 4 && ReadWord(data, 0) == kCommittedReportMagic) {
        // The status word needs four more bytes, so a shorter file carries no status anyone recorded
        if (data.size() < 8 || ReadWord(data, 4) > 1) {
            throw ReportError{"invalid committed report execution status", {}};
        }
        execution_complete = ReadWord(data, 4) == 1;
        pos = 8;
    }
    if (data.size() - pos < kWordBytes) {
        throw ReportError{"report is missing the region count", {}};
    }
    const uint32_t region_count = ReadWord(data, pos);
    pos += kWordBytes;
    std::vector<Bytes> region_chunks;
    for (uint32_t region = 0; region < region_count; ++region) {
        if (pos + kWordBytes > data.size()) {
            throw ReportError{"report is truncated before region " + std::to_string(region) + " length", {}};
        }
        const uint32_t length = ReadWord(data, pos);
        pos += kWordBytes;
        if (length > data.size() - pos) {
            throw ReportError{"report region " + std::to_string(region) + " claims " + std::to_string(length) +
                                  " bytes, but only " + std::to_string(data.size() - pos) + " remain",
                              {}};
        }
        region_chunks.emplace_back(data, pos, length);
        pos += length;
    }
    if (pos != data.size()) {
        throw ReportError{"report has " + std::to_string(data.size() - pos) + " trailing bytes after " +
                              std::to_string(region_count) + " regions",
                          {}};
    }
    ScanResult scan;
    if (!execution_complete.has_value()) {
        RecordTable table;
        for (uint32_t region = 0; region < region_chunks.size(); ++region) {
            DecodeArchivedRegion(region_chunks[region], region, table);
        }
        ReplayContext ctx;
        ctx.source_file = source_file;
        scan.findings = RunReplay(table, ctx);
        return scan;
    }
    ReplayResult replay = ReplayRegions(region_chunks, source_file, *execution_complete, std::nullopt);
    bool incomplete = !*execution_complete;
    for (const auto& evidence : replay.evidence) {
        incomplete = incomplete || evidence.status == "UNAVAILABLE" || evidence.status == "INVALID_TAIL";
        scan.overflow = scan.overflow || evidence.status == "OVERFLOW";
    }
    if (incomplete) {
        throw ReportError{"committed report is incomplete; verified findings are available on the error",
                          std::move(replay.findings), true};
    }
    scan.findings = std::move(replay.findings);
    return scan;
}

// The IR name tables are the single source; a value outside the enum renders as the reports always have
std::string PipeName(uint32_t pipe)
{
    try {
        return ir::PipeTypeToString(static_cast<ir::PipeType>(pipe));
    } catch (const ir::TypeError&) {
        return "PIPE(" + std::to_string(pipe) + ")";
    }
}

std::string MemorySpaceName(uint32_t space)
{
    // The wire has ten spaces; the IR enum has more, and a value past the wire table keeps the report's own name
    return space < 10 ? ir::MemorySpaceToString(static_cast<ir::MemorySpace>(space)) : "space" + std::to_string(space);
}

std::string LayoutName(int32_t layout)
{
    const char* name = ir::EnumToString(static_cast<ir::Layout>(layout));
    return std::string(strrchr(name, ':') + 1); // EnumToString renders "Layout::ND"; the report says "ND"
}

std::string Hex(int64_t value)
{
    const bool negative = value < 0;
    const uint64_t magnitude = negative ? static_cast<uint64_t>(-(value + 1)) + 1U : static_cast<uint64_t>(value);
    char buffer[24] = {0};
    std::snprintf(buffer, sizeof(buffer), negative ? "-%llx" : "%llx", static_cast<unsigned long long>(magnitude));
    return buffer;
}

std::string PyList(const std::vector<int64_t>& values)
{
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        text += (i > 0 ? ", " : "") + std::to_string(values[i]);
    }
    return text + "]";
}

std::string PyTuple(const std::vector<int64_t>& values)
{
    std::string text = "(";
    for (size_t i = 0; i < values.size(); ++i) {
        text += (i > 0 ? ", " : "") + std::to_string(values[i]);
    }
    return text + (values.size() == 1 ? ",)" : ")");
}

std::string PyTuple(const std::vector<std::string>& parts)
{
    std::string text = "(";
    for (size_t i = 0; i < parts.size(); ++i) {
        text += (i > 0 ? ", " : "") + parts[i];
    }
    return text + (parts.size() == 1 ? ",)" : ")");
}

std::string GroupKey(const std::vector<std::string>& parts) { return PyTuple(parts); }

} // namespace sanitizer
} // namespace pypto
