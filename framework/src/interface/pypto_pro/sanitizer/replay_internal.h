/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_REPLAY_INTERNAL_H_
#define PYPTO_PRO_SANITIZER_REPLAY_INTERNAL_H_

#include <variant>

#include "pypto_pro/sanitizer/checks.h"
#include "pypto_pro/sanitizer/record_upgrade.h"

namespace pypto {
namespace sanitizer {

template <typename Registry, typename Bases = typename Registry::Bases>
struct RecordTableOf;

template <typename Registry, typename... Bases>
struct RecordTableOf<Registry, std::tuple<Bases...>> {
    using type = std::tuple<Records<typename Registry::template Family<Bases>::Replay>...>;
};

// All branches of a base share one stream in arrival order
using RecordTable = RecordTableOf<ir::SanitizerRegistry>::type;

// A replay slot holds either the record itself or a variant containing its branch's latest version
template <typename Wire, typename Slot>
inline constexpr bool HoldsRecord = std::is_convertible_v<LatestRecord<Wire>, Slot>;

template <typename Wire, typename Table>
struct RecordSlot;

template <typename Wire, typename... Slots>
struct RecordSlot<Wire, std::tuple<Records<Slots>...>> {
    using Matches = decltype(std::tuple_cat(
        std::conditional_t<HoldsRecord<Wire, Slots>, std::tuple<Slots>, std::tuple<>>{}...));
    static_assert(std::tuple_size_v<Matches> == 1, "each sanitizer record must belong to exactly one stream");
    using type = std::tuple_element_t<0, Matches>;
};

template <typename Table, typename Wire>
void StoreRecord(Table& table, const Wire& wire, uint32_t region, uint32_t line)
{
    using Slot = typename RecordSlot<Wire, Table>::type;
    std::get<Records<Slot>>(table).push_back({RecordVersions<Wire>::Upgrade(wire), region, line});
}

// One row of the table for the replay loop; the type-erased form of a detection class
struct SanitizerDetectionRow {
    const char* name;
    const char* level;
    uint32_t order;
    std::vector<Finding> (*run)(const RecordTable&, const ReplayContext&);
};

// Hands a detection the records of its own type; the table keeps it as a plain function pointer
template <typename Detection, typename Registry = ir::SanitizerRegistry>
std::vector<Finding> RunDetection(const typename RecordTableOf<Registry>::type& table, const ReplayContext& ctx)
{
    using Table = typename RecordTableOf<Registry>::type;
    using Record = DetectionRecord<Detection, Registry>;
    using Slot = typename RecordSlot<Record, Table>::type;
    const auto& records = std::get<Records<Slot>>(table);
    if constexpr (std::is_same_v<Record, Slot>) {
        return Detection::Run(records, ctx);
    } else {
        Records<Record> prefix;
        prefix.reserve(records.size());
        for (const auto& item : records) {
            if constexpr (std::is_same_v<Record, std::variant_alternative_t<0, Slot>>) {
                prefix.push_back({ReadPrefix<Record>(item.record), item.region, item.line});
            } else if (const auto* value = std::get_if<LatestRecord<Record>>(&item.record)) {
                prefix.push_back({CopyRecordPrefix<Record>(*value), item.region, item.line});
            }
        }
        return Detection::Run(prefix, ctx);
    }
}

// A detection class names its record type, its name, its level and its check; this adapts it to the table
template <typename Detection>
constexpr SanitizerDetectionRow MakeDetection()
{
    return SanitizerDetectionRow{Detection::kName, LevelName(Detection::kLevel), Detection::kOrder,
                                 &RunDetection<Detection>};
}

// True when some detection of the list handles the record type
template <typename Record, typename List>
struct HasDetectionFor : std::false_type {};
template <typename Record, typename... Detections>
struct HasDetectionFor<Record, std::tuple<Detections...>> {
    using Registry = ir::SanitizerRecordsOf<std::tuple<Detections...>>;
    // A branch reader consumes its prefix from the latest version stored by StoreRecord
    static constexpr bool value = (HoldsRecord<Record, LatestRecord<DetectionRecord<Detections, Registry>>> || ...);
};

// True when every record type of the record list is handled by some detection of the list
template <typename Records, typename List>
struct EveryRecordHasDetection : std::false_type {};
template <typename... Records, typename List>
struct EveryRecordHasDetection<std::tuple<Records...>, List>
    : std::bool_constant<(HasDetectionFor<Records, List>::value && ...)> {};

// Append one decoded record (words excludes the commit marker and starts with the record head)
void AppendRecord(RecordTable& table, uint32_t region, const uint32_t* words, uint32_t count);

const std::vector<SanitizerDetectionRow>& Detections();

// Run the selected detections in order and fold repeats of one diagnostic
std::vector<Finding> RunReplay(const RecordTable& table, const ReplayContext& ctx,
                               const std::vector<SanitizerDetectionRow>& detections = Detections());

} // namespace sanitizer
} // namespace pypto

#endif // PYPTO_PRO_SANITIZER_REPLAY_INTERNAL_H_
