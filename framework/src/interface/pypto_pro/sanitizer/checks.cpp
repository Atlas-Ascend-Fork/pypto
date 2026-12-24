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
#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace pypto {
namespace {

template <typename T, size_t N>
constexpr bool Unique(const std::array<T, N>& values)
{
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (values[i] == values[j]) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

namespace ir {
namespace {

constexpr auto kRecordIds = std::apply(
    [](auto... records) { return std::array{SanitizerRecordTraits<decltype(records)>::kDet...}; }, SanitizerRecords{});

constexpr auto kRecordNames = std::apply(
    [](auto... records) { return std::array{std::string_view(SanitizerRecordTraits<decltype(records)>::kName)...}; },
    SanitizerRecords{});

constexpr bool BuiltinIdsUnchanged()
{
    for (size_t i = 0; i < std::tuple_size_v<BuiltinSanitizerRecords>; ++i) {
        if (kRecordIds[i] != i + 1) {
            return false;
        }
    }
    return true;
}

static_assert(BuiltinIdsUnchanged(), "the wire ids of built-in sanitizer records are fixed");
static_assert(Unique(kRecordIds), "duplicate sanitizer record id");
static_assert(Unique(kRecordNames), "duplicate sanitizer record name");

template <typename Record>
void AddLayout(SanitizerLayouts& layouts)
{
    using Traits = SanitizerRecordTraits<Record>;
    SanitizerFields fields;
    for (uint32_t i = 0; i < sizeof(Record) / sizeof(uint32_t); ++i) {
        fields.emplace_back(Traits::kFieldNames[i], Traits::kFieldSigned[i] ? "s" : "u");
    }
    for (const char* name : kSanitizerTrailingFieldNames) {
        fields.emplace_back(name, "u");
    }
    layouts.emplace(Traits::kDet, std::make_pair(Traits::kName, std::move(fields)));
}

template <typename... Checks>
constexpr auto Collectors(std::tuple<Checks...>)
{
    std::array<Collector, (Checks::kCollectors.size() + ...)> rows{};
    size_t index = 0;
    auto append = [&](const auto& entries) {
        for (const auto& entry : entries) {
            rows[index++] = entry;
        }
    };
    (append(Checks::kCollectors), ...);
    return rows;
}

constexpr auto kCollectors = Collectors(pypto::sanitizer::SanitizerDetectionList{});

constexpr bool ValidCollectors()
{
    for (const auto& row : kCollectors) {
        if (!row.op || !*row.op || !row.collect) {
            return false;
        }
    }
    return true;
}

static_assert(ValidCollectors(), "a sanitizer collector needs an op and a callback");

template <typename Base>
constexpr bool ValidUpgrades()
{
    using Branches = SanitizerRegistry::Branches<Base>;
    return sanitizer::ValidBranchOps(Branches{}, kCollectors);
}

static_assert(std::apply([](auto... bases) { return (ValidUpgrades<decltype(bases)>() && ...); },
                         SanitizerRegistry::Bases{}),
              "each sanitizer branch needs a registered collector for every op and unique ops per base");

} // namespace

uint32_t SanitizerRecordWordCount(uint32_t detId)
{
    static constexpr auto counts = std::apply(
        [](auto... records) { return std::array{SanitizerRecordWordCount<decltype(records)>()...}; },
        SanitizerRecords{});
    for (size_t i = 0; i < kRecordIds.size(); ++i) {
        if (kRecordIds[i] == detId) {
            return counts[i];
        }
    }
    return 0;
}

SanitizerLayouts SanitizerRecordLayouts()
{
    SanitizerLayouts layouts;
    std::apply([&](auto... records) { (AddLayout<decltype(records)>(layouts), ...); }, SanitizerRecords{});
    return layouts;
}

const std::vector<Collector>& CollectorsFor(const std::string& op)
{
    static const auto table = [] {
        std::unordered_map<std::string, std::vector<Collector>> rows;
        for (const auto& row : kCollectors) {
            rows[row.op].push_back(row);
        }
        for (auto& entry : rows) {
            auto& collectors = entry.second;
            std::stable_sort(collectors.begin(), collectors.end(),
                             [](const Collector& a, const Collector& b) { return a.order < b.order; });
        }
        return rows;
    }();
    static const std::vector<Collector> empty;
    const auto it = table.find(op);
    return it == table.end() ? empty : it->second;
}

} // namespace ir

namespace sanitizer {

static_assert(EveryRecordHasDetection<ir::SanitizerRecords, SanitizerDetectionList>::value,
              "every sanitizer record needs a detection");

constexpr auto kCheckNames = std::apply(
    [](auto... checks) { return std::array{std::string_view(decltype(checks)::kName)...}; }, SanitizerDetectionList{});
static_assert(Unique(kCheckNames), "duplicate sanitizer check name");

const std::vector<SanitizerDetectionRow>& Detections()
{
    static const auto table = [] {
        auto rows = std::apply([](auto... checks) { return std::vector{MakeDetection<decltype(checks)>()...}; },
                               SanitizerDetectionList{});
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            return a.order != b.order ? a.order < b.order : std::string_view(a.name) < b.name;
        });
        return rows;
    }();
    return table;
}

} // namespace sanitizer
} // namespace pypto
