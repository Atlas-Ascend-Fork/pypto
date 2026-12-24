/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_RECORD_UPGRADE_H_
#define PYPTO_PRO_SANITIZER_RECORD_UPGRADE_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "pypto_pro/sanitizer/collectors.h"

namespace pypto {
namespace sanitizer {

template <typename Wire>
struct NextVersion {
    using type = Wire;
};

template <typename Next, auto... Defaults>
struct AppendFields {
    using type = Next;
    static constexpr std::array<int64_t, sizeof...(Defaults)> kDefaults{Defaults...};

    template <typename Wire>
    static constexpr bool IsCompatible()
    {
        using Old = ir::SanitizerRecordTraits<Wire>;
        using New = ir::SanitizerRecordTraits<Next>;
        constexpr auto oldWords = ir::SanitizerRecordWordCount<Wire>();
        constexpr auto newWords = ir::SanitizerRecordWordCount<Next>();
        if (Old::kDet >= New::kDet || newWords <= oldWords || oldWords + sizeof...(Defaults) != newWords) {
            return false;
        }
        for (size_t i = 0; i < std::size(Old::kFieldNames); ++i) {
            if (std::string_view(Old::kFieldNames[i]) != New::kFieldNames[i] ||
                Old::kFieldSigned[i] != New::kFieldSigned[i]) {
                return false;
            }
        }
        return true;
    }

    template <typename Wire>
    static Next Convert(const Wire& wire)
    {
        static_assert(IsCompatible<Wire>(), "a sanitizer extension must preserve the prefix and default each new word");
        return std::apply([&](auto... members) { return Next{wire.*members..., Defaults...}; },
                          ir::SanitizerRecordTraits<Wire>::kFields);
    }
};

template <size_t N, typename... Branches>
constexpr bool ValidBranchOps(std::tuple<Branches...>, const std::array<ir::Collector, N>& collectors)
{
    std::array<std::string_view, (Branches::kOps.size() + ... + 0)> names{};
    size_t count = 0;
    const auto hasCollector = [&](std::string_view op) {
        for (const auto& row : collectors) {
            if (row.op && op == row.op) {
                return true;
            }
        }
        return false;
    };
    const auto add = [&](const auto& ops) {
        for (const auto* op : ops) {
            if (!op || !*op || !hasCollector(op)) {
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                if (names[i] == op) {
                    return false;
                }
            }
            names[count++] = op;
        }
        return !ops.empty();
    };
    return (add(Branches::kOps) && ...);
}

template <typename Wire, typename Upgrade>
uint32_t AppendVersion(const ir::CallPtr& call, std::vector<ir::ExprPtr>& fields)
{
    using Next = typename Upgrade::type;
    static_assert(Upgrade::template IsCompatible<Wire>(), "incompatible sanitizer record extension");
    constexpr auto count = Upgrade::kDefaults.size();
    static_assert(std::tuple_size_v<decltype(Upgrade::kSources)> == count, "each new field needs a source");
    auto values = std::apply([&](const auto&... read) { return std::array<ir::ExprPtr, count>{read(call)...}; },
                             Upgrade::kSources);

    const auto start = fields.size();
    uint32_t id = ir::SanitizerRecordTraits<Next>::kDet;
    if constexpr (!std::is_same_v<Next, typename NextVersion<Next>::type>) {
        id = AppendVersion<Next, NextVersion<Next>>(call, fields);
    }
    // Only a later version of this branch can require defaults for a missing intermediate version
    if (fields.size() == start && std::all_of(values.begin(), values.end(), [](const auto& v) { return !v; })) {
        return ir::SanitizerRecordTraits<Wire>::kDet;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!values[i]) {
            values[i] = ir::collectors::Int64Const(Upgrade::kDefaults[i]);
        }
    }
    fields.insert(fields.begin() + start, values.begin(), values.end());
    return id;
}

template <typename Base, typename Branches>
uint32_t ExtendRecord(const ir::CallPtr& call, std::vector<ir::ExprPtr>& fields)
{
    uint32_t id = ir::SanitizerRecordTraits<Base>::kDet;
    const auto select = [&](const auto& branch) {
        using Branch = std::decay_t<decltype(branch)>;
        const auto& ops = Branch::kOps;
        if (std::find(ops.begin(), ops.end(), call->name_) == ops.end()) {
            return false;
        }
        id = AppendVersion<Base, Branch>(call, fields);
        return true;
    };
    std::apply([&](const auto&... branches) { return (select(branches) || ...); }, Branches{});
    return id;
}

template <typename Registry>
uint32_t SelectRecordLayout(uint32_t detId, const ir::CallPtr& op, std::vector<ir::ExprPtr>& fields)
{
    const auto extend = [&](const auto& wire) {
        using Wire = std::decay_t<decltype(wire)>;
        using Branches = typename Registry::template Branches<Wire>;
        if constexpr (std::tuple_size_v<Branches> != 0) {
            if (detId == ir::SanitizerRecordTraits<Wire>::kDet) {
                detId = ExtendRecord<Wire, Branches>(op, fields);
                return true;
            }
        }
        return false;
    };
    std::apply([&](const auto&... records) { return (extend(records) || ...); }, typename Registry::Bases{});
    return detId;
}

template <typename Wire, typename Next = typename NextVersion<Wire>::type>
struct RecordVersions {
    using Latest = typename RecordVersions<Next>::Latest;
    using Layouts = decltype(std::tuple_cat(std::tuple<Wire>{}, typename RecordVersions<Next>::Layouts{}));

    static Latest Upgrade(const Wire& wire) { return RecordVersions<Next>::Upgrade(NextVersion<Wire>::Convert(wire)); }
};

template <typename Wire>
struct RecordVersions<Wire, Wire> {
    using Latest = Wire;
    using Layouts = std::tuple<Wire>;

    static const Wire& Upgrade(const Wire& wire) { return wire; }
};

template <typename Wire>
using LatestRecord = typename RecordVersions<Wire>::Latest;

template <typename Base, typename Branches>
struct RecordFamily;

template <typename Base, typename... Branches>
struct RecordFamily<Base, std::tuple<Branches...>> {
    using Extensions = decltype(std::tuple_cat(typename RecordVersions<typename Branches::type>::Layouts{}...));
    using Replay = std::conditional_t<sizeof...(Branches) == 0, Base,
                                      std::variant<Base, LatestRecord<typename Branches::type>...>>;
};

// Resolve each base only after every check has declared its upgrades
template <typename Bases, typename Upgrades>
struct RecordSet;

template <typename... Wires, typename... Upgrades>
struct RecordSet<std::tuple<Wires...>, std::tuple<Upgrades...>> {
    using Bases = std::tuple<Wires...>;

    template <typename Base>
    using Branches = decltype(std::tuple_cat(
        std::conditional_t<std::is_same_v<Base, typename Upgrades::Base>, std::tuple<Upgrades>, std::tuple<>>{}...));

    static_assert((std::tuple_size_v<Branches<Wires>> + ... + 0) == sizeof...(Upgrades),
                  "each sanitizer upgrade must reference one registered base");

    template <typename Base>
    using Family = RecordFamily<Base, Branches<Base>>;

    using Layouts = decltype(std::tuple_cat(Bases{}, typename Family<Wires>::Extensions{}...));
};

template <typename Prefix, typename Wire>
Prefix CopyRecordPrefix(const Wire& wire)
{
    static_assert(sizeof(Prefix) <= sizeof(Wire), "record prefix exceeds its source");
    Prefix prefix;
    std::memcpy(static_cast<void*>(&prefix), &wire, sizeof(prefix));
    return prefix;
}

template <typename Base, typename... Branches>
Base ReadPrefix(const std::variant<Base, Branches...>& record)
{
    return std::visit([](const auto& value) { return CopyRecordPrefix<Base>(value); }, record);
}

} // namespace sanitizer
} // namespace pypto

#endif // PYPTO_PRO_SANITIZER_RECORD_UPGRADE_H_
