/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_DETECTION_H_
#define PYPTO_PRO_SANITIZER_DETECTION_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "pypto_pro/sanitizer/collectors.h"
#include "pypto_pro/sanitizer/record_upgrade.h"
#include "pypto_pro/sanitizer/sanitizer_replay.h"

namespace pypto {
namespace sanitizer {

namespace ir = pypto::ir;

// What the checks need beyond the records: the kernel's source file and which regions completed
struct ReplayContext {
    std::string source_file;
    std::optional<std::vector<uint32_t>> complete_regions;

    bool RegionComplete(uint32_t region) const
    {
        if (!complete_regions.has_value()) {
            return true;
        }
        const auto& regions = *complete_regions;
        return std::find(regions.begin(), regions.end(), region) != regions.end();
    }

    std::string Location(uint32_t line) const
    {
        return line > 0 ? source_file + ":" + std::to_string(line) : std::string("<unknown>");
    }

    Finding MakeFinding(uint32_t line, std::string kind, std::string message, std::string hint, std::string groupKey,
                        std::string stopKind = {}) const
    {
        Finding finding;
        finding.kind = std::move(kind);
        finding.message = std::move(message);
        finding.location = Location(line);
        finding.hint = std::move(hint);
        finding.group_key = std::move(groupKey);
        finding.stop_kind = std::move(stopKind);
        return finding;
    }
};

template <typename Record>
struct StampedRecord {
    Record record{};
    uint32_t region = 0;
    uint32_t line = 0; // the source line the device wrote after the struct fields
};

template <typename Record>
using Records = std::vector<StampedRecord<Record>>;

using ir::Collector;
using ir::CollectorContext;

constexpr auto Argument(size_t index, const char* requiredName = nullptr)
{
    return [index, requiredName](const ir::CallPtr& call) {
        return ir::collectors::ReadArgument(call, index, requiredName);
    };
}

constexpr auto ValidDim(size_t index, int axis)
{
    return [read = Argument(index), axis](const ir::CallPtr& call) {
        const auto tile = read(call);
        return tile ? ir::collectors::TileDim(tile, axis) : nullptr;
    };
}

template <typename T = int>
constexpr auto Attribute(const char* name, std::optional<int64_t> fallback = std::nullopt)
{
    return [name, fallback](const ir::CallPtr& call) -> ir::ExprPtr {
        if (call->HasKwarg(name)) {
            return ir::collectors::Int64Const(call->GetKwarg<T>(name));
        }
        return fallback ? ir::collectors::Int64Const(*fallback) : nullptr;
    };
}

constexpr auto IsOp(const char* name)
{
    return [name](const ir::CallPtr& call) { return ir::collectors::Int64Const(call->name_ == name); };
}

template <typename Wire, const auto& Sources>
ir::StmtPtr CollectFields(CollectorContext& ctx, const ir::CallPtr& call)
{
    return std::apply([&](const auto&... read) { return ctx.Log<Wire>(call, read(call)...); }, Sources);
}

enum class Level {
    Error,
    Warning,
};

constexpr const char* LevelName(Level level)
{
    switch (level) {
        case Level::Error:
            return "ERROR";
        case Level::Warning:
            return "WARNING";
        default:
            throw std::logic_error("unknown sanitizer detection level");
    }
}

// A replay-only check inherits empty registration data and follows the built-in checks
struct Check {
    using NewRecords = std::tuple<>;
    using Upgrades = std::tuple<>;
    static constexpr bool kReadFamily = false;
    static constexpr std::array<Collector, 0> kCollectors{};
    static constexpr uint32_t kOrder = 10;
};

// Only the template supplies placeholders. Braces in substituted values are literal
template <typename... Args>
std::string Format(std::string_view pattern, const Args&... args)
{
    std::string text;
    text.reserve(pattern.size());
    const auto append = [&](const auto& value) {
        const auto pos = pattern.find("{}");
        if (pos == std::string_view::npos) {
            throw std::logic_error("too many arguments for sanitizer diagnostic");
        }
        text += pattern.substr(0, pos);
        if constexpr (std::is_integral_v<std::decay_t<decltype(value)>>) {
            text += std::to_string(value);
        } else {
            text += std::string_view(value);
        }
        pattern.remove_prefix(pos + 2);
    };
    (append(args), ...);
    if (pattern.find("{}") != std::string_view::npos) {
        throw std::logic_error("missing argument for sanitizer diagnostic");
    }
    text += pattern;
    return text;
}

// Shared vocabulary of the reports
std::string PipeName(uint32_t pipe);
std::string MemorySpaceName(uint32_t space);
std::string LayoutName(int32_t layout);

// Formatting helpers: the report text is part of the contract, so numbers render as Python printed them
std::string Hex(int64_t value);     // "{x:x}": lowercase, no prefix, no padding ("-1f" when negative)
std::string HeadHex(uint32_t head); // "0x{head:08x}"
std::string PyList(const std::vector<int64_t>& values);      // "[1, 2]"
std::string PyTuple(const std::vector<int64_t>& values);     // "(1, 2)", "(1,)" for one value
std::string PyTuple(const std::vector<std::string>& parts);  // nestable: parts are already rendered values
std::string GroupKey(const std::vector<std::string>& parts); // identity tuple: PyTuple over rendered parts
inline std::string Key(int64_t value) { return std::to_string(value); }

} // namespace sanitizer
} // namespace pypto

#endif // PYPTO_PRO_SANITIZER_DETECTION_H_
