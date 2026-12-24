/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// The baseline holds what the Python replay at commit 78a0e6ab5 produced for the same inputs

#include <algorithm>
#include <any>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op/test_op_helpers.h"
#include "ir/op_attr_types.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "tilefwk/tilefwk_error.h"
#include "pypto_pro/sanitizer/replay_internal.h"

namespace pypto {
namespace sanitizer {

#define TEST_EVENT_FIELDS(FIELD) \
    FIELD(uint32_t, event_id)    \
    FIELD(int32_t, offset)
#define TEST_EVENT_V2_FIELDS(FIELD) \
    TEST_EVENT_FIELDS(FIELD)        \
    FIELD(int32_t, stride)
#define TEST_EVENT_V3_FIELDS(FIELD) \
    TEST_EVENT_V2_FIELDS(FIELD)     \
    FIELD(uint32_t, count)
#define TEST_SIGNAL_FIELDS(FIELD) \
    TEST_EVENT_FIELDS(FIELD)      \
    FIELD(uint32_t, channel)
#define TEST_TILE_SIGNAL_FIELDS(FIELD) \
    PYPTO_TILE_SCALAR_FIELDS(FIELD)    \
    FIELD(int32_t, stride)
PYPTO_SANITIZER_RECORD(TestEvent, 101, TEST_EVENT_FIELDS);
PYPTO_SANITIZER_RECORD(TestEventV2, 102, TEST_EVENT_V2_FIELDS);
PYPTO_SANITIZER_RECORD(TestEventV3, 103, TEST_EVENT_V3_FIELDS);
PYPTO_SANITIZER_RECORD(TestSignal, 104, TEST_SIGNAL_FIELDS);
PYPTO_SANITIZER_RECORD(TestTileSignal, 105, TEST_TILE_SIGNAL_FIELDS);
#undef TEST_TILE_SIGNAL_FIELDS
#undef TEST_SIGNAL_FIELDS
#undef TEST_EVENT_V3_FIELDS
#undef TEST_EVENT_V2_FIELDS
#undef TEST_EVENT_FIELDS

struct EventFields : AppendFields<TestEventV2Record, -1> {
    using Base = TestEventRecord;
    static constexpr std::array kOps = {"test.event"};
    static constexpr auto kSources = std::make_tuple(Attribute("stride"));
};

struct SignalFields : AppendFields<TestSignalRecord, 0U> {
    using Base = TestEventRecord;
    static constexpr std::array kOps = {"test.signal", "test.signal_alias"};
    static constexpr auto kSources = std::make_tuple(Attribute("channel"));
};

struct TileSignalFields : AppendFields<TestTileSignalRecord, -1> {
    using Base = ir::TileScalarRecord;
    static constexpr std::array kOps = {"test.signal"};
    static constexpr auto kSources = std::make_tuple(Attribute("stride"));
};

template <>
struct NextVersion<TestEventV2Record> : AppendFields<TestEventV3Record, 1U> {
    static constexpr auto kSources = std::make_tuple(Argument(1));
};

namespace {

using Json = nlohmann::json;

const Json& Baseline()
{
    static const Json baseline = []() {
        const auto path = std::filesystem::path(SANITIZER_REPLAY_BASELINE_DIR) / "sanitizer_replay_baseline.json";
        std::ifstream file(path);
        EXPECT_TRUE(file.is_open()) << path.string();
        return Json::parse(file);
    }();
    return baseline;
}

// The baseline stores Python tuples as nested JSON lists; the C++ findings carry their canonical tuple text
std::string KeyText(const Json& value)
{
    if (value.is_array()) {
        std::string text = "(";
        for (size_t i = 0; i < value.size(); ++i) {
            text += (i > 0 ? ", " : "") + KeyText(value[i]);
        }
        return text + (value.size() == 1 ? ",)" : ")");
    }
    return value.is_string() ? value.get<std::string>() : value.dump();
}

std::string Describe(const Finding& finding)
{
    return finding.kind + " | " + finding.message + " | " + finding.location + " | " + finding.hint + " | " +
           finding.level + " | hits=" + std::to_string(finding.hits) + " | key=" + finding.group_key;
}

void ExpectFindings(const Json& expected, const std::vector<Finding>& actual, const std::string& name)
{
    ASSERT_EQ(expected.size(), actual.size()) << name << ": finding count differs";
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto& reference = expected[i];
        const Finding want{reference.at("kind").get<std::string>(),     reference.at("message").get<std::string>(),
                           reference.at("location").get<std::string>(), reference.at("hint").get<std::string>(),
                           reference.at("level").get<std::string>(),    reference.at("hits").get<int64_t>(),
                           KeyText(reference.at("group_key"))};
        EXPECT_EQ(Describe(want), Describe(actual[i])) << name << ": finding " << i;
    }
}

RecordTable TableFrom(const Json& records)
{
    RecordTable table;
    for (const auto& record : records) {
        const auto words = record.at("words").get<std::vector<uint32_t>>();
        AppendRecord(table, record.at("region").get<uint32_t>(), words.data(), static_cast<uint32_t>(words.size()));
    }
    return table;
}

Bytes BytesFrom(const std::string& hex)
{
    Bytes bytes;
    bytes.reserve(hex.size() / 2);
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        bytes.push_back(static_cast<char>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return bytes;
}

std::vector<Bytes> ChunksFrom(const Json& chunks)
{
    std::vector<Bytes> result;
    for (const auto& chunk : chunks) {
        result.push_back(BytesFrom(chunk.get<std::string>()));
    }
    return result;
}

std::string CaseName(size_t index)
{
    const auto& reference = Baseline().at(index);
    return reference.at("level").get<std::string>() + "/" + std::to_string(index) + "/" +
           reference.at("name").get<std::string>();
}

// The recorded context of a case: the source file and, when it was recorded, which regions had completed
ReplayContext ContextFrom(const Json& reference)
{
    ReplayContext ctx;
    ctx.source_file = reference.at("ctx").at("source_file").get<std::string>();
    if (!reference.at("ctx").at("complete_regions").is_null()) {
        ctx.complete_regions = reference.at("ctx").at("complete_regions").get<std::vector<uint32_t>>();
    }
    return ctx;
}

std::optional<uint32_t> OptionalWord(const Json& value)
{
    return value.is_null() ? std::nullopt : std::optional<uint32_t>(value.get<uint32_t>());
}

// Writes each field's position through the field list, then checks that memory holds 0, 1, 2, ... in order
template <typename Record>
void ExpectFieldListFollowsMemberOrder()
{
    Record record{};
    std::apply(
        [&](auto... fields) {
            uint32_t index = 0;
            ((record.*fields = index++), ...);
        },
        ir::SanitizerRecordTraits<Record>::kFields);
    std::vector<uint32_t> words(sizeof(Record) / sizeof(uint32_t));
    std::memcpy(words.data(), &record, sizeof(Record));
    for (uint32_t word = 0; word < words.size(); ++word) {
        EXPECT_EQ(words[word], word) << typeid(Record).name() << " field " << word;
    }
}

struct EventOwner : Check {
    using Record = TestEventRecord;
    using NewRecords = std::tuple<TestEventRecord>;
    static constexpr bool kReadFamily = true;

    template <typename Slot>
    static std::vector<Finding> Run(const Records<Slot>& records, const ReplayContext&)
    {
        EXPECT_EQ(records.size(), 4u);
        if (records.size() != 4) {
            return {};
        }
        EXPECT_TRUE(std::holds_alternative<TestEventRecord>(records[0].record));
        const auto& current = std::get<TestEventV3Record>(records[1].record);
        EXPECT_EQ(current.stride, 0);
        EXPECT_EQ(current.count, 0u);
        EXPECT_EQ(std::get<TestSignalRecord>(records[2].record).channel, 8u);
        const auto& upgraded = std::get<TestEventV3Record>(records[3].record);
        EXPECT_EQ(upgraded.stride, 8);
        EXPECT_EQ(upgraded.count, 1u);
        return {};
    }
};

struct EventReader : Check {
    using Record = TestEventRecord;

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext&)
    {
        EXPECT_EQ(records.size(), 4u);
        if (records.size() == 4) {
            EXPECT_EQ(records[0].record.offset, -4);
            EXPECT_EQ(records[1].record.offset, 7);
            EXPECT_EQ(records[2].record.offset, 6);
            EXPECT_EQ(records[3].record.offset, -5);
            EXPECT_EQ(records[3].line, 23u);
            EXPECT_EQ(records[3].region, 1u);
        }
        return {};
    }
};

struct EventPrefixOwner : EventReader {
    using NewRecords = std::tuple<TestEventRecord>;
};

struct StrideReader : Check {
    using Record = TestEventV2Record;
    using Upgrades = std::tuple<EventFields>;

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext&)
    {
        EXPECT_EQ(records.size(), 2u);
        if (records.size() == 2) {
            EXPECT_EQ(records[0].record.stride, 0);
            EXPECT_EQ(records[0].line, 20u);
            EXPECT_EQ(records[1].record.stride, 8);
            EXPECT_EQ(records[1].region, 1u);
        }
        return {};
    }
};

struct SignalReader : Check {
    using Record = TestSignalRecord;
    using Upgrades = std::tuple<SignalFields>;

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx)
    {
        std::vector<Finding> findings;
        for (const auto& item : records) {
            const auto& rec = item.record;
            if (rec.channel > rec.event_id) {
                findings.push_back(ctx.MakeFinding(item.line, "TEST_CHANNEL",
                                                   Format("channel {} exceeds event {}", rec.channel, rec.event_id), {},
                                                   GroupKey({Key(item.region)})));
            }
        }
        return findings;
    }
};

struct TileSignalReader : Check {
    using Record = TestTileSignalRecord;
    using Upgrades = std::tuple<TileSignalFields>;
};

using EventChecks = std::tuple<StrideReader, EventOwner, EventReader, SignalReader>;
using EventRegistry = ir::SanitizerRecordsOf<EventChecks>;

using namespace ir::test_helpers;

int64_t EvalViewField(const ir::ExprPtr& expr)
{
    if (auto value = ir::As<ir::ConstInt>(expr)) {
        return value->value_;
    }
    if (auto add = ir::As<ir::Add>(expr)) {
        return EvalViewField(add->left_) + EvalViewField(add->right_);
    }
    if (auto sub = ir::As<ir::Sub>(expr)) {
        return EvalViewField(sub->left_) - EvalViewField(sub->right_);
    }
    if (auto mul = ir::As<ir::Mul>(expr)) {
        return EvalViewField(mul->left_) * EvalViewField(mul->right_);
    }
    ADD_FAILURE() << "unexpected expression in a static view record";
    return 0;
}

void ExpectViewRecord(const ir::CallPtr& view, int32_t footprint, int32_t capacity, size_t expectedFindings)
{
    auto region = ir::test_helpers::MakePtrVar("region", ir::DataType::INT8);
    auto logCapacity = ir::test_helpers::MakeScalarVar("log_capacity", ir::DataType::INT64);
    uint32_t tileCount = 0;
    CollectorContext ctx(region, logCapacity, view->GetType(), tileCount);
    const auto& collectors = ir::CollectorsFor(view->name_);
    ASSERT_FALSE(collectors.empty());
    auto stmt = ir::As<ir::AssignStmt>(collectors.front().collect(ctx, view));
    ASSERT_NE(stmt, nullptr);
    auto log = ir::As<ir::Call>(stmt->value_);
    ASSERT_NE(log, nullptr);
    ASSERT_EQ(log->name_, "block.sanitizer_log");

    // Skip the log region and capacity between the payload and the source line
    std::array<uint32_t, 1 + ir::SanitizerRecordWordCount<ir::ViewShapeRecord>()> words{};
    ASSERT_EQ(log->args_.size(), words.size() + 2);
    for (size_t i = 0; i < words.size(); ++i) {
        const auto& arg = i + 1 == words.size() ? log->args_.back() : log->args_[i];
        words[i] = static_cast<uint32_t>(EvalViewField(arg));
    }
    RecordTable table;
    AppendRecord(table, 0, words.data(), words.size());
    const auto& records = std::get<Records<ir::ViewShapeRecord>>(table);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records.front().record.fp_bytes, footprint);
    EXPECT_EQ(records.front().record.src_bytes, capacity);
    const auto findings = RunReplay(table, {"kernel.py", std::nullopt});
    ASSERT_EQ(findings.size(), expectedFindings);
    if (!findings.empty()) {
        EXPECT_EQ(findings.front().kind, "GM_OUT_OF_BOUNDS");
    }
}

TEST(SanitizerReplay, FormatPreservesIntegerRangeAndLiteralValues)
{
    EXPECT_EQ(Format("{} {} {}", INT64_MIN, UINT64_MAX, "a{}b"), "-9223372036854775808 18446744073709551615 a{}b");
}

TEST(SanitizerReplay, FormatRejectsArgumentCountMismatch)
{
    EXPECT_THROW(Format("{} {}", 1), std::logic_error);
    EXPECT_THROW(Format("{}", 1, 2), std::logic_error);
}

TEST(SanitizerReplay, ValidDimReadsTheSelectedTileAtItsActualRank)
{
    const auto span = ir::Span::Unknown();
    const auto check = [&](ir::Layout layout, const std::vector<int64_t>& shape) {
        ir::HardwareInfo hw;
        hw.convLayout = static_cast<int>(layout);
        const ir::TileType type(shape, ir::DataType::FP16, std::nullopt, std::nullopt, hw);
        auto tile = std::make_shared<ir::Var>("tile", std::make_shared<ir::MutexTileType>(type, 1), span);
        const std::vector<ir::ExprPtr> args{ir::collectors::Int64Const(0), tile};
        const auto call = std::make_shared<ir::Call>("test.event", args, span);
        const auto rank = static_cast<int>(shape.size());
        for (int axis = 0; axis < rank; ++axis) {
            auto dim = ir::As<ir::Call>(ValidDim(1, axis)(call));
            ASSERT_NE(dim, nullptr);
            EXPECT_EQ(dim->name_, "block.tile_valid_shape");
            ASSERT_EQ(dim->args_.size(), 1u);
            EXPECT_EQ(dim->args_[0], tile);
            EXPECT_EQ(dim->GetKwarg<int>("axis"), axis);
        }
        EXPECT_THROW(ValidDim(1, -1)(call), npu::tile_fwk::Error);
        EXPECT_THROW(ValidDim(1, rank)(call), npu::tile_fwk::Error);
        EXPECT_THROW(ValidDim(0, 0)(call), npu::tile_fwk::Error);
        EXPECT_EQ(ValidDim(2, 0)(call), nullptr);
    };
    check(ir::Layout::NC1HWC0, {1, 2, 8, 8, 16});
    check(ir::Layout::NDC1HWC0, {1, 1, 2, 8, 8, 16});
    check(ir::Layout::FRACTAL_Z, {18, 1, 16, 16});
    check(ir::Layout::FRACTAL_Z, {2, 3, 3, 16, 16});
    check(ir::Layout::FRACTAL_Z_3D, {18, 1, 16, 16});
}

TEST(SanitizerReplay, NonConvTileExposesOnlyRowAndColumnEvenWithHigherRankIR)
{
    const auto span = ir::Span::Unknown();
    const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{2, 4, 8}, ir::DataType::FP16, std::nullopt,
                                                     std::nullopt);
    const auto tile = std::make_shared<ir::Var>("tile", type, span);
    const auto call = std::make_shared<ir::Call>("test.event", std::vector<ir::ExprPtr>{tile}, span);
    EXPECT_NE(ValidDim(0, 0)(call), nullptr);
    EXPECT_NE(ValidDim(0, 1)(call), nullptr);
    EXPECT_THROW(ValidDim(0, 2)(call), npu::tile_fwk::Error);
}

TEST(SanitizerReplay, NewArgumentsExtendOnlyTheMatchingCall)
{
    const auto span = ir::Span::Unknown();
    const auto event = ir::collectors::Int64Const(2);
    const auto offset = ir::collectors::Int64Const(-4);
    const std::vector<ir::ExprPtr> args{event};
    const std::vector<std::pair<std::string, std::any>> kwargs{{"stride", 0}};
    const auto legacy = std::make_shared<ir::Call>("test.event", args, span);
    const auto other = std::make_shared<ir::Call>("test.other", args, kwargs, span);
    const auto current = std::make_shared<ir::Call>("test.event", args, kwargs, span);
    std::vector<ir::ExprPtr> fields{event, offset};
    EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, legacy, fields), 101u);
    EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, other, fields), 101u);
    ASSERT_EQ(fields.size(), 2u);
    EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, current, fields), 102u);
    ASSERT_EQ(fields.size(), 3u);
    const auto stride = ir::As<ir::ConstInt>(fields[2]);
    ASSERT_NE(stride, nullptr);
    EXPECT_EQ(stride->value_, 0);
}

TEST(SanitizerReplay, LaterArgumentKeepsDynamicExpressionAndFillsMissingIntermediateField)
{
    const auto span = ir::Span::Unknown();
    const auto event = ir::collectors::Int64Const(2);
    const auto offset = ir::collectors::Int64Const(-4);
    const auto count = std::make_shared<ir::Var>("count", std::make_shared<ir::ScalarType>(ir::DataType::INT32), span);
    const auto call = std::make_shared<ir::Call>("test.event", std::vector<ir::ExprPtr>{event, count}, span);
    std::vector<ir::ExprPtr> fields{event, offset};
    EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, call, fields), 103u);
    ASSERT_EQ(fields.size(), 4u);
    EXPECT_EQ(fields[0], event);
    EXPECT_EQ(fields[1], offset);
    const auto stride = ir::As<ir::ConstInt>(fields[2]);
    ASSERT_NE(stride, nullptr);
    EXPECT_EQ(stride->value_, -1);
    EXPECT_EQ(fields[3], count);
}

TEST(SanitizerReplay, BranchesSelectOnlyTheirOwnFieldsAndBase)
{
    const auto span = ir::Span::Unknown();
    const auto event = ir::collectors::Int64Const(2);
    const auto offset = ir::collectors::Int64Const(-4);
    const std::vector<ir::ExprPtr> args{event, offset};
    const std::vector<std::pair<std::string, std::any>> kwargs{{"stride", 8}, {"channel", 3}};
    for (const auto* name : SignalFields::kOps) {
        auto call = std::make_shared<ir::Call>(name, args, kwargs, span);
        std::vector<ir::ExprPtr> fields{event, offset};
        EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, call, fields), 104u);
        ASSERT_EQ(fields.size(), 3u);
        const auto channel = ir::As<ir::ConstInt>(fields[2]);
        ASSERT_NE(channel, nullptr);
        EXPECT_EQ(channel->value_, 3);
        EXPECT_EQ(SelectRecordLayout<EventRegistry>(5, call, fields), 5u);
        EXPECT_EQ(fields.size(), 3u);
    }

    auto call = std::make_shared<ir::Call>("test.signal", args, span);
    std::vector<ir::ExprPtr> fields{event, offset};
    EXPECT_EQ(SelectRecordLayout<EventRegistry>(101, call, fields), 101u);
    EXPECT_EQ(fields.size(), 2u);
}

TEST(SanitizerReplay, SameOpSelectsAnIndependentBranchForEachBase)
{
    using Checks = std::tuple<SignalReader, TileSignalReader, EventReader, EventOwner, StrideReader>;
    using Registry = ir::SanitizerRecordsOf<Checks>;
    const auto span = ir::Span::Unknown();
    const auto value = ir::collectors::Int64Const(2);
    const std::vector<std::pair<std::string, std::any>> kwargs{{"stride", 8}, {"channel", 3}};
    const auto call = std::make_shared<ir::Call>("test.signal", std::vector<ir::ExprPtr>{value}, kwargs, span);
    std::vector<ir::ExprPtr> event{value, value};
    std::vector<ir::ExprPtr> tile{value, value, value};
    EXPECT_EQ(SelectRecordLayout<Registry>(101, call, event), 104u);
    EXPECT_EQ(SelectRecordLayout<Registry>(5, call, tile), 105u);
    ASSERT_EQ(event.size(), 3u);
    ASSERT_EQ(tile.size(), 4u);
    const auto channel = ir::As<ir::ConstInt>(event.back());
    const auto stride = ir::As<ir::ConstInt>(tile.back());
    ASSERT_NE(channel, nullptr);
    ASSERT_NE(stride, nullptr);
    EXPECT_EQ(channel->value_, 3);
    EXPECT_EQ(stride->value_, 8);
}

TEST(SanitizerReplay, BranchesRequireDistinctOpsAndCompatibleLayouts)
{
    constexpr auto collect = [](CollectorContext&, const ir::CallPtr&) -> ir::StmtPtr { return nullptr; };
    constexpr std::array collectors = {Collector{"test.event", collect}, Collector{"test.signal", collect},
                                       Collector{"test.signal_alias", collect}};
    using Branches = EventRegistry::Branches<TestEventRecord>;
    EXPECT_TRUE(ValidBranchOps(Branches{}, collectors));
    EXPECT_FALSE((ValidBranchOps(std::tuple<EventFields, SignalFields, EventFields>{}, collectors)));
    EXPECT_FALSE(ValidBranchOps(Branches{}, std::array{collectors[0], collectors[1]}));
    EXPECT_FALSE((AppendFields<TestEventV3Record, 1U>::IsCompatible<TestEventRecord>()));
    EXPECT_FALSE((AppendFields<TestEventV3Record, 1U>::IsCompatible<ir::TileScalarRecord>()));
    EXPECT_FALSE((AppendFields<TestSignalRecord>::IsCompatible<TestEventV2Record>()));
    EXPECT_TRUE((HasDetectionFor<TestSignalRecord, EventChecks>::value));
    EXPECT_TRUE((HasDetectionFor<TestEventV3Record, EventChecks>::value));
    EXPECT_FALSE((HasDetectionFor<TestSignalRecord, std::tuple<EventOwner, StrideReader>>::value));
    using Layouts = EventRegistry::Family<TestEventRecord>::Extensions;
    EXPECT_TRUE((std::is_same_v<Layouts, std::tuple<TestEventV2Record, TestEventV3Record, TestSignalRecord>>));
}

TEST(SanitizerReplay, OlderBranchReaderCoversItsSuccessorsWithoutAFamilyReader)
{
    using Checks = std::tuple<EventPrefixOwner, StrideReader, SignalReader>;
    using Registry = ir::SanitizerRecordsOf<Checks>;
    using Layouts = Registry::Family<TestEventRecord>::Extensions;
    EXPECT_TRUE((EveryRecordHasDetection<Layouts, Checks>::value));
    EXPECT_FALSE((HasDetectionFor<TestSignalRecord, std::tuple<EventPrefixOwner, StrideReader>>::value));
}

TEST(SanitizerReplay, ExtensionsShareOneOrderedStreamWithPrefixReaders)
{
    using Table = RecordTableOf<EventRegistry>::type;
    EXPECT_EQ(std::tuple_size_v<Table>, std::tuple_size_v<ir::BuiltinSanitizerRecords> + 1);
    Table table;
    StoreRecord(table, TestEventRecord{2, -4}, 0, 19);
    StoreRecord(table, TestEventV3Record{2, 7, 0, 0}, 0, 20);
    StoreRecord(table, TestSignalRecord{2, 6, 8}, 0, 21);
    StoreRecord(table, TestEventV2Record{3, -5, 8}, 1, 23);
    EXPECT_TRUE((RunDetection<EventOwner, EventRegistry>(table, {}).empty()));
    EXPECT_TRUE((RunDetection<EventReader, EventRegistry>(table, {}).empty()));
    EXPECT_TRUE((RunDetection<StrideReader, EventRegistry>(table, {}).empty()));
    const auto findings = RunDetection<SignalReader, EventRegistry>(table, {"events.py", std::nullopt});
    ASSERT_EQ(findings.size(), 1u);
    EXPECT_EQ(findings[0].message, "channel 8 exceeds event 2");
    EXPECT_EQ(findings[0].location, "events.py:21");
}

TEST(SanitizerReplay, GmReplayKeepsOrdinaryAndMergedWindowsDistinct)
{
    // Three rows exceed the two-matrix axis only when there is one row per matrix
    const uint32_t plain[] = {ir::SanitizerRecordHead(1), 3, 0, 0, 0, 0, 0, 2, 2, 4, 0, 0, 3, 4, 0, 2, 19};
    const uint32_t merged[] = {ir::SanitizerRecordHead(10), 3, 0, 0, 0, 0, 0, 2, 2, 4, 0, 0, 3, 4, 0, 2, 2, 20};
    RecordTable table;
    AppendRecord(table, 0, plain, std::size(plain));
    AppendRecord(table, 0, merged, std::size(merged));
    const auto& records = std::get<Records<DetectionRecord<checks::gm_bounds::Detection>>>(table);
    ASSERT_EQ(records.size(), 2u);
    EXPECT_TRUE(std::holds_alternative<ir::GmAccessRecord>(records[0].record));
    EXPECT_EQ(std::get<LatestRecord<GmAccessV2Record>>(records[1].record).nd_inner, 2u);
    EXPECT_EQ(records[1].line, 20u);
    const auto findings = RunReplay(table, {"kernel.py", std::nullopt});
    ASSERT_EQ(findings.size(), 1u);
    EXPECT_EQ(findings[0].kind, "GM_OUT_OF_BOUNDS");
    EXPECT_EQ(findings[0].location, "kernel.py:19");
}

TEST(SanitizerReplay, MakeTensorChecksByteFootprintAgainstLogicalTensorSize)
{
    auto& reg = ir::OpRegistry::GetInstance();
    auto src = MakeTensorVar("src", {2, 3}, ir::DataType::FP32);
    auto shape = MakeIntTuple({2, 3});
    auto compact = reg.Create("ptr.make_tensor", {src, shape, MakeIntTuple({})}, Sp());
    ExpectViewRecord(compact, 24, 24, 0);

    auto wide = reg.Create("ptr.make_tensor", {src, shape, MakeIntTuple({12, 1})}, {{"dtype", ir::DataType::FP16}},
                           Sp());
    ExpectViewRecord(wide, 30, 24, 1);
}

TEST(SanitizerReplay, MakeTensorDistinguishesRawPointerAndStridedSource)
{
    auto& reg = ir::OpRegistry::GetInstance();
    auto ptr = MakePtrVar("ptr", ir::DataType::FP16);
    auto src = reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({2, 3}), MakeIntTuple({8, 1})}, Sp());
    ExpectViewRecord(src, 22, -1, 0);

    auto view = reg.Create("ptr.make_tensor", {src, MakeIntTuple({11}), MakeIntTuple({})}, Sp());
    ExpectViewRecord(view, 22, 22, 0);
}

TEST(SanitizerReplay, MakeTensorUsesMemRefCapacityBeforeViewStride)
{
    auto memref = std::make_shared<ir::MemRef>(ir::MemorySpace::DDR, ir::collectors::Int64Const(0), 32);
    ir::TensorView layout({ir::collectors::Int64Const(8), ir::collectors::Int64Const(1)}, ir::Layout::ND);
    auto type = std::make_shared<ir::TensorType>(std::vector<int64_t>{2, 3}, ir::DataType::FP16, memref, layout);
    auto src = std::make_shared<ir::Var>("src", type, Sp());
    auto& reg = ir::OpRegistry::GetInstance();
    auto view = reg.Create("ptr.make_tensor", {src, MakeIntTuple({16}), MakeIntTuple({})}, Sp());
    ExpectViewRecord(view, 32, 32, 0);
}

TEST(SanitizerReplay, EachCollectorIsRegisteredOncePerOp)
{
    const auto check = [](const auto& entries) {
        for (const auto& entry : entries) {
            const std::string op = entry.op;
            const auto& rows = ir::CollectorsFor(op);
            const auto same = [&](const ir::Collector& row) { return row.collect == entry.collect; };
            EXPECT_EQ(std::count_if(rows.begin(), rows.end(), same), 1) << op;
        }
    };
    std::apply([&](auto... checks) { (check(decltype(checks)::kCollectors), ...); }, SanitizerDetectionList{});
}

TEST(SanitizerReplay, AccessCollectorsPrecedePhaseCollectors)
{
    const auto store = ir::CollectorsFor("block.store");
    const auto move = ir::CollectorsFor("block.move");
    const auto insert = ir::CollectorsFor("block.insert");
    ASSERT_GE(store.size(), 2u);
    ASSERT_GE(move.size(), 2u);
    ASSERT_GE(insert.size(), 2u);
    EXPECT_EQ(store[0].collect, &checks::gm_bounds::Detection::Collect);
    EXPECT_EQ(store[1].collect, (&checks::phase_state_machine::Detection::Collect<ir::PhaseOpKind::Store, 1>));
    EXPECT_EQ(move[0].collect, &checks::tile_bounds::Detection::CollectMove);
    EXPECT_EQ(move[1].collect, (&checks::phase_state_machine::Detection::Collect<ir::PhaseOpKind::Move, 1>));
    EXPECT_EQ(insert[0].collect, &checks::tile_bounds::Detection::CollectInsert);
    EXPECT_EQ(insert[1].collect, (&checks::phase_state_machine::Detection::Collect<ir::PhaseOpKind::Insert, 1>));
}

TEST(SanitizerReplay, FieldListsFollowTheDeclaredMemberOrder)
{
    std::apply([](auto... records) { (ExpectFieldListFollowsMemberOrder<decltype(records)>(), ...); },
               ir::SanitizerRecords{});
}

TEST(SanitizerReplay, ReportOrderIsIndependentOfRecordIds)
{
    RecordTable table;
    StoreRecord(table, ir::MutexAccessRecord{3, 1, 1}, 0, 30);
    StoreRecord(table, ir::ViewShapeRecord{4, 0, 0, 0, 0, 2, 0, 0, 0, 0, 16, 8}, 0, 40);
    StoreRecord(table, ir::TileScalarRecord{1, 32, 32}, 0, 50);
    StoreRecord(table, ir::ScalarAxisRecord{0, 0, 0, 4, 0, 4, 0}, 0, 90);

    const auto findings = RunReplay(table, {"kernel.py", std::nullopt});
    ASSERT_EQ(findings.size(), 4u);
    EXPECT_EQ(findings[0].location, "kernel.py:50");
    EXPECT_EQ(findings[1].location, "kernel.py:90");
    EXPECT_EQ(findings[2].location, "kernel.py:40");
    EXPECT_EQ(findings[3].location, "kernel.py:30");
}

TEST(SanitizerReplay, SliceBitAddressBeyondInt64)
{
    constexpr int32_t extent = 1 << 30;
    ir::TileAccessRecord slice{};
    slice.layout_kind = static_cast<int32_t>(ir::Layout::ND);
    slice.dim_row = INT32_MAX;
    slice.dim_col = extent;
    slice.shape_col = extent;
    slice.off_row = extent;
    slice.dtype_bits = 8;

    RecordTable table;
    StoreRecord(table, slice, 0, 10);
    slice.base_addr = 1;
    StoreRecord(table, slice, 0, 20);
    constexpr int32_t wideExtent = 3 << 29;
    slice.off_row = wideExtent;
    slice.dim_col = wideExtent;
    slice.shape_col = wideExtent;
    slice.dtype_bits = 64;
    StoreRecord(table, slice, 0, 30);

    const auto findings = RunReplay(table, {"kernel.py", std::nullopt});
    ASSERT_EQ(findings.size(), 2u);
    EXPECT_EQ(findings[0].kind, "TILE_SLICE_UNALIGNED");
    EXPECT_EQ(findings[0].message, "Tile ND slice start [1073741824, 0] bit address 9223372036854775816 "
                                   "is not 32-byte (256-bit) aligned");
    EXPECT_EQ(findings[0].location, "kernel.py:20");
    EXPECT_EQ(findings[1].kind, "TILE_SLICE_UNALIGNED");
    EXPECT_EQ(findings[1].message, "Tile ND slice start [1610612736, 0] bit address 166020696663385964552 "
                                   "is not 32-byte (256-bit) aligned");
    EXPECT_EQ(findings[1].location, "kernel.py:30");
}

TEST(SanitizerReplay, ReportFailsWhenBufferedHeaderCannotBeWritten)
{
    if (!std::filesystem::is_character_file("/dev/full")) {
        GTEST_SKIP() << "/dev/full is unavailable";
    }
    const bool written = BuildReportFile({}, "/dev/full", true);
    const int error = errno;
    EXPECT_FALSE(written);
    EXPECT_TRUE(error == ENOSPC || error == EIO);
}

// A case is identified by its index so that a failing run names the baseline entry
class SanitizerReplayBaseline : public ::testing::TestWithParam<size_t> {};

TEST_P(SanitizerReplayBaseline, ReproducesThePythonReplay)
{
    const auto& reference = Baseline().at(GetParam());
    const std::string level = reference.at("level").get<std::string>();
    const std::string name = CaseName(GetParam());
    if (level == "check") {
        RecordTable table = TableFrom(reference.at("records"));
        const auto& expected = reference.at("findings");
        const ReplayContext ctx = ContextFrom(reference);
        for (const auto& detection : Detections()) {
            if (detection.name != reference.at("name").get<std::string>()) {
                continue;
            }
            // A check called on its own leaves the level at the Finding default; the table assigns it in replay
            std::vector<Finding> actual = detection.run(table, ctx);
            ExpectFindings(expected, actual, name);
            return;
        }
        FAIL() << name << ": no detection of that name";
    }
    if (level == "replay") {
        const auto& records = reference.at("records");
        if (records.size() == 1 && records.at(0).contains("unencodable")) {
            ASSERT_EQ(records.at(0).at("unencodable"), "_Record");
            // The Python baseline injected three findings from a synthetic detection without a wire record
            const auto run = [](const RecordTable&, const ReplayContext& ctx) {
                const auto first = ctx.MakeFinding(10, "PHASE_MISMATCH", "mode mismatch", "fix mode", "()");
                const auto second = ctx.MakeFinding(10, "PHASE_MISMATCH", "contract mismatch", "fix tile", "()");
                return std::vector<Finding>{first, second, first};
            };
            const auto actual = RunReplay({}, ContextFrom(reference), {{"synthetic", "ERROR", 1, run}});
            ExpectFindings(reference.at("findings"), actual, name);
            return;
        }
        ExpectFindings(reference.at("findings"), RunReplay(TableFrom(records), ContextFrom(reference)), name);
        return;
    }
    if (level == "regions") {
        ReplayResult result = ReplayRegions(
            ChunksFrom(reference.at("chunks")), reference.at("source_file").get<std::string>(),
            reference.at("execution_complete").get<bool>(), OptionalWord(reference.at("max_records")));
        const auto& evidence = reference.at("evidence");
        ASSERT_EQ(evidence.size(), result.evidence.size()) << name << ": evidence count differs";
        for (size_t i = 0; i < evidence.size(); ++i) {
            EXPECT_EQ(evidence[i].at("status").get<std::string>(), result.evidence[i].status) << name;
            EXPECT_EQ(evidence[i].at("valid_records").get<uint32_t>(), result.evidence[i].valid_records) << name;
            EXPECT_EQ(evidence[i].at("attempted_records").get<uint32_t>(), result.evidence[i].attempted_records)
                << name;
            EXPECT_EQ(evidence[i].at("dropped_records").get<uint32_t>(), result.evidence[i].dropped_records) << name;
            EXPECT_EQ(evidence[i].at("reason").get<std::string>(), result.evidence[i].reason) << name;
            EXPECT_EQ(evidence[i].at("valid_words").get<uint32_t>(), result.evidence[i].valid_words) << name;
        }
        ExpectFindings(reference.at("findings"), result.findings, name);
        return;
    }
    if (level == "scan") {
        const Bytes bytes = BytesFrom(reference.at("bin_hex").get<std::string>());
        const auto source_file = reference.at("source_file").get<std::string>();
        if (!reference.at("error").is_null()) {
            try {
                ScanReport(bytes, source_file);
                FAIL() << name << ": expected a report error";
            } catch (const ReportError& error) {
                EXPECT_EQ(reference.at("error").at("message").get<std::string>(), error.message) << name;
                ExpectFindings(reference.at("error").at("findings"), error.findings, name + " (error findings)");
            }
            return;
        }
        ExpectFindings(reference.at("findings"), ScanReport(bytes, source_file).findings, name);
        return;
    }
    FAIL() << name << ": unknown baseline level";
}

INSTANTIATE_TEST_SUITE_P(SanitizerReplay, SanitizerReplayBaseline, ::testing::Range(size_t{0}, Baseline().size()));

} // namespace
} // namespace sanitizer
} // namespace pypto
