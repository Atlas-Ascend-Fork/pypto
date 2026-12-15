/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_pld_window_abi.cpp
 * \brief Host tests for the append-only WindowInfo jetty fields and pool sizing.
 */

#include "gtest/gtest.h"

#include "pld_window_host.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace {

using pypto::pld::EffectiveJettyCount;
using pypto::pld::kDefaultPoolBytes;
using pypto::pld::kRegionAlign;
using pypto::pld::PublishWindowInfo;
using pypto::pld::ResolvePoolBytes;

constexpr uint64_t kSamplePayloadBytes = 4096;
constexpr uint64_t kSampleSignalWords = 8;
constexpr int32_t kSampleJetties = 56;
constexpr uint64_t kLegacyPayloadBytes = 128;
constexpr uint64_t kLegacySignalWords = 4;
constexpr int32_t kLegacyJetties = 12;
constexpr unsigned char kUnwrittenByte = 0xAB;
constexpr uint64_t kExactPoolBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kUnalignedPoolBytes = 33;
constexpr int32_t kIssuerJettyCap = 16;
constexpr size_t kSingleChannel = 1;

TEST(PldWindowAbi, JettyFieldsAreAppendOnly)
{
    static_assert(PYPTO_COMM_ABI_VERSION == 1, "public ABI stayed at 1");
    static_assert(PYPTO_COMM_JETTY_MODE_PER_PEER == 0, "per-peer mode value");
    static_assert(PYPTO_COMM_JETTY_MODE_MULTI_ISSUER == 1, "multi-issuer mode value");
    static_assert(
        offsetof(PyptoCommWindowInfo, descAddr) == offsetof(PyptoCommWindowInfo, abiVersion) + sizeof(uint32_t),
        "descAddr follows abiVersion; lifetime is not in the public Info");
    static_assert(
        offsetof(PyptoCommWindowInfo, jettyMode) == offsetof(PyptoCommWindowInfo, signalWords) + sizeof(uint64_t),
        "jettyMode must follow signalWords");
    static_assert(
        offsetof(PyptoCommWindowInfo, numJetties) == offsetof(PyptoCommWindowInfo, jettyMode) + sizeof(int32_t),
        "numJetties must follow jettyMode");
    static_assert(sizeof(PyptoCommWindowInfo) >= offsetof(PyptoCommWindowInfo, numJetties) + sizeof(int32_t),
                  "Info must cover the appended fields");

    PyptoCommWindowInfo info{};
    EXPECT_EQ(info.structSize, sizeof(info));
    EXPECT_EQ(info.abiVersion, static_cast<uint32_t>(PYPTO_COMM_ABI_VERSION));
    EXPECT_EQ(info.jettyMode, PYPTO_COMM_JETTY_MODE_PER_PEER);
    EXPECT_EQ(info.numJetties, 0);

    PyptoCommWindowSpec spec{};
    EXPECT_EQ(spec.jetties, 0);
    EXPECT_EQ(spec.layer, -1);
    EXPECT_EQ(spec.payloadAddr, 0);
    EXPECT_EQ(spec.signalAddr, 0);
}

TEST(PldWindowAbi, PublishKeepsJettyFieldsForCurrentCaller)
{
    PyptoCommWindowInfo full{};
    full.payloadBytes = kSamplePayloadBytes;
    full.signalWords = kSampleSignalWords;
    full.jettyMode = PYPTO_COMM_JETTY_MODE_MULTI_ISSUER;
    full.numJetties = kSampleJetties;

    PyptoCommWindowInfo out{};
    PublishWindowInfo(full, &out);

    EXPECT_EQ(out.structSize, sizeof(out));
    EXPECT_EQ(out.abiVersion, static_cast<uint32_t>(PYPTO_COMM_ABI_VERSION));
    EXPECT_EQ(out.payloadBytes, kSamplePayloadBytes);
    EXPECT_EQ(out.signalWords, kSampleSignalWords);
    EXPECT_EQ(out.jettyMode, PYPTO_COMM_JETTY_MODE_MULTI_ISSUER);
    EXPECT_EQ(out.numJetties, kSampleJetties);
}

TEST(PldWindowAbi, PublishDoesNotWritePastOlderStructSize)
{
    alignas(PyptoCommWindowInfo) unsigned char raw[sizeof(PyptoCommWindowInfo)];
    std::memset(raw, kUnwrittenByte, sizeof(raw));
    auto* out = reinterpret_cast<PyptoCommWindowInfo*>(raw);
    const auto oldSize = static_cast<uint32_t>(offsetof(PyptoCommWindowInfo, jettyMode));
    out->structSize = oldSize;

    PyptoCommWindowInfo full{};
    full.payloadBytes = kLegacyPayloadBytes;
    full.signalWords = kLegacySignalWords;
    full.jettyMode = PYPTO_COMM_JETTY_MODE_MULTI_ISSUER;
    full.numJetties = kLegacyJetties;
    PublishWindowInfo(full, out);

    EXPECT_EQ(out->structSize, oldSize);
    EXPECT_EQ(out->payloadBytes, kLegacyPayloadBytes);
    EXPECT_EQ(out->signalWords, kLegacySignalWords);
    EXPECT_EQ(raw[offsetof(PyptoCommWindowInfo, jettyMode)], kUnwrittenByte);
    EXPECT_EQ(raw[offsetof(PyptoCommWindowInfo, numJetties)], kUnwrittenByte);
}

TEST(PldWindowAbi, PoolBytesUsePyptoBuffsizeOnly)
{
    const auto unset = ResolvePoolBytes(nullptr);
    EXPECT_FALSE(unset.invalid);
    EXPECT_EQ(unset.bytes, kDefaultPoolBytes);

    const auto exact = ResolvePoolBytes(std::to_string(kExactPoolBytes).c_str());
    EXPECT_FALSE(exact.invalid);
    EXPECT_EQ(exact.bytes, kExactPoolBytes);

    const auto aligned = ResolvePoolBytes(std::to_string(kUnalignedPoolBytes).c_str());
    EXPECT_FALSE(aligned.invalid);
    EXPECT_EQ(aligned.bytes, (kUnalignedPoolBytes + kRegionAlign - 1) / kRegionAlign * kRegionAlign);

    for (const char* bad : {"", "0", "abc", "12abc", "200MB", "-1", "18446744073709551615"}) {
        const auto decision = ResolvePoolBytes(bad);
        EXPECT_TRUE(decision.invalid) << bad;
        EXPECT_EQ(decision.bytes, kDefaultPoolBytes) << bad;
    }
}

TEST(PldWindowAbi, EffectiveJettyCountFollowsTopology)
{
    EXPECT_EQ(EffectiveJettyCount(true, kIssuerJettyCap, kSingleChannel), kIssuerJettyCap);
    EXPECT_EQ(EffectiveJettyCount(false, kIssuerJettyCap, kSingleChannel), static_cast<int32_t>(kSingleChannel));
    EXPECT_EQ(EffectiveJettyCount(false, 0, 0), 0);
}

} // namespace
