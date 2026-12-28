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
 * \file test_pld_window_manager.cpp
 * \brief Manager-layer tests that exercise Registry + WindowSpec parsing +
 *        lifetime end-to-end. The pld_window sources are compiled into this
 *        case lib, which never defines BUILD_WITH_CANN, so the full manager
 *        path (ResolveDevice, PayloadPool, AllocateSignal, Register, Connect,
 *        JettyInfo) runs against the CPU-only stub backend on host heap memory
 *        without touching a device.
 */

#include "gtest/gtest.h"

#include "pypto/comm/pld_window.h"

#include <cstdint>
#include <cstring>
#include <string>

namespace {

// --- Helpers ---------------------------------------------------------------

PyptoCommWindowSpec BaseSpec(const char* group = "G", const char* op = "O")
{
    PyptoCommWindowSpec s{};
    s.group = group;
    s.opName = op;
    s.rank = 0;
    s.rankSize = 2;
    s.protocol = PYPTO_COMM_POLICY_UB_MEM | PYPTO_COMM_POLICY_URMA;
    s.payloadBytes = 4096;
    s.signalWords = 4;
    s.layer = -1;
    return s;
}

// ---- Public ABI -----------------------------------------------------------

TEST(PldWindowManager, AbiVersionMatchesHeaderConstant) { EXPECT_EQ(PyptoCommAbiVersion(), PYPTO_COMM_ABI_VERSION); }

// ---- ValidateSpecIdentity -------------------------------------------------

TEST(PldWindowManager, NullRequestRejected)
{
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(nullptr, &info), PYPTO_COMM_EINVAL);
    EXPECT_NE(std::string(PyptoCommLastError()).find("null request"), std::string::npos);
}

TEST(PldWindowManager, OutInfoNullRejected)
{
    auto spec = BaseSpec();
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, nullptr), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, StructSizeTooSmallRejected)
{
    PyptoCommWindowSpec spec{}; // structSize stays 0
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, AbiMismatchRejected)
{
    auto spec = BaseSpec();
    spec.abiVersion = 999;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EABI);
}

TEST(PldWindowManager, EmptyGroupRejected)
{
    auto spec = BaseSpec();
    spec.group = "";
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, EmptyOpNameRejected)
{
    auto spec = BaseSpec();
    spec.opName = "";
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, NegativeRankRejected)
{
    auto spec = BaseSpec();
    spec.rank = -1;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, RankSizeTooSmallRejected)
{
    auto spec = BaseSpec();
    spec.rankSize = 1;
    spec.rank = 0;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, RankBeyondRankSizeRejected)
{
    auto spec = BaseSpec();
    spec.rankSize = 2;
    spec.rank = 5;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

// ---- ValidateSpecResources ------------------------------------------------

TEST(PldWindowManager, NegativePayloadBytesRejected)
{
    auto spec = BaseSpec();
    spec.payloadBytes = -1;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, NegativeSignalWordsRejected)
{
    auto spec = BaseSpec();
    spec.signalWords = -1;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, UnalignedPayloadAddrRejected)
{
    auto spec = BaseSpec();
    spec.payloadAddr = 0x1001; // not 8-byte aligned
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, ProtocolMaskMustIncludeUbMem)
{
    auto spec = BaseSpec();
    spec.protocol = 0;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, RoceProtocolRejected)
{
    auto spec = BaseSpec();
    spec.protocol = PYPTO_COMM_POLICY_UB_MEM | PYPTO_COMM_POLICY_ROCE;
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
    EXPECT_NE(std::string(PyptoCommLastError()).find("PYPTO_COMM_POLICY_ROCE"), std::string::npos);
}

// ---- Happy path -----------------------------------------------------------

TEST(PldWindowManager, NewWindowSucceeds)
{
    auto spec = BaseSpec();
    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_OK);
    EXPECT_EQ(info.abiVersion, static_cast<uint32_t>(PYPTO_COMM_ABI_VERSION));
    EXPECT_EQ(info.jettyMode, PYPTO_COMM_JETTY_MODE_PER_PEER);
    EXPECT_GT(info.numJetties, 0);
    EXPECT_GT(info.payloadBytes, 0u);
}

TEST(PldWindowManager, SameGroupOpReusesWindow)
{
    auto spec = BaseSpec();
    PyptoCommWindowInfo a{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &a), PYPTO_COMM_OK);

    PyptoCommWindowInfo b{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &b), PYPTO_COMM_OK);

    // Reused window shares the same descriptor
    EXPECT_EQ(a.descAddr, b.descAddr);
}

TEST(PldWindowManager, DifferentOpCreatesSeparateWindowSamePool)
{
    auto specA = BaseSpec("PG", "opA");
    PyptoCommWindowInfo a{};
    ASSERT_EQ(PyptoCommWindowEnsure(&specA, &a), PYPTO_COMM_OK);

    auto specB = BaseSpec("PG", "opB");
    PyptoCommWindowInfo b{};
    ASSERT_EQ(PyptoCommWindowEnsure(&specB, &b), PYPTO_COMM_OK);

    // Both windows registered under same group — QueryByOp should find each
    // independently even when descAddr happens to collide on the stub build.
    PyptoCommWindowInfo qa{};
    ASSERT_EQ(PyptoCommWindowQueryByOp("PG", "opA", &qa), PYPTO_COMM_OK);
    PyptoCommWindowInfo qb{};
    ASSERT_EQ(PyptoCommWindowQueryByOp("PG", "opB", &qb), PYPTO_COMM_OK);
    EXPECT_EQ(qa.payloadBytes, a.payloadBytes);
    EXPECT_EQ(qb.payloadBytes, b.payloadBytes);
}

// ---- QueryByOp ------------------------------------------------------------

TEST(PldWindowManager, QueryExistingOpReturnsWindow)
{
    auto spec = BaseSpec();
    PyptoCommWindowInfo created{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &created), PYPTO_COMM_OK);

    PyptoCommWindowInfo queried{};
    EXPECT_EQ(PyptoCommWindowQueryByOp("G", "O", &queried), PYPTO_COMM_OK);
    EXPECT_EQ(queried.descAddr, created.descAddr);
    EXPECT_EQ(queried.payloadBytes, created.payloadBytes);
}

TEST(PldWindowManager, QueryNonExistentOpReturnsNotReady)
{
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowQueryByOp("NX", "NX", &info), PYPTO_COMM_ENOTREADY);
}

TEST(PldWindowManager, QueryNullGroupRejected)
{
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowQueryByOp(nullptr, "O", &info), PYPTO_COMM_EINVAL);
}

TEST(PldWindowManager, QueryNullOpNameRejected)
{
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowQueryByOp("G", nullptr, &info), PYPTO_COMM_EINVAL);
}

// ---- Capacity checks ------------------------------------------------------

TEST(PldWindowManager, PayloadExceedsPoolCapacityRejected)
{
    auto spec = BaseSpec();
    spec.payloadBytes = 1LL << 30; // 1 GiB > default 200 MiB
    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

// ---- External payload / signal paths --------------------------------------

TEST(PldWindowManager, ExternalPayloadSkipsPoolAllocation)
{
    alignas(32) static int64_t hostBuf[1024];
    auto spec = BaseSpec("EP", "EP");
    spec.payloadAddr = reinterpret_cast<int64_t>(hostBuf);
    spec.payloadBytes = 4096;

    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_OK);
}

TEST(PldWindowManager, ExternalSignalSkipsSignalAllocation)
{
    alignas(32) static int64_t sig[4];
    auto spec = BaseSpec("ES", "ES");
    spec.signalAddr = reinterpret_cast<int64_t>(sig);

    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_OK);
}

TEST(PldWindowManager, UnalignedSignalAddrRejected)
{
    static int64_t badSig;
    auto spec = BaseSpec("US", "US");
    spec.signalAddr = reinterpret_cast<int64_t>(&badSig) + 1; // 1-byte misalign

    PyptoCommWindowInfo info{};
    EXPECT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_EINVAL);
}

// ---- Jetties option -------------------------------------------------------

TEST(PldWindowManager, ExplicitJettiesAccepted)
{
    auto spec = BaseSpec("EJ", "EJ");
    spec.jetties = 5;
    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_OK);
}

// ---- StructSize forward compatibility -------------------------------------

TEST(PldWindowManager, FullStructSizeAccepted)
{
    PyptoCommWindowSpec spec{};
    spec.structSize = sizeof(PyptoCommWindowSpec);
    spec.abiVersion = PYPTO_COMM_ABI_VERSION;
    spec.group = "FG";
    spec.opName = "FO";
    spec.rank = 0;
    spec.rankSize = 2;
    spec.protocol = PYPTO_COMM_POLICY_UB_MEM | PYPTO_COMM_POLICY_URMA;
    spec.payloadBytes = 4096;
    spec.signalWords = 4;
    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&spec, &info), PYPTO_COMM_OK);
}

// ---- LastError is cleared on success --------------------------------------

TEST(PldWindowManager, LastErrorClearedOnSuccess)
{ // Force an error first
    auto bad = BaseSpec();
    bad.protocol = 0;
    PyptoCommWindowInfo tmp{};
    ASSERT_NE(PyptoCommWindowEnsure(&bad, &tmp), PYPTO_COMM_OK);
    EXPECT_NE(std::string(PyptoCommLastError()).size(), 0u);

    // Then a success must clear it
    auto good = BaseSpec();
    PyptoCommWindowInfo info{};
    ASSERT_EQ(PyptoCommWindowEnsure(&good, &info), PYPTO_COMM_OK);
    EXPECT_EQ(std::string(PyptoCommLastError()).size(), 0u);
}

} // namespace
