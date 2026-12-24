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
 * \file test_dist_ops.cpp
 * \brief Coverage tests for dist_ops.cpp type deduction (channel_at, channel.init)
 */

#include "gtest/gtest.h"

#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "core/ir_error.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/op_registry.h"
#include "ir/type.h"
#include "test_op_helpers.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace ir {

using namespace test_helpers;

namespace {
TypePtr WindowRefType()
{
    static const auto windowType = std::make_shared<StructType>("Window", std::vector<StructField>{}, Sp(), true);
    return std::make_shared<PtrType>(windowType, MemorySpace::DDR);
}
} // namespace

class DistChannelOpsTest : public testing::Test {};

TEST_F(DistChannelOpsTest, ChannelAt_ReturnsInt64Scalar)
{
    auto& reg = OpRegistry::GetInstance();
    auto window = std::make_shared<Var>("win", WindowRefType(), Sp());
    auto call = reg.Create("dist.channel_at", {window, MakeScalarVar("index", DataType::INT64)}, Sp());
    ASSERT_NE(call, nullptr);
    auto result_type = As<ScalarType>(call->GetType());
    ASSERT_NE(result_type, nullptr);
    EXPECT_EQ(result_type->dtype_, DataType::INT64);
}

TEST_F(DistChannelOpsTest, ChannelAt_RejectsInvalidArguments)
{
    auto& reg = OpRegistry::GetInstance();
    auto window = std::make_shared<Var>("win", WindowRefType(), Sp());
    auto index = MakeScalarVar("index", DataType::INT64);

    EXPECT_THROW((void)reg.Create("dist.channel_at", {window}, Sp()), npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("dist.channel_at", {index, index}, Sp()), npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("dist.channel_at", {window, MakeScalarVar("index", DataType::FP32)}, Sp()),
                 npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("dist.channel_at", {window, index}, {{"by_peer", false}}, Sp()),
                 npu::tile_fwk::Error);
}

TEST_F(DistChannelOpsTest, InitChannel_ReturnsNoneAndValidatesOperands)
{
    auto& reg = OpRegistry::GetInstance();
    auto structType = std::make_shared<StructType>("Channel", std::vector<StructField>{}, Sp(), true);
    auto channel = std::make_shared<Var>("ch", std::make_shared<PtrType>(structType, MemorySpace::Local), Sp());
    auto handle = MakeScalarVar("handle", DataType::INT64);
    auto ubBuf = MakeScalarVar("ub_buf", DataType::INT64);
    auto call = reg.Create("channel.init", {channel, handle, ubBuf}, Sp());
    ASSERT_NE(call, nullptr);
    EXPECT_NE(As<NoneType>(call->GetType()), nullptr);

    EXPECT_THROW((void)reg.Create("channel.init", {handle, handle, ubBuf}, Sp()), npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("channel.init", {channel, MakeScalarVar("fmt", DataType::FP32), ubBuf}, Sp()),
                 npu::tile_fwk::Error);
}

} // namespace ir
} // namespace pypto
