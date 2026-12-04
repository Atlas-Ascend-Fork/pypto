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
 * \file test_host_agent_stub.cpp
 * \brief
 */

#include "machine/runtime/launcher/device_launcher_binding.h"
#include "cost_model/simulation/cost_model_launcher.h"
#include "gtest/gtest.h"

TEST(HostAgentStubTest, FinalizeIsIdempotent)
{
    auto* agent = npu::tile_fwk::dynamic::HostAgentStub::GetAgent();
    ASSERT_NE(agent, nullptr);
    uint8_t* ptr1 = agent->AllocHostAddr(16);
    uint8_t* ptr2 = agent->AllocHostAddr(32);
    ASSERT_NE(ptr1, nullptr);
    ASSERT_NE(ptr2, nullptr);
    agent->Finalize();
    agent->Finalize();
    uint8_t* ptr3 = agent->AllocHostAddr(64);
    ASSERT_NE(ptr3, nullptr);
}
