/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Source License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>

// MakeDrcoStitchTaskId is file-local; compiling the translation unit here is the only way to reach the fallback path.
#include "machine/device/dynamic/context/device_stitch_context.cpp"

using namespace npu::tile_fwk;
using namespace npu::tile_fwk::dynamic;

// An invalid DRCO core type must warn with func/op indices and fall back to AIV instead of producing a bad task id.
TEST(DeviceStitchContextDrcoLog, MakeDrcoStitchTaskId_InvalidCoreTypeFallsBackToAiv)
{
    DevAscendProgram prog{};
    prog.devArgs.enableAicoreResolve = true;
    DevCceBinary cceBinary{};
    cceBinary.coreType = static_cast<uint32_t>(CoreType::INVALID); // neither AIV, AIC, HUB nor HUB_MIX
    prog.cceCodeList.HostAssignDataSize(reinterpret_cast<uintdevptr_t>(&cceBinary), 1);

    // DevLocalVector data lives inline right after the DevAscendFunction object (At() is relative to `this`)
    std::vector<uint8_t> funcStorage(sizeof(DevAscendFunction) + sizeof(int) * 4, 0);
    auto* devFunc = reinterpret_cast<DevAscendFunction*>(funcStorage.data());
    new (devFunc) DevAscendFunction{};
    reinterpret_cast<int*>(funcStorage.data() + sizeof(DevAscendFunction))[0] = 0;
    devFunc->opCalleeList_.AssignOffsetSize(sizeof(DevAscendFunction), 1);

    DevAscendFunctionDuppedData dupData{};
    dupData.GetSource() = devFunc;
    DevAscendFunctionDupped consumerDup{WsAllocation(reinterpret_cast<uintdevptr_t>(&dupData), 0)};

    const uint32_t taskId = MakeDrcoStitchTaskId(&prog, consumerDup, 3, 0);

    // fallback must still yield a DRCO-encoded id for the AIV core type
    EXPECT_EQ(taskId, EncodeDrcoCoreType(MakeTaskID(3, 0), static_cast<uint32_t>(CoreType::AIV)));
}
