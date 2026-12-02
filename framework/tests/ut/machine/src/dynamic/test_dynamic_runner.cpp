/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dynamic_runner.cpp
 * \brief
 */

#include "gtest/gtest.h"
#include <cstdlib>
#include <memory>
#define private public
#include "machine/runtime/runner/kernel_binary.h"
#include "machine/runtime/launcher/device_launcher.h"
#include "machine/runtime/runner/host_prof.h"
#include "interface/tensor/logical_tensor.h"
#include "tilefwk/tilefwk.h"
#include "tilefwk/platform.h"
#include "interface/inner/tilefwk.h"
#include "interface/configs/config_manager.h"
#include "interface/operation/operation.h"
#include "tilefwk/data_type.h"
#include "machine/device/machine_interface/pypto_aicpu_interface.h"
#include "machine/utils/machine_ws_intf.h"
#include "interface/program/tilefwk_program.h"
#include "utils/file_utils.h"
#include "tilefwk/aicpu_common.h"
#include "machine/device/dynamic/device_utils.h"
#include "machine/runtime/memory_utils/memory_pool.h"
#include "machine/runtime/runner/fed_prof_manager.h"
#undef private
using namespace npu::tile_fwk;

extern "C" uint32_t DynPyptoKernelServerNull(void* targ);
extern "C" uint32_t DynTileFwkBackendKernelServer(void* targ);
extern "C" uint32_t StaticTileFwkBackendKernelServer(void* targ);
extern "C" int DynTileFwkBackendKernelServerInit(void* targ);
class TestDynamicDeviceRunner : public testing::Test {
public:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_EXECUTE_GRAPH);
        config::SetPlatformConfig(KEY_ENABLE_COST_MODEL, false);
    }

    void TearDown() override {}
};

// 必须在加载 pypto server .so 的用例之前执行：ExecuteFunc 在符号未就绪时返回非 0，覆盖 pypto_aicpu_interface.cpp 中
// DEV_ERROR 分支。
TEST_F(TestDynamicDeviceRunner, DynPyptoKernelServer_ReturnsErrorWhenKernelNotLoaded)
{
    EXPECT_EQ(DynPyptoKernelServer(nullptr), static_cast<uint32_t>(ServerKernelErr::KERNEL_EXEC_FAILED));
}

TEST_F(TestDynamicDeviceRunner, DynPyptoKernelServerInit_ReturnsErrorWhenKernelNotLoaded)
{
    EXPECT_EQ(DynPyptoKernelServerInit(nullptr), static_cast<uint32_t>(ServerKernelErr::KERNEL_EXEC_FAILED));
}

TEST_F(TestDynamicDeviceRunner, TestInitArgs)
{
    [[maybe_unused]] DeviceArgs args;
    args.nrAic = 2;
    args.nrAiv = 2;
    args.nrValidAic = args.nrAic;
    npu::tile_fwk::FedProfManager::GetInstance().PerCoreProfSync(false);
}

TEST_F(TestDynamicDeviceRunner, test_pypto_kernel_server_null)
{
    DeviceKernelArgs pyptoKernelArgs;
    DeviceArgs devKernelArgs;
    devKernelArgs.aicpuSoLen = 2;
    pyptoKernelArgs.cfgdata = static_cast<int64_t*>(static_cast<void*>(&devKernelArgs));
    auto ret = DynPyptoKernelServerNull(&pyptoKernelArgs);
    EXPECT_EQ(ret, static_cast<uint32_t>(DevCommonErr::FILE_ERROR));
}

TEST_F(TestDynamicDeviceRunner, DISABLED_test_dump_device_perf)
{
    setenv("DUMP_DEVICE_PERF", "true", 1);
    DeviceArgs devKernelArgs;
    config::SetOptionsNg<int64_t>("debug.runtime_debug_mode", 1);
    npu::tile_fwk::dynamic::KernelBinary::InitMetaData(devKernelArgs);
    devKernelArgs.nrAic = 1;
    devKernelArgs.nrAiv = 2;
    devKernelArgs.nrValidAic = 1;
    devKernelArgs.nrAicpu = 3;
    constexpr uint64_t AICPU_NUM_OF_RUN_AICPU_TASKS = 1;
    const uint64_t perfDataNum = devKernelArgs.nrAic + devKernelArgs.nrAiv + AICPU_NUM_OF_RUN_AICPU_TASKS;
    std::vector<uint8_t> metricStorage(perfDataNum * FED_PROF_PER_CORE_PROF_ALIGNED_SIZE, 0);
    FedProfPerCoreProf* metr = reinterpret_cast<FedProfPerCoreProf*>(metricStorage.data());
    FedProfLeafTaskProf taskStat{};
    taskStat.timestampEnd = 1;
    metr->status.leafTaskCount = 1;
    metr->leafTaskProfList[0] = taskStat;
    metr->aicoreDevTaskInfo[0].cnt = 1;
    metr->aicoreDevTaskInfo[0].aicoreEveryDevTypeTimeStamp[0].type = 0;
    metr->aicoreDevTaskInfo[0].aicoreEveryDevTypeTimeStamp[0].devTaskIdx = 0;
    metr->aicoreDevTaskInfo[0].aicoreEveryDevTypeTimeStamp[0].timestamp = 1;
    metr->status.currLaunchRound = 1;

    auto aicpuMetPer = std::make_unique<FedProfAicpuProf>();
    aicpuMetPer->devTaskPerfs[0][0].cnt = 1;
    aicpuMetPer->devTaskPerfs[0][0].timeStamp[0] = 1;
    aicpuMetPer->devTaskPerfs[1][0].cnt = 1;
    aicpuMetPer->devTaskPerfs[1][0].timeStamp[0] = 2;
    aicpuMetPer->devTaskPerfs[2][0].cnt = 1;
    aicpuMetPer->devTaskPerfs[2][0].timeStamp[0] = 3;
    devKernelArgs.fedProfAddrList[FED_PROF_AICPU_PROF] = npu::tile_fwk::dynamic::PtrToValue(
        static_cast<void*>(aicpuMetPer.get()));

    npu::tile_fwk::FedProfDeviceArgs profArgs(devKernelArgs);
    auto& prof = npu::tile_fwk::FedProfManager::GetInstance();
    prof.args_ = profArgs;
    uint64_t perCoreProfAddr = prof.DeviceDataAllocate(FED_PROF_PER_CORE_PROF);
    uint64_t aicpuProfAddr = prof.DeviceDataAllocate(FED_PROF_AICPU_PROF);
    NormalizedRtMemcpy(npu::tile_fwk::dynamic::ValueToPtr(perCoreProfAddr), metricStorage.size(), metricStorage.data(),
                       metricStorage.size(), RtMemcpyKind::HOST_TO_DEVICE);
    NormalizedRtMemcpy(npu::tile_fwk::dynamic::ValueToPtr(aicpuProfAddr), sizeof(FedProfAicpuProf), aicpuMetPer.get(),
                       sizeof(FedProfAicpuProf), RtMemcpyKind::HOST_TO_DEVICE);
    prof.PerCoreProfDumpSwimlane();
    std::string jsonPath = npu::tile_fwk::config::LogTopFolder() + "/tilefwk_L1_prof_data.json";
    EXPECT_EQ(IsPathExist(jsonPath), true);
    setenv("DUMP_DEVICE_PERF", "true", 1);
    prof.AicpuProfMaybeDumpSwimlane(true);
    jsonPath = npu::tile_fwk::config::LogTopFolder() + "/machine_runtime_operator_trace.json";
    unsetenv("DUMP_DEVICE_PERF");
    EXPECT_EQ(IsPathExist(jsonPath), false);
}

TEST_F(TestDynamicDeviceRunner, test_launch_init)
{
    DeviceKernelArgs pyptoKernelArgs;
    DeviceArgs devKernelArgs;
    devKernelArgs.fedProfAddrList[FED_PROF_AICPU_PROF] = 1;
    pyptoKernelArgs.parameter.runMode = RUN_SPLITTED_STREAM_CTRL;
    pyptoKernelArgs.cfgdata = static_cast<int64_t*>(static_cast<void*>(&devKernelArgs));
    auto ret = DynTileFwkBackendKernelServer(&pyptoKernelArgs);
    EXPECT_NE(ret, 0);
}

TEST_F(TestDynamicDeviceRunner, test_launch_init_server)
{
    auto ret = DynTileFwkBackendKernelServerInit(nullptr);
    EXPECT_EQ(ret, 0);
}

TEST_F(TestDynamicDeviceRunner, test_static) { EXPECT_EQ(StaticTileFwkBackendKernelServer(nullptr), 0); }

TEST_F(TestDynamicDeviceRunner, DynPyptoKernelServerNull_RejectsNullArgs)
{
    EXPECT_EQ(DynPyptoKernelServerNull(nullptr), static_cast<uint32_t>(DevCommonErr::NULLPTR));
}
