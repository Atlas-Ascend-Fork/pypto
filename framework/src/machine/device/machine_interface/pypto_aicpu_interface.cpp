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
 * \file pypto_aicpu_interface.cpp
 * \brief
 */

#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include "pypto_aicpu_interface.h"
#include "machine/device/tilefwk/aicpu_common.h"
#include "machine/utils/machine_ws_intf.h"

namespace {
npu::tile_fwk::BackendServerHandleManager g_handleManager;
}
using namespace npu::tile_fwk;
extern "C" {
__attribute__((visibility("default"))) uint32_t DynPyptoKernelServerNull(void* args)
{
#ifdef __DEVICE__
    InitLogSwitch();
#endif
    if (args == nullptr) {
        PYPTO_SHIM_ERROR(DevCommonErr::NULLPTR, "#sche.task.pre.dyn.server: Server init input args is null");
        return static_cast<uint32_t>(DevCommonErr::NULLPTR);
    }
    auto kargs = (DeviceKernelArgs*)args;
    if (kargs == nullptr) {
        PYPTO_SHIM_ERROR(DevCommonErr::NULLPTR, "#sche.task.pre.dyn.server: Server init DeviceKernelArgs is null");
        return static_cast<uint32_t>(DevCommonErr::NULLPTR);
    }
    if (kargs->cfgdata == nullptr) {
        PYPTO_SHIM_ERROR(DevCommonErr::NULLPTR, "#sche.task.pre.dyn.server: Server init cfgdata is null");
        return static_cast<uint32_t>(DevCommonErr::NULLPTR);
    }
    auto devArgs = reinterpret_cast<DeviceArgs*>(kargs->cfgdata);
    auto data = reinterpret_cast<char*>(devArgs->aicpuSoBin);
    if (!g_handleManager.SaveSoFile(data, devArgs->aicpuSoLen, devArgs->deviceId)) {
        PYPTO_SHIM_ERROR(DevCommonErr::FILE_ERROR,
                         "#sche.task.pre.dyn.server: Failed to prepare server SO memfd for device=%u, imageBytes=%lu",
                         static_cast<unsigned>(devArgs->deviceId), devArgs->aicpuSoLen);
        return static_cast<uint32_t>(DevCommonErr::FILE_ERROR);
    }
    g_handleManager.SetTileFwkKernelMap();
    return 0;
}

__attribute__((visibility("default"))) uint32_t DynPyptoKernelServer(void* args)
{
    auto ret = g_handleManager.ExecuteFunc(args, dyExecFuncKey);
    if (ret != 0) {
        PYPTO_SHIM_ERROR(ServerKernelErr::KERNEL_EXEC_FAILED,
                         "#sche.task.run.dyn.server: TileFwk kernelFunc [%s] exec not Success",
                         dynServerKernelFun.c_str());
        return static_cast<uint32_t>(ServerKernelErr::KERNEL_EXEC_FAILED);
    }
    return 0;
}

__attribute__((visibility("default"))) uint32_t DynPyptoKernelServerInit(void* args)
{
    const uint32_t setupRet = DynPyptoKernelServerNull(args);
    if (setupRet != 0) {
        PYPTO_SHIM_ERROR(ServerKernelErr::KERNEL_EXEC_FAILED,
                         "#sche.task.pre.dyn.server.init: Setup for TileFwk kernel function [%s] failed, ret=%u",
                         dynServerKernelInitFun.c_str(), setupRet);
        return static_cast<uint32_t>(ServerKernelErr::KERNEL_EXEC_FAILED);
    }
    auto ret = g_handleManager.ExecuteFunc(args, dyInitFuncKey);
    if (ret != 0) {
        PYPTO_SHIM_ERROR(ServerKernelErr::KERNEL_EXEC_FAILED,
                         "#sche.task.pre.dyn.server.init: TileFwk kernel function [%s] failed, ret=%d",
                         dynServerKernelInitFun.c_str(), ret);
        return static_cast<uint32_t>(ServerKernelErr::KERNEL_EXEC_FAILED);
    }
    return 0;
}
}
