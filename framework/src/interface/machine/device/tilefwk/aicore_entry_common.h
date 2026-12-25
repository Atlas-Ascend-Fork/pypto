/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aicore_entry_common.h
 * \brief Arch-independent DRCO helpers shared by the C310 (KernelEntryDrco) and calendar
 * (KernelEntryCalendar) entry flows of aicore_entry_drco.h.
 */

#ifndef AICORE_ENTRY_COMMON_H
#define AICORE_ENTRY_COMMON_H

#include "tilefwk/aicore_pto_debug.h"

using DrcoDeviceTask = npu::tile_fwk::DrcoDeviceTask;
using DrcoDeviceTaskReadyQueue = npu::tile_fwk::DrcoDeviceTaskReadyQueue;
using DrcoLocalReadyQueue = npu::tile_fwk::DrcoLocalReadyQueue;
using DrcoLocalReadyMatrix = npu::tile_fwk::DrcoLocalReadyMatrix;
using DrcoGlobalStitchNodeMatrix = npu::tile_fwk::DrcoGlobalStitchNodeMatrix;
using DevAscendFunctionOperationSuccInfo = npu::tile_fwk::DevAscendFunctionOperationSuccInfo;
using DevAscendFunctionDuppedStitchNode = npu::tile_fwk::DevAscendFunctionDuppedStitchNode;

#define DRCO_DCCI_SINGLE_CACHE_LINE(ptr) dcci((__gm__ uint8_t*)ptr, SINGLE_CACHE_LINE, CACHELINE_OUT)

#define DRCO_BUSY_BACKOFF_CYC 500

INLINE void DrcoBusyBackOff()
{
    uint64_t t0 = get_sys_cnt();
    while (get_sys_cnt() - t0 < DRCO_BUSY_BACKOFF_CYC) {
    }
}

template <typename T>
INLINE T DrcoGmLoad(__gm__ T* ptr)
{
    DRCO_DCCI_SINGLE_CACHE_LINE(ptr);
    return *ptr;
}

template <typename T>
INLINE void DrcoGmStore(__gm__ T* ptr, T value)
{
    *ptr = value;
    DRCO_DCCI_SINGLE_CACHE_LINE(ptr);
}

template <typename T>
INLINE T DrcoGmLoadArray(__gm__ T* ptr, uint32_t idx)
{
    DRCO_DCCI_SINGLE_CACHE_LINE(&ptr[idx]);
    return ptr[idx];
}

// Shared per-core DFX/context setup (KernelArgs/prof binding, dfx gates, CORE_BEGIN traces);
// callers must capture `start` at the top of their entry so CORE_BEGIN covers total entry time.
INLINE void DrcoInitEntryDfx(DeviceArgs* devArgs, uint32_t blockIdx, uint64_t start, __gm__ KernelArgs** argsOut,
                             __gm__ FedProfPerCoreProf** metricOut, ExecuteContext* ctx)
{
    // restore full-lane vector-mask mode before any framework vector op: CTRL state persists
    // on the core and preceding leaf kernels can leave count mode / a partial mask behind
    set_mask_norm();
    __gm__ KernelArgs* args = (__gm__ KernelArgs*)(devArgs->sharedBuffer + blockIdx * SHARED_BUFFER_SIZE);
    *argsOut = args;
    __gm__ FedProfPerCoreProf* metric = (__gm__ FedProfPerCoreProf*)(devArgs->fedProfAddrList[FED_PROF_PER_CORE_PROF] +
                                                                     blockIdx * FED_PROF_PER_CORE_PROF_ALIGNED_SIZE);
    *metricOut = metric;
    ctx->args = args;
    ctx->blockIdx = static_cast<int32_t>(blockIdx);
    ctx->perCoreProf = metric;
    __gm__ DevDfxArgs* devDfxAddr = (__gm__ DevDfxArgs*)devArgs->devDfxArgAddr;
    ctx->devTaskProfStatus.profEnabled = devDfxAddr->isOpenPerfTrace != 0;
    ctx->profLevel = devDfxAddr->profLevel;
    // reserved[0]: same field as dotStatus (dynamic) and profLevel (calendar) — same PRO_LEVEL values.
    args->taskEntry.reserved[0] = static_cast<int32_t>(devDfxAddr->profLevel);
    uint8_t aicoreLogLevel = static_cast<uint8_t>(AicoreLogLevel::NONE);
#if ENABLE_AICORE_PRINT
    if (devDfxAddr->logLevel >= 0) {
        aicoreLogLevel = static_cast<uint8_t>(devDfxAddr->logLevel);
    }
#endif
    if (ctx->devTaskProfStatus.profEnabled && metric->status.currLaunchRound < FED_PROF_DEV_TASK_MAX_COUNT) {
        uint64_t round = metric->status.currLaunchRound;
        ctx->devTaskProfStatus.devTaskProf = &(metric->aicoreDevTaskInfo[round]);
        FedProfDevTaskProfRecord(INVALID_DEV_TASK_ID, ctx->devTaskProfStatus.devTaskProf, PERF_TRACE_CORE_BEGIN, start);
    }
    FedProfDevTaskProfRecord(INVALID_DEV_TASK_ID, ctx->devTaskProfStatus.devTaskProf, PERF_TRACE_CORE_INIT);
    InitCtx(ctx, metric, nullptr, aicoreLogLevel);
}

// Re-resolve the current ring slot and return its ready-queue pointer (baseOut optionally
// receives the slot base for callers that keep it in state)
INLINE __gm__ DrcoDeviceTaskReadyQueue* DrcoRefreshReadyQueue(
    __gm__ npu::tile_fwk::RuntimeDataRingBufferHeadData* ringHead, __gm__ npu::tile_fwk::DevStartArgsBase** baseOut)
{
    DRCO_DCCI_SINGLE_CACHE_LINE(ringHead);
    __gm__ npu::tile_fwk::DevStartArgsBase* base = npu::tile_fwk::RuntimeDataRingBufferHeadData::GetRuntimeDataCurrent(
        ringHead);
    DRCO_DCCI_SINGLE_CACHE_LINE(base);
    if (baseOut != nullptr) {
        *baseOut = base;
    }
    return DrcoGmLoad(&base->drcoDeviceTaskReadyQueue);
}

#endif // AICORE_ENTRY_COMMON_H
