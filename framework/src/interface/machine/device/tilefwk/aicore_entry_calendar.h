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
 * \file aicore_entry_calendar.h
 * \brief KernelEntryCalendar: the calendar submode of ENABLE_AICORE_RESOLVE on any arch —
 * every devtask carries a calendar schedule replayed by the aicores themselves.
 */

#ifndef AICORE_ENTRY_CALENDAR_H
#define AICORE_ENTRY_CALENDAR_H

#include "tilefwk/aicore_entry_common.h"

// Calendar DRCO: launch is stream-ordered after the ctrl task, so every core just walks the round-indexed
// devtask stream; cross-core deps use CoreTaskState roundIdxDone dcci polls, boundaries use leader roundDone slots.

struct CalendarEntryState {
    uint32_t blockIdx;
    __gm__ KernelArgs* args;
    __gm__ FedProfPerCoreProf* metric;
    ExecuteContext ctx;
    __gm__ DrcoDeviceTaskReadyQueue* deviceTaskReadyQueue;
    // calendar schedule of the current devtask; plain (non-__gm__) pointer: ccec forbids
    // member calls (GetTaskPreds) on __gm__-qualified objects
    npu::tile_fwk::CalendarData* calendar;
    // GM array CoreTaskState* per core (DeviceArgs::coreTaskStateRows): the launch's shared
    // state rows for calendar cross-core dependency waiting and own done-flag publishing
    __gm__ npu::tile_fwk::CoreTaskState** coreTaskStateRows;
    // consumption position in the append stream (slot index = devTaskIdx % QUEUE_SIZE)
    uint32_t devTaskIdx;
    // number of aicore blocks (AIC + AIV) of this launch, from DeviceArgs::GetBlockNum()
    uint32_t coreNum;
    // DFX: at least one leaf executed for the current devtask (first-leaf trace gate)
    bool isExecutedLeafTask;
};

INLINE void InitCalendarEntry(CalendarEntryState* state, int64_t cfgdata)
{
    uint64_t start = get_sys_cnt();
    auto devArgs = (DeviceArgs*)cfgdata;
#if defined(__AIV__) && defined(__MIX__)
    state->blockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    state->blockIdx = get_block_idx();
#endif
    state->coreNum = devArgs->GetBlockNum();
    DrcoInitEntryDfx(devArgs, state->blockIdx, start, &state->args, &state->metric, &state->ctx);
    state->isExecutedLeafTask = false;
    state->coreTaskStateRows = reinterpret_cast<__gm__ npu::tile_fwk::CoreTaskState**>(devArgs->coreTaskStateRows);
    if (unlikely(state->coreTaskStateRows == nullptr)) {
        // calendar mode is mandatory: without the CoreTaskState rows (old runner image)
        // cross-core dep-waiting is impossible — trap instead of running unsynchronized
        SetLastWordStatus(state->args, STAGE_GET_FUNCDATA_STOP);
        Trap();
        return;
    }
    __gm__ npu::tile_fwk::RuntimeDataRingBufferHeadData*
        ringHead = (__gm__ npu::tile_fwk::RuntimeDataRingBufferHeadData*)devArgs->runtimeDataRingBufferAddr;
    state->deviceTaskReadyQueue = DrcoRefreshReadyQueue(ringHead, nullptr);
    state->devTaskIdx = 0;
}

// Fetch the queue entry of the current round: launch is stream-ordered after the ctrl task, so the
// whole append stream is already published — no tail polling, no head bookkeeping, no leader
INLINE __gm__ DrcoDeviceTask* GetCalendarDeviceTask(CalendarEntryState* state)
{
    __gm__ DrcoDeviceTask* elem = &state->deviceTaskReadyQueue
                                       ->dynFuncDataListList[state->devTaskIdx % npu::tile_fwk::DEVICE_TASK_QUEUE_SIZE];
    if (DrcoGmLoad(&elem->dynFuncDataList) == nullptr) {
        return nullptr; // end sentinel appended by the host: the stream is fully consumed
    }
    return elem;
}

INLINE void SpinWait(uint32_t backoff)
{
    Barrier();
    volatile uint32_t spins = backoff;
    while (spins--) {
    }
}

// Leader-based devtask barrier: followers publish their slot then poll the leader's; the leader sweeps a
// swap-and-pop pending set and publishes last (monotonic counters; the follower poll is timeout-guarded
// below, the leader sweep stays watchdog-covered).
INLINE void CalendarDevTaskBoundary(CalendarEntryState* state, uint32_t target)
{
    constexpr uint32_t leaderIdx = 0;
    if (state->blockIdx == leaderIdx) {
        // leader: publish last (releases all followers); pending cores are swept once per pass,
        // ready ones leave via swap-and-pop — finished cores are never re-polled
        uint32_t pending[npu::tile_fwk::MAX_AICORE_NUM_FOR_QUEUE];
        uint32_t pendingNum = 0;
        for (uint32_t c = 1; c < state->coreNum; c++) {
            pending[pendingNum++] = c;
        }
        // The leader is the sole reader of the follower slots and each dcci fetch costs
        // ~0.5-1us — the pass itself throttles the poll rate, no extra pause needed.
        while (pendingNum != 0) {
            for (uint32_t i = 0; i < pendingNum;) {
                if (DrcoGmLoad(&state->deviceTaskReadyQueue->coreRoundDone[pending[i]].roundDone) >= target) {
                    pending[i] = pending[--pendingNum]; // swap-and-pop; don't advance i:
                    continue;                           // the swapped-in core is unchecked
                }
                i++;
            }
        }
        DrcoGmStore(&state->deviceTaskReadyQueue->coreRoundDone[leaderIdx].roundDone, target);
        return;
    }
    // follower: publish first, then wait for the leader's slot alone; the unbounded dcci poll is
    // guarded by the framework timeout macro (same pattern as GetCoreFunctionData's devtask wait),
    // so a hung leader traps with a status instead of spinning forever
    __gm__ KernelArgs* args = state->args;
    DrcoGmStore(&state->deviceTaskReadyQueue->coreRoundDone[state->blockIdx].roundDone, target);
    AICORE_TIMEOUT_CHECK_BEGIN(t0, loop_count);
    while (DrcoGmLoad(&state->deviceTaskReadyQueue->coreRoundDone[leaderIdx].roundDone) < target) {
        SpinWait(512);
        AICORE_TIMEOUT_CHECK_RETURN_VOID(t0, loop_count, AICORE_DEVICE_TASK_WAIT_TIMEOUT,
                                         STAGE_GET_PARALLEL_DEVTASK_TIMEOUT);
    }
}

INLINE void ProcessTaskId(__gm__ KernelArgs* args, ExecuteContext* ctx, bool& isFirstTask, uint32_t curTaskIdx,
                          uint8_t& lastMixResourceType, uint32_t finishRegValue)
{
    if (isFirstTask) {
        FedProfDevTaskProfRecord(ctx->SeqNo(), ctx->devTaskProfStatus.devTaskProf,
                                 PERF_TRACE_CORE_DEV_TASK_WAIT_RCV_FIRST_LEAF_TASK);
        isFirstTask = false;
        ctx->profLevel = args->taskEntry.reserved[0];
        ctx->lastTaskFinishCycle = 0;
    }

#ifndef __HAS_SUB_FUNC__
    (void)curTaskIdx;
    (void)lastMixResourceType;
#endif
    PmuTestBegin(ctx->profLevel);
#ifdef __HAS_SUB_FUNC__
    // Master removed the ExecCoreFunctionKernel wrapper (the dynamic loop calls
    // ExecDynCoreFunctionKernel directly); Calendar's ProcessTaskId does the same here.
    ExecDynCoreFunctionKernel(ctx, curTaskIdx, lastMixResourceType);
#endif
    PmuTestEnd(ctx->profLevel);
    SendRegFinish(finishRegValue);
    SetStatus(args, STAGE_FINISH_CUR_TASK);
}

// Calendar entry: replay each devtask's per-core slices; dep-waits poll pred CoreTaskState roundIdxDone vs
// the current round (taskId is the calendar stitchedId), devtask ordering via leader-based boundary.
INLINE void KernelEntryCalendar(int64_t ffts_addr, int64_t inputs, int64_t outputs, int64_t workspace,
                                int64_t tilingdata, int64_t cfgdata)
{
    UNUSED(ffts_addr);
    UNUSED(outputs);
    UNUSED(workspace);
    UNUSED(tilingdata);

    CalendarEntryState state = {};
    InitCalendarEntry(&state, cfgdata);
    // Master's IO-address arena (launch RT-patches `inputs` to the arena base): bind it like the
    // other entries — per-leaf addresses resolve as ctx.ioAddressArena + ioAddressArenaOffset
    state.ctx.ioAddressArena = (inputs != 0) ? reinterpret_cast<__gm__ uint64_t*>(inputs) : nullptr;
    if (state.deviceTaskReadyQueue == nullptr) { // defensive: ctrl task always publishes it
        state.args->taskEntry.reserved[0] = state.ctx.profLevel;
        DfxProcWhenCoreExit(&state.ctx, state.args, state.metric);
        return;
    }

    uint8_t lastMixResourceType = static_cast<uint8_t>(MixResourceType::MIX_UNKNOWN);
    // own flag row is launch-constant (grow-only rows published before the aicore starts)
    __gm__ npu::tile_fwk::CoreTaskState* ownRow = state.coreTaskStateRows[state.blockIdx];
    // widest own row range used this launch (for the end-of-launch self-reset below)
    uint32_t maxCoreTaskCount = 0;
    // Launch-wide timeout base for the dep-wait dcci polls below (pattern of KernelEntryDrco);
    // the macro's status reporting reads the bare `args` name, so alias the launch args here
    __gm__ KernelArgs* args = state.args;
    AICORE_TIMEOUT_CHECK_BEGIN(t0, loop_count);
    while (true) {
        __gm__ DrcoDeviceTask* deviceTask = GetCalendarDeviceTask(&state);
        if (deviceTask == nullptr) {
            break;
        }
        UpdateCacheDevTask(&state.ctx, state.ctx.curLeafTaskParallelIdx, (int64_t)deviceTask->dynFuncDataList);
        state.calendar = DrcoGmLoad(&deviceTask->calendar); // calendar of the current devtask
        if (unlikely(state.calendar == nullptr)) {
            // calendar mode is mandatory: null means the host appended a devtask without a
            // schedule — unsupported, trap rather than silently draining
            SetLastWordStatus(state.args, STAGE_GET_FUNCDATA_STOP);
            Trap();
            return;
        }
        uint32_t ownCoreTaskCount = state.calendar->coreTasksNum[state.blockIdx];
        maxCoreTaskCount = ownCoreTaskCount > maxCoreTaskCount ? ownCoreTaskCount : maxCoreTaskCount;
        bool firstLeafTask = true;
        state.isExecutedLeafTask = false;
        // Batch processing of this core's calendar slice (core tasks in calendar order)
        for (uint32_t calqueTail = 0; calqueTail < ownCoreTaskCount; ++calqueTail) {
            // 1. Dep-wait: poll pred's roundIdxDone until it exceeds the current round (cell = round+1;
            //    0 = never) — a stale previous-round value never releases the wait
            auto predRange = state.calendar->GetTaskPreds(state.blockIdx, calqueTail);
            for (auto pred = predRange.first; pred != predRange.second; ++pred) {
                __gm__ npu::tile_fwk::CoreTaskState* predRow = state.coreTaskStateRows[pred->coreId];
                // Exponential backoff 2→128 iters: long waits stop flooding L2 with dcci,
                // short (critical-path) waits stay near-tight polls; the unbounded poll is
                // guarded by the framework timeout macro (same pattern as GetDrcoDeviceTask's
                // busy-wait), so a stuck predecessor traps with a status instead of spinning
                uint32_t backoff = 2;
                constexpr uint32_t backoffBorder = 128;
                while (DrcoGmLoad(&predRow[pred->incorePos].roundIdxDone) <= state.devTaskIdx) {
                    SpinWait(backoff);
                    backoff = (backoff < backoffBorder) ? (backoff << 1) : backoffBorder;
                    AICORE_TIMEOUT_CHECK_RETURN_VOID(t0, loop_count, AICORE_LEAF_TASK_RUN_TIMEOUT,
                                                     STAGE_RUN_LEAFTASK_TIMEOUT);
                }
            }

            // 2. Process task idx (high register bits dropped: no AICPU register dispatch in
            //    DRCO, the calendar stitchedId is the full func|leaf task id)
            ProcessTaskId(state.args, &state.ctx, firstLeafTask,
                          /*curTaskIdx=*/state.calendar->coreCalendars[state.blockIdx][calqueTail].stitchedId,
                          lastMixResourceType,
                          /*finishRegValue=*/calqueTail);

            // 3. Publish the completion round as round+1 (0 = never; row is non-null whenever
            // ownCoreTaskCount > 0: capacity >= per-core task count)
            DrcoGmStore(&ownRow[calqueTail].roundIdxDone, state.devTaskIdx + 1u);
        }
        // firstLeafTask flips to false in ProcessTaskId on the first processed task; a core
        // with an empty calendar row keeps false and logs nothing).
        state.isExecutedLeafTask = !firstLeafTask;

        // Devtask boundary: no core enters the next devtask until every core finished this one
        // (cross-devtask deps are implicit in the append-stream order)
        CalendarDevTaskBoundary(&state, state.devTaskIdx + 1u);

        DfxProcWhenDevTaskStop(&state.ctx, state.args, state.metric, state.isExecutedLeafTask);
        state.devTaskIdx += 1;
    }
    // Self-reset own row after the sentinel: rows persist across launches, next launch's round-0
    // waits must not see stale completions (past the final boundary no core is inside a dep-wait)
    if (ownRow != nullptr) {
        for (uint32_t i = 0; i < maxCoreTaskCount; i++) {
            DrcoGmStore(&ownRow[i].roundIdxDone, 0u);
        }
    }
    // DFX exit: publishes the per-core prof (leaf task flush + launch round), mirroring the other
    // KernelEntry versions — this is what feeds the host-side "AICore End-to-End Time"
    state.args->taskEntry.reserved[0] = state.ctx.profLevel;
    DfxProcWhenCoreExit(&state.ctx, state.args, state.metric);
    return;
}

#endif // AICORE_ENTRY_CALENDAR_H
