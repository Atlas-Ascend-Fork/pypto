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
 * \file calendar_schedule.cpp
 * \brief Host-only calendar-schedule validation. Compiled into tile_fwk_runtime only
 * (machine/runtime is never globbed by the AICPU ctrl-server targets).
 *
 * The calendar arrives prebuilt in binary form (see tools/scripts/build_calendar_bin.py): the
 * bijection and cycle checks of the old on-line builder ran offline against dyn_topo.txt. What
 * still makes sense at devtask-build time is validating the LOADED CalendarData against the
 * devtask it is about to drive — this is what the device will actually execute:
 *   1. rows match the devtask's task set (every row task exists, no duplicates, rows non-empty)
 *   2. no dangling waits (every predPool position must be a live dispatched task)
 *   3. deadlock freedom (the dependency digraph — waits + per-core row order — is acyclic);
 *      this subsumes the old same-core inversion and cycle checks, but over the post-subsumption
 *      wait edges the aicores really spin on
 *   4. core-type affinity (AIC/AIV rows match the task's core type)
 */

#include "machine/runtime/runner/calendar_schedule.h"
#include <algorithm>
#include <unordered_set>
#include <vector>
#include "interface/machine/device/tilefwk/aikernel_device_task.h"
#include "machine/utils/dynamic/dev_encode_program.h"
#include "machine/utils/dynamic/dev_workspace.h"
#include "machine/utils/dynamic/device_task.h"
#include "machine/utils/device_log.h"
#include "tilefwk/error_code.h"

namespace npu::tile_fwk::dynamic {
namespace {

// Calendar row type by core index: AIC [0, nrValidAic), AIV [nrValidAic, blockNum).
int GetCoreType(uint32_t coreIdx, uint32_t nrValidAic, uint32_t blockNum)
{
    if (coreIdx < nrValidAic) {
        return static_cast<int>(CoreType::AIC);
    }
    if (coreIdx < blockNum) {
        return static_cast<int>(CoreType::AIV);
    }
    return static_cast<int>(CoreType::INVALID);
}

// Core type name for assert messages: AIC / AIV / other.
const char* GetCoreTypeName(int coreType)
{
    if (coreType == static_cast<int>(CoreType::AIC)) {
        return "AIC";
    }
    if (coreType == static_cast<int>(CoreType::AIV)) {
        return "AIV";
    }
    return "other";
}

} // namespace

void CheckGraphCorrectness(DynDeviceTask* dyntask, const DevAscendProgram* devProg, const CalendarData& calendar,
                           uint32_t taskId)
{
    // 1st-check: rows are self-consistent and match this devtask's task set. A binary built for
    // a different program (or a stale schedule) fails here: foreign task ids or missing rows.
    const size_t funcSize = dyntask->stitchedList.size();
    std::unordered_set<uint32_t> seenTasks;
    size_t totalRowTasks = 0;
    for (uint32_t coreIdx = 0; coreIdx < MAX_AICORE_NUM_FOR_QUEUE; ++coreIdx) {
        const uint32_t rowLen = calendar.coreTasksNum[coreIdx];
        if (rowLen == 0) {
            DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED,
                           calendar.coreCalendars[coreIdx] == nullptr && calendar.taskPredRanges[coreIdx] == nullptr,
                           "#ctrl.task.calendar.rows: devtask %u core %u has no row but a row pointer is set.", taskId,
                           coreIdx);
            continue;
        }
        DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED,
                       calendar.coreCalendars[coreIdx] != nullptr && calendar.taskPredRanges[coreIdx] != nullptr,
                       "#ctrl.task.calendar.rows: devtask %u core %u has %u tasks but a row pointer is null.", taskId,
                       coreIdx, rowLen);
        for (uint32_t incoreIdx = 0; incoreIdx < rowLen; ++incoreIdx) {
            const uint32_t taskIdRow = calendar.coreCalendars[coreIdx][incoreIdx].stitchedId;
            const uint32_t funcIdx = FuncID(taskIdRow);
            const uint32_t opIdx = TaskID(taskIdRow);
            DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED,
                           funcIdx < funcSize && opIdx < dyntask->stitchedList[funcIdx].GetOperationSize(),
                           "#ctrl.task.calendar.mismatch: devtask %u dispatches task %u (func %u, op %u) which is "
                           "not a task of this devtask (funcs %zu) — binary built for another program?",
                           taskId, taskIdRow, funcIdx, opIdx, funcSize);
            DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, seenTasks.insert(taskIdRow).second,
                           "#ctrl.task.calendar.mismatch: devtask %u dispatches task %u twice.", taskId, taskIdRow);
        }
        totalRowTasks += rowLen;
    }
    DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, totalRowTasks > 0,
                   "#ctrl.task.calendar.mismatch: devtask %u calendar has no real-core tasks.", taskId);

    // 2nd-check: no dangling waits. Every predPool position must point at a live dispatched
    // task — a wait on a missing row cell (stale binary, corrupt pool) deadlocks the aicores.
    for (uint32_t coreIdx = 0; coreIdx < MAX_AICORE_NUM_FOR_QUEUE; ++coreIdx) {
        const uint32_t rowLen = calendar.coreTasksNum[coreIdx];
        if (rowLen == 0) {
            continue;
        }
        for (uint32_t incoreIdx = 0; incoreIdx < rowLen; ++incoreIdx) {
            const auto& range = calendar.taskPredRanges[coreIdx][incoreIdx];
            DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, range.begin <= range.end,
                           "#ctrl.task.calendar.range: devtask %u task %u has reversed pred range [%u, %u).", taskId,
                           calendar.coreCalendars[coreIdx][incoreIdx].stitchedId, range.begin, range.end);
            if (range.end > range.begin) {
                DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, calendar.predPool != nullptr,
                               "#ctrl.task.calendar.range: devtask %u task %u has %u preds but predPool is null.",
                               taskId, calendar.coreCalendars[coreIdx][incoreIdx].stitchedId, range.end - range.begin);
            }
            for (uint32_t k = range.begin; k < range.end; ++k) {
                const auto& pos = calendar.predPool[k];
                DEV_ASSERT_MSG(
                    CtrlErr::DEVICE_TASK_BUILD_FAILED,
                    pos.coreId < MAX_AICORE_NUM_FOR_QUEUE && pos.incorePos < calendar.coreTasksNum[pos.coreId] &&
                        calendar.coreCalendars[pos.coreId] != nullptr,
                    "#ctrl.task.calendar.wait: devtask %u task %u waits for position (%u, %u) which is "
                    "not a dispatched task — dangling wait, the aicores would deadlock.",
                    taskId, calendar.coreCalendars[coreIdx][incoreIdx].stitchedId, pos.coreId, pos.incorePos);
            }
        }
    }

    // 3rd-check: deadlock freedom. Node = dispatched (core, incore); edges = what the task
    // needs completed: its waits plus its row predecessor (a core dispatches its row strictly
    // in order, spinning before each task). A cycle in this digraph is a hang on device.
    // Node ids: prefix sum of the row lengths over the cores.
    {
        std::vector<uint32_t> nodeOfCore(MAX_AICORE_NUM_FOR_QUEUE + 1, 0);
        for (uint32_t coreIdx = 0; coreIdx < MAX_AICORE_NUM_FOR_QUEUE; ++coreIdx) {
            nodeOfCore[coreIdx + 1] = nodeOfCore[coreIdx] + calendar.coreTasksNum[coreIdx];
        }
        const uint32_t nodeNum = nodeOfCore[MAX_AICORE_NUM_FOR_QUEUE];
        std::vector<std::vector<uint32_t>> depends(nodeNum);
        for (uint32_t coreIdx = 0; coreIdx < MAX_AICORE_NUM_FOR_QUEUE; ++coreIdx) {
            const uint32_t rowLen = calendar.coreTasksNum[coreIdx];
            for (uint32_t incoreIdx = 0; incoreIdx < rowLen; ++incoreIdx) {
                const uint32_t node = nodeOfCore[coreIdx] + incoreIdx;
                if (incoreIdx > 0) {
                    depends[node].push_back(node - 1); // row predecessor: dispatched first on this core
                }
                const auto& range = calendar.taskPredRanges[coreIdx][incoreIdx];
                for (uint32_t k = range.begin; k < range.end; ++k) {
                    const auto& pos = calendar.predPool[k];
                    depends[node].push_back(nodeOfCore[pos.coreId] + pos.incorePos);
                }
            }
        }
        // Iterative 3-color DFS: colors 0/1/2 = unvisited / on dfsStack / fully processed.
        std::vector<uint16_t> colors(nodeNum, 0);
        std::vector<uint32_t> dfsStack;
        std::vector<size_t> cursor(nodeNum, 0);
        bool isCycle = false;
        enum VisitRes { NoMoreChildren, Descended, CycleFound };
        auto visitNextChild = [&](uint32_t node) {
            while (cursor[node] < depends[node].size()) {
                const uint32_t child = depends[node][cursor[node]++];
                if (colors[child] == 1) {
                    return CycleFound;
                }
                if (colors[child] == 0) {
                    dfsStack.push_back(child);
                    return Descended;
                }
            }
            return NoMoreChildren;
        };
        for (uint32_t startNode = 0; startNode < nodeNum && !isCycle; ++startNode) {
            if (colors[startNode] != 0) {
                continue;
            }
            dfsStack.push_back(startNode);
            while (!dfsStack.empty() && !isCycle) {
                const uint32_t currentNode = dfsStack.back();
                if (colors[currentNode] == 0) {
                    colors[currentNode] = 1;
                }
                const int visitRes = visitNextChild(currentNode);
                if (visitRes == CycleFound) {
                    isCycle = true;
                } else if (visitRes == NoMoreChildren) {
                    colors[currentNode] = 2;
                    dfsStack.pop_back();
                }
            }
        }
        DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, !isCycle,
                       "#ctrl.task.calendar.loop: devtask %u calendar has a dependency cycle (waits + per-core row "
                       "order) — the aicores would deadlock, check calendar correctness.",
                       taskId);
    }

    // 4th-check: core-type affinity. AIC rows [0, nrValidAic), AIV rows [nrValidAic, blockNum);
    // HUB tasks carry no row in the loaded calendar, nothing to check for them.
    const uint32_t nrValidAic = devProg->devArgs.nrValidAic;
    const uint32_t aivEnd = static_cast<uint32_t>(devProg->devArgs.GetBlockNum());
    for (uint32_t coreIdx = 0; coreIdx < MAX_AICORE_NUM_FOR_QUEUE; ++coreIdx) {
        const uint32_t rowLen = calendar.coreTasksNum[coreIdx];
        for (uint32_t incoreIdx = 0; incoreIdx < rowLen; ++incoreIdx) {
            const uint32_t taskIdRow = calendar.coreCalendars[coreIdx][incoreIdx].stitchedId;
            const int coreType = dyntask->GetOperationCoreType(taskIdRow);
            DEV_ASSERT_MSG(CtrlErr::DEVICE_TASK_BUILD_FAILED, coreType == GetCoreType(coreIdx, nrValidAic, aivEnd),
                           "#ctrl.task.calendar.coreType: devtask %u task %u (type %s) in the calendar on core %u; "
                           "AIC requires [0, %u], AIV requires [%u, %u].",
                           taskId, taskIdRow, GetCoreTypeName(coreType), coreIdx, nrValidAic - 1, nrValidAic,
                           aivEnd - 1);
        }
    }
}

} // namespace npu::tile_fwk::dynamic
