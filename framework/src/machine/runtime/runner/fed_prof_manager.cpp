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
 * \file fed_prof_manager.cpp
 * \brief
 */

#include "machine/runtime/runner/fed_prof_manager.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include "tilefwk/pypto_fwk_log.h"
#include "adapter/api/runtime_api.h"
#include "machine/runtime/runner/runtime_utils.h"
#include "machine/runtime/runner/fed_prof_io_json.h"
#include "machine/runtime/launcher/launcher_router.h"
#include "machine/runtime/memory_utils/memory_pool.h"
#include "machine/device/dynamic/device_common.h"
#include "interface/machine/device/tilefwk/aikernel_profile_aicpu.h"
#include "interface/configs/config_manager.h"
#include "machine/utils/checkinject.h"
#include "utils/file_utils.h"

namespace npu::tile_fwk {
namespace {
constexpr uint32_t AICPU_NUM_OF_RUN_AICPU_TASKS = 1;
constexpr int DUMP_LEVEL_FOUR = 4;
bool g_perfHeaderInited = false;
} // namespace

FedProfManager& FedProfManager::GetInstance()
{
    static FedProfManager instance;
    return instance;
}

FedProfManager::FedProfManager() : args_()
{
    profList_[FED_PROF_PER_CORE_PROF] = std::make_unique<FedProfPerCoreProfHolder>();
    profList_[FED_PROF_AICPU_PROF] = std::make_unique<FedProfAicpuProfHolder>();
}
FedProfManager::~FedProfManager()
{
    MACHINE_LOGD("Start to clean up profile data.");
    AicpuProfDumpThreadStop();
    AicpuProfReleaseData();
    PerCoreProfReleaseData();
}

void FedProfManager::InitDeviceArgs(const DeviceArgs& args) { args_ = FedProfDeviceArgs(args); }

uint32_t FedProfManager::GetCoreCount() const { return args_.nrAic + args_.nrAiv + AICPU_NUM_OF_RUN_AICPU_TASKS; }

uint64_t FedProfManager::DeviceDataAllocate(FedProfKind kind) { return profList_[kind]->DeviceDataAllocate(args_); }

void FedProfManager::PerCoreProfResetData() const
{
    for (uint32_t i = 0; i < GetCoreCount(); i++) {
        int rc = RuntimeMemset(dynamic::ValueToPtr(PerCoreProfDevAddr() + i * FED_PROF_PER_CORE_PROF_ALIGNED_SIZE),
                               FED_PROF_PER_CORE_PROF_SIZE, 0, FED_PROF_PER_CORE_PROF_SIZE);
        if (rc != 0) {
            MACHINE_LOGW("CoreId %u, RuntimeMemset failed, rc: %d", i, rc);
        }
    }
}

void FedProfManager::PerCoreProfReleaseData() { profList_[FED_PROF_PER_CORE_PROF]->DeviceDataRelease(); }

void FedProfManager::AicpuProfReleaseData() { profList_[FED_PROF_AICPU_PROF]->DeviceDataRelease(); }

void FedProfManager::PerCoreProfResetMetadata(bool multipleLaunch)
{
    if (PerCoreProfDevAddr() == 0 || (multipleLaunch && perCoreProfDataInited_)) {
        return;
    }
    for (uint32_t coreId = 0; coreId < GetCoreCount(); coreId++) {
        RuntimeMemset(dynamic::ValueToPtr(PerCoreProfDevAddr() + coreId * FED_PROF_PER_CORE_PROF_ALIGNED_SIZE),
                      sizeof(FedProfPerCoreProf), 0, sizeof(FedProfPerCoreProf));
    }
    if (multipleLaunch) {
        perCoreProfDataInited_ = true;
    }
}

void FedProfManager::PerCoreProfSync(bool debugEnable)
{
    if (debugEnable) {
        // 多轮控核，nrValidAic和scheCpuNum需实时刷新，否则泳道图会出错
        args_.nrValidAic = GetCfgBlockdim(args_.archInfo);
        args_.scheCpuNum = dynamic::CalcSchAicpuNumByBlockDim(args_.nrValidAic, args_.nrAicpu, args_.archInfo);
        PerCoreProfDumpSwimlane();
    }
}

void FedProfManager::DumpCalendar(uint32_t blockDim)
{
    args_.nrValidAic = blockDim; // Need to set blockDim, because GetCfgBlockdim() always equal to 32 on DAVID
    std::vector<uint8_t> hostBuffer;
    std::vector<FedProfDataBase*> dataList;
    profList_[FED_PROF_PER_CORE_PROF]->DeviceDataGet(hostBuffer, dataList, args_, FedProfLaunchArgs{});
    json perCoreProfObjList = json::array();
    profList_[FED_PROF_PER_CORE_PROF]->DumpJson(perCoreProfObjList, hostBuffer, dataList, args_, FedProfLaunchArgs{});
    dynamic::FedProfEnsureTopoInRunFolder();
    std::string jsonFilePath = config::RunLogFolder() + "/schedule.json";
    if (!SaveFile(jsonFilePath, perCoreProfObjList.dump(4))) {
        MACHINE_LOGW("Construct custom op json failed");
        return;
    }
    std::string output_path = config::RunLogFolder() + "/dump_calendar.json";
    std::string topo_txt_path = config::RunLogFolder() + "/dyn_topo.txt";
    if (IsPathExist(topo_txt_path)) {
        std::string command = "python3 " + GetPyptoLibPath() +
                              "/scripts/dump_calendar.py --topo_json_file=" + topo_txt_path +
                              " --swim_json_file=" + jsonFilePath + " --output=" + output_path;
        if (system(command.c_str()) != 0) {
            MACHINE_LOGW("Failed to execute dump_calendar.py.");
        }
    }
    // No DeviceDataClear: PerCoreProfDumpE2EOnly (runs next in the epilogue) resets the header.
}

// Calendar replay: E2E line only — read scalar header + leaf tasks, write the header back zeroed for the next launch.
void FedProfManager::PerCoreProfDumpE2EOnly()
{
    if (PerCoreProfDevAddr() == 0) {
        return; // prof buffer not allocated (no calendar/debug profiling): nothing to read or reset
    }
    struct TaskTime {
        uint32_t coreIdx;
        int16_t seqNo;
        int16_t leafIdx;
        int32_t taskId;
        int64_t start;
        int64_t end;
    };
    const uint64_t freq = (args_.archInfo == ArchInfo::DAV_2201) ? dynamic::FREQ_DAV_2201 : dynamic::FREQ_DAV_3510;
    const auto blockNum = args_.GetBlockNum();
    const bool printAicoreTasksTime = GetEnvVar("PRINT_AICORE_TASKS_TIME") == "true";
    std::vector<TaskTime> taskTimes;
    std::vector<FedProfLeafTaskProf> taskStats;
    int64_t minStart = INT64_MAX;
    int64_t maxEnd = 0;
    for (uint32_t i = 0; i < blockNum && i < GetCoreCount(); i++) {
        uint8_t* devPtr = static_cast<uint8_t*>(
            dynamic::ValueToPtr(PerCoreProfDevAddr() + i * FED_PROF_PER_CORE_PROF_ALIGNED_SIZE));
        FedProfPerCoreStatus hdr;
        if (NormalizedRtMemcpy(&hdr, sizeof(hdr), devPtr, sizeof(hdr), RtMemcpyKind::DEVICE_TO_HOST) != 0) {
            MACHINE_LOGW("task perf D2H copy failed, index: %u", i);
            continue;
        }
        const int64_t numTasks = std::clamp<int64_t>(hdr.leafTaskCount, 0, FED_PROF_LEAF_TASK_MAX_COUNT);
        const size_t statsBytes = static_cast<size_t>(numTasks) * sizeof(FedProfLeafTaskProf);
        taskStats.resize(static_cast<size_t>(numTasks));
        if (statsBytes != 0 && NormalizedRtMemcpy(taskStats.data(), statsBytes, devPtr + sizeof(FedProfPerCoreProf),
                                                  statsBytes, RtMemcpyKind::DEVICE_TO_HOST) != 0) {
            MACHINE_LOGW("task stats D2H copy failed, index: %u", i);
            continue;
        }
        for (const auto& task : taskStats) {
            if (task.timestampEnd != 0 && task.timestampEnd >= task.timestampStart) {
                minStart = std::min(minStart, task.timestampStart);
                maxEnd = std::max(maxEnd, task.timestampEnd);
                if (printAicoreTasksTime) {
                    taskTimes.push_back(
                        {i, task.devTaskIdx, task.leafFuncIdx, task.taskId, task.timestampStart, task.timestampEnd});
                }
            }
        }
        // Reset the whole scalar header (not just leafTaskCount) for a clean per-launch state.
        hdr = FedProfPerCoreStatus{};
        (void)NormalizedRtMemcpy(devPtr, sizeof(hdr), &hdr, sizeof(hdr), RtMemcpyKind::HOST_TO_DEVICE);
    }
    const double laneDuration = (minStart == INT64_MAX) ?
                                    0.0 :
                                    static_cast<double>(maxEnd - minStart) / static_cast<double>(freq);
    if (printAicoreTasksTime) {
        // Per-task timeline: raw device timestamps, one line per task sorted by start, single write.
        std::sort(taskTimes.begin(), taskTimes.end(),
                  [](const TaskTime& a, const TaskTime& b) { return a.start < b.start; });
        std::string timeline;
        char line[160];
        for (const auto& t : taskTimes) {
            int n = snprintf(line, sizeof(line), "AICore Task: core=%u seqNo=%d leaf=%d taskId=%d start=%ld end=%ld\n",
                             t.coreIdx, t.seqNo, t.leafIdx, t.taskId, t.start, t.end);
            if (n > 0) {
                timeline.append(line, static_cast<size_t>(n));
            }
        }
        fwrite(timeline.data(), 1, timeline.size(), stdout);
    }
    fprintf(stdout, "AICore End-to-End Time: %.2f\n", laneDuration);
    fflush(stdout);
}

int FedProfManager::SetDebugEnable(const ToSubMachineConfig& profLevelConfig)
{
    if (DeviceDataAllocate(FED_PROF_PER_CORE_PROF) == 0) {
        return static_cast<int>(DevCommonErr::MALLOC_FAILED);
    }
    int32_t ret = 0;
    // Calendar replay: skip the ~7.7MB header memsets per core (~80ms/launch). Prof pointers are
    // published once via DeviceArgs::fedProfAddrList, so no per-launch re-publish is needed.
    // Non-debug launches skip it too: the E2E reader re-zeroes the scalar header per launch.
    const bool debugEnabled = config::GetDebugOption<int64_t>(CFG_RUNTIME_DBEUG_MODE) != CFG_DEBUG_NONE;
    const bool skipHeaderReset = g_perfHeaderInited && !debugEnabled;
    if (!skipHeaderReset) {
        PerCoreProfResetMetadata(AicpuProfDevAddr() != 0);
    }
    g_perfHeaderInited = true;
    if (IsAicoreResolveEnabled()) {
        DevDfxArgs devDfxarg;
        ret = RuntimeMemcpyDirect(&devDfxarg, sizeof(DevDfxArgs), reinterpret_cast<uint8_t*>(args_.devDfxArgAddr),
                                  sizeof(DevDfxArgs), RtMemcpyKind::DEVICE_TO_HOST);
        if (ret != RT_SUCCESS) {
            MACHINE_LOGE(RtErr::RT_MEMCPY_FAILED,
                         "RuntimeMemcpyDirect DEVICE_TO_HOST devDfxArg failed, ret: %d, kind=%d, size=%lu bytes, "
                         "dst=%p, src=%p",
                         static_cast<int>(ret), static_cast<int>(RtMemcpyKind::DEVICE_TO_HOST), sizeof(DevDfxArgs),
                         reinterpret_cast<void*>(&devDfxarg), reinterpret_cast<void*>(args_.devDfxArgAddr));
            return ret;
        }
        devDfxarg.profLevel = profLevelConfig.profConfig.Contains(FedProfFlag::AICORE_TIME) ? 2 : 0;
        ret = RuntimeMemcpyDirect(reinterpret_cast<uint8_t*>(args_.devDfxArgAddr), sizeof(DevDfxArgs), &devDfxarg,
                                  sizeof(DevDfxArgs), RtMemcpyKind::HOST_TO_DEVICE);
        if (ret != RT_SUCCESS) {
            MACHINE_LOGE(RtErr::RT_MEMCPY_FAILED,
                         "RuntimeMemcpyDirect HOST_TO_DEVICE devDfxArg failed, ret: %d, kind=%d, size=%lu bytes, "
                         "dst=%p, src=%p",
                         static_cast<int>(ret), static_cast<int>(RtMemcpyKind::HOST_TO_DEVICE), sizeof(DevDfxArgs),
                         reinterpret_cast<void*>(args_.devDfxArgAddr), reinterpret_cast<void*>(&devDfxarg));
            return ret;
        }
    }
    MACHINE_LOGD("Set debug enable aicore 0 devPtr: %p", dynamic::ValueToPtr(PerCoreProfDevAddr()));
    return 0;
}

void FedProfManager::PerCoreProfDumpSwimlane()
{
    if (dynamic::LauncherRouter::IsCalendarReplayLaunch()) {
        PerCoreProfDumpE2EOnly();
        return;
    }
    // Copy topo/program into the run folder only for calendar-dump runs — a plain
    // runtime_debug_mode=1 UT should not produce swimlane dirs on every launch
    if (config::GetRuntimeOption<bool>(CALENDAR_DUMP)) {
        dynamic::FedProfEnsureTopoInRunFolder();
    }
    MACHINE_LOGI("GetBlockNum : %lu", args_.GetBlockNum());
    std::vector<uint8_t> hostBuffer;
    std::vector<FedProfDataBase*> dataList;
    profList_[FED_PROF_PER_CORE_PROF]->DeviceDataGet(hostBuffer, dataList, args_, FedProfLaunchArgs{});

    json perCoreProfObjList = json::array();
    profList_[FED_PROF_PER_CORE_PROF]->DumpJson(perCoreProfObjList, hostBuffer, dataList, args_, FedProfLaunchArgs{});
    profList_[FED_PROF_PER_CORE_PROF]->DeviceDataClear();
    PerCoreProfDumpSwimlaneDraw(perCoreProfObjList);
}

void FedProfManager::PerCoreProfDumpSwimlaneDraw(const json& perCoreProfObjList)
{
    std::string jsonFilePath = config::RunLogFolder() + "/tilefwk_L1_prof_data.json";
    if (!SaveFile(jsonFilePath, perCoreProfObjList.dump(DUMP_LEVEL_FOUR))) {
        MACHINE_LOGW("Construct custom op json failed");
        return;
    }
    MACHINE_LOGD("tilefwk_L1_prof_data has been saved in: %s", jsonFilePath.c_str());
    std::string topo_txt_path = config::RunLogFolder() + "/dyn_topo.txt";
    std::string program_json_path = config::LogTopFolder() + "/program.json";
    std::string mix_event_path = config::GetAbsoluteTopFolder() + "/mix_event_info.json";
    std::string draw_swim_lane_py_path = GetPyptoLibPath() + "/scripts/draw_swim_lane.py";
    config::SetRunDataOption(KEY_SWIM_GRAPH_PATH, config::GetAbsoluteRunFolder() + "/merged_swimlane.json");
    uint64_t freq = (args_.archInfo == ArchInfo::DAV_2201) ? dynamic::FREQ_DAV_2201 : dynamic::FREQ_DAV_3510;

    if (IsPathExist(program_json_path) && IsPathExist(topo_txt_path)) {
        MACHINE_LOGI("The files program.json and dyn_topo.txt exist. Start merging the swimlane.");
        std::string command = "python3 " + draw_swim_lane_py_path + " \"" + jsonFilePath + "\" \"" + topo_txt_path +
                              "\" \"" + program_json_path +
                              "\" --label_type=1 --time_convert_denominator=" + std::to_string(freq) +
                              " --mix_event_info=\"" + mix_event_path + "\"";
        int ret = Checkinject(command.c_str(), command.size());
        if (ret != 0) {
            MACHINE_LOGE(DevCommonErr::SYSTEM_CALL_FAILED, "Draw swimlane cmd illegal char.");
            return;
        }
        if (system(command.c_str()) != 0) {
            MACHINE_LOGW("Failed to execute draw_swim_lane.py. Stop merging the swimlane.");
        }
    } else {
        MACHINE_LOGW("program.json or dyn_topo.txt missing. Stop merging the swimlane.");
    }
}
} // namespace npu::tile_fwk
