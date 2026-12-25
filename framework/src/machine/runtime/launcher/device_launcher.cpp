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
 * \file device_launcher.cpp
 * \brief
 */

#include <cstddef>
#include "machine/runtime/launcher/device_launcher.h"
#include "machine/runtime/launcher/launcher_router.h"

#include "tilefwk/aicore_print_base.h"
#include "tilefwk/pypto_fwk_log.h"
#include "tilefwk/error_code.h"
#include "adapter/api/msprof_api.h"
#include "adapter/api/acl_api.h"
#include "adapter/api/adump_api.h"
#include "adapter/api/runtime_api.h"
#include "interface/utils/op_info_manager.h"
#include "interface/utils/common.h"
#include "interface/configs/config_manager.h"
#include "machine/runtime/memory_utils/eslmodel_memory_utils.h"
#include "interface/configs/config_manager_ng.h"
#include "machine/runtime/context/stream_context.h"
#include "machine/runtime/context/device_launcher_context.h"
#include "machine/runtime/runner/runtime_utils.h"
#include "machine/runtime/runner/device_dfx.h"
#include "machine/runtime/runner/kernel_binary.h"
#include "machine/runtime/launcher/device_launcher_driver_gate.h"
#include "machine/runtime/launcher/emulation_launcher.h"
#include "machine/runtime/launcher/aicore_model_launcher.h"
#include "machine/runtime/launcher/ctrl_flow_cache_manager.h"
#include "machine/runtime/bundle/pack/kernel_bundle_pack.h"
#include "machine/host/perf_analysis.h"
#include "machine/runtime/memory_utils/memory_pool.h"
#include "interface/program/tilefwk_program.h"

namespace npu::tile_fwk::dynamic {
namespace {

bool IsEarlyLaunchActive(bool isCaptureMode, int launchEarlyMode)
{
    if (launchEarlyMode == 1) { // early launch in all modes (capture + merge/eager)
        return true;
    }
    if (launchEarlyMode == 0 && isCaptureMode) { // early launch only in capture mode
        return true;
    }
    return false;
}

bool IsRingEventSyncEnabled(int launchEarlyMode, bool ctrlFlowCacheReplay)
{
    if (launchEarlyMode == 2) {
        return false;
    }
    // Slot-reuse restore race only applies when host ctrl-flow cache replays on device.
    if (!ctrlFlowCacheReplay) {
        return false;
    }
    return true;
}

uintptr_t ResolveRingEpoch(AclRtStream aicoreStream, bool isCapture)
{
    if (!isCapture) {
        return 0;
    }
    AclMdlRI rtModel = nullptr;
    bool streamCapture = false;
    if (GetStreamCaptureInfo(aicoreStream, rtModel, streamCapture) && streamCapture && rtModel != nullptr) {
        return reinterpret_cast<uintptr_t>(rtModel);
    }
    return 1; // capturing, but model handle is unavailable
}

// Early-launch + CF-cache replay 时，ctrl 会复用 ring slot / 改 rawTensorAddr，而上一轮 aicore 可能还在读。
// 用每 KernelBinary 一对 ping-pong event：ctrl 在 launch 前 wait「waitDepth 轮之前」的 aicore record，
// 保证 slot 复用发生时，旧消费者已退场。waitDepth = min(ping-pong(=2), ringbuf)。
//
// ringbuf>=2（waitDepth=2）时序：第 3 轮 ctrl 等第 1 轮 aicore；第 2 轮仍可与第 1 轮重叠。
//
//   launch:     L1          L2          L3              L4
//   ctrl:    --[c1]------[c2]----[c3 wait E0]----[c4 wait E1]-->
//   aicore:  ----[a1]------[a2]------[a3]----------[a4]-------->
//   record:       E0^       E1^       E0^           E1^
//                          \__________/
//                     L3.ctrl 等到 a1 完成后才进
//
// ringbuf==1（waitDepth=1）时序：第 2 轮起就会复用唯一 slot，故 L2.ctrl 就要等 L1.aicore。
//
//   launch:     L1              L2
//   ctrl:    --[c1]----[c2 wait E0]-->
//   aicore:  ----[a1]------[a2]------>
//   record:       E0^       E1^
//
int RunRingEventWaitBeforeCtrl(int64_t sequence, RtStream ctrlStream, KernelBinary* kernel, bool isCapture)
{
    const int64_t ringBufSize = static_cast<int64_t>(DEFAULT_RUNTIME_DATA_RING_BUFFER_COUNT);
    const int64_t waitDepth = KernelBinary::kRingPingPongCount < ringBufSize ? KernelBinary::kRingPingPongCount :
                                                                               ringBufSize;
    if (sequence <= waitDepth) {
        return 0;
    }
    const int64_t idx = (sequence - waitDepth - 1) % KernelBinary::kRingPingPongCount;
    int rc = AclRtStreamWaitEvent(ctrlStream, kernel->RingEvent(isCapture, idx));
    if (rc < 0) {
        MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtStreamWaitEvent (ctrl) failed: rc=%d", rc);
        return rc;
    }
    return 0;
}

int RunRingEventRecordAfterAicore(int64_t sequence, AclRtStream aicoreStream, KernelBinary* kernel, bool isCapture)
{
    const int64_t idx = (sequence - 1) % KernelBinary::kRingPingPongCount;
    int rc = AclRtRecordEvent(kernel->RingEvent(isCapture, idx), aicoreStream);
    if (rc < 0) {
        MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtRecordEvent failed: rc=%d", rc);
        return rc;
    }
    return 0;
}
} // namespace

void DeviceLauncher::InitDevArgs(DeviceArgs& devArgs) { KernelBinary::InitMetaData(devArgs); }
bool DeviceLauncher::inited_ = false;
std::vector<uint8_t> DeviceLauncher::tensorInfo_(kDefaultTensorinfoSize);
std::unordered_map<Function*, DeviceLauncher::DeviceRunCacheInfo> DeviceLauncher::cacheInfoDict_;
std::atomic<int64_t> DeviceLauncher::sequence_(0);
AclRtEvent DeviceLauncher::preSyncEvent_ = nullptr;
std::mutex DeviceLauncher::preSyncEventMutex_;

void DeviceLauncher::CheckAscendDriverVersionOnboard() { AscendDriverVersionGate::EnsureDriverVersionForOnboardOnce(); }

int DeviceLauncher::SetCaptureStream(RtStream aicoreStream, RtStream aicpuStream, bool& isCapture)
{
    AclMdlRI rtModel = nullptr;

    if (!GetStreamCaptureInfo(aicoreStream, rtModel, isCapture)) {
        return -1;
    }
    DeviceLauncherContext::Get().SetCaptureMode(isCapture);

    if (isCapture) {
        if (rtModel == nullptr) {
            MACHINE_LOGE(DevCommonErr::NULLPTR, "rtModel is null!");
            return -1;
        }
        RtError ret = RuntimeStreamAddToModel(aicpuStream, rtModel);
        if (ret != 0) {
            MACHINE_LOGE(RtErr::RT_LAUNCH_FAILED, "RuntimeStreamAddToModel failed, return[%d]", ret);
            return -1;
        }
    }
    return 0;
}

int DeviceLauncher::RunWithProfile(RtStream aicoreStream, RtStream aicpuStream, bool isCapture)
{
    if (config::IsRuntimeDebugAllEnabled()) {
        if (isCapture) {
            MACHINE_LOGW("The swimlane function is not currently supported in CaptureMode. The contents of "
                         "tilefwk_L1_prof_data may be empty.");
            return 0;
        }
        int rc = DynamicLaunchSynchronize(aicpuStream, nullptr, aicoreStream);
        if (rc < 0) {
            return rc;
        }
        FedProfManager::GetInstance().PerCoreProfSync(true);
        FedProfManager::GetInstance().PerCoreProfResetData();
    }
    return 0;
}

int DeviceLauncher::DynamicLaunchSynchronize(RtStream schedStream, RtStream ctrlStream, RtStream aicoreStream)
{
    int rcAicore = RuntimeStreamSynchronize(aicoreStream);
    int rcAicpu = IsAicoreResolveEnabled() ? 0 : RuntimeStreamSynchronize(schedStream);
    int rcCtrl = 0;
    if (ctrlStream != nullptr) {
        rcCtrl = RuntimeStreamSynchronize(ctrlStream);
    }
    if (IsPtoDataDumpEnabled()) {
        MACHINE_LOGD("AdxDumpDataDumpServerUnInit called during DynamicLaunchSynchronize");
        (void)AdxDumpDataDumpServerUnInit();
    }
    int retAicorePrint = DeviceDfx::GetInstance().DumpAicoreLog();
    if (rcAicore != 0 || rcAicpu != 0 || rcCtrl != 0 || retAicorePrint != 0) {
        MACHINE_LOGW("sync stream failed aicpu:%d aicore:%d ctrl cpu:%d, aicorePrint: %d", rcAicpu, rcAicore, rcCtrl,
                     retAicorePrint);
    }
    return rcAicore + rcAicpu + rcCtrl;
}

int DeviceLauncher::DeviceLaunchOnceWithDeviceTensorData(
    Function* function, const std::vector<DeviceTensorData>& inputList, const std::vector<DeviceTensorData>& outputList,
    RtStream aicoreStream, bool streamSynchronize, [[maybe_unused]] CachedOperator* cachedOperator,
    [[maybe_unused]] DevControlFlowCache* inputDevCtrlCache, const DeviceLauncherConfig& config)
{
    MACHINE_LOGI("Kernel Launch");
    aicoreStream = aicoreStream == nullptr ? GetContextAiCoreStream() : aicoreStream;
    KernelLaunchInfo launchInfo(GetContextScheStream(), GetContextCtrlStream(), aicoreStream, config.blockdim,
                                config.aicpuNum);
    // 1.Add stream to capture model
    int rc = SetCaptureStream(launchInfo.aicoreStream, launchInfo.schedStream, launchInfo.isCaptureActivate);
    if (rc < 0) {
        return rc;
    }

    // 2. Change capture mode to relaxed
    if (launchInfo.isCaptureActivate) {
        ExchangeCaptureModeRelax();
    }
    HOST_PERF_TRACE(TracePhase::RunDeviceSetCapture);

    HostProf::GetInstance().SetProfFunction(function);
    rc = AclInit(nullptr);
    if (rc != 0 && rc != ACLRT_ERROR_REPEAT_INITIALIZE) {
        return rc;
    }
    HOST_PERF_TRACE(TracePhase::RunDeviceInit);

    CheckAscendDriverVersionOnboard();
    CheckDeviceId();

    auto kernel = std::make_unique<KernelBinary>(Program::GetInstance().GetFunctionSharedPtr(function));

    std::vector<DeviceTensorData> tensors;
    tensors.reserve(inputList.size() + outputList.size());
    tensors.insert(tensors.end(), inputList.begin(), inputList.end());
    tensors.insert(tensors.end(), outputList.begin(), outputList.end());

    int64_t wsSize = kernel->GetWorkspaceSize(tensors);
    HOST_PERF_TRACE(TracePhase::RunDevInitInOutTensor);

    int64_t* wsAddr = nullptr;
    if (wsSize > 0) {
        DeviceMemoryUtils devMem;
        wsAddr = reinterpret_cast<int64_t*>(devMem.AllocDev(static_cast<size_t>(wsSize), nullptr));
        if (wsAddr == nullptr) {
            MACHINE_LOGE(RtErr::RT_MALLOC_FAILED, "Failed to alloc workspace of size %ld bytes", wsSize);
            return -1;
        }
    }

    uint8_t* ctrlFlowCache = PrepareLaunch(kernel.get(), tensors, nullptr, LaunchMode::DEVICE_RT);

    DataDumpInit();
    rc = LaunchKernel(aicoreStream, ctrlFlowCache, kernel.get(), wsAddr, tensors, false, 0);
    if (rc != 0) {
        return rc;
    }

    rc = RunWithProfile(aicoreStream, launchInfo.schedStream, launchInfo.isCaptureActivate);
    if (rc < 0) {
        return rc;
    }
    if (streamSynchronize) {
        rc = DynamicLaunchSynchronize(launchInfo.schedStream, launchInfo.ctrlStream, aicoreStream);
        ASSERT(DevCommonErr::PARAM_CHECK_FAILED, DevMemoryPool::Instance().CheckAllSentinels());
    }
    MACHINE_LOGI("finish Kernel Launch.");

    HOST_PERF_TRACE(TracePhase::RunDevRunProfile);
    DataDumpUnInit();
    return rc;
}

int DeviceLauncher::DeviceSynchronize(RtStream aicpuStream, RtStream aicoreStream)
{
    int rc = DynamicLaunchSynchronize(aicpuStream, nullptr, aicoreStream);
    return rc;
}

int DeviceLauncher::DeviceRunOnce(Function* function, DevControlFlowCache* hostCtrlCache,
                                  const DeviceLauncherConfig& config)
{
    auto& inputDataList = ProgramData::GetInstance().GetInputDataList();
    auto& outputDataList = ProgramData::GetInstance().GetOutputDataList();
    std::vector<DeviceTensorData> inputDeviceDataList;
    std::vector<DeviceTensorData> outputDeviceDataList;
    DeviceMemoryUtils devMemoryUtilis(true);
    std::tie(inputDeviceDataList, outputDeviceDataList) = BuildInputOutputFromHost(devMemoryUtilis, inputDataList,
                                                                                   outputDataList);

    DeviceMemoryUtils devMemory(false);
    uint8_t* devCtrlCache = nullptr;
    if (hostCtrlCache) {
        devCtrlCache = devMemory.CopyToDev(reinterpret_cast<uint8_t*>(hostCtrlCache), hostCtrlCache->usedCacheSize,
                                           nullptr);
    }

    int rc = DeviceLaunchOnceWithDeviceTensorData(function, inputDeviceDataList, outputDeviceDataList, nullptr, true,
                                                  nullptr, reinterpret_cast<DevControlFlowCache*>(devCtrlCache),
                                                  config);
    CopyFromDev(DeviceMemoryUtils(), outputDataList);
    if (HasInplaceArgs(function) || outputDataList.size() == 0) {
        CopyFromDev(DeviceMemoryUtils(), inputDataList);
    }
    for (const auto& data : inputDeviceDataList) {
        devMemoryUtilis.Free(static_cast<uint8_t*>(data.GetAddr()));
    }
    for (const auto& data : outputDeviceDataList) {
        devMemoryUtilis.Free(static_cast<uint8_t*>(data.GetAddr()));
    }
    devMemory.Free(devCtrlCache);
    return rc;
}

void DeviceLauncher::SetDevRunCacheKernelEnable(Function* func, bool enabled)
{
    cacheInfoDict_[func].devProgEnabled = enabled;
}

bool DeviceLauncher::IsDevRunCacheKernelEnable(Function* func) { return cacheInfoDict_[func].devProgEnabled; }

void DeviceLauncher::SetDevRunCacheKernel(Function* func, uint8_t* devProg)
{
    if (!IsDevRunCacheKernelEnable(func)) {
        return;
    }
    *CachedOperator::GetCfgDataDevAddrHolder(&(cacheInfoDict_[func].cacheOperator)) = devProg;
}

CachedOperator* DeviceLauncher::GetDevRunCacheOperator(Function* func)
{
    if (!IsDevRunCacheKernelEnable(func)) {
        return nullptr;
    }
    return &(cacheInfoDict_[func].cacheOperator);
}

void DeviceLauncher::DataDumpInit()
{
    if (IsPtoDataDumpEnabled()) {
        MACHINE_LOGD("AdxDumpDataDumpServerInit is called");
        int sf = AdxDumpDataDumpServerInit();
        if (sf != 0) {
            MACHINE_LOGW("AdxDumpDataDumpServerInit failed, ret=%d", sf);
        }
    }
}

void DeviceLauncher::DataDumpUnInit()
{
    if (IsPtoDataDumpEnabled()) {
        MACHINE_LOGD("AdxDumpDataDumpServerUnInit called during DataDumpUnInit");
        int sf = AdxDumpDataDumpServerUnInit();
        if (sf != 0) {
            MACHINE_LOGW("AdxDumpDataDumpServerUnInit failed, ret=%d", sf);
        }
    }
}

int32_t DataFormat2CannFormat(const TileOpFormat format)
{
    constexpr int32_t GE_FORMAT_ND = 2;
    constexpr int32_t GE_FORMAT_NZ = 29;
    switch (format) {
        case TileOpFormat::TILEOP_ND:
            return GE_FORMAT_ND;
        case TileOpFormat::TILEOP_NZ:
            return GE_FORMAT_NZ;
        default:
            throw std::invalid_argument("Unknown Format");
    }
}

void DeviceLauncher::DumpIOTensorsWithCann(AclRtStream stream, std::vector<DeviceTensorData>& tensors,
                                           const std::string& funcName)
{
    if (AdxDumpGetDumpSwitch(AdxDumpType::OPERATOR) != 0) {
        std::vector<AdxTensorInfoV2> dumpTensors;
        for (auto& tensor : tensors) {
            AdxTensorInfoV2 info;
            info.type = AdxTensorType::INPUT;
            info.addrType = AdxAddressType::TRADITIONAL;
            info.tensorSize = static_cast<size_t>(tensor.GetDataSize());
            info.format = DataFormat2CannFormat(tensor.Format());
            info.dataType = static_cast<int32_t>(DataType2CannType(tensor.GetDataType()));
            info.tensorAddr = static_cast<int64_t*>(tensor.GetAddr());
            info.placement = static_cast<int32_t>(AdxTensorPlacement::kOnDeviceHbm);
            info.shape = tensor.GetShape();
            info.originShape = tensor.GetShape();
            dumpTensors.push_back(info);
        }
        AdxDumpDumpTensorV2(funcName, funcName, dumpTensors, stream);
    }
}

uint8_t* DeviceLauncher::CopyControlFlowCache(DevControlFlowCache* ctrlCache)
{
    uint8_t* devCache = nullptr;
    auto cacheSize = ctrlCache->usedCacheSize;
    auto bufNum = DEFAULT_RUNTIME_DATA_RING_BUFFER_COUNT;

    int ret = RuntimeMalloc((void**)&devCache, cacheSize * bufNum, RT_MEMORY_HBM, PYPTO);
    if (devCache == nullptr) {
        MACHINE_LOGW("control flow cache malloc failed, fallback to run without cache");
        return nullptr;
    }
    // 维测：device 侧 blob 基址对齐。RuntimeMalloc(HBM) 实测 512B 对齐，但无文档契约；
    // 另外 ring slot i 的基址是 devCache + i*cacheSize，cacheSize 非 64 倍数时 slot 1..3 会错位
    // （当前 device 只用 slot 0，见 LaunchKernel 里 kArgs.ctrlFlowCache 直接传基址）。
    MACHINE_LOGI(
        "#ctrl.cache.align: site=CopyControlFlowCache base=%p cacheSize=%llu bufNum=%d align64=%lu "
        "slotStrideAlign64=%lu %s",
        static_cast<void*>(devCache), static_cast<unsigned long long>(cacheSize), bufNum,
        static_cast<unsigned long>(reinterpret_cast<uintptr_t>(devCache) % npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN),
        static_cast<unsigned long>(cacheSize % npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN),
        reinterpret_cast<uintptr_t>(devCache) % npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN == 0 ? "OK" : "MISALIGNED");

    for (int i = 0; i < bufNum; ++i) {
        ret = static_cast<int>(RuntimeMemcpyDirect(devCache + i * cacheSize, cacheSize, ctrlCache, cacheSize,
                                                   RtMemcpyKind::HOST_TO_DEVICE));
        if (ret != 0) {
            MACHINE_LOGW("control flow cache memcpy failed, ret: %d, fallback to run without cache", ret);
            RuntimeFree(devCache);
            return nullptr;
        }
    }
    return devCache;
}

void DeviceLauncher::FreeControlFlowCache(uint8_t* ctrlCache)
{
    if (ctrlCache != nullptr) {
        RuntimeFree(ctrlCache);
    }
}

void DeviceLauncher::AddAicpuStream(const bool isCapture, AclMdlRI& rtModel)
{
    if (isCapture) {
        RuntimeStreamAddToModel(GetContextCtrlStream(), rtModel);
        RuntimeStreamAddToModel(GetContextScheStream(), rtModel);
    }
}

void DeviceLauncher::SaveStream(AclRtStream aicoreStream)
{
    // 存储 current stream，后续控核接口需使用current stream
    GetStreamContext().SetCurrentStream(aicoreStream);
}

void DeviceLauncher::GetCaptureInfo(AclRtStream aicoreStream, AclMdlRI& rtModel)
{
    bool isCapture = false;
    (void)GetStreamCaptureInfo(aicoreStream, rtModel, isCapture);
    DeviceLauncherContext::Get().SetCaptureMode(isCapture);
}

bool DeviceLauncher::IsCaptureMode() { return DeviceLauncherContext::Get().IsCaptureMode(); }

int DeviceLauncher::SetDevPerfAddr(const bool debugEnable, const bool isCaptureMode,
                                   const ToSubMachineConfig& profLevelConfig)
{
    int ret = 0;
    // PGO 选项是算子作用域化的（generic.experimental_pgo_path / generic.experimental_pgo_update），必须在算子作用域
    // 生效期间（每次 launch）重新登记，不能只在进程初始化时读一次，否则多算子会互相覆盖。
    FedProfManager::GetInstance().PgoUpdatePath();
    if (debugEnable || KernelBinary::GetEnableDumpDevPref() || HostProf::GetInstance().GetHostProfType() == 1 ||
        config::GetRuntimeOption<bool>(CALENDAR_DUMP) || dynamic::LauncherRouter::IsCalendarDeviceExecution()) {
        if (isCaptureMode) {
            ExchangeCaptureModeRelax();
        }
        ret = FedProfManager::GetInstance().SetDebugEnable(profLevelConfig);
        if (isCaptureMode) {
            ExchangeCaptureModeGlobal();
        }
    }
    return ret;
}

int DeviceLauncher::LaunchSyncTask(AclRtStream aicoreStream, bool isCaptureMode, int launchEarlyMode)
{
    if (IsEarlyLaunchActive(isCaptureMode, launchEarlyMode)) {
        return 0;
    }

    //  close early launch
    auto schedStream = GetStreamContext().GetScheStream();
    auto ctrlStream = GetStreamContext().GetCtrlStream();
    return RunPreSync(IsAicoreResolveEnabled() ? nullptr : schedStream, ctrlStream, aicoreStream);
}

int DeviceLauncher::GetOrCreatePreSyncEvent(AclRtEvent& event)
{
    if (preSyncEvent_ == nullptr) {
        AclRtEvent created = nullptr;
        AclError ret = AclRtCreateEventExWithFlag(&created, ACL_EVENT_SYNC);
        if (ret != ACLRT_SUCCESS) {
            MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtCreateEvent failed: rc=%d", ret);
            return -1;
        }
        preSyncEvent_ = created;
    }
    event = preSyncEvent_;
    return 0;
}

void DeviceLauncher::Finalize()
{
    std::lock_guard<std::mutex> lock(preSyncEventMutex_);
    if (preSyncEvent_ != nullptr) {
        AclError ret = AclRtDestroyEvent(preSyncEvent_);
        if (ret != ACLRT_SUCCESS) {
            MACHINE_LOGW("AclRtDestroyEvent failed: rc=%d", ret);
        }
        preSyncEvent_ = nullptr;
    }
}

int DeviceLauncher::RunPreSync(RtStream scheStream, RtStream ctrlStream, RtStream aicoreStream)
{
    std::lock_guard<std::mutex> lock(preSyncEventMutex_);
    AclRtEvent event = nullptr;
    int rc = GetOrCreatePreSyncEvent(event);
    if (rc < 0) {
        return rc;
    }
    rc = AclRtRecordEvent(event, aicoreStream);
    if (rc != ACLRT_SUCCESS) {
        MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtRecordEvent failed: rc=%d", rc);
        return rc;
    }

    if (scheStream) {
        rc = AclRtStreamWaitEvent(scheStream, event);
        if (rc != ACLRT_SUCCESS) {
            MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtStreamWaitEvent (sche) failed: rc=%d", rc);
            return rc;
        }
    }

    rc = AclRtStreamWaitEvent(ctrlStream, event);
    if (rc != ACLRT_SUCCESS) {
        MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtStreamWaitEvent (ctrl) failed: rc=%d", rc);
        return rc;
    }
    return 0;
}

int DeviceLauncher::LaunchAicpuKernel(AicpuLaunchDesc& launchDesc, [[maybe_unused]] bool debugEnable,
                                      [[maybe_unused]] Function* function, const std::vector<DeviceTensorData>& tensors)
{
    auto ctrlStream = GetStreamContext().GetCtrlStream();
    auto schedStream = GetStreamContext().GetScheStream();
    HostProf::GetInstance().SetProfFunction(function, tensors);
    int ret = 0;
    auto args = static_cast<AiCpuArgs*>(launchDesc.args);
    const int nrAicpu = static_cast<int>(DeviceLauncher::GetDevProg(function)->devArgs.nrAicpu);
    const bool launchSchedSameCluster = static_cast<int>(
        DeviceLauncher::GetDevProg(function)->devArgs.launchSchedSameCluster);
    if (launchSchedSameCluster) {
        MACHINE_LOGW("When available AICPUs are insufficient, execute export PYPTO_LAUNCH_SCHED_SAME_CLUSTER=false "
                     "to disable the constraint that forces scheduling threads onto the same cluster.");
    }
    args->kArgs.parameter.ctrlBlockNum = static_cast<int>(DeviceLauncher::GetDevProg(function)->ctrlBlockDim);
    auto startTime = MspfSysCycleTime();
    args->kArgs.parameter.runMode = RUN_SPLITTED_STREAM_CTRL;
    launchDesc.stream = ctrlStream;
    launchDesc.blockDim = 1U;
    ret = LoadAicpuOp::GetInstance().LaunchBuiltInOpWithHostArgs(launchDesc, "PyptoRun");
    HostProf::GetInstance().ReportHostProfInfo(ctrlStream, startTime, 1, MSPF_GE_TASK_TYPE_AI_CPU, false);
    if (ret != RT_SUCCESS) {
        return ret;
    }
    if (IsAicoreResolveEnabled()) {
        return ret;
    }
    args->kArgs.parameter.runMode = RUN_SPLITTED_STREAM_SCHE;
    startTime = MspfSysCycleTime();
    const int scheCpuNum = static_cast<int>(DeviceLauncher::GetDevProg(function)->devArgs.scheCpuNum);
    launchDesc.stream = schedStream;
    launchDesc.blockDim = static_cast<uint32_t>(nrAicpu);
    ret = LoadAicpuOp::GetInstance().LaunchBuiltInOpWithHostArgs(launchDesc, "PyptoRun");
    HostProf::GetInstance().ReportHostProfInfo(schedStream, startTime, scheCpuNum, MSPF_GE_TASK_TYPE_AI_CPU, false);
    return ret;
}

int DeviceLauncher::LaunchAicoreKernel(AclRtStream aicoreStream, void* kernel, RtArgsEx& rtArgs,
                                       RtTaskCfgInfo& rtTaskCfg, bool debugEnable, Function* function)
{
    auto tilingKey = OpInfoManager::GetInstance().GetOpTilingKey();
    auto* devProg = DeviceLauncher::GetDevProg(function);
    int blockDim = static_cast<int>(devProg->ctrlBlockDim);
    if (blockDim == 0) {
        blockDim = static_cast<int>(devProg->devArgs.nrValidAic);
    }
    auto startTime = MspfSysCycleTime();
    auto ret = RuntimeKernelLaunchWithHandleV2(kernel, tilingKey, blockDim, &rtArgs, nullptr, aicoreStream, &rtTaskCfg);
    HostProf::GetInstance().ReportHostProfInfo(aicoreStream, startTime, blockDim, MSPF_GE_TASK_TYPE_MIX_AIC, true);
    // One stream sync covers every epilogue consumer below; a repeat sync would be a no-op.
    constexpr bool isOpenAicorePrint = static_cast<bool>(ENABLE_AICORE_PRINT);
    const bool dumpCalendar = config::GetRuntimeOption<bool>(CALENDAR_DUMP);
    if (dumpCalendar || debugEnable || (!IsCaptureMode() && isOpenAicorePrint) || IsPtoDataDumpEnabled() ||
        dynamic::LauncherRouter::IsCalendarDeviceExecution()) {
        auto scheStream = GetStreamContext().GetScheStream();
        int rc = DeviceSynchronize(scheStream, aicoreStream);
        if (rc != 0) {
            MACHINE_LOGE(HostLauncherErr::SYNC_FAILED, "sync failed");
            return rc;
        }
        if (dumpCalendar) {
            FedProfManager::GetInstance().DumpCalendar(blockDim);
        }
        // Calendar timing only: with just aicore print / data dump enabled this branch historically
        // synced streams without touching per-core counters. The E2E dump also re-zeroes the stats
        // header — with the prof buffer unallocated it would read from a null base, with another
        // collector's buffer allocated it would clobber that data.
        if (!debugEnable && (dumpCalendar || dynamic::LauncherRouter::IsCalendarDeviceExecution())) {
            FedProfManager::GetInstance().PerCoreProfDumpE2EOnly();
        }
    }
    if (debugEnable) {
        FedProfManager::GetInstance().PerCoreProfSync(debugEnable);
        ASSERT(DevCommonErr::PARAM_CHECK_FAILED, DevMemoryPool::Instance().CheckAllSentinels());
    }
    if (IsPtoDataDumpEnabled()) {
        uint32_t hostPid = GetProcessId();
        std::string sourceDir = "output/dump_tensor_" + std::to_string(hostPid);
        std::string targetDir = config::LogTopFolder() + "/dump_tensor_" + std::to_string(hostPid);
        if (IsPathExist(sourceDir)) {
            std::rename(sourceDir.c_str(), targetDir.c_str());
        }
    }
    // Zero the per-core prof slots after every consumer so the next launch records fresh data, and
    // advance the per-launch dump folder (run_NN) so the next launch's dyn_topo/dumps stay isolated.
    if (dumpCalendar) {
        FedProfManager::GetInstance().PerCoreProfResetData();
        config::RotateRunLogFolder();
    }
    return ret;
}

// 在这个范围之类的流不受ASCENT_RT_LAUNCH_BLOCKING的影响, 依旧是异步
int32_t DeviceLauncher::SetLaunchNoBlocking(const AclRtStream& aicoreStream)
{
    auto schedStream = GetStreamContext().GetScheStream();
    auto ctrlStream = GetStreamContext().GetCtrlStream();
    int32_t ret = 0;
    AclRtStreamAttrValue attrValue;
    attrValue.launchBlockingMode = 1;
    ret = AclRtSetStreamAttribute(schedStream, npu::tile_fwk::AclRtStreamAttr::STREAM_ATTR_LAUNCH_BLOCKING, &attrValue);
    if (ret != 0) {
        MACHINE_LOGE(MachineError::HOST_LAUNCHER, "ScheStream Launch set no blocking failed, ret: %d", ret);
        return static_cast<int32_t>(MachineError::HOST_LAUNCHER);
    }
    ret = AclRtSetStreamAttribute(ctrlStream, npu::tile_fwk::AclRtStreamAttr::STREAM_ATTR_LAUNCH_BLOCKING, &attrValue);
    if (ret != 0) {
        MACHINE_LOGE(MachineError::HOST_LAUNCHER, "CtrlStream Launch set no blocking failed, ret: %d", ret);
        return static_cast<int32_t>(MachineError::HOST_LAUNCHER);
    }
    ret = AclRtSetStreamAttribute(aicoreStream, npu::tile_fwk::AclRtStreamAttr::STREAM_ATTR_LAUNCH_BLOCKING,
                                  &attrValue);
    if (ret != 0) {
        MACHINE_LOGE(MachineError::HOST_LAUNCHER, "AicoreStream Launch set no blocking failed, ret: %d", ret);
        return static_cast<int32_t>(MachineError::HOST_LAUNCHER);
    }
    return ret;
}

int DeviceLauncher::LaunchKernel(AclRtStream aicoreStream, uint8_t* ctrlFlowCache, KernelBinary* kernel,
                                 int64_t* workspace, const std::vector<DeviceTensorData>& tensors, bool isDebugMode,
                                 int launchEarlyMode)
{
    auto& aicpuLaunchDesc = kernel->GetAicpuLaunchDesc();
    auto& rtAicoreArgs = kernel->GetRtAicoreArgs();
    auto& rtTaskCfg = kernel->GetRtTaskCfg();

    auto [args, argsSize] = kernel->BuildKernelArgs(tensors);
    aicpuLaunchDesc.args = args;
    aicpuLaunchDesc.argsSize = argsSize;

    args->kArgs.ctrlFlowCache = (int64_t*)ctrlFlowCache;
    args->kArgs.workspace = workspace;
    args->kArgs.parameter.globalRound = ++sequence_;
    args->kArgs.maxDynamicAssembleOutcastMem = kernel->GetMaxDynamicAssembleOutcastMem();
    args->kArgs.maxDynamicCellMatchTableMem = kernel->GetMaxDynamicCellMatchTableMem();
    args->kArgs.runtimeDynamicCellMatchAddr = kernel->GetRuntimeDynamicCellMatchAddr();
    args->kArgs.runtimeDynamicCellMatchCapacity = kernel->GetRuntimeDynamicCellMatchCapacity();
    args->kArgs.schedSyncMode = kernel->GetSyncMode();
    auto isCaptureMode = DeviceLauncher::IsCaptureMode();
    bool debugEnable = !isCaptureMode && isDebugMode;
    const bool ringSync = IsRingEventSyncEnabled(launchEarlyMode, kernel->IsCtrlFlowCacheReplay());
    int64_t ringSequence = 0;
    if (ringSync) {
        MACHINE_ASSERT(
            kernel->BeginRingLaunch(ResolveRingEpoch(aicoreStream, isCaptureMode), isCaptureMode, ringSequence))
            << "create ping-pong events failed";
    }

    int ret = LaunchSyncTask(aicoreStream, isCaptureMode, launchEarlyMode);
    MACHINE_ASSERT(ret == RT_SUCCESS) << "launch pre sync failed: " << ret;

    if (ringSync) {
        ret = RunRingEventWaitBeforeCtrl(ringSequence, GetStreamContext().GetCtrlStream(), kernel, isCaptureMode);
        MACHINE_ASSERT(ret == RT_SUCCESS) << "launch ring event wait failed: " << ret;
    }

    ret = DeviceLauncher::SetDevPerfAddr(debugEnable, isCaptureMode, kernel->GetMachineConfig());
    MACHINE_ASSERT(ret == 0) << "set dev perf addr failed: " << ret;
    if (!isCaptureMode) {
        args->kArgs.toSubMachineConfig = kernel->GetMachineConfig();
    }
    bool isEnableBlocking = IsLaunchBlockingEnabled();
    if (!isCaptureMode && isEnableBlocking) {
        // 失败情况包括：
        // 1)、在eager 模式下设置了RT_LAUNCHING_BLOCKING【用户想使用这个功能】
        //  无更新runtime 包及时中断。方便提示用户完成runtime 更新；
        // 2)、pypto 的数据内存格式与rt
        // 本身数据格式内存大小不一致，属性设置失败，此时需要及时中断，否则任务死锁，导致异常卡死。
        if (SetLaunchNoBlocking(aicoreStream) != 0) {
            MACHINE_LOGE(MachineError::HOST_LAUNCHER, "SetLaunchNoBlocking failed; please update the CANN package");
            return static_cast<int32_t>(MachineError::HOST_LAUNCHER);
        }
    }
    ret = LaunchAicpuKernel(aicpuLaunchDesc, debugEnable, kernel->GetFunction(), tensors);
    MACHINE_ASSERT(ret == RT_SUCCESS) << "launch aicpu failed: " << ret;

    if (IsAicoreResolveEnabled() && dynamic::LauncherRouter::IsCalendarDeviceExecution()) {
        // Calendar DRCO: aicore waits for the whole ctrl task (queue reset + end sentinel) so the fetch is
        // leader-less/wait-free.
        AclRtEvent ctrlDone;
        if (AclRtCreateEventExWithFlag(&ctrlDone, ACL_EVENT_SYNC) == 0) {
            MACHINE_ASSERT(AclRtRecordEvent(ctrlDone, GetStreamContext().GetCtrlStream()) == RT_SUCCESS)
                << "record ctrl event failed";
            MACHINE_ASSERT(AclRtStreamWaitEvent(aicoreStream, ctrlDone) == RT_SUCCESS)
                << "aicore wait ctrl event failed";
        } else {
            MACHINE_LOGE(RtErr::RT_EVENT_FAILED, "AclRtCreateEvent failed for Calendar DRCO ordering.");
            return static_cast<int32_t>(RtErr::RT_EVENT_FAILED);
        }
    }

    // Master's launch-args mechanism: the kernelname/cfgdata/IO-arena host-args are prepared
    // inside KernelBinary (aicpuArgBuf_ + rtAicoreArgs_), replacing the manual kernelArgs writes.
    kernel->MaterializeIoAddressArenaForAicore(args);
    ret = LaunchAicoreKernel(aicoreStream, kernel->GetKernelBin(), rtAicoreArgs, rtTaskCfg, debugEnable,
                             kernel->GetFunction());
    MACHINE_ASSERT(ret == RT_SUCCESS) << "launch aicore failed: " << ret;

    if (ringSync) {
        ret = RunRingEventRecordAfterAicore(ringSequence, aicoreStream, kernel, isCaptureMode);
        MACHINE_ASSERT(ret == RT_SUCCESS) << "launch ring event record failed: " << ret;
    }

    if (!isCaptureMode && FedProfManager::GetInstance().IsPgoDumpRequested()) {
        // PGO：prof 数据在 launch 同步完成后才完整，导出时机放在同步之后
        (void)DynamicLaunchSynchronize(GetStreamContext().GetScheStream(), GetStreamContext().GetCtrlStream(),
                                       aicoreStream);
        FedProfManager::GetInstance().PgoDump();
    }
    return ret;
}

void DeviceLauncher::EmulationLaunch(Function* function, const std::vector<DeviceTensorData>& tensors,
                                     DevControlFlowCache* ctrlCache, LaunchMode launchMode)
{
    DeviceLauncherConfig config;
    DeviceLauncherConfigFillDeviceInfo(config);
    int ret = 0;
    if (launchMode == LaunchMode::EMULATION) {
        ret = EmulationLauncher::EmulationLaunchDeviceTensorData(function, tensors, {}, config, ctrlCache);
        MACHINE_ASSERT(ret == RT_SUCCESS) << "emulation run failed: " << ret;
    } else if (launchMode == LaunchMode::AICORE_MODEL) {
        ret = AicoreModelLauncher::AicoreModelLaunchDeviceTensorData(function, tensors, {}, config, ctrlCache);
        MACHINE_ASSERT(ret == RT_SUCCESS) << "aicore model run failed: " << ret;
    }
}

uint8_t* DeviceLauncher::PrepareLaunch(KernelBinary* kernel, std::vector<DeviceTensorData>& tensors, AclMdlRI rtModel,
                                       LaunchMode launchMode)
{
    AddAicpuStream(IsCaptureMode(), rtModel);
    HOST_PERF_TRACE(TracePhase::LaunchAttachStream);
    auto& cacheMgr = CtrlFlowCacheManager::Instance();
    // findOrBuildDevCache===>kermode FindCtrlFlowcache
    uint8_t* ctrlFlowCache = cacheMgr.FindOrBuildDevCache(kernel, tensors, IsCaptureMode());
    HOST_PERF_TRACE(TracePhase::FindCtrlFlowCache);
    // The one place kernel-bundle packing is decided, for every launch mode and both cache flavours. The cache
    // build above has by now stashed its bytes with the hook (value-dependent ops stash nothing, which is what
    // makes their bundle cacheless). No-op unless PYPTO_ENABLE_KERNEL_BUNDLE=1; packs once per op.
    bundle::KernelBundlePackHook::Instance().MaybePack(kernel->GetFunction()->GetDyndevAttribute().get());
    // emulation launch
    // Calendar replay executes on device (PyptoRun aicpu + aicore in LaunchKernel); the host-server
    // emulation re-drives the same cached devtask at ~200ms per launch.
    // Recording stopped (cache arena exhausted at encode time): the partial cache must not be
    // replayed, but the launch must go on — cancel the replay and clean its state, then fall
    // through so the model still executes via EmulationLaunch instead of ending the launch early.
    // The stopped flag is baked into the cache by the host encoder, so the host mirror bound by
    // FindOrBuildDevCache carries the same value as the device copy: no per-launch D2H readback.
    if (const DevControlFlowCache* activeHostCache = kernel->GetActiveHostCtrlFlowCache();
        ctrlFlowCache != nullptr && activeHostCache != nullptr && activeHostCache->IsRecordingStopped()) {
        kernel->SetCtrlFlowCacheReplay(false);
        ctrlFlowCache = nullptr;
    }
    if (launchMode == LaunchMode::DEVICE_RT ||
        (!IsCaptureMode() && LauncherRouter::IsCalendarDeviceExecution() && ctrlFlowCache != nullptr)) {
        return ctrlFlowCache;
    }
    CtrlFlowCacheBlob hostCache;
    DevControlFlowCache* ctrlCache = cacheMgr.GetHostCtrlFlowCache(kernel, tensors, ctrlFlowCache, hostCache);
    EmulationLaunch(kernel->GetFunction(), tensors, ctrlCache, launchMode);
    return ctrlFlowCache;
}

} // namespace npu::tile_fwk::dynamic
