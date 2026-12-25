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
 * \file ctrl_flow_cache_manager.cpp
 * \brief Implementation of CtrlFlowCacheManager.
 */

#include "machine/runtime/launcher/ctrl_flow_cache_manager.h"

#include <sstream>
#include <vector>

#include "tilefwk/pypto_fwk_log.h"
#include "tilefwk/error_code.h"
#include "interface/function/function.h"
#include "machine/runtime/launcher/device_launcher.h"
#include "machine/runtime/runner/kernel_binary.h"
#include "machine/runtime/runner/runtime_utils.h"
#include "machine/utils/dynamic/dev_encode_program.h"
#include "machine/utils/dynamic/dev_encode_program_ctrlflow_cache.h"

namespace {

// Cache key: shapes of ALL tensors (control flow may depend on any shape, e.g. loop count =
// A.shape[0] + B[0]) plus the data of the value-depend tensors.
uint64_t ComputeValueDependHash(const std::vector<npu::tile_fwk::dynamic::DeviceTensorData>& tensors,
                                const std::vector<size_t>& indices)
{
    uint64_t h = 14695981039346656037ull;
    for (const auto& tensor : tensors) {
        for (auto dim : tensor.GetShape()) {
            h ^= static_cast<uint64_t>(dim);
            h *= 1099511628211ull;
        }
    }
    for (size_t idx : indices) {
        if (idx >= tensors.size()) {
            continue;
        }
        auto addr = reinterpret_cast<const uint8_t*>(tensors[idx].GetAddr());
        int64_t dataSize = tensors[idx].GetDataSize();
        if (addr != nullptr && dataSize > 0) {
            for (int64_t i = 0; i < dataSize; i++) {
                h ^= addr[i];
                h *= 1099511628211ull;
            }
        }
    }
    return h;
}

// 单 KernelBinary 的 ctrl cache 设备内存预算（字节）。
// JIT 装饰器配置 runtime_options={"ctrl_flow_cache_budget": <bytes>}：-1 无上限，
// >= 0 即为预算；config.json 注册默认值 512MB。
bool IsCtrlFlowCacheOverBudget(uint64_t cacheBytes)
{
    const int64_t budget = npu::tile_fwk::config::GetRuntimeOption<int64_t>(npu::tile_fwk::CTRL_FLOW_CACHE_BUDGET);
    if (budget < 0) {
        return false;
    }
    return cacheBytes >= static_cast<uint64_t>(budget);
}

} // namespace

namespace npu::tile_fwk::dynamic {

// D2H copies of value-depend tensors; must outlive the emulation build.
struct ValueDependHostStaging {
    std::vector<std::vector<uint8_t>> dataBuffers;
    std::map<size_t, uintptr_t> devIdxToHostAddr;
};

static ValueDependHostStaging StageValueDependTensorsOnHost(const std::vector<DeviceTensorData>& tensors,
                                                            const std::vector<size_t>& valueDependIndices,
                                                            std::vector<DeviceTensorData>& stagedTensors)
{
    ValueDependHostStaging staging;
    AclModeGuard guard(AclMdlRICaptureMode::RELAXED);
    // Stream-ordered D2H: async copies enqueued on the launch (current) stream wait for the tensor
    // producers; a plain synchronous copy could read half-written data.
    RtStream stream = GetStreamContext().GetCurrentStream();
    if (stream == nullptr) {
        stream = GetContextAiCoreStream();
    }
    for (size_t tensorIdx : valueDependIndices) {
        if (tensorIdx >= tensors.size()) {
            continue;
        }
        const auto& tensor = tensors[tensorIdx];
        auto dataSize = static_cast<uint64_t>(tensor.GetDataSize());
        if (tensor.GetAddr() == nullptr || dataSize == 0) {
            continue;
        }
        staging.dataBuffers.emplace_back(static_cast<size_t>(dataSize));
        RuntimeMemcpyAsync(staging.dataBuffers.back().data(), dataSize, tensor.GetAddr(), dataSize,
                           RtMemcpyKind::DEVICE_TO_HOST, stream);
        staging.devIdxToHostAddr[tensorIdx] = reinterpret_cast<uintptr_t>(staging.dataBuffers.back().data());
        stagedTensors[tensorIdx] = DeviceTensorData(tensor.GetDataType(), staging.devIdxToHostAddr[tensorIdx],
                                                    tensor.GetShape());
    }
    RuntimeStreamSynchronize(stream);
    return staging;
}

CtrlFlowCacheManager& CtrlFlowCacheManager::Instance()
{
    static CtrlFlowCacheManager instance;
    return instance;
}

uint8_t* CtrlFlowCacheManager::FindOrBuildDevCache(KernelBinary* kernel, std::vector<DeviceTensorData>& tensors,
                                                   bool isCaptureMode)
{
    // Device RT entry: skip find/build entirely for value-depend programs.
    // Actual Emulation build path is separately gated in EmulationLauncher.
    if (kernel->DisableHostCtrlFlowCacheBuild()) {
        COMPILER_LOGI("Skip host control flow cache build due to disableCtrlFlowCache.");
        kernel->SetCtrlFlowCacheReplay(false);
        return nullptr;
    }
    if (!kernel->HasValueDepend()) {
        // No value-depend: original shape-based cache reuse logic (unchanged).
        auto devCache = kernel->FindCtrlFlowCache(tensors, true);
        if (devCache == nullptr) {
            // 动态 shape 准入：设备 cache 字节达到预算后不再新建，防无界增长（软失败，仅失去加速）
            const uint64_t cacheBytes = kernel->GetCtrlFlowCacheDeviceBytes();
            if (IsCtrlFlowCacheOverBudget(cacheBytes)) {
                COMPILER_LOGI("Skip ctrl flow cache build: cache bytes %lu, run without cache.",
                              static_cast<unsigned long>(cacheBytes));
                kernel->SetCtrlFlowCacheReplay(false);
                return nullptr;
            }
            AclModeGuard guard(AclMdlRICaptureMode::RELAXED);
            devCache = kernel->BuildControlFlowCache(tensors, true);
        }
        // Host-built cache is already isActivated when copied to device; restore runs on first launch.
        kernel->SetCtrlFlowCacheReplay(devCache != nullptr);
        COMPILER_LOGD("find ctrlflow cache: %p", devCache);
        return devCache;
    }
    if (isCaptureMode) {
        return nullptr;
    }
    // Value-depend: single-slot cache keyed by the value-depend tensor data.
    return FindOrBuildValueDependDevCache(kernel, tensors);
}

// Hash hit replays; mismatch/first build rebuilds. Runtime-check stages device tensors to host.
uint8_t* CtrlFlowCacheManager::FindOrBuildValueDependDevCache(KernelBinary* kernel,
                                                              std::vector<DeviceTensorData>& tensors)
{
    const auto& valueDependIndices = kernel->GetValueDependInputIndices();
    ValueDependHostStaging staging;
    const std::map<size_t, uintptr_t>* hostAddrMap = nullptr;
    const std::vector<DeviceTensorData>* hashTensors = &tensors;
    std::vector<DeviceTensorData> stagedTensors;
    if (kernel->IsValueDependRuntimeCheck()) {
        // Calendar fully off: keep the original flow (the device reads the value-dep inputs
        // itself, no per-launch D2H copy). Dump and replay still stage and build the host
        // cache: the build also emits dyn_topo.txt for the offline calendar bin builder.
        if (!LauncherRouter::IsCalendarDeviceExecution() && !config::GetRuntimeOption<bool>(CALENDAR_DUMP)) {
            kernel->FreeAndClearValueDependCache(); // drop any stale cache from a calendar-on launch
            kernel->SetCtrlFlowCacheReplay(false);
            return nullptr;
        }
        // Mixed inputs: the hash covers every value-depend tensor (cpu twins are read from
        // host memory), but only the runtime-check subset without twins is D2H-copied.
        const auto& stagingIndices = kernel->GetFunction()->GetDyndevAttribute()->valueDependRuntimeCheckIndices;
        stagedTensors = tensors;
        staging = StageValueDependTensorsOnHost(tensors, stagingIndices, stagedTensors);
        hostAddrMap = &staging.devIdxToHostAddr;
        hashTensors = &stagedTensors;
    }
    uint64_t dataHash = ComputeValueDependHash(*hashTensors, valueDependIndices);
    if (kernel->GetCachedCtrlFlowHash() == dataHash && kernel->GetValueDependDevCache() != nullptr) {
        kernel->SetCtrlFlowCacheReplay(true);
        kernel->BindValueDependActiveHost();
        return kernel->GetValueDependDevCache();
    }
    // Hash mismatch or first build: free old, rebuild. Build commits hash, device ptr, and host mirror together.
    kernel->FreeAndClearValueDependCache();
    AclModeGuard guard(AclMdlRICaptureMode::RELAXED);
    uint8_t* devCache = kernel->BuildControlFlowCache(tensors, true, false, dataHash, hostAddrMap);
    kernel->SetCtrlFlowCacheReplay(devCache != nullptr);
    if (devCache != nullptr &&
        reinterpret_cast<DevAscendProgram*>(kernel->GetFunction()->GetDyndevAttribute()->devProgBinary.data())
            ->controlFlowCache.isRecordingStopped) {
        kernel->SetCtrlFlowCacheReplay(false);
    }
    return devCache;
}

DevControlFlowCache* CtrlFlowCacheManager::GetHostCtrlFlowCache(KernelBinary* kernel,
                                                                std::vector<DeviceTensorData>& tensors,
                                                                uint8_t* devCache, CtrlFlowCacheBlob& hostCache)
{
    DevControlFlowCache* ctrlCache = kernel->FindHostCtrlFlowCache(tensors, hostCache);
    if (ctrlCache == nullptr && devCache != nullptr) {
        auto devProg = reinterpret_cast<DevAscendProgram*>(
            kernel->GetFunction()->GetDyndevAttribute()->devProgBinary.data());
        size_t ctrlCacheSize = devProg->ctrlFlowCacheSize;
        CtrlFlowCacheBlob hostCacheVec;
        hostCacheVec.resize(ctrlCacheSize);
        // 维测：blob 基址必须 64B 对齐（CtrlFlowCacheBlob 用 AlignedAllocator<uint8_t,0x40> 保证）。
        MACHINE_LOGI("#ctrl.cache.align: site=GetHostCtrlFlowCache.build base=%p size=%zu align64=%lu %s",
                     static_cast<void*>(hostCacheVec.data()), ctrlCacheSize,
                     static_cast<unsigned long>(reinterpret_cast<uintptr_t>(hostCacheVec.data()) %
                                                npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN),
                     reinterpret_cast<uintptr_t>(hostCacheVec.data()) % npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN == 0 ?
                         "OK" :
                         "MISALIGNED");
        AclModeGuard guard(AclMdlRICaptureMode::RELAXED);
        RuntimeMemcpy(hostCacheVec.data(), ctrlCacheSize, devCache, ctrlCacheSize, RtMemcpyKind::DEVICE_TO_HOST);
        kernel->AttachHostCtrlFlowCache(tensors, std::move(hostCacheVec));
        ctrlCache = kernel->FindHostCtrlFlowCache(tensors, hostCache);
    }
    if (ctrlCache != nullptr) {
        MACHINE_LOGI("#ctrl.cache.align: site=GetHostCtrlFlowCache.copy base=%p size=%zu align64=%lu %s",
                     static_cast<void*>(hostCache.data()), hostCache.size(),
                     static_cast<unsigned long>(reinterpret_cast<uintptr_t>(hostCache.data()) %
                                                npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN),
                     reinterpret_cast<uintptr_t>(hostCache.data()) % npu::tile_fwk::DUPPED_STITCH_NODE_ALIGN == 0 ?
                         "OK" :
                         "MISALIGNED");
    }
    return ctrlCache;
}

} // namespace npu::tile_fwk::dynamic
