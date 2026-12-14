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
 * \file aicore_tcm.h
 */

#ifndef AICORE_TCM_H
#define AICORE_TCM_H

// DRCO_TCM_ENABLE 定义在 aikernel_device_task.h（host/AICore 共用）。
// 以下内容仅 9201 且启用 TCM 时提供（__atom_*_hscb 等 intrinsic）；调用点均只在对应分支内使用。
#if defined(__DAV_920R1__) && DRCO_TCM_ENABLE
// HSCB（TCM）原子原语：TCM 无缓存、直达，写后其他核立即可见；非 RMW 的写/读用普通 HSCB 访问即可，不必走原子。
INLINE void DrcoStoreHscbU32(uint64_t phyAddr, uint32_t value)
{
    __st_hscb(value, phyAddr, int16_t(0), bisheng::cce::HscbReqType::Comp);
}

INLINE void DrcoStoreHscbU64(uint64_t phyAddr, uint64_t value)
{
    __st_hscb(value, phyAddr, int16_t(0), bisheng::cce::HscbReqType::Comp);
}

// HSCB(TCM) 写可见性栅栏：Comp 写完成仍需 DSB 才能保证对其它核可见，跨核 SyncAllMix 前必须栅一次。
INLINE void DrcoHscbFlush() { __asm__ volatile("DSB #0"); }

INLINE uint32_t DrcoLoadHscbU32(uint64_t phyAddr) { return static_cast<uint32_t>(__ld_hscb_u32(phyAddr, int16_t(0))); }

INLINE uint64_t DrcoLoadHscbU64(uint64_t phyAddr) { return static_cast<uint64_t>(__ld_hscb_u64(phyAddr, int16_t(0))); }

// __atom_*_hscb 的地址入参是 uint64_t 物理地址值，不是指针；统一在此转成 uint64_t。
INLINE uint32_t DrcoAtomicExchToU32Hscb(uint64_t phyAddr, uint32_t value)
{
    return static_cast<uint32_t>(__atom_exch_hscb(phyAddr, value));
}

template <typename T, T SENTINEL, T DEC>
INLINE T DrcoAtomicResolveDependOnceHscb(T* phyAddr)
{
    // TCM 只能经 HSCB 访问：PA 不可解引用；哨兵判定用普通 HSCB 读即可（TCM 无缓存直达，读即最新值）。
    const uint64_t phyAddrU64 = reinterpret_cast<uint64_t>(phyAddr);
    T cur;
    if constexpr (sizeof(T) == sizeof(uint64_t)) {
        cur = static_cast<T>(DrcoLoadHscbU64(phyAddrU64));
    } else {
        cur = static_cast<T>(DrcoLoadHscbU32(phyAddrU64));
    }
    if (cur == SENTINEL) {
        return SENTINEL;
    }
    T old;
    if constexpr (sizeof(T) == sizeof(uint64_t)) {
        uint64_t runtimeDec = static_cast<uint64_t>(DEC);
        old = static_cast<T>(__atom_add_hscb(phyAddrU64, runtimeDec));
    } else {
        old = static_cast<T>(__atom_add_hscb(phyAddrU64, DEC));
    }
    return old;
}

// TCM（HSCB）predCount：predCountTcmPaToAicore 非 0 时返回 TCM 物理地址句柄。
// 注意：该地址只可作为 __atom_*_hscb / __st_hscb / __ld_hscb 的入参，严禁解引用（AICore 普通访存走 MMU，PA
// 不可直接访问）。 调用方先用 DrcoRootFuncInTcm 判定，再选 GM / TCM 两套原子原语。
INLINE bool DrcoRootFuncInTcm(__gm__ npu::tile_fwk::DrcoRootFuncData* rootFuncData)
{
    // 并行（BN parallel）入口尚未接 TCM predCount 拷贝，故并行编译下恒走 GM，避免"PA 非 0 但未拷贝"读到脏 TCM。
#if DRCO_TCM_ENABLE && !ENABLE_AICORE_BN_PARALLEL
    return rootFuncData->predCountTcmPaToAicore != 0;
#else
    (void)rootFuncData;
    return false;
#endif
}

INLINE int32_t* DrcoGetCurrentRootFuncPredCountTcm(__gm__ npu::tile_fwk::DrcoRootFuncData* rootFuncData)
{
    return reinterpret_cast<int32_t*>(rootFuncData->predCountTcmPaToAicore);
}

// predCount 段：GM→TCM。按 func 分片：每个核负责 f = coreId, coreId+coreNum, ... 的整段 func，
// 连续写 TCM（不留跨步）。每 func 的 TCM PA 已由 host 构建期写入 predCountTcmPaToAicore。
INLINE void DrcoTcmCopyPredCountSection(DrcoEntryState* state, __gm__ npu::tile_fwk::DrcoRootFuncData* rootFuncDataList,
                                        uint32_t funcCount, uint32_t coreId, uint32_t coreNum)
{
    for (uint32_t f = coreId; f < funcCount; f += coreNum) {
        const uint32_t opSize = rootFuncDataList[f].predCountOpSize;
        __gm__ int32_t* src = DrcoGetCurrentRootFuncPredCount(
            state->controlFlowCacheBase, state->metadataBase,
            static_cast<uint32_t>(rootFuncDataList[f].funcDynamicDataOffset));
        const uint64_t dstPa = rootFuncDataList[f].predCountTcmPaToAicore;
        // 每 2 个 op 合并成一次 u64 写（8B 对齐：dstPa 64B 对齐、op 偶 => op*4 是 8 的倍数）。
        for (uint32_t op = 0; op + 1 < opSize; op += 2) {
            const uint64_t lo = static_cast<uint32_t>(src[op]);
            const uint64_t hi = static_cast<uint32_t>(src[op + 1]);
            DrcoStoreHscbU64(dstPa + static_cast<uint64_t>(op) * sizeof(int32_t), lo | (hi << 32));
        }
        // 奇数尾巴：最后一个 op 单独 u32 写。
        if ((opSize & 1u) != 0) {
            const uint32_t last = opSize - 1;
            DrcoStoreHscbU32(dstPa + static_cast<uint64_t>(last) * sizeof(int32_t), static_cast<uint32_t>(src[last]));
        }
    }
}

// taskId 的 predCount TCM 物理地址（middleQueue 门协议）：返回值只可喂 __atom_*_hscb，禁止解引用。
INLINE int32_t* DrcoTaskPredCountAddrTcm(DrcoEntryState* state, uint32_t taskId)
{
    __gm__ npu::tile_fwk::DrcoRootFuncData* rootFuncData = DrcoGetCurrentRootFuncData(state,
                                                                                      npu::tile_fwk::FuncID(taskId));
    return DrcoGetCurrentRootFuncPredCountTcm(rootFuncData) + npu::tile_fwk::TaskID(taskId);
}
#endif // __DAV_920R1__

INLINE void DrcoTcmEntryInit(DrcoEntryState* state, __gm__ npu::tile_fwk::DrcoDeviceTask* deviceTask,
                             uint32_t devTaskIdx, DeviceArgs* devArgs)
{
#if defined(__DAV_920R1__) && DRCO_TCM_ENABLE
    const uint32_t coreNum = static_cast<uint32_t>(devArgs->GetBlockNum());
    __gm__ npu::tile_fwk::DynFuncHeader* header = deviceTask->dynFuncDataList;
    const uint32_t funcCount = header->funcNum;
    if (funcCount == 0) {
        return;
    }
    __gm__ npu::tile_fwk::DynFuncData* funcDataList = reinterpret_cast<__gm__ npu::tile_fwk::DynFuncData*>(header + 1);
    __gm__ npu::tile_fwk::DrcoRootFuncData*
        rootFuncDataList = reinterpret_cast<__gm__ npu::tile_fwk::DrcoRootFuncData*>(funcDataList + funcCount);
    if (coreNum == 0) {
        return;
    }
    // 布局/PA 均由 host 构建期写好：func0 的 PA != 0 表示本 devTask 启用 TCM（否则 host 置 0 → 全走 GM）。
    if (rootFuncDataList[0].predCountTcmPaToAicore != 0) {
        const uint32_t coreId = BlockDescBlockIdx(state->blockDesc);
        DrcoTcmCopyPredCountSection(state, rootFuncDataList, funcCount, coreId, coreNum);
        // 本核 HSCB(TCM) 写先落盘可见，再由下面的跨核屏障保证全核都写完——否则他核 resolve 可能读到旧 predCount → 挂死。
        DrcoHscbFlush();
    }
    // TCM 启用时入口后屏障：保证全核 predCount 已进 TCM，resolve 侧才可读。
    SyncAllMix();
#else
    (void)state;
    (void)deviceTask;
    (void)devTaskIdx;
    (void)devArgs;
#endif
}

#endif // AICORE_TCM_H
