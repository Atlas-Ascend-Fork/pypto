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
 * \file reduce_copy.cpp
 * \brief
 */

#include "passes/tile_graph_pass/graph_partition/reduce_copy.h"
#include "interface/function/function.h"
#include "interface/tensor/logical_tensor.h"
#include "passes/pass_log/pass_log.h"
#include "passes/pass_utils/graph_utils.h"
#include "passes/tile_graph_pass/data_path/memory_path_utils.h"
#include "interface/configs/config_manager.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/utils/common.h"
#include <vector>
#include <numeric>
#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <tuple>

#undef MODULE_NAME
#define MODULE_NAME "ReduceCopy"

namespace npu::tile_fwk {

// 自动合并护栏(实测依据: progress1/dump_graphs 四 kernel Before dump, 2026-09-04):
// 单次合并组的总工作量(AIC+AIV)上限。候选组超过该规模意味着串行 carry 脊柱与并行分支
// 已被融进同一巨型 kernel(mla sg143: 1.24M cycles, 4858-op, e2e +244%/+327%), 拒绝。
// 取值依据: 必须放行 gqa 全融合组 213,934 cycles(合并到 1 最优, 1163us)与
// mha_grad 101,220 cycles; 拒绝 mla 巨型组与 sparse 跨拷贝组(>250k)。
constexpr int kAutoMixMaxMergeLatency = 250000;

// 自动 CV Mix 合图护栏: 合并后子图 AIC/AIV op 数上限(历史默认值), 超限拒绝合并
constexpr int kMaxSubgraphAICOpNum = 2000;
constexpr int kMaxSubgraphAIVOpNum = 2240;

// hinge L1 门阈值系数: 多路 hinge(扇入/扇出)合并后, 组内 UB->L1 搬运量达到 L1 容量的该倍数时调度器无法把
// L1 块全部常驻, 会把 UB->L1 直连改成经 GM 的 spill 并按核数放大占用 workspace, 拒绝合并
// (经验值: 512KB L1 对应 4MB)。
constexpr int64_t kUbToL1L1CapacityRatio = 8;

// 合并上限初始化; hinge L1 门仅在配置了 workspace 上限时启用(上限为 0 表示不限制, spill 不会导致编译失败)。
static void SetMergeLimits(MergeInput& mergeInput)
{
    mergeInput.maxLatency = kAutoMixMaxMergeLatency;
    mergeInput.maxSubgraphAICOpNum = kMaxSubgraphAICOpNum;
    mergeInput.maxSubgraphAIVOpNum = kMaxSubgraphAIVOpNum;
    const int64_t maxWorkspaceKb = config::GetRuntimeOption<int64_t>(MAX_WORKSPACE_KB);
    const int64_t l1Limit = static_cast<int64_t>(Platform::Instance().GetDie().GetMemoryLimit(MemoryType::MEM_L1));
    mergeInput.maxSubgraphUbToL1Bytes = maxWorkspaceKb > 0 ? l1Limit * kUbToL1L1CapacityRatio : 0;
}

// 串行损失阈值: 汇聚 sink 合并的串行化损失(Σbranch − max)超过合入 root 总 latency 的
// 该倍数时, 为省边界通信付出的代价远超 root 可消化的规模, 拒绝合并(经验调优值)。
constexpr int64_t kSerialLossRatio = 8;

static bool IsValidMergeGroup(const std::vector<int>& mergeGroup, const std::unordered_set<int>& noMergeSubgraph)
{
    for (int subidx : mergeGroup) {
        if (noMergeSubgraph.count(subidx) > 0) {
            return false;
        }
    }
    return true;
}

static void LogSubgraphLatencies(const std::vector<int>& aicLatency, const std::vector<int>& aivLatency)
{
    for (size_t i = 0; i < aicLatency.size(); i++) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Subgraph %zu : AIC Latency %d cycles, AIV Latency %d cycles.", i,
                          aicLatency[i], aivLatency[i]);
    }
}

// 合并阶段仅更新 op 的 subgraphID, 不增删 op、不改 latency, 旧 per-subgraph 统计可直接按新 ID 累加,
// 无需为日志重建全图; 若后续 Merge 引入 op 增删或 latency 修改, 需改回重算 BuildGraph
static void LogMergedSubgraphLatencies(const MergeInput& mergeInput, const MergeOutput& output)
{
    std::vector<int> mergedAICLatency(output.numSubgraphUpdated, 0);
    std::vector<int> mergedAIVLatency(output.numSubgraphUpdated, 0);
    for (size_t src = 0; src < output.subgraphIdUpdated.size(); ++src) {
        const auto dst = output.subgraphIdUpdated[src];
        mergedAICLatency[dst] += mergeInput.subgraphAICLatency[src];
        mergedAIVLatency[dst] += mergeInput.subgraphAIVLatency[src];
    }
    LogSubgraphLatencies(mergedAICLatency, mergedAIVLatency);
}

Status ReduceCopyMerge::RunOnFunction(Function& function)
{
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "***************************** ReduceCopy Pass start, graph: %s *****************************",
                      function.GetMagicName().c_str());
    if (!IsCVMixArch(Platform::Instance().GetSoc().GetNPUArch())) {
        APASS_LOG_INFO_F(Elements::Operation, "Platform does not support CV mix graph, skip ReduceCopy Pass.");
        return SUCCESS;
    }
    size_t subgraphNumBefore = function.GetTotalSubGraphCount();
    MergeInput mergeInput;
    SetMergeLimits(mergeInput);
    mergeInput.aivRatio = {1e-6, 1e6};
    APASS_LOG_DEBUG_F(Elements::Operation, "Merge limits: graph=%s maxSubgraphAICOpNum=%d maxSubgraphAIVOpNum=%d.",
                      function.GetMagicName().c_str(), mergeInput.maxSubgraphAICOpNum, mergeInput.maxSubgraphAIVOpNum);
    APASS_LOG_INFO_F(Elements::Operation, "Subgraph Info before ReduceCopy Pass:");
    BuildGraph(function, mergeInput);
    MarkNoMergeSubgraph(function, mergeInput);
    BuildMergeGroup(function, mergeInput);
    CombineForkSubgraph(function, mergeInput);
    MixGraphMerger merger;
    bool enableAutoMix = (function.paramConfigs_.autoMixPartition != 0);
    APASS_LOG_INFO_F(Elements::Operation, "Enable auto CV mix partition: %s", enableAutoMix ? "True" : "False");
    merger.enableAutoMix = enableAutoMix;
    MergeOutput output = merger.Merge(mergeInput);
    function.SetTotalSubGraphCount(output.numSubgraphUpdated);
    for (auto& op : function.Operations()) {
        int src = op.GetSubgraphID();
        if (src >= static_cast<int>(output.subgraphIdUpdated.size())) {
            APASS_LOG_ERROR_F(Elements::Operation,
                              "Current op subgraphID %d is out of ReduceCopy subgraph update record range [0, %zu).",
                              src, output.subgraphIdUpdated.size());
            return FAILED;
        }
        op.UpdateSubgraphID(output.subgraphIdUpdated[src]);
    }
    APASS_LOG_DEBUG_F(Elements::Operation, "Subgraph Info after ReduceCopy Pass:");
    LogMergedSubgraphLatencies(mergeInput, output);
    // 存在 CV 混合 scope 时 auto-mix 被有意跳过, 不属于"性能评估后不合并"的场景, 不告警
    if (enableAutoMix && !mergeInput.hasScopedOp && function.GetTotalSubGraphCount() == subgraphNumBefore) {
        APASS_LOG_WARN_F(Elements::Operation, "CV mix merging was not performed, since fusion would degrade "
                                              "performance or may cause loop on this computation graph.");
    }
    APASS_LOG_INFO_F(Elements::Operation, "ReduceCopy result: graph=%s autoMix=%s before=%zu after=%zu",
                     function.GetMagicName().c_str(), enableAutoMix ? "True" : "False", subgraphNumBefore,
                     function.GetTotalSubGraphCount());
    return SUCCESS;
}

void ReduceCopyMerge::CombineForkSubgraph(Function& function, MergeInput& mergeInput)
{
    std::unordered_map<int, std::unordered_set<int>> forkSubgraphsMap;
    for (auto& op : function.Operations()) {
        std::unordered_set<int> forkSubgraphIds;
        if (IsAssembleLike(op.GetOpcode())) {
            for (auto& prod : op.ProducerOps()) {
                forkSubgraphIds.insert(prod->GetSubgraphID());
            }
        }
        if (forkSubgraphIds.size() <= 1) {
            continue;
        }
        for (auto& idx : forkSubgraphIds) {
            for (auto& idy : forkSubgraphIds) {
                if (idx != idy) {
                    forkSubgraphsMap[idx].insert(idy);
                }
            }
        }
    }
    for (int i = 0; i < static_cast<int>(mergeInput.mergeGroup.size()); i++) {
        size_t originalSize = mergeInput.mergeGroup[i].size();
        std::set<int> combinedGroup(mergeInput.mergeGroup[i].begin(), mergeInput.mergeGroup[i].end());
        for (auto& subgraphId : mergeInput.mergeGroup[i]) {
            if (forkSubgraphsMap.count(subgraphId) > 0) {
                combinedGroup.insert(forkSubgraphsMap[subgraphId].begin(), forkSubgraphsMap[subgraphId].end());
            }
        }
        if (combinedGroup.size() != originalSize) {
            mergeInput.mergeGroup[i].clear();
            mergeInput.mergeGroup[i].insert(mergeInput.mergeGroup[i].end(), combinedGroup.begin(), combinedGroup.end());
            mergeInput.isValidMergeGroup[i] = IsValidMergeGroup(mergeInput.mergeGroup[i], noMergeSubgraph);
            APASS_LOG_DEBUG_F(Elements::Operation, "merge group %d after combine fork: %s, isEnforce: %s, isValid: %s.",
                              i, IntVecToStr(mergeInput.mergeGroup[i]).c_str(),
                              mergeInput.isEnforceMergeGroup[i] ? "True" : "False",
                              mergeInput.isValidMergeGroup[i] ? "True" : "False");
        }
    }
}

static void MarkCrossSubgraph(Function& function, std::unordered_set<int>& noMergeSubgraph)
{
    for (auto& op : function.Operations()) {
        if (op.GetOpcode() != Opcode::OP_RESHAPE) {
            continue;
        }
        int src = op.GetSubgraphID();
        bool hasSameConsumerId = false;
        bool hasOtherConsumerId = false;
        for (auto& consumerOp : op.ConsumerOps()) {
            if (consumerOp->GetSubgraphID() == src) {
                hasSameConsumerId = true;
            } else {
                hasOtherConsumerId = true;
            }
        }
        if (hasSameConsumerId && hasOtherConsumerId) {
            noMergeSubgraph.insert(src);
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Subgraph %d is not mergeable because its inner tensor is consumed by other subgraph.",
                              src);
        }
        bool hasSameProducerId = false;
        bool hasOtherProducerId = false;
        for (auto& producerOp : op.ProducerOps()) {
            if (producerOp->GetSubgraphID() == src) {
                hasSameProducerId = true;
            } else {
                hasOtherProducerId = true;
            }
        }
        if (hasSameProducerId && hasOtherProducerId) {
            noMergeSubgraph.insert(src);
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Subgraph %d is not mergeable because its inner tensor is produced by other subgraph.",
                              src);
        }
    }
}

static void MarkLoopCarryPathSubgraphs(const MergeInput& mergeInput, const std::set<int>& readerSgs,
                                       const std::set<int>& writerSgs, int pathId,
                                       std::vector<std::set<int>>& subgraphLoopPaths)
{
    if (readerSgs.empty() || writerSgs.empty()) {
        return;
    }
    std::vector<bool> forwardReach(mergeInput.numSubgraph, false);
    std::vector<bool> backwardReach(mergeInput.numSubgraph, false);
    std::vector<int> stack;
    for (int sg : readerSgs) {
        forwardReach[sg] = true;
        stack.push_back(sg);
    }
    while (!stack.empty()) {
        int cur = stack.back();
        stack.pop_back();
        for (int next : mergeInput.subGraphOutGraph[cur]) {
            if (!forwardReach[next]) {
                forwardReach[next] = true;
                stack.push_back(next);
            }
        }
    }
    for (int sg : writerSgs) {
        backwardReach[sg] = true;
        stack.push_back(sg);
    }
    while (!stack.empty()) {
        int cur = stack.back();
        stack.pop_back();
        for (int prev : mergeInput.subGraphInGraph[cur]) {
            if (!backwardReach[prev]) {
                backwardReach[prev] = true;
                stack.push_back(prev);
            }
        }
    }
    for (int sg = 0; sg < mergeInput.numSubgraph; ++sg) {
        if (forwardReach[sg] && backwardReach[sg]) {
            subgraphLoopPaths[sg].insert(pathId);
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Subgraph %d is on feedback loop-carry path of slot %d (merge only within same path).",
                              sg, pathId);
        }
    }
}

// 目的: 一次遍历收集全部 feedback slot 的写端/读端子图集合(写端=产出该 slot outcast
// tensor 的算子所在子图, 读端=消费该 slot incast tensor 的算子所在子图), 按 slot 分发,
// 避免逐 slot 全量扫描; 越界防御收敛到循环条件(槽位表与 IO 表约定平行, 见 RemoveOutcast)
static void CollectFeedbackSlotEndSgs(Function& function, const std::set<int>& feedbackSlots,
                                      std::map<int, std::set<int>>& slotWriters,
                                      std::map<int, std::set<int>>& slotReaders)
{
    auto slotScope = function.GetSlotScope();
    if (slotScope == nullptr) {
        return;
    }
    auto& incastSlots = slotScope->ioslot.incastSlot;
    auto& outcastSlots = slotScope->ioslot.outcastSlot;
    auto& incasts = function.GetIncast();
    auto& outcasts = function.GetOutcast();
    // 槽位表与 IO 表的平行约定由多个生产方维护(BuildIncastOutcastSlot/RemoveOutcast/LoopUnroll/
    // LoadJson), 失配时尾部条目被跳过会导致对应 slot 的通路不标记、门控静默失效, 留 WARN 便于定位
    if (outcasts.size() != outcastSlots.size()) {
        APASS_LOG_WARN_F(Elements::Operation, "outcasts(%zu) vs outcastSlot(%zu) size mismatch, tail entries skipped.",
                         outcasts.size(), outcastSlots.size());
    }
    if (incasts.size() != incastSlots.size()) {
        APASS_LOG_WARN_F(Elements::Operation, "incasts(%zu) vs incastSlot(%zu) size mismatch, tail entries skipped.",
                         incasts.size(), incastSlots.size());
    }
    for (size_t i = 0; i < outcasts.size() && i < outcastSlots.size(); ++i) {
        for (int s : outcastSlots[i]) {
            if (feedbackSlots.count(s) > 0) {
                for (auto& op : outcasts[i]->GetProducers()) {
                    slotWriters[s].insert(op->GetSubgraphID());
                }
            }
        }
    }
    for (size_t i = 0; i < incasts.size() && i < incastSlots.size(); ++i) {
        for (int s : incastSlots[i]) {
            if (feedbackSlots.count(s) > 0) {
                for (auto& op : incasts[i]->GetConsumers()) {
                    slotReaders[s].insert(op->GetSubgraphID());
                }
            }
        }
    }
}

// 目的: 通路归属按"环"而非单条 slot 链归类 —— 同一环的多条 carry 链(如 online softmax 的
// out/sum/max)迭代域相同, 链间合并不改变执行次数语义, 按链归类会误判为异路而阻断融合;
// 判定同环的依据是两条链存在共享子图(某子图同时位于两条链的读写端), 共享子图会将环的
// 迭代耦合, 归一安全; 互相独立的环仍保持不同通路。
// 不变量: 前端 pypto.frontend.jit 的 loop_unroll + 原位赋值版本化保证同一条环上的多条
// carry 链必共享至少一个端点子图(同迭代体内读写三件套的算子落在同一 sg), 因此"共享端点
// 归组"能覆盖所有合法同环形态; 不共享端点的两条 slot 链属于不同迭代环, 归为异路正确。
static void MarkLoopGroupedCarryPaths(const MergeInput& mergeInput, const std::vector<int>& slotList,
                                      const std::vector<std::set<int>>& readers,
                                      const std::vector<std::set<int>>& writers,
                                      std::vector<std::set<int>>& subgraphLoopPaths)
{
    int slotNum = static_cast<int>(slotList.size());
    std::vector<int> parent(slotNum);
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&parent](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    std::unordered_map<int, int> sgToSlot;
    for (int i = 0; i < slotNum; ++i) {
        std::set<int> ends = readers[i];
        ends.insert(writers[i].begin(), writers[i].end());
        for (int sg : ends) {
            auto it = sgToSlot.find(sg);
            if (it != sgToSlot.end()) {
                parent[findRoot(it->second)] = findRoot(i);
            } else {
                sgToSlot[sg] = i;
            }
        }
    }
    for (int i = 0; i < slotNum; ++i) {
        if (findRoot(i) != i) {
            continue;
        }
        std::set<int> loopReaders;
        std::set<int> loopWriters;
        for (int j = 0; j < slotNum; ++j) {
            if (findRoot(j) == i) {
                loopReaders.insert(readers[j].begin(), readers[j].end());
                loopWriters.insert(writers[j].begin(), writers[j].end());
            }
        }
        MarkLoopCarryPathSubgraphs(mergeInput, loopReaders, loopWriters, slotList[i], subgraphLoopPaths);
    }
}

Status ReduceCopyMerge::MarkNoMergeSubgraph(Function& function, MergeInput& mergeInput)
{
    noMergeSubgraph.clear();
    noMergeSubgraphEnforce.clear();
    int subgraphNum = function.GetTotalSubGraphCount();
    std::vector<int> subgraphOpNum(subgraphNum, 0);
    std::vector<bool> subgraphHasReshape(subgraphNum, false);
    std::vector<bool> subgraphHasInnerDDR(subgraphNum, false);
    for (auto& op : function.Operations()) {
        int src = op.GetSubgraphID();
        // noMergeSubgraphEnforce
        if (OpcodeManager::Inst().GetCoreType(op.GetOpcode()) == OpCoreType::AICPU) {
            noMergeSubgraphEnforce.insert(src);
            APASS_LOG_DEBUG_F(Elements::Operation, "Subgraph %d is not mergeable because it has AICPU op.", src);
        }
        // noMergeSubgraph
        subgraphOpNum[src] += 1;
        if (op.GetOpcode() == Opcode::OP_RESHAPE) {
            subgraphHasReshape[src] = true;
        }
        for (auto& operand : op.GetOOperands()) {
            if (operand->GetMemoryTypeToBe() != MemoryType::MEM_DEVICE_DDR) {
                continue;
            }
            for (auto& consumer : operand->GetConsumers()) {
                if (consumer->GetSubgraphID() == src) {
                    subgraphHasInnerDDR[src] = true;
                    break;
                }
            }
        }
    }
    MarkCrossSubgraph(function, noMergeSubgraph);
    for (int i = 0; i < subgraphNum; i++) {
        if (subgraphOpNum[i] == 1 && subgraphHasReshape[i] == true) {
            // reshape-only 子图不再一刀切 noMerge: 该类子图为前端 broadcast lower 自动生成的纯形状
            // 适配(asis==tobe 无 memtype 变迁), 真正危险的跨子图 inner-tensor 形态已由 MarkCrossSubgraph
            // 单独标记. 通用规则导致 automix 路径 ~60% 的候选组被静默拒绝(gqa 全融合 69->1 的根因).
            APASS_LOG_DEBUG_F(Elements::Operation, "Subgraph %d is reshape-only, treated as mergeable.", i);
        } else if (subgraphHasInnerDDR[i]) {
            APASS_LOG_DEBUG_F(Elements::Operation, "Subgraph %d has inner DDR tensor.", i);
        }
    }
    MarkFeedbackSubgraphs(function, mergeInput);
    return SUCCESS;
}

void ReduceCopyMerge::MarkFeedbackSubgraphs(Function& function, MergeInput& mergeInput)
{
    auto slotScope = function.GetSlotScope();
    if (slotScope == nullptr) {
        return;
    }
    auto& incastSlots = slotScope->ioslot.incastSlot;
    auto& outcastSlots = slotScope->ioslot.outcastSlot;

    std::set<int> incastSlotSet;
    for (auto& slots : incastSlots) {
        for (int s : slots) {
            incastSlotSet.insert(s);
        }
    }
    std::set<int> outcastSlotSet;
    for (auto& slots : outcastSlots) {
        for (int s : slots) {
            outcastSlotSet.insert(s);
        }
    }

    std::set<int> feedbackSlots;
    std::set_intersection(incastSlotSet.begin(), incastSlotSet.end(), outcastSlotSet.begin(), outcastSlotSet.end(),
                          std::inserter(feedbackSlots, feedbackSlots.begin()));
    if (feedbackSlots.empty()) {
        return;
    }

    mergeInput.subgraphLoopPaths.assign(mergeInput.numSubgraph, std::set<int>());
    std::map<int, std::set<int>> slotWriters;
    std::map<int, std::set<int>> slotReaders;
    CollectFeedbackSlotEndSgs(function, feedbackSlots, slotWriters, slotReaders);
    std::vector<int> slotList(feedbackSlots.begin(), feedbackSlots.end());
    std::vector<std::set<int>> readers(slotList.size());
    std::vector<std::set<int>> writers(slotList.size());
    for (size_t i = 0; i < slotList.size(); ++i) {
        readers[i] = std::move(slotReaders[slotList[i]]);
        writers[i] = std::move(slotWriters[slotList[i]]);
    }
    MarkLoopGroupedCarryPaths(mergeInput, slotList, readers, writers, mergeInput.subgraphLoopPaths);
}

// 目的: 按子图累计 UB->L1 搬运 op(SLICE/CONTRACT 等, 输入在 UB、输出在 L1)的输出大小,
// 作为该子图的 L1 常驻需求; 多个输出 tensor 指向同一块底层内存(同一 raw tensor)时只累加一次。
static void AccumulateUbToL1Bytes(Operation& op, int64_t& ubToL1Bytes, std::unordered_set<int>& l1RawMagics)
{
    bool hasUbInput = false;
    for (auto& operand : op.GetIOperands()) {
        if (operand != nullptr && operand->GetMemoryTypeOriginal() == MemoryType::MEM_UB) {
            hasUbInput = true;
            break;
        }
    }
    if (!hasUbInput) {
        return;
    }
    for (auto& operand : op.GetOOperands()) {
        if (operand == nullptr || operand->GetMemoryTypeOriginal() != MemoryType::MEM_L1 ||
            operand->GetRawTensor() == nullptr) {
            continue;
        }
        if (l1RawMagics.insert(operand->GetRawMagic()).second) {
            ubToL1Bytes += static_cast<int64_t>(operand->MemorySize());
        }
    }
}

Status ReduceCopyMerge::BuildGraph(Function& function, MergeInput& mergeInput)
{
    int subgraphNum = function.GetTotalSubGraphCount();
    mergeInput.numSubgraph = subgraphNum;
    mergeInput.subgraphAICLatency.clear();
    mergeInput.subgraphAICLatency.resize(subgraphNum, 0);
    mergeInput.subgraphAIVLatency.clear();
    mergeInput.subgraphAIVLatency.resize(subgraphNum, 0);
    mergeInput.subgraphAICOpNum.clear();
    mergeInput.subgraphAICOpNum.resize(subgraphNum, 0);
    mergeInput.subgraphAIVOpNum.clear();
    mergeInput.subgraphAIVOpNum.resize(subgraphNum, 0);
    mergeInput.subgraphUbToL1Bytes.assign(subgraphNum, 0);
    std::vector<std::unordered_set<int>> l1RawMagics(subgraphNum);
    mergeInput.subGraphOutGraph.clear();
    mergeInput.subGraphOutGraph.resize(subgraphNum);
    mergeInput.subGraphInGraph.clear();
    mergeInput.subGraphInGraph.resize(subgraphNum);
    for (auto& op : function.Operations()) {
        int src = op.GetSubgraphID();
        if (op.GetCvFuseId() >= 0) {
            mergeInput.hasScopedOp = true;
        }
        bool isCube = op.HasAttr(OpAttributeKey::isCube) && op.GetBoolAttribute(OpAttributeKey::isCube);
        int opLatency = op.GetLatency();
        if (isCube) {
            mergeInput.subgraphAICOpNum[src] += 1;
            mergeInput.subgraphAICLatency[src] += opLatency;
        } else {
            mergeInput.subgraphAIVOpNum[src] += 1;
            mergeInput.subgraphAIVLatency[src] += opLatency;
        }
        AccumulateUbToL1Bytes(op, mergeInput.subgraphUbToL1Bytes[src], l1RawMagics[src]);
        for (auto& consumer : op.ConsumerOps()) {
            int dst = consumer->GetSubgraphID();
            if (src != dst) {
                mergeInput.subGraphOutGraph[src].insert(dst);
                mergeInput.subGraphInGraph[dst].insert(src);
            }
        }
    }
    LogSubgraphLatencies(mergeInput.subgraphAICLatency, mergeInput.subgraphAIVLatency);
    return SUCCESS;
}

bool ReduceCopyMerge::IsEnforceMergeBoundary(LogicalTensorPtr& tensor)
{
    std::unordered_set<int> boundaryScopeIds;
    for (auto& op : tensor->GetProducers()) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Boundary tensor %d has producer %d with scopeInfoCvFuseId %d.",
                          tensor->GetMagic(), op->GetOpMagic(), op->GetCvFuseId());
        if (op->GetCvFuseId() == -1) {
            return false;
        }
        boundaryScopeIds.insert(op->GetCvFuseId());
    }
    for (auto& op : tensor->GetConsumers()) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Boundary tensor %d has consumer %d with scopeInfoCvFuseId %d.",
                          tensor->GetMagic(), op->GetOpMagic(), op->GetCvFuseId());
        if (op->GetCvFuseId() == -1) {
            return false;
        }
        boundaryScopeIds.insert(op->GetCvFuseId());
    }
    if (boundaryScopeIds.size() == 1) {
        return true;
    }
    return false;
}

void ReduceCopyMerge::UpdateBoundaryTensorSize(LogicalTensorPtr& tensor, int tensorSize)
{
    for (auto& op : tensor->GetProducers()) {
        subgraphOutputSize[op->GetSubgraphID()] += tensorSize;
        subgraphToOutputTensors[op->GetSubgraphID()].push_back(tensor->GetMagic());
    }
    for (auto& op : tensor->GetConsumers()) {
        subgraphInputSize[op->GetSubgraphID()] += tensorSize;
        subgraphToInputTensors[op->GetSubgraphID()].push_back(tensor->GetMagic());
    }
}

// 预判非 DDR boundary tensor 是否会被 IntraSubgraphAdapter 在 producer 侧不插新搬运 op 而
// 直接 DDR 化(写路径无 ASSEMBLE 隔离). consumer 侧插不插 VIEW 都不改变 tensor 本体被无条件
// DDR 化的事实, 故判定只看 producer.
static bool WillBeDdrWithoutNewCopyOp(LogicalTensorPtr tensor)
{
    const auto& producers = tensor->GetProducers();
    if (producers.size() > 1) {
        for (const auto& producer : producers) {
            OpCalcType calcType = OpcodeManager::Inst().GetOpCalcType(producer->GetOpcode());
            if (calcType != OpCalcType::MOVE_OUT && calcType != OpCalcType::MOVE_LOCAL) {
                return false;
            }
        }
    } else if (producers.size() == 1) {
        Operation* producer = *(producers.begin());
        if (!IsAssembleLike(producer->GetOpcode()) && producer->GetOpcode() != Opcode::OP_COPY_OUT &&
            !GraphUtils::IsCrossCoreMoveOp(producer)) {
            return false;
        }
    }
    return true;
}

// 端点 op 核型: isCube 记录切图后分配的 CV 核(核无关的搬运 op 亦被赋值), 优先于 opcode 核型;
// AICPU 与其余不支持的核心类型显式单列, 不得隐式落入 AIV 桶(旧实现按 isCube 二值累加,
// 会把核型未知的端点伪装成跨核流的一端)。
static EndpointCoreKind GetEndpointCoreKind(const Operation& op)
{
    const auto coreType = OpcodeManager::Inst().GetCoreType(op.GetOpcode());
    if (coreType == OpCoreType::AICPU) {
        return EndpointCoreKind::AICPU;
    }
    if (coreType != OpCoreType::AIC && coreType != OpCoreType::AIV && coreType != OpCoreType::ANY) {
        return EndpointCoreKind::UNKNOWN;
    }
    if (op.HasAttr(OpAttributeKey::isCube)) {
        return op.GetBoolAttribute(OpAttributeKey::isCube) ? EndpointCoreKind::AIC : EndpointCoreKind::AIV;
    }
    if (coreType == OpCoreType::AIC) {
        return EndpointCoreKind::AIC;
    }
    if (coreType == OpCoreType::AIV) {
        return EndpointCoreKind::AIV;
    }
    return EndpointCoreKind::UNKNOWN;
}

// 端点 op 级直连通路资格: 判定"本 op ↔ 本 boundary tensor"的 memtype 对能否免 DDR 往返直连,
// 与 GenerateMoveOp 的 memtype-pair -> opcode 映射同源(IsSpecialDirectMemoryPath 覆盖
// L0C2UB/UB2L1/L0C2L1; 跨核 C-V 边界实际只命中 L0C2UB/UB2L1, L0C2L1 为 C-C 通路)。
// 资格(dtype/对齐/跨核)已由 AssignMemoryType 落成 memtype, 且跨 memtype 数据流必有搬运 op
// 隔离, 故按邻接 op 的 memtype 对判定等价于搬运两端判定(后续若出现输出 L1/UB 的融合算子
// 需复核此前提)。仅判定本 op 自身, 不继承同子图其他 op 的命中; 门控侧须按候选组过滤后计入。
static bool HasDirectPath(const LogicalTensorPtr& tensor, Operation& op, bool producer)
{
    const auto self = tensor->GetMemoryTypeOriginal();
    // producer 查写入方向(输入操作数 -> tensor), consumer 查读出方向(tensor -> 输出操作数)
    const auto& operands = producer ? op.GetIOperands() : op.GetOOperands();
    for (const auto& operand : operands) {
        if (operand == nullptr) {
            continue;
        }
        const auto other = operand->GetMemoryTypeOriginal();
        if (producer ? MemoryPathUtils::IsSpecialDirectMemoryPath(other, self) :
                       MemoryPathUtils::IsSpecialDirectMemoryPath(self, other)) {
            return true;
        }
    }
    return false;
}

void ReduceCopyMerge::RecordBoundaryTensorInfo(LogicalTensorPtr& tensor, MergeInput& mergeInput,
                                               const std::set<int>& connectGraphs)
{
    BoundaryTensorInfo tensorInfo;
    tensorInfo.tensorMagic = tensor->GetMagic();
    // 目的: 除当前已是 DDR 的 tensor 外, 预判 IntraSubgraphAdapter 中"不插新搬运 op 直接 DDR 化"的
    // boundary tensor 也须参与 inner-external-use 检查(其后必落地 DDR, 且无新 op 隔离)
    tensorInfo.isDDR = tensor->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR ||
                       tensor->GetMemoryTypeToBe() == MemoryType::MEM_DEVICE_DDR || WillBeDdrWithoutNewCopyOp(tensor);
    std::set<std::pair<int, int>> producerEndpoints;
    std::set<std::pair<int, int>> consumerEndpoints;
    for (auto& op : tensor->GetProducers()) {
        const bool directPath = HasDirectPath(tensor, *op, true);
        tensorInfo.producers.push_back({op->GetSubgraphID(), GetEndpointCoreKind(*op), directPath});
        producerEndpoints.insert({op->GetSubgraphID(), op->GetCvFuseId()});
    }
    for (auto& op : tensor->GetConsumers()) {
        const bool directPath = HasDirectPath(tensor, *op, false);
        tensorInfo.consumers.push_back({op->GetSubgraphID(), GetEndpointCoreKind(*op), directPath});
        consumerEndpoints.insert({op->GetSubgraphID(), op->GetCvFuseId()});
    }
    for (const auto& endpoint : producerEndpoints) {
        tensorInfo.producerSubgraphs.push_back(endpoint.first);
        tensorInfo.producerCvFuseIds.push_back(endpoint.second);
    }
    for (const auto& endpoint : consumerEndpoints) {
        tensorInfo.consumerSubgraphs.push_back(endpoint.first);
        tensorInfo.consumerCvFuseIds.push_back(endpoint.second);
    }
    int tensorId = static_cast<int>(mergeInput.boundaryTensors.size());
    mergeInput.boundaryTensors.push_back(tensorInfo);
    for (int subgraphId : connectGraphs) {
        mergeInput.subgraphToBoundaryTensorIds[subgraphId].push_back(tensorId);
    }
}

void ReduceCopyMerge::UpdateConnectRecord(Function& function, MergeInput& mergeInput)
{
    for (auto tensor : GraphUtils::GetAllTensors(function)) {
        int tensorSize = tensor->MemorySize();
        if (tensor->GetProducers().size() == 0 || tensor->GetConsumers().size() == 0) {
            continue;
        }
        std::set<int> connectGraphs;
        for (auto& op : tensor->GetProducers()) {
            connectGraphs.insert(op->GetSubgraphID());
        }
        for (auto& op : tensor->GetConsumers()) {
            connectGraphs.insert(op->GetSubgraphID());
        }
        if (connectGraphs.size() <= 1) {
            continue;
        }
        int tensorMagic = tensor->GetMagic();
        UpdateBoundaryTensorSize(tensor, tensorSize);
        RecordBoundaryTensorInfo(tensor, mergeInput, connectGraphs);
        std::vector<int> mergeGroup(connectGraphs.begin(), connectGraphs.end());
        tensorToMergeGroup[tensorMagic] = mergeGroup;
        APASS_LOG_DEBUG_F(Elements::Operation, "Found boundary tensor %d of subgraphs %s.", tensor->GetMagic(),
                          IntVecToStr(mergeGroup).c_str());
        mergeGroupToPriority[mergeGroup] += tensorSize;
        if (IsEnforceMergeBoundary(tensor)) {
            APASS_LOG_DEBUG_F(Elements::Operation, "----boundary tensor %d is marked as enforced.", tensor->GetMagic());
            enforceMergeGroup.insert(mergeGroup);
        }
    }
}

Status ReduceCopyMerge::BuildMergeGroup(Function& function, MergeInput& mergeInput)
{
    APASS_LOG_DEBUG_F(Elements::Operation, "Build merge group before mix subgraph merge start.");
    subgraphInputSize.resize(mergeInput.numSubgraph, 0);
    subgraphOutputSize.resize(mergeInput.numSubgraph, 0);
    mergeInput.boundaryTensors.clear();
    mergeInput.subgraphToBoundaryTensorIds.clear();
    mergeInput.subgraphToBoundaryTensorIds.resize(mergeInput.numSubgraph);
    UpdateConnectRecord(function, mergeInput);
    std::multimap<int, std::vector<int>> sortedMergeGroup;
    for (auto& pair : mergeGroupToPriority) {
        std::vector<int> boundaryGroup = pair.first;
        std::sort(boundaryGroup.begin(), boundaryGroup.end());
        sortedMergeGroup.insert({pair.second, boundaryGroup});
    }
    for (int subIdx = 0; subIdx < mergeInput.numSubgraph; subIdx++) {
        if (subgraphToOutputTensors.count(subIdx) == 0) {
            continue;
        }
        std::set<int> localGroup;
        for (auto localBoundary : subgraphToOutputTensors[subIdx]) {
            localGroup.insert(tensorToMergeGroup[localBoundary].begin(), tensorToMergeGroup[localBoundary].end());
        }
        if (localGroup.size() > 1) {
            std::vector<int> group(localGroup.begin(), localGroup.end());
            sortedMergeGroup.insert({subgraphOutputSize[subIdx], group});
        }
    }
    for (int subIdx = 0; subIdx < mergeInput.numSubgraph; subIdx++) {
        if (subgraphToInputTensors.count(subIdx) == 0) {
            continue;
        }
        std::set<int> localGroup;
        for (auto localBoundary : subgraphToInputTensors[subIdx]) {
            localGroup.insert(tensorToMergeGroup[localBoundary].begin(), tensorToMergeGroup[localBoundary].end());
        }
        if (localGroup.size() > 1) {
            std::vector<int> group(localGroup.begin(), localGroup.end());
            sortedMergeGroup.insert({subgraphInputSize[subIdx], group});
        }
    }
    UpdateMergeInput(mergeInput, sortedMergeGroup);
    return SUCCESS;
}

void ReduceCopyMerge::UpdateMergeInput(MergeInput& mergeInput, std::multimap<int, std::vector<int>>& sortedMergeGroup)
{
    int groupIdx = 0;
    std::set<std::vector<int>> visitedMergeGroup;
    for (auto it = sortedMergeGroup.rbegin(); it != sortedMergeGroup.rend(); it++) {
        if (visitedMergeGroup.count(it->second) > 0 || !IsValidMergeGroup(it->second, noMergeSubgraphEnforce)) {
            continue;
        }
        visitedMergeGroup.insert(it->second);
        mergeInput.mergeGroup.push_back(it->second);
        bool isEnforce = enforceMergeGroup.count(it->second) > 0 ? true : false;
        mergeInput.isEnforceMergeGroup.push_back(isEnforce);
        mergeInput.isValidMergeGroup.push_back(IsValidMergeGroup(it->second, noMergeSubgraph));
        APASS_LOG_DEBUG_F(Elements::Operation, "merge group %d: %s, isEnforce: %s.", groupIdx,
                          IntVecToStr(it->second).c_str(), isEnforce ? "True" : "False");
        groupIdx++;
    }
}

Status ReduceCopyMerge::PostCheck(Function& function)
{
    (void)function;
    APASS_LOG_INFO_F(Elements::Function, "PostCheck for ReduceCopy.");
    if (!IsCVMixArch(Platform::Instance().GetSoc().GetNPUArch())) {
        APASS_LOG_INFO_F(Elements::Operation,
                         "Platform does not support CV mix graph, skip PostCheck for ReduceCopy Pass.");
        return SUCCESS;
    }
    return SUCCESS;
}

static bool ValidateInput(const MergeInput& input)
{
    if (input.numSubgraph < 0 || input.maxLatency < 0) {
        return false;
    }
    int n = input.numSubgraph;
    if ((int)input.subgraphAICLatency.size() != n || (int)input.subgraphAIVLatency.size() != n ||
        (int)input.subgraphAICOpNum.size() != n || (int)input.subgraphAIVOpNum.size() != n ||
        (int)input.subGraphOutGraph.size() != n) {
        return false;
    }
    if (input.mergeGroup.size() != input.isEnforceMergeGroup.size()) {
        return false;
    }
    if (!input.subgraphToBoundaryTensorIds.empty() && static_cast<int>(input.subgraphToBoundaryTensorIds.size()) != n) {
        return false;
    }
    if (!input.subgraphLoopPaths.empty() && static_cast<int>(input.subgraphLoopPaths.size()) != n) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (input.subgraphAICLatency[i] < 0 || input.subgraphAIVLatency[i] < 0) {
            return false;
        }
    }
    return true;
}

void MixGraphMerger::Initialize(const MergeInput& input)
{
    mInput = input;
    mWarnedInnerTensorMagics.clear();
    mParent.resize(input.numSubgraph);
    mRank.resize(input.numSubgraph, 0);
    for (int i = 0; i < input.numSubgraph; ++i) {
        mParent[i] = i;
    }
    // root 的 loop-carry 通路集合: 初始为各原始子图自身集合, 合并时取并集
    mRootLoopPaths = input.subgraphLoopPaths;
    mOutput.numSubgraphUpdated = input.numSubgraph;
    mOutput.subgraphIdUpdated.resize(input.numSubgraph);
    for (int i = 0; i < input.numSubgraph; ++i) {
        mOutput.subgraphIdUpdated[i] = i;
    }
    InitBoundaryTensorIndex();
    BuildMergedGraph(mCachedOutGraph, mCachedInGraph);
}

void MixGraphMerger::InitBoundaryTensorIndex()
{
    mRootToBoundaryTensorIds.assign(mInput.numSubgraph, std::vector<int>());
    mTensorVisitStamp.assign(mInput.boundaryTensors.size(), 0);
    mVisitStamp = 0;
    if (mInput.subgraphToBoundaryTensorIds.empty()) {
        return;
    }
    mRootToBoundaryTensorIds = mInput.subgraphToBoundaryTensorIds;
    // 出度0 sink: 不作为任何 boundary tensor 的 producer 的子图 (即最终输出端点)
    std::vector<bool> isProducer(mInput.numSubgraph, false);
    for (const auto& bt : mInput.boundaryTensors) {
        for (int s : bt.producerSubgraphs) {
            if (s >= 0 && s < mInput.numSubgraph) {
                isProducer[s] = true;
            }
        }
    }
    mGlobalOutputSinks.clear();
    for (int i = 0; i < mInput.numSubgraph; ++i) {
        if (!isProducer[i]) {
            mGlobalOutputSinks.insert(i);
        }
    }
}

int MixGraphMerger::FindParent(int x)
{
    if (mParent[x] != x) {
        mParent[x] = FindParent(mParent[x]);
    }
    return mParent[x];
}

void MixGraphMerger::UnionSets(int x, int y)
{
    int px = FindParent(x);
    int py = FindParent(y);
    if (px == py) {
        return;
    }
    if (mRank[px] < mRank[py]) {
        mParent[px] = py;
    } else if (mRank[px] > mRank[py]) {
        mParent[py] = px;
    } else {
        mParent[py] = px;
        mRank[px]++;
    }
}

std::vector<int> MixGraphMerger::GetActualGroup(const std::vector<int>& group)
{
    std::set<int> actualSet;
    for (int idx : group) {
        if (idx >= 0 && idx < mInput.numSubgraph) {
            actualSet.insert(FindParent(idx));
        }
    }
    return std::vector<int>(actualSet.begin(), actualSet.end());
}

void MixGraphMerger::BuildMergedGraph(std::vector<std::set<int>>& outGraph, std::vector<std::set<int>>& inGraph)
{
    int n = mInput.numSubgraph;
    outGraph.assign(n, std::set<int>());
    inGraph.assign(n, std::set<int>());
    for (int i = 0; i < n; ++i) {
        int pi = FindParent(i);
        for (int j : mInput.subGraphOutGraph[i]) {
            int pj = FindParent(j);
            if (pi != pj) {
                outGraph[pi].insert(pj);
                inGraph[pj].insert(pi);
            }
        }
    }
}

bool MixGraphMerger::HasCycle(const std::vector<std::set<int>>& outGraph, const std::vector<std::set<int>>& inGraph)
{
    int n = mInput.numSubgraph;
    mInDegreeBuf.assign(n, 0);
    mIsRootBuf.assign(n, false);
    std::vector<int>& inDegree = mInDegreeBuf;
    std::vector<bool>& isRoot = mIsRootBuf;
    int rootCount = 0;
    for (int i = 0; i < n; ++i) {
        if (FindParent(i) == i) {
            isRoot[i] = true;
            inDegree[i] = inGraph[i].size();
            rootCount++;
        }
    }
    mQueueBuf = {};
    std::queue<int>& q = mQueueBuf;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (isRoot[i] && inDegree[i] == 0) {
            q.push(i);
        }
    }
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        count++;
        for (int v : outGraph[u]) {
            if (isRoot[v]) {
                inDegree[v]--;
                if (inDegree[v] == 0) {
                    q.push(v);
                }
            }
        }
    }
    return count != rootCount;
}

// 目的: enforce 合并不受 op 数上限拦截, 超限时仅打 WARN 用于观测编译时间风险, 不改变合并行为
void MixGraphMerger::WarnIfEnforceOpNumExceeds(const std::vector<int>& actualGroup)
{
    int totalAICOpNum = 0;
    int totalAIVOpNum = 0;
    for (int root : actualGroup) {
        for (int i = 0; i < mInput.numSubgraph; ++i) {
            if (FindParent(i) == root) {
                totalAICOpNum += mInput.subgraphAICOpNum[i];
                totalAIVOpNum += mInput.subgraphAIVOpNum[i];
            }
        }
    }
    if (totalAICOpNum > mInput.maxSubgraphAICOpNum) {
        APASS_LOG_WARN_F(Elements::Operation, "Enforce merged group=%s aicOps=%d exceeds maxSubgraphAICOpNum=%d.",
                         IntVecToStr(actualGroup).c_str(), totalAICOpNum, mInput.maxSubgraphAICOpNum);
    }
    if (totalAIVOpNum > mInput.maxSubgraphAIVOpNum) {
        APASS_LOG_WARN_F(Elements::Operation, "Enforce merged group=%s aivOps=%d exceeds maxSubgraphAIVOpNum=%d.",
                         IntVecToStr(actualGroup).c_str(), totalAIVOpNum, mInput.maxSubgraphAIVOpNum);
    }
}

bool MixGraphMerger::CanMergeWithoutCycle(const std::vector<int>& actualGroup)
{
    if (actualGroup.size() <= 1) {
        return false;
    }
    int root = actualGroup[0];
    std::set<int> del(actualGroup.begin() + 1, actualGroup.end());
    std::unordered_set<int> affectedNodes;
    affectedNodes.insert(root);
    for (int d : del) {
        affectedNodes.insert(d);
        for (int u : mCachedInGraph[d]) {
            affectedNodes.insert(u);
        }
        for (int v : mCachedOutGraph[d]) {
            affectedNodes.insert(v);
        }
    }
    std::unordered_map<int, std::set<int>> savedOut, savedIn;
    for (int node : affectedNodes) {
        savedOut[node] = mCachedOutGraph[node];
        savedIn[node] = mCachedInGraph[node];
    }
    MergeNodesInCachedGraph(root, del);
    bool hasCycle = HasCycle(mCachedOutGraph, mCachedInGraph);
    for (auto& kv : savedOut) {
        mCachedOutGraph[kv.first] = std::move(kv.second);
    }
    for (auto& kv : savedIn) {
        mCachedInGraph[kv.first] = std::move(kv.second);
    }
    if (hasCycle) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: detect cycle.");
        return false;
    }
    return true;
}

bool MixGraphMerger::CheckLatencyConstraint(const std::vector<int>& actualGroup)
{
    int totalAIC = 0;
    int totalAIV = 0;
    int totalAICOpNum = 0;
    int totalAIVOpNum = 0;
    for (int root : actualGroup) {
        for (int i = 0; i < mInput.numSubgraph; ++i) {
            if (FindParent(i) == root) {
                totalAIC += mInput.subgraphAICLatency[i];
                totalAIV += mInput.subgraphAIVLatency[i];
                totalAICOpNum += mInput.subgraphAICOpNum[i];
                totalAIVOpNum += mInput.subgraphAIVOpNum[i];
            }
        }
    }
    if (totalAIC == 0 || totalAIV == 0) {
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "Merge skipped: merged subgraph must be mixed (both AIC and AIV non-zero).");
        return false;
    }
    if (totalAICOpNum > mInput.maxSubgraphAICOpNum) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: group=%s aicOps=%d exceeds maxSubgraphAICOpNum=%d.",
                          IntVecToStr(actualGroup).c_str(), totalAICOpNum, mInput.maxSubgraphAICOpNum);
        return false;
    }
    if (totalAIVOpNum > mInput.maxSubgraphAIVOpNum) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: group=%s aivOps=%d exceeds maxSubgraphAIVOpNum=%d.",
                          IntVecToStr(actualGroup).c_str(), totalAIVOpNum, mInput.maxSubgraphAIVOpNum);
        return false;
    }
    int totalLatency = totalAIC + totalAIV;
    if (totalLatency > mInput.maxLatency) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: total latency %d cycles exceeds max latency %d cycles.",
                          totalLatency, mInput.maxLatency);
        return false;
    }
    double ratio = (double)totalAIV / (double)totalAIC;
    if (ratio < mInput.aivRatio.first || ratio > mInput.aivRatio.second) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: AIV/AIC ratio %.2f out of range [%.2f, %.2f]", ratio,
                          mInput.aivRatio.first, mInput.aivRatio.second);
        return false;
    }
    return true;
}

bool MixGraphMerger::IsInvalidMergedInnerTensor(int tensorId, const std::unordered_set<int>& mergedRoots,
                                                std::vector<int>& prodIn, std::vector<int>& prodOut,
                                                std::vector<int>& consIn, std::vector<int>& consOut)
{
    const auto& tensorInfo = mInput.boundaryTensors[tensorId];
    if (!tensorInfo.isDDR) {
        return false;
    }
    bool hasProducerInMix = false;
    bool hasConsumerInMix = false;
    bool hasExternalEndpoint = false;
    for (int subgraphId : tensorInfo.producerSubgraphs) {
        int root = FindParent(subgraphId);
        if (mergedRoots.count(root) > 0) {
            hasProducerInMix = true;
            prodIn.push_back(subgraphId);
        } else {
            hasExternalEndpoint = true;
            prodOut.push_back(subgraphId);
        }
    }
    for (int subgraphId : tensorInfo.consumerSubgraphs) {
        int root = FindParent(subgraphId);
        if (mergedRoots.count(root) > 0) {
            hasConsumerInMix = true;
            consIn.push_back(subgraphId);
        } else {
            hasExternalEndpoint = true;
            consOut.push_back(subgraphId);
        }
    }
    return hasProducerInMix && hasConsumerInMix && hasExternalEndpoint;
}

// Enforce merge 只对全端点属于同一个有效 scope 的 tensor 进行豁免；其它情况沿用原子图端点检查。
// 该前提与 IsEnforceMergeBoundary 的单一 CvFuseId 判定一致；无法获得完整 scope 的端点不会进入豁免。
static bool HasSingleValidCvFuseId(const BoundaryTensorInfo& tensorInfo)
{
    if (tensorInfo.producerSubgraphs.size() != tensorInfo.producerCvFuseIds.size() ||
        tensorInfo.consumerSubgraphs.size() != tensorInfo.consumerCvFuseIds.size()) {
        return false;
    }
    int cvFuseId = -1;
    bool hasEndpoint = false;
    auto collect = [&](const std::vector<int>& ids) {
        for (int id : ids) {
            if (id < 0) {
                return false;
            }
            if (!hasEndpoint) {
                cvFuseId = id;
                hasEndpoint = true;
            } else if (cvFuseId != id) {
                return false;
            }
        }
        return true;
    };
    return collect(tensorInfo.producerCvFuseIds) && collect(tensorInfo.consumerCvFuseIds) && hasEndpoint;
}

bool MixGraphMerger::IsInvalidMergedInnerTensorByCvFuseId(int tensorId, const std::unordered_set<int>& mergedRoots,
                                                          std::vector<int>& prodIn, std::vector<int>& prodOut,
                                                          std::vector<int>& consIn, std::vector<int>& consOut)
{
    const auto& tensorInfo = mInput.boundaryTensors[tensorId];
    if (!tensorInfo.isDDR || HasSingleValidCvFuseId(tensorInfo)) {
        return false;
    }
    return IsInvalidMergedInnerTensor(tensorId, mergedRoots, prodIn, prodOut, consIn, consOut);
}

bool MixGraphMerger::CheckNoExternalUseOfMergedInnerTensor(const std::vector<int>& actualGroup, bool checkByCvFuseId)
{
    std::unordered_set<int> mergedRoots(actualGroup.begin(), actualGroup.end());
    ++mVisitStamp;
    for (int root : actualGroup) {
        for (int tensorId : mRootToBoundaryTensorIds[root]) {
            if (mTensorVisitStamp[tensorId] == mVisitStamp) {
                continue;
            }
            mTensorVisitStamp[tensorId] = mVisitStamp;
            std::vector<int> prodIn, prodOut, consIn, consOut;
            bool isInvalid = false;
            if (checkByCvFuseId) {
                isInvalid = IsInvalidMergedInnerTensorByCvFuseId(tensorId, mergedRoots, prodIn, prodOut, consIn,
                                                                 consOut);
            } else {
                isInvalid = IsInvalidMergedInnerTensor(tensorId, mergedRoots, prodIn, prodOut, consIn, consOut);
            }
            if (isInvalid) {
                LogMergedInnerTensorRejection(actualGroup, tensorId, prodIn, prodOut, consIn, consOut, checkByCvFuseId);
                return false;
            }
        }
    }
    return true;
}

void MixGraphMerger::LogMergedInnerTensorRejection(const std::vector<int>& actualGroup, int tensorId,
                                                   const std::vector<int>& prodIn, const std::vector<int>& prodOut,
                                                   const std::vector<int>& consIn, const std::vector<int>& consOut,
                                                   bool checkByCvFuseId)
{
    const auto& tinfo = mInput.boundaryTensors[tensorId];
    if (!mWarnedInnerTensorMagics.insert(tinfo.tensorMagic).second) {
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "Merge group [%s] not merged: tensor %d blocked by inner-external-use again, "
                          "see previous WARN for detail.",
                          IntVecToStr(actualGroup).c_str(), tinfo.tensorMagic);
        return;
    }
    // scope 缺失(端点数不匹配或 CvFuseId=-1)与 scope 不一致两类成因分开提示, 便于定位配置问题
    bool hasScopelessEndpoint = tinfo.producerSubgraphs.size() != tinfo.producerCvFuseIds.size() ||
                                tinfo.consumerSubgraphs.size() != tinfo.consumerCvFuseIds.size();
    for (int cvFuseId : tinfo.producerCvFuseIds) {
        hasScopelessEndpoint = hasScopelessEndpoint || cvFuseId < 0;
    }
    for (int cvFuseId : tinfo.consumerCvFuseIds) {
        hasScopelessEndpoint = hasScopelessEndpoint || cvFuseId < 0;
    }
    const char* cause = checkByCvFuseId ?
                            (hasScopelessEndpoint ? "scope information is missing (CvFuseId=-1)" :
                                                    "producer/consumer carry different scopes (CvFuseId)") :
                            "producer/consumer carry different scopes (CvFuseId)";
    APASS_LOG_WARN_F(Elements::Operation,
                     "Merge group [%s] not merged: tensor %d producer(ingroup[%s] outgroup[%s]) "
                     "consumer(ingroup[%s] outgroup[%s]) has both in-group and out-group endpoints. "
                     "Likely cause: %s.",
                     IntVecToStr(actualGroup).c_str(), tinfo.tensorMagic, IntVecToStr(prodIn).c_str(),
                     IntVecToStr(prodOut).c_str(), IntVecToStr(consIn).c_str(), IntVecToStr(consOut).c_str(), cause);
}

// 多分支门槛: 2+ 个 root/branch 视为多分支(fan-in/fan-out)。tensor 层 N:M 判定、
// sink 入边门槛与两阶段 N:M 的双侧最少 root 数共用。
static constexpr int kMultiBranchThreshold = 2;

// hinge 护栏分支数门槛: 2 路扇出为最常见良性拓扑(gqa cube->2 vec / mha 输出级 2:2 /
// softmax 共享读端双写链), 已由 sink 定量门控与同通路门控把关; >=3 路互不可达扇出
// 才构成 Unroll 型(mla_prolog_quant 8~16 路)并行度损失的主体。
static constexpr int kHingeBranchThreshold = 3;

// 两个 loop-carry 通路集合是否存在共享环
static bool HasSharedLoopPath(const std::set<int>& a, const std::set<int>& b)
{
    for (int path : a) {
        if (b.count(path) > 0) {
            return true;
        }
    }
    return false;
}

// 组内 root 图可达性: 从 from 沿 succGraph 有向边 DFS, 判断是否能到达 targets 中除自身外的节点
static bool HasReachableRoot(const std::unordered_map<int, std::set<int>>& succGraph, int from,
                             const std::set<int>& targets, std::set<int>& visited)
{
    if (visited.count(from) > 0) {
        return false;
    }
    visited.insert(from);
    auto it = succGraph.find(from);
    if (it == succGraph.end()) {
        return false;
    }
    for (int next : it->second) {
        if (next != from && targets.count(next) > 0) {
            return true;
        }
        if (HasReachableRoot(succGraph, next, targets, visited)) {
            return true;
        }
    }
    return false;
}

// 端点对跨核判定: 仅 AIC↔AIV(双向)为跨核数据流; AICPU/UNKNOWN 端点对不构成跨核,
// 由门控侧按"不计入本次跨核边"豁免。
static bool IsCrossCoreEndpointPair(EndpointCoreKind prodKind, EndpointCoreKind consKind)
{
    return (prodKind == EndpointCoreKind::AIC && consKind == EndpointCoreKind::AIV) ||
           (prodKind == EndpointCoreKind::AIV && consKind == EndpointCoreKind::AIC);
}

bool MixGraphMerger::ClassifyTwoStageSides(const std::vector<int>& actualGroup, std::set<int>& producers,
                                           std::set<int>& consumers)
{
    const std::set<int> group(actualGroup.begin(), actualGroup.end());
    for (int root : actualGroup) {
        bool hasPred = false;
        bool hasSucc = false;
        for (int pred : mCachedInGraph[root]) {
            hasPred = hasPred || (pred != root && group.count(pred) > 0);
        }
        for (int succ : mCachedOutGraph[root]) {
            hasSucc = hasSucc || (succ != root && group.count(succ) > 0);
        }
        if (hasPred == hasSucc) {
            APASS_LOG_DEBUG_F(Elements::Operation, "N:M staged unknown: root %d is intermediate or isolated.", root);
            return false;
        }
        (hasSucc ? producers : consumers).insert(root);
    }
    if (producers.size() < kMultiBranchThreshold || consumers.size() < kMultiBranchThreshold) {
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "N:M staged unknown: one side below multi-branch threshold (prod=%zu, cons=%zu).",
                          producers.size(), consumers.size());
        return false;
    }
    return true;
}

bool MixGraphMerger::VerifyTwoStageDependencies(const std::set<int>& producers, const std::set<int>& consumers,
                                                const std::set<std::pair<int, int>>& directPathRootPairs)
{
    for (int prod : producers) {
        for (int cons : consumers) {
            if (mCachedOutGraph[prod].count(cons) == 0) {
                APASS_LOG_DEBUG_F(Elements::Operation, "N:M staged unknown: missing scheduler dependency %d -> %d.",
                                  prod, cons);
                return false;
            }
            if (directPathRootPairs.count({prod, cons}) == 0) {
                APASS_LOG_DEBUG_F(Elements::Operation,
                                  "N:M staged unknown: direct path missing on dependency %d -> %d.", prod, cons);
                return false;
            }
        }
    }
    return true;
}

bool MixGraphMerger::IsTwoStageLossAcceptable(const std::set<int>& producers, const std::set<int>& consumers)
{
    std::unordered_map<int, int64_t> latency;
    for (int i = 0; i < mInput.numSubgraph; ++i) {
        const int root = FindParent(i);
        if (producers.count(root) > 0 || consumers.count(root) > 0) {
            latency[root] += static_cast<int64_t>(mInput.subgraphAICLatency[i]) + mInput.subgraphAIVLatency[i];
        }
    }
    int64_t prodSum = 0;
    int64_t prodMax = 0;
    int64_t consSum = 0;
    int64_t consMax = 0;
    for (int root : producers) {
        prodSum += latency[root];
        prodMax = std::max(prodMax, latency[root]);
    }
    for (int root : consumers) {
        consSum += latency[root];
        consMax = std::max(consMax, latency[root]);
    }
    // Use the opposite stage's maximum, not its sum: adding more parallel
    // roots must not inflate the hinge budget. Both existing ratio gates must pass.
    const int64_t prodLoss = prodSum - prodMax;
    const int64_t consLoss = consSum - consMax;
    const bool allowed = prodMax > 0 && consMax > 0 && prodLoss <= kSerialLossRatio * consMax &&
                         consLoss <= kSerialLossRatio * prodMax;
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "N:M staged: producers=%zu consumers=%zu prodLoss=%ld consLoss=%ld "
                      "prodBudget=%ld consBudget=%ld decision=%s.",
                      producers.size(), consumers.size(), prodLoss, consLoss, kSerialLossRatio * consMax,
                      kSerialLossRatio * prodMax, allowed ? "allow" : "reject");
    return allowed;
}

// 两阶段 N:M 收益评估: 组内须为严格两层完全二部结构(生产/消费侧各>=2 root, 无中间/孤立
// root, 每个 prod->cons 均有调度依赖且带跨核直连证据 directPathRootPairs), 双侧并行损失
// sum-max 均不超过 kSerialLossRatio x 对侧 max 时放行。twoStageRoots 输出结构成员全集,
// 供 hinge 护栏按条目豁免(仅跳过端点与分支全落在结构内的条目)。
bool MixGraphMerger::CheckTwoStageNmBenefit(const std::vector<int>& actualGroup,
                                            const std::set<std::pair<int, int>>& directPathRootPairs,
                                            std::set<int>& twoStageRoots)
{
    std::set<int> producers;
    std::set<int> consumers;
    if (!ClassifyTwoStageSides(actualGroup, producers, consumers) ||
        !VerifyTwoStageDependencies(producers, consumers, directPathRootPairs) ||
        !IsTwoStageLossAcceptable(producers, consumers)) {
        return false;
    }
    twoStageRoots.insert(producers.begin(), producers.end());
    twoStageRoots.insert(consumers.begin(), consumers.end());
    return true;
}

void MixGraphMerger::CollectTensorEndpointPairs(int tensorId, const std::unordered_set<int>& mergedRoot,
                                                StructuralPattern& pattern)
{
    const auto& info = mInput.boundaryTensors[tensorId];
    // 仅"分属不同候选 root 的真实 op 对"才构成本次新增边界; 同 root 关系已被前序合并
    // 内部化, 不计本次收益。
    for (const auto& prod : info.producers) {
        const int prodRoot = FindParent(prod.subgraphId);
        for (const auto& cons : info.consumers) {
            const int consRoot = FindParent(cons.subgraphId);
            if (prodRoot == consRoot) {
                continue;
            }
            // 仅 AIC↔AIV 端点对参与本收益门; AICPU/UNKNOWN 端点对不计入本次跨核边:
            // 核型无明确策略, 既不触发直连要求, 其 memtype 通路也不计入直连收益
            // (AICPU 子图正常已被 MarkNoMergeSubgraph 前置排除, 此处为防御性豁免)。
            if (!IsCrossCoreEndpointPair(prod.coreKind, cons.coreKind)) {
                continue;
            }
            const bool pairDirectPath = prod.directPath || cons.directPath;
            if (pairDirectPath) {
                pattern.directConsumersByRoot[prodRoot].insert(consRoot);
            }
            if (mergedRoot.count(prodRoot) == 0 || mergedRoot.count(consRoot) == 0) {
                continue;
            }
            const auto [prodHasAIC, prodHasAIV] = pattern.rootCoreKinds.at(prodRoot);
            const auto [consHasAIC, consHasAIV] = pattern.rootCoreKinds.at(consRoot);
            // 仅"一端纯 C、另一端纯 V"的 root 对要求直连资格。
            if (prodHasAIC == consHasAIV && prodHasAIV == consHasAIC && prodHasAIC != prodHasAIV) {
                pattern.hasCrossCoreEdge = true;
                pattern.hasDirectPathEdge = pattern.hasDirectPathEdge || pairDirectPath;
            }
            if (pairDirectPath) {
                pattern.directPathRootPairs.insert({prodRoot, consRoot});
            }
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Cross-core endpoint pair on boundary tensor %d: prod sg%d -> cons sg%d, "
                              "direct path %s.",
                              info.tensorMagic, prod.subgraphId, cons.subgraphId, pairDirectPath ? "hit" : "miss");
        }
    }
}

void MixGraphMerger::BuildRootLevelEdges(const std::set<int>& prodRoots, const std::set<int>& consRoots,
                                         StructuralPattern& pattern)
{
    // 建 root 级方向边 (prodRoot -> consRoot), 跳过 self-loop
    for (int prodRoot : prodRoots) {
        for (int consRoot : consRoots) {
            if (prodRoot == consRoot) {
                continue;
            }
            pattern.hasSimpleTensorEdge = true;
            pattern.rootPreds[consRoot].insert(prodRoot);
            pattern.rootSuccs[prodRoot].insert(consRoot);
        }
    }
}

void MixGraphMerger::CollectRootCoreKinds(const std::unordered_set<int>& roots,
                                          std::unordered_map<int, std::pair<bool, bool>>& rootCoreKinds)
{
    // root 级核构成: 按 union-find 集合聚合 AIC/AIV op 数。同通路门控(IsMixRoot)与
    // 直连门控(rootCoreKinds)共用此判据, 判据变更只改此处, 防止两门控结论分叉。
    for (int sg = 0; sg < mInput.numSubgraph; ++sg) {
        const int root = FindParent(sg);
        if (roots.count(root) > 0) {
            auto& [hasAIC, hasAIV] = rootCoreKinds[root];
            hasAIC = hasAIC || mInput.subgraphAICOpNum[sg] > 0;
            hasAIV = hasAIV || mInput.subgraphAIVOpNum[sg] > 0;
        }
    }
}

void MixGraphMerger::CollectStructuralPattern(const std::vector<int>& actualGroup,
                                              const std::unordered_set<int>& mergedRoot, StructuralPattern& pattern)
{
    // root 级核构成(纯C/纯V/混合): 混合 root 的跨核串行化代价已沉没, 无干净两核并行可牺牲,
    // 涉及混合 root 的边不触发直连门; 纯 C root <-> 纯 V root 的边按候选组汇总直连收益。
    CollectRootCoreKinds(mergedRoot, pattern.rootCoreKinds);
    ++mVisitStamp;
    for (int root : actualGroup) {
        for (int tensorId : mRootToBoundaryTensorIds[root]) {
            if (mTensorVisitStamp[tensorId] == mVisitStamp) {
                continue;
            }
            mTensorVisitStamp[tensorId] = mVisitStamp;
            const auto& info = mInput.boundaryTensors[tensorId];
            // 分侧收集候选组内的 producer/consumer 端点及其当前 root(端点级事实, 不做整侧核类型聚合)
            std::set<int> prodRoots;
            std::set<int> consRoots;
            for (int s : info.producerSubgraphs) {
                int parent = FindParent(s);
                if (mergedRoot.count(parent) > 0) {
                    prodRoots.insert(parent);
                    pattern.allProdRoots.insert(parent);
                }
            }
            for (int s : info.consumerSubgraphs) {
                int parent = FindParent(s);
                if (mergedRoot.count(parent) > 0) {
                    consRoots.insert(parent);
                }
            }
            CollectTensorEndpointPairs(tensorId, mergedRoot, pattern);
            if (prodRoots.empty() || consRoots.empty()) {
                continue;
            }
            // Evaluate complete N:M candidates after collecting their scheduler dependencies.
            if (prodRoots.size() >= kMultiBranchThreshold && consRoots.size() >= kMultiBranchThreshold) {
                APASS_LOG_DEBUG_F(Elements::Operation,
                                  "N:M tensor %d (prod=%zu, cons=%zu): defer to candidate stage evaluation.",
                                  info.tensorMagic, prodRoots.size(), consRoots.size());
            }
            BuildRootLevelEdges(prodRoots, consRoots, pattern);
        }
    }
}

bool MixGraphMerger::AllOutputSinksInCandidate(const std::unordered_set<int>& mergedRoot)
{
    if (mGlobalOutputSinks.size() < kMultiBranchThreshold) {
        return false;
    }
    for (int sinkSg : mGlobalOutputSinks) {
        if (mergedRoot.count(FindParent(sinkSg)) == 0) {
            return false;
        }
    }
    APASS_LOG_DEBUG_F(Elements::Operation, "Structural merge allowed: candidate consolidates all %zu output sinks.",
                      mGlobalOutputSinks.size());
    return true;
}

std::set<int> MixGraphMerger::CollectIncomingRoots(int root)
{
    std::set<int> incomingRoots;
    for (int tensorId : mRootToBoundaryTensorIds[root]) {
        const auto& info = mInput.boundaryTensors[tensorId];
        for (int s : info.producerSubgraphs) {
            int predRoot = FindParent(s);
            if (predRoot != root) {
                incomingRoots.insert(predRoot);
            }
        }
    }
    return incomingRoots;
}

bool MixGraphMerger::CheckStructuralSinkBenefit(const std::vector<int>& actualGroup,
                                                const std::unordered_set<int>& mergedRoot,
                                                const std::set<int>& allProdRoots, bool allowSinkMerge)
{
    // sink(汇聚点): 候选组内不产出任何 boundary tensor 的 root —— 纯消费输入、无对外输出,
    // 合并它的收益只有省边界拷贝/调度, 却可能把多个并行 producer 串进单 kernel。
    // sink 保护: 不产出 boundary tensor 的 root, 当前 producer root 数 > 1 才拒绝。
    // 若所有 producer 已经归到同一个 root，合入 sink 不再减少并行分支。
    // 串行损失保护: 分支串行化损失(Σbranch − max)超过 kSerialLossRatio × 合入root 时才拒绝,
    // 损失可被 root 规模消化时放行。
    // 输出级 consolidate 旁路: 全图 ≥2 个出度0 sink 且本候选含其全部时,
    // 视为合并并行输出级(下游无并行可损失), 跳过 sink 保护。
    // 推迟门控: 常规合并轮凡涉及 sink 的候选组一律推迟, 防止 sink 提前合入后逐轮吞并大量小子图;
    // 仅常规合并收敛后的 sink 尝试轮(allowSinkMerge=true)才执行上述检查并尝试合并。
    if (AllOutputSinksInCandidate(mergedRoot)) {
        if (!allowSinkMerge) {
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Structural merge deferred: candidate consolidates all output sinks, "
                              "wait for sink merge round.");
            return false;
        }
        return true;
    }
    for (int root : actualGroup) {
        if (allProdRoots.count(root) > 0) {
            continue;
        }

        const std::set<int> incomingRoots = CollectIncomingRoots(root);
        if (incomingRoots.size() < kMultiBranchThreshold) {
            continue;
        }
        if (!allowSinkMerge) {
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Structural merge deferred: convergence sink at root %d (rootInDeg=%zu), "
                              "wait for sink merge round.",
                              root, incomingRoots.size());
            return false;
        }
        // sink 收益保护(相对 root 标尺): 分支串行化损失(Σ-max)超过 root 总 latency 的
        // kSerialLossRatio 倍时拒绝。详见 IsSinkMergeUnbeneficial。
        if (IsSinkMergeUnbeneficial(root, incomingRoots)) {
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Structural merge skipped: convergence sink at root %d (rootInDeg=%zu).", root,
                              incomingRoots.size());
            return false;
        }
    }
    return true;
}

std::unordered_map<int, std::set<int>> MixGraphMerger::CollectHingeToBranchRoots(
    const std::vector<int>& actualGroup, const std::unordered_set<int>& mergedRoot)
{
    ++mVisitStamp;
    std::unordered_map<int, std::set<int>> hingeToBranchRoots;
    for (int root : actualGroup) {
        for (int tensorId : mRootToBoundaryTensorIds[root]) {
            if (mTensorVisitStamp[tensorId] == mVisitStamp) {
                continue;
            }
            mTensorVisitStamp[tensorId] = mVisitStamp;
            const auto& info = mInput.boundaryTensors[tensorId];
            for (int s : info.producerSubgraphs) {
                int prodRoot = FindParent(s);
                for (int c : info.consumerSubgraphs) {
                    int consRoot = FindParent(c);
                    if (consRoot == prodRoot) {
                        continue;
                    }
                    if (mergedRoot.count(consRoot) > 0) {
                        hingeToBranchRoots[prodRoot].insert(consRoot);
                    }
                    if (mergedRoot.count(prodRoot) > 0) {
                        hingeToBranchRoots[consRoot].insert(prodRoot);
                    }
                }
            }
        }
    }
    return hingeToBranchRoots;
}

bool MixGraphMerger::IsUbToL1Excessive(int hingeRoot, const std::set<int>& branches)
{
    if (mInput.maxSubgraphUbToL1Bytes <= 0 ||
        mInput.subgraphUbToL1Bytes.size() != static_cast<size_t>(mInput.numSubgraph)) {
        return false;
    }
    int64_t totalUbToL1 = 0;
    for (int i = 0; i < mInput.numSubgraph; ++i) {
        const int root = FindParent(i);
        if (root == hingeRoot || branches.count(root) > 0) {
            totalUbToL1 += mInput.subgraphUbToL1Bytes[i];
        }
    }
    if (totalUbToL1 < mInput.maxSubgraphUbToL1Bytes) {
        return false;
    }
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "Structural merge skipped: hinge root %d with %zu branches, ubToL1=%lld bytes reaches "
                      "maxSubgraphUbToL1Bytes=%lld bytes.",
                      hingeRoot, branches.size(), static_cast<long long>(totalUbToL1),
                      static_cast<long long>(mInput.maxSubgraphUbToL1Bytes));
    return true;
}

bool MixGraphMerger::AreBranchesRingCoupled(const std::set<int>& branches)
{
    if (mRootLoopPaths.empty()) {
        return false;
    }
    for (int branch : branches) {
        for (int other : branches) {
            if (branch != other && !HasSharedLoopPath(mRootLoopPaths[branch], mRootLoopPaths[other])) {
                return false;
            }
        }
    }
    return true;
}

bool MixGraphMerger::IsHingeSerialLossAbsorbable(int hingeRoot, const std::set<int>& branches,
                                                 const StructuralPattern& pattern)
{
    // Aggregate latency by current root: a branch may already contain multiple subgraphs.
    std::unordered_map<int, int64_t> rootLatency;
    for (int i = 0; i < mInput.numSubgraph; ++i) {
        const int root = FindParent(i);
        if (root == hingeRoot || branches.count(root) > 0) {
            rootLatency[root] += static_cast<int64_t>(mInput.subgraphAICLatency[i]) + mInput.subgraphAIVLatency[i];
        }
    }
    const int64_t hingeLatency = rootLatency[hingeRoot];
    int64_t sumBranchLatency = 0;
    int64_t maxBranchLatency = 0;
    for (int branch : branches) {
        const int64_t latency = rootLatency[branch];
        sumBranchLatency += latency;
        maxBranchLatency = std::max(maxBranchLatency, latency);
    }
    // A direct-path 1:N hinge can remove a shared GM round trip for every branch.
    // Charge the hinge's parallel-loss budget only when its latency is comparable to
    // the largest branch; otherwise the direct-path benefit cannot amortize serialization.
    const auto& directConsumersByRoot = pattern.directConsumersByRoot;
    const auto directIt = directConsumersByRoot.find(hingeRoot);
    if (hingeLatency <= maxBranchLatency && directIt != directConsumersByRoot.end() &&
        std::includes(directIt->second.begin(), directIt->second.end(), branches.begin(), branches.end())) {
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "Structural merge allowed: direct-path 1:N hinge root %d has %zu branches.", hingeRoot,
                          branches.size());
        return true;
    }
    // Include the longest parallel branch in the hinge execution baseline.
    const int64_t baselineLatency = hingeLatency + maxBranchLatency;
    const int64_t serialLoss = sumBranchLatency - maxBranchLatency;
    const int64_t budget = kSerialLossRatio * baselineLatency;
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "Hinge serial-loss gate: hinge=%d branchSum=%lld cycles branchMax=%lld cycles "
                      "baseline=%lld cycles serialLoss=%lld cycles budget=%lld cycles decision=%s.",
                      hingeRoot, static_cast<long long>(sumBranchLatency), static_cast<long long>(maxBranchLatency),
                      static_cast<long long>(baselineLatency), static_cast<long long>(serialLoss),
                      static_cast<long long>(budget), serialLoss <= budget ? "allow" : "reject");
    return serialLoss <= budget;
}

bool MixGraphMerger::CheckStructuralHingeBenefit(const std::vector<int>& actualGroup,
                                                 const std::unordered_set<int>& mergedRoot,
                                                 const StructuralPattern& pattern, const std::set<int>& twoStageRoots)
{
    const auto& rootSuccs = pattern.rootSuccs;
    // hinge(铰链端点): 多个组内 root 共同挂靠的边界 tensor 对端 —— 作生产者时 1:N 扇出供数、
    // 作消费者时 N:1 扇入汇数, 端点可在组内或组外; 其直连挂靠的组内 root 集合即"分支"。
    // 并行分支串行化防护(实测依据: mla_prolog_quant automix, Unroll 展开后的扇出/扇入组把
    // 8~16 路可跨核并行的分支串进单 kernel, e2e +6.6%): 同一 hinge 端点(组内或组外的生产者/
    // 消费者)聚合挂着 >= kHingeBranchThreshold 个组内 root, 且这些 root 在组内 root 图上两两
    // 互不可达(无依赖路径)、亦非同环耦合时, 判定为并行分支被串行化, 拒绝; 分支间存在组内
    // 依赖路径的链式合并(可打通 L0C2UB 的 cube+glue 链)与同环多链不受影响。
    const auto hingeToBranchRoots = CollectHingeToBranchRoots(actualGroup, mergedRoot);
    for (const auto& kv : hingeToBranchRoots) {
        // 仅当 hinge 端点及其全部分支都属于两阶段结构时, 该条目的双侧损失检查已由
        // CheckTwoStageNmBenefit 覆盖; 组外 hinge 与混入结构外分支的条目仍走原有护栏。
        if (twoStageRoots.count(kv.first) > 0 &&
            std::includes(twoStageRoots.begin(), twoStageRoots.end(), kv.second.begin(), kv.second.end())) {
            continue;
        }
        if (kv.second.size() < kHingeBranchThreshold) {
            continue;
        }
        if (AreBranchesRingCoupled(kv.second)) {
            continue;
        }
        bool hasDependentPair = false;
        for (int branch : kv.second) {
            std::set<int> others = kv.second;
            others.erase(branch);
            std::set<int> visited;
            if (HasReachableRoot(rootSuccs, branch, others, visited)) {
                hasDependentPair = true;
                break;
            }
        }
        if (hasDependentPair) {
            continue;
        }
        if (IsUbToL1Excessive(kv.first, kv.second)) {
            return false;
        }
        if (IsHingeSerialLossAbsorbable(kv.first, kv.second, pattern)) {
            continue;
        }
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "Structural merge skipped: hinge root %d fans to %zu independent parallel branches [%s].",
                          kv.first, kv.second.size(),
                          IntVecToStr(std::vector<int>(kv.second.begin(), kv.second.end())).c_str());
        return false;
    }
    return true;
}

bool MixGraphMerger::CheckMergeBenefitByStructuralPattern(const std::vector<int>& actualGroup, bool allowSinkMerge)
{
    auto npuArch = Platform::Instance().GetSoc().GetNPUArch();
    if (npuArch == NPUArch::ARCH_FUSE) {
        return true;
    }
    const std::unordered_set<int> mergedRoot(actualGroup.begin(), actualGroup.end());
    StructuralPattern pattern;
    CollectStructuralPattern(actualGroup, mergedRoot, pattern);
    // sink(汇聚点, 不产出 boundary tensor 的 root)保护与推迟门控, 详见 CheckStructuralSinkBenefit
    if (!CheckStructuralSinkBenefit(actualGroup, mergedRoot, pattern.allProdRoots, allowSinkMerge)) {
        return false;
    }
    // N:M requires a special direct path and bounded loss on both dependency stages.
    const auto hasMultipleBranches = [](const auto& entry) { return entry.second.size() >= kMultiBranchThreshold; };
    const bool hasNto1 = std::any_of(pattern.rootPreds.begin(), pattern.rootPreds.end(), hasMultipleBranches);
    const bool has1toN = std::any_of(pattern.rootSuccs.begin(), pattern.rootSuccs.end(), hasMultipleBranches);
    std::set<int> twoStageRoots;
    if (hasNto1 && has1toN) {
        // 直连证据按 root 对在 CheckTwoStageNmBenefit 内逐边校验(每个 prod->cons 依赖均须
        // 带直连), 不再用整候选聚合的 hasDirectPathEdge 作为放行依据。
        if (!CheckTwoStageNmBenefit(actualGroup, pattern.directPathRootPairs, twoStageRoots)) {
            return false;
        }
    }
    // hinge(铰链端点, 多个组内 root 共同挂靠的边界 tensor 对端)并行分支串行化防护,
    // 详见 CheckStructuralHingeBenefit
    if (!CheckStructuralHingeBenefit(actualGroup, mergedRoot, pattern, twoStageRoots)) {
        return false;
    }
    // 通过条件: 至少存在一个简单 tensor edge
    if (!pattern.hasSimpleTensorEdge) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Structural merge skipped: no simple tensor edge benefit.");
        return false;
    }
    // 仅纯 C/V root 之间的跨核边触发直连要求, 这些边中至少一条具备直连资格即可。
    if (pattern.hasCrossCoreEdge && !pattern.hasDirectPathEdge) {
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "Structural merge skipped: pure C/V roots have no direct-path (L0C2UB/UB2L1) benefit.");
        return false;
    }
    APASS_LOG_DEBUG_F(Elements::Operation, "Structural merge allowed: has simple tensor edge benefit.");
    return true;
}

// 判断汇聚 sink 的合并是否无收益需拒绝(整体收益估算, 相对 root 标尺):
// 合并 = root 吞并并行分支: 收益(省边界拷贝/调度)与 root 自身规模同量级;
// 损失 = 分支串行化新增耗时 ΣbranchLatency - max(branchLatency)。
// 串行损失达到 root 总 latency 的 kSerialLossRatio 倍时, 为省边界通信付出的代价
// 远超 root 可消化的规模, 拒绝; 损失可被 root 规模消化时放行。
// 相对判据随算子规模自适应, 无需绝对阈值标定。
// 调用方需保证入边数 ≥ 2(kMultiBranchThreshold 门控)。
bool MixGraphMerger::IsSinkMergeUnbeneficial(int root, const std::set<int>& incomingRoots)
{
    int64_t rootLatency = 0;
    for (size_t i = 0; i < static_cast<size_t>(mInput.numSubgraph); ++i) {
        if (FindParent(static_cast<int>(i)) == root) {
            rootLatency += static_cast<int64_t>(mInput.subgraphAICLatency[i]) + mInput.subgraphAIVLatency[i];
        }
    }
    int64_t sumLatency = 0;
    int64_t maxLatency = 0;
    for (int incomingRoot : incomingRoots) {
        int64_t latency = 0;
        for (size_t i = 0; i < static_cast<size_t>(mInput.numSubgraph); ++i) {
            if (FindParent(static_cast<int>(i)) == incomingRoot) {
                latency += static_cast<int64_t>(mInput.subgraphAICLatency[i]) + mInput.subgraphAIVLatency[i];
            }
        }
        sumLatency += latency;
        maxLatency = std::max(maxLatency, latency);
    }
    const int64_t serialLoss = sumLatency - maxLatency;
    // root 无算子(纯汇合点)时无收益来源, 任何串行损失都无法消化, 直接拒绝
    if (rootLatency <= 0) {
        return serialLoss > 0;
    }
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "Sink merge gate: root=%d rootLatency=%lld cycles branches=%zu serialLoss=%lld cycles "
                      "lossPerRoot=%lld cycles, merge %s.",
                      root, static_cast<long long>(rootLatency), incomingRoots.size(),
                      static_cast<long long>(serialLoss), static_cast<long long>(serialLoss / rootLatency),
                      serialLoss > rootLatency * kSerialLossRatio ? "rejected" : "allowed");
    return serialLoss > rootLatency * kSerialLossRatio;
}

bool MixGraphMerger::IsLoopPathMixed(const std::vector<int>& actualGroup)
{
    const std::set<int>* ref = nullptr;
    for (int root : actualGroup) {
        const auto& paths = mRootLoopPaths[root];
        if (ref == nullptr) {
            ref = &paths;
            continue;
        }
        if (*ref != paths) {
            return true;
        }
    }
    return false;
}

bool MixGraphMerger::IsMixRoot(int root)
{
    std::unordered_map<int, std::pair<bool, bool>> coreKinds;
    CollectRootCoreKinds({root}, coreKinds);
    const auto it = coreKinds.find(root);
    return it != coreKinds.end() && it->second.first && it->second.second;
}

bool MixGraphMerger::CheckLoopPathConsistency(const std::vector<int>& actualGroup, bool allowSinkMerge)
{
    // 环外挂靠推迟到 sink 轮，仅允许收敛后直接相连的一对一 Mix root。
    // 不同 carry 环之间仍需要通过共环检查。
    if (mRootLoopPaths.empty()) {
        return true;
    }
    if (!IsLoopPathMixed(actualGroup)) {
        return true;
    }
    for (size_t i = 0; i < actualGroup.size(); ++i) {
        for (size_t j = i + 1; j < actualGroup.size(); ++j) {
            const auto& pathsA = mRootLoopPaths[actualGroup[i]];
            const auto& pathsB = mRootLoopPaths[actualGroup[j]];
            if (pathsA == pathsB) {
                continue;
            }
            if (HasSharedLoopPath(pathsA, pathsB)) {
                continue;
            }
            if (allowSinkMerge && actualGroup.size() == 2 && pathsA.empty() != pathsB.empty()) {
                const int feeder = pathsA.empty() ? actualGroup[i] : actualGroup[j];
                const int carry = pathsA.empty() ? actualGroup[j] : actualGroup[i];
                const auto& successors = mCachedOutGraph[feeder];
                const auto& predecessors = mCachedInGraph[carry];
                if (successors.size() == 1 && successors.count(carry) > 0 && predecessors.size() == 1 &&
                    predecessors.count(feeder) > 0 && IsMixRoot(feeder) && IsMixRoot(carry)) {
                    continue;
                }
            }
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Merge skipped: loop-carry path mismatch inside group [%s] "
                              "(mismatched pair is cross-ring or off-ring attachment).",
                              IntVecToStr(actualGroup).c_str());
            return false;
        }
    }
    return true;
}

bool MixGraphMerger::CanMergeWithConstraints(const std::vector<int>& actualGroup, bool allowSinkMerge)
{
    if (actualGroup.size() <= 1) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge skipped: already merged.");
        return false;
    }
    if (!CheckLoopPathConsistency(actualGroup, allowSinkMerge)) {
        return false;
    }
    if (!CanMergeWithoutCycle(actualGroup)) {
        return false;
    }
    if (!CheckNoExternalUseOfMergedInnerTensor(actualGroup)) {
        return false;
    }
    if (!CheckLatencyConstraint(actualGroup)) {
        return false;
    }
    return CheckMergeBenefitByStructuralPattern(actualGroup, allowSinkMerge);
}

void MixGraphMerger::UpdateBoundaryTensorIndex(const std::vector<int>& actualGroup)
{
    std::vector<int> mergedTensorIds;
    for (int root : actualGroup) {
        mergedTensorIds.insert(mergedTensorIds.end(), mRootToBoundaryTensorIds[root].begin(),
                               mRootToBoundaryTensorIds[root].end());
        mRootToBoundaryTensorIds[root].clear();
    }
    int newRoot = FindParent(actualGroup[0]);
    mRootToBoundaryTensorIds[newRoot].swap(mergedTensorIds);
}

void MixGraphMerger::PerformMerge(const std::vector<int>& actualGroup)
{
    if (actualGroup.size() <= 1) {
        return;
    }
    int root = actualGroup[0];
    for (size_t i = 1; i < actualGroup.size(); ++i) {
        UnionSets(root, actualGroup[i]);
    }
    // 合并后真实 root 继承组内全部成员的通路归属。union-by-rank 可能使集合根轮转离开
    // actualGroup[0], 必须以 FindParent 重取的根为落点(与 ApplyMergeToGraph 同一时机取根),
    // 否则 enforce 路径(不经过同通路门控, 集合可异构)真实 root 会漏继承, 后续门控静默失效
    if (!mRootLoopPaths.empty()) {
        int newRoot = FindParent(actualGroup[0]);
        for (int sg : actualGroup) {
            if (sg != newRoot) {
                mRootLoopPaths[newRoot].insert(mRootLoopPaths[sg].begin(), mRootLoopPaths[sg].end());
            }
        }
    }
    ApplyMergeToGraph(actualGroup);
    UpdateBoundaryTensorIndex(actualGroup);
}

void MixGraphMerger::ApplyMergeToGraph(const std::vector<int>& actualGroup)
{
    if (actualGroup.size() <= 1) {
        return;
    }
    int root = FindParent(actualGroup[0]);
    std::set<int> del;
    for (int d : actualGroup) {
        if (d != root) {
            del.insert(d);
        }
    }
    MergeNodesInCachedGraph(root, del);
}

void MixGraphMerger::MergeNodesInCachedGraph(int root, const std::set<int>& del)
{
    for (int d : del) {
        for (int u : mCachedInGraph[d]) {
            mCachedOutGraph[u].erase(d);
            mCachedOutGraph[u].insert(root);
        }
        for (int v : mCachedOutGraph[d]) {
            mCachedInGraph[v].erase(d);
            mCachedInGraph[v].insert(root);
        }
        mCachedInGraph[root].insert(mCachedInGraph[d].begin(), mCachedInGraph[d].end());
        mCachedOutGraph[root].insert(mCachedOutGraph[d].begin(), mCachedOutGraph[d].end());
        mCachedInGraph[d].clear();
        mCachedOutGraph[d].clear();
    }
    mCachedInGraph[root].erase(root);
    mCachedOutGraph[root].erase(root);
}

void MixGraphMerger::UpdateOutput()
{
    std::vector<int> mapping(mInput.numSubgraph, -1);
    int newId = 0;
    for (int i = 0; i < mInput.numSubgraph; ++i) {
        int root = FindParent(i);
        if (mapping[root] == -1) {
            mapping[root] = newId++;
        }
        mOutput.subgraphIdUpdated[i] = mapping[root];
    }
    mOutput.numSubgraphUpdated = newId;
}

static bool ValidateOutput(const MergeOutput& output, int numSubgraph)
{
    if (output.numSubgraphUpdated <= 0 || output.numSubgraphUpdated > numSubgraph) {
        return false;
    }
    if ((int)output.subgraphIdUpdated.size() != numSubgraph) {
        return false;
    }
    std::set<int> ids;
    for (int i = 0; i < numSubgraph; ++i) {
        int id = output.subgraphIdUpdated[i];
        if (id < 0 || id >= output.numSubgraphUpdated) {
            return false;
        }
        ids.insert(id);
    }
    for (int i = 0; i < output.numSubgraphUpdated; ++i) {
        if (ids.find(i) == ids.end()) {
            return false;
        }
    }
    return true;
}

bool MixGraphMerger::TryMergeGroup(size_t groupIdx, const MergeInput& input, int mergeLoopStep, bool allowSinkMerge)
{
    std::vector<int> actualGroup = GetActualGroup(input.mergeGroup[groupIdx]);
    if (actualGroup.size() <= 1) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Skip merge group %zu: already merged", groupIdx);
        return false;
    }
    if (input.isEnforceMergeGroup[groupIdx]) {
        // true: enforce 组改走 CvFuseId 判定, 同 scope 的组外端点豁免(终将并入同一混合子图),
        // 防止 enforce 组互相等待无法合并; auto-mix 路径保持默认 subgraphId 判定不变
        if (CanMergeWithoutCycle(actualGroup) && CheckNoExternalUseOfMergedInnerTensor(actualGroup, true)) {
            // enforce 路径不受 op 数上限拦截, 但超限时打 WARN 提示编译时间风险(观测用, 不改变合并行为)
            WarnIfEnforceOpNumExceeds(actualGroup);
            APASS_LOG_DEBUG_F(Elements::Operation, "Merge group %zu succeeded via enforce path: actualGroup=%s.",
                              groupIdx, IntVecToStr(actualGroup).c_str());
            PerformMerge(actualGroup);
            return true;
        }
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge group %zu [%s] skipped due to constraints, see above for reason.",
                          groupIdx, IntVecToStr(actualGroup).c_str());
        return false;
    }
    if (!input.hasScopedOp && enableAutoMix && mergeLoopStep != 0 && input.isValidMergeGroup[groupIdx] &&
        CanMergeWithConstraints(actualGroup, allowSinkMerge)) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge group %zu succeeded via autoMix path: actualGroup=%s.", groupIdx,
                          IntVecToStr(actualGroup).c_str());
        PerformMerge(actualGroup);
        return true;
    }
    if (mergeLoopStep != 0) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Merge group %zu [%s] skipped due to constraints.", groupIdx,
                          IntVecToStr(actualGroup).c_str());
    }
    return false;
}

MergeOutput MixGraphMerger::Merge(const MergeInput& input)
{
    if (!ValidateInput(input)) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Invalid input parameters");
        return mOutput;
    }
    Initialize(input);
    // 存在 CV 混合 scope(cvFuseId>=0)时禁用 auto-mix, 该 scope 涉及的子图由 enforce 路径合并为 Mix 子图,
    // 防止 auto-mix 改变手动 scope 的切分结果
    if (input.hasScopedOp && enableAutoMix) {
        APASS_LOG_INFO_F(Elements::Operation, "Auto mix partition is skipped since scoped op exists.");
    }
    const int mergeLoopNum = 5;
    // sink 合并推迟门控: 常规轮(allowSinkMerge=false)不允许合并含汇聚 sink 的候选组(避免提前吞并大量小子图);
    // 常规轮收敛或常规轮数耗尽后切换为 sink 尝试轮, 且仅执行一轮, 无论该轮是否有更新都结束合并
    bool allowSinkMerge = false;
    for (int mergeLoopStep = 0; mergeLoopStep < mergeLoopNum + 1; mergeLoopStep++) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Enter merge loop %d (sink merge allowed: %s).", mergeLoopStep,
                          allowSinkMerge ? "True" : "False");
        bool hasUpdated = false;
        for (size_t i = 0; i < input.mergeGroup.size(); ++i) {
            if (TryMergeGroup(i, input, mergeLoopStep, allowSinkMerge)) {
                hasUpdated = true;
            }
        }
        if (allowSinkMerge) {
            // sink 尝试轮仅一轮, 执行完即结束合并(后续轮不再重试 sink 候选组)
            break;
        } else if (mergeLoopStep > 0 && (!hasUpdated || mergeLoopStep == mergeLoopNum - 1)) {
            // 常规合并收敛, 或常规轮数耗尽(保证 sink 尝试轮必被执行): 切换为 sink 尝试轮,
            // 对被推迟的 sink 候选组做均衡/悬殊检查并尝试合并
            allowSinkMerge = true;
        }
    }
    UpdateOutput();
    if (!ValidateOutput(mOutput, input.numSubgraph)) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Invalid output detected");
    }
    return mOutput;
}

} // namespace npu::tile_fwk
