/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "score_sort.h"

#include "prior_dfs_sort.h"

#include "passes/pass_log/pass_log.h"
#include "interface/utils/simt_utils.h"
#include "tilefwk/platform.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace npu::tile_fwk {

constexpr double READ_PROGRESS_EXPONENT = 2.0; // 释放收益按已读读者比例的这个次方增强
constexpr size_t MIN_MERGE_PREDECESSORS = 2;   // 后继的前驱数不少于这个值时，把它看作合流点

bool ScoreSort::IsVecOp(Operation* op)
{
    if (DependencyManager::IsOpAlloc(op)) {
        return true;
    }
    const auto core = OpcodeManager::Inst().GetCoreType(op->GetOpcode());
    return core == OpCoreType::AIV || core == OpCoreType::ANY;
}

// 非 alloc 的 op，保持传入顺序
ScoreSort::OpList ScoreSort::GetOrdinaryOps(const std::vector<Operation*>& operations)
{
    OpList ops;
    ops.reserve(operations.size());
    for (auto* op : operations) {
        if (!DependencyManager::IsOpAlloc(op)) {
            ops.push_back(op);
        }
    }
    return ops;
}

// 下面两个函数用来拼接日志内容。它们只出现在日志宏的参数中，DEBUG 关闭时不会被调用。
static std::string JoinIds(const std::vector<int>& ids)
{
    std::string text;
    for (int id : ids) {
        if (!text.empty()) {
            text += ", ";
        }
        text += std::to_string(id);
    }
    return text;
}

static std::string DescribeOps(const std::vector<Operation*>& ops)
{
    std::string text;
    for (auto* op : ops) {
        if (!text.empty()) {
            text += ", ";
        }
        text += std::to_string(op->GetOpMagic()) + "(" + op->GetOpcodeStr() + ")";
    }
    return text;
}

bool ScoreSort::ValidateParameters(const Parameters& parameters)
{
    const auto& thresholds = parameters.thresholds;
    if (!(0 < thresholds[0] && thresholds[0] < thresholds[1] && thresholds[1] <= 1)) {
        APASS_LOG_WARN_F(Elements::Operation,
                         "ScoreSort: invalid band thresholds %.6f and %.6f, expected 0 < first < second <= 1.",
                         thresholds[0], thresholds[1]);
        return false;
    }
    for (size_t i = 0; i < parameters.bands.size(); ++i) {
        const Band& band = parameters.bands[i];
        const double values[] = {band.weights[0], band.weights[1], band.weights[2], band.s4,
                                 band.alpha,      band.beta,       band.p};
        for (double value : values) {
            if (!std::isfinite(value) || value < 0) {
                APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: band[%zu] has an invalid value %.6f.", i, value);
                return false;
            }
        }
    }
    return true;
}

double ScoreSort::ReadCredit(int memId, const State& state, double alpha) const
{
    const BufferState& buffer = state.buffers.at(memId);
    if (buffer.remaining == 1) {
        return buffers_.at(memId).bytes; // 这是最后一次访问，执行后整个 buffer 都能释放
    }
    if (buffer.unread <= 1) {
        return 0; // 已经没有其他读者能从中受益
    }
    const Buffer& bufferInfo = buffers_.at(memId);
    const double fraction = static_cast<double>(bufferInfo.readers - buffer.unread) / bufferInfo.readers;
    return bufferInfo.bytes * (1 + alpha * std::pow(fraction, READ_PROGRESS_EXPONENT)) / buffer.unread;
}

double ScoreSort::IndirectCredit(Operation* current, const State& state, const Band& band)
{
    const OpInfo& info = ops_.at(current);
    // 收集 (memId, 贡献)：合流后继要读的、当前已驻留、序列结束后不再使用、并且当前 op 不读的 buffer
    creditByBuffer_.clear();
    for (auto* next : successors_.at(current)) {
        if (predecessors_.at(next).size() < MIN_MERGE_PREDECESSORS) {
            continue;
        }
        const auto missing = state.unfinishedPreds.at(next); // 该后继尚未执行的前驱数
        const double discount = std::pow(static_cast<double>(missing), band.p);
        for (int memId : ops_.at(next).reads) {
            if (!state.buffers.at(memId).live || buffers_.at(memId).liveOut ||
                std::binary_search(info.reads.begin(), info.reads.end(), memId)) {
                continue;
            }
            const double credit = ReadCredit(memId, state, band.alpha);
            creditByBuffer_.emplace_back(memId, credit / discount);
        }
    }
    // 同一个 memId 取最大值，再按 memId 升序累加
    std::sort(creditByBuffer_.begin(), creditByBuffer_.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    double indirect = 0;
    for (size_t i = 0; i < creditByBuffer_.size();) {
        size_t end = i + 1;
        while (end < creditByBuffer_.size() && creditByBuffer_[end].first == creditByBuffer_[i].first) {
            ++end;
        }
        double best = 0;
        for (size_t j = i; j < end; ++j) {
            best = std::max(best, creditByBuffer_[j].second);
        }
        indirect += best;
        i = end;
    }
    return indirect;
}

bool ScoreSort::ScoreOp(Operation* current, const State& state, Step& step)
{
    const OpInfo& info = ops_.at(current);
    // 按当前驻留量选择参数档位：低于第一个阈值是第 0 档，低于第二个阈值是第 1 档，否则是第 2 档
    const double ratio = static_cast<double>(state.resident) / capacity_;
    const size_t level = ratio < parameters_.thresholds[0] ? 0 : ratio < parameters_.thresholds[1] ? 1 : 2;
    const Band& band = parameters_.bands[level];
    const double s1 = band.weights[1];
    const double s2 = band.weights[2];
    double progress = 0; // 释放收益
    double pressure = 0; // 分配压力
    for (int memId : info.reads) {
        if (!state.buffers.at(memId).live) {
            APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: op[%d] reads non-resident UB buffer[%d], not runnable.",
                              current->GetOpMagic(), memId);
            return false; // 输入尚未驻留，该 op 此刻不可执行
        }
        if (!buffers_.at(memId).liveOut) {
            progress += ReadCredit(memId, state, band.alpha);
        }
    }
    for (int memId : info.writes) {
        if (!state.buffers.at(memId).live) {
            const Buffer& buffer = buffers_.at(memId);
            const size_t fanout = buffer.readers > 0 ? buffer.readers - 1 : 0;
            pressure += buffer.bytes * (1 + band.beta * fanout / maxReaders_);
        }
    }
    const double indirect = IndirectCredit(current, state, band);
    step.score = info.depthScores[level] + (s1 * progress - s2 * pressure + band.s4 * indirect) / normalBytes_;
    step.peak = state.resident + AllocatedBytes(info, state);
    if (std::isfinite(step.score)) {
        return true;
    }
    APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: op[%d] gets a non-finite score, not runnable.",
                      current->GetOpMagic());
    return false; // 得分非有限时放弃本次排序，回退 PriorDFS
}

bool ScoreSort::Evaluate(const Cluster& cluster, State& state, Trial& trial)
{
    // 只保存这个簇会改动的 buffer。中途失败也要恢复，所以循环内不用 return，统一在后面恢复。
    const Bytes savedResident = state.resident;
    savedBuffers_.clear();
    savedBuffers_.reserve(cluster.touchedBuffers.size());
    for (int memId : cluster.touchedBuffers) {
        savedBuffers_.push_back(state.buffers.at(memId));
    }

    trial.score = 0;
    trial.peak = 0;
    trial.excess = 0;
    double scores = 0; // 簇内各个 op 的得分之和
    bool valid = true;
    size_t advanced = 0; // 已经调用过 Advance() 的 op 个数
    for (auto* current : cluster.ops) {
        Step step;
        if (!ScoreOp(current, state, step)) {
            APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: cluster[%d] is not runnable at op[%d].", cluster.id,
                              current->GetOpMagic());
            valid = false;
            break;
        }
        scores += step.score;
        trial.peak = std::max(trial.peak, step.peak);
        trial.excess += std::max<Bytes>(step.peak - capacity_, 0);
        Advance(current, ops_.at(current), step.peak, state);
        ++advanced;
    }
    for (size_t i = 0; i < cluster.touchedBuffers.size(); ++i) {
        state.buffers.at(cluster.touchedBuffers[i]) = savedBuffers_[i];
    }
    // 只恢复实际推进过的 op。中途失败时，簇内后面的 op 没有执行过，恢复它们会多加前驱计数。
    for (size_t i = 0; i < advanced; ++i) {
        Operation* current = cluster.ops[i];
        for (auto* successor : successors_.at(current)) {
            ++state.unfinishedPreds.at(successor);
        }
        state.done.erase(current);
    }
    state.resident = savedResident;
    if (!valid || !std::isfinite(scores)) {
        return false;
    }
    trial.score = scores / cluster.ops.size();
    return true;
}

ScoreSort::Bytes ScoreSort::AllocatedBytes(const OpInfo& info, const State& state) const
{
    // 输出 buffer 已经驻留时（原地更新）不重复计入
    Bytes allocated = 0;
    for (int memId : info.writes) {
        if (!state.buffers.at(memId).live) {
            allocated += buffers_.at(memId).bytes;
        }
    }
    return allocated;
}

void ScoreSort::ApplyCluster(const Cluster& cluster, State& state) const
{
    for (auto* current : cluster.ops) {
        const OpInfo& info = ops_.at(current);
        Advance(current, info, state.resident + AllocatedBytes(info, state), state);
    }
}

// 离线调参得到的打分参数。
// 各档参数依次为 {d2, s1, s2}, s4, alpha, beta, p。
// 三行依次对应低、中、高 UB 占用率，最后一行为档位切换阈值。
const ScoreSort::Parameters& ScoreSort::Candidate3Parameters()
{
    static const Parameters parameters = {
        {{{{0.4145591034363193, 0.5143332064806847, 0.0711076900829961}, 4, 0.2, 0.8, 1.7721432456899116},
          {{0.012037718055575325, 0.49085474224873066, 0.497107539695694},
           15.28362807434862,
           0.6799952958568692,
           1.5,
           2},
          {{8.297869895409083e-05, 0.203492313357313, 0.796424707943733}, 4, 0, 0.24661592109591313, 3}}},
        {0.1749715876701202, 0.660947790265097}};
    return parameters;
}

Status ScoreSort::BuildModel(const std::vector<Operation*>& normal, bool taskLocal, bool requiresSimt)
{
    const auto capacity = state_.localMemSize.find(MemoryType::MEM_UB);
    if (capacity == state_.localMemSize.end() || capacity->second <= 0) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: invalid UB capacity.");
        return FAILED;
    }
    // 参数不合法的原因由 ValidateParameters() 打印
    if (!ValidateParameters(parameters_)) {
        return FAILED;
    }
    capacity_ = capacity->second;
    if (requiresSimt) {
        // 与后调度保持一致：需要 SIMT 的图使用更小的 UB 容量。否则累计超额会被低估，
        // Score 与 PriorDFS 比较时可能选到实际超额更大的顺序
        const auto arch = Platform::Instance().GetSoc().GetNPUArch();
        FE_ASSERT(IsCVMixArch(arch)) << "requires_simt is only supported on DAV_3510 or DAV_9201";
        capacity_ = GetSimtDynamicUbSize(arch);
    }
    taskLocal_ = taskLocal;
    normalSet_.insert(normal.begin(), normal.end());
    std::unordered_set<int> checkedTensors; // 本次建模中已经判断过边界属性的 logical tensor
    for (auto* op : normal) {
        // ops_ 按 op magic 排序和查找，magic 重复时后一个会覆盖前一个，所以显式拒绝
        if (ops_.count(op) != 0) {
            APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: duplicate op magic[%d].", op->GetOpMagic());
            return FAILED;
        }
        OpInfo opInfo;
        OpSet predecessors;
        for (auto* pred : state_.depManager.GetPredecessors(op)) {
            if (normalSet_.count(pred) != 0) {
                predecessors.insert(pred);
            }
        }
        // skip 类 op 和 ASSEMBLE 不参与同 memId 访问的先后判定
        const bool trackHazards = !IsSkipOp(*op) && op->GetOpcode() != Opcode::OP_ASSEMBLE;
        if (Collect(op->GetIOperands(), false, trackHazards, op, opInfo, predecessors, checkedTensors) != SUCCESS ||
            Collect(op->GetOOperands(), true, trackHazards, op, opInfo, predecessors, checkedTensors) != SUCCESS) {
            APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: failed to collect UB buffers for op[%d].",
                             op->GetOpMagic());
            return FAILED;
        }
        std::set_union(opInfo.reads.begin(), opInfo.reads.end(), opInfo.writes.begin(), opInfo.writes.end(),
                       std::back_inserter(opInfo.touched));
        ops_[op] = std::move(opInfo);
        predecessors_[op].assign(predecessors.begin(), predecessors.end());
    }
    // BuildClusters() 会在拓扑序确定后重新计算这些值。先用默认深度完成建模，
    // 这样直接调用 ScoreOp() 的单元测试仍然得到与原公式相同的结果。
    for (auto& entry : ops_) {
        for (size_t level = 0; level < parameters_.bands.size(); ++level) {
            entry.second.depthScores[level] = parameters_.bands[level].weights[0] * entry.second.depth / maxDepth_;
        }
    }
    return FinalizeModel();
}

Status ScoreSort::FinalizeModel()
{
    // 列表内没有人写过的 buffer 视为进入列表时已驻留
    for (auto& entry : buffers_) {
        Buffer& buffer = entry.second;
        buffer.liveIn = buffer.liveIn || (written_.count(entry.first) == 0);
        // 按 task 记账时不使用 liveOut：跨 task 的 buffer 在本 task 最后一次访问后即视为释放
        buffer.liveOut = !taskLocal_ && buffer.liveOut;
        if (buffer.bytes < 0) {
            APASS_LOG_WARN_F(Elements::Tensor, "ScoreSort: UB buffer[%d] has a negative size.", entry.first);
            return FAILED;
        }
        normalBytes_ = std::max(normalBytes_, buffer.bytes);
    }
    // 统计每个 buffer 被多少个 op 读取、访问，并由前驱表反向建立后继表
    for (auto& entry : ops_) {
        const OpInfo& opInfo = entry.second;
        for (int memId : opInfo.reads) {
            maxReaders_ = std::max(maxReaders_, ++buffers_.at(memId).readers);
        }
        for (int memId : opInfo.touched) {
            ++buffers_.at(memId).accesses;
        }
        successors_[entry.first]; // 没有后继的 op 也要有后继表，之后按 op 取后继时不再判空
        for (auto* pred : predecessors_.at(entry.first)) {
            successors_[pred].push_back(entry.first);
        }
    }
    return SUCCESS;
}

Status ScoreSort::Collect(const LogicalTensors& tensors, bool write, bool trackHazards, Operation* op, OpInfo& opInfo,
                          OpSet& predecessors, std::unordered_set<int>& checkedTensors)
{
    std::set<int> ids;
    for (const auto& tensor : tensors) {
        if (!tensor || tensor->GetMemoryTypeOriginal() != MemoryType::MEM_UB) {
            continue;
        }
        const int id = tensor->memoryrange.memId;
        ids.insert(id);
        Buffer& buffer = buffers_[id];
        const auto localBuffer = state_.localBufferMap.find(id);
        if (localBuffer == state_.localBufferMap.end() || localBuffer->second == nullptr) {
            APASS_LOG_WARN_F(Elements::Tensor, "ScoreSort: op[%d] tensor[%d] has no local buffer info for memId[%d].",
                             op->GetOpMagic(), tensor->GetMagic(), id);
            return FAILED;
        }
        buffer.bytes = static_cast<Bytes>(localBuffer->second->size);
        if (write) {
            written_.insert(id);
        }
        // 生产者或消费者在列表之外（alloc 除外），说明该 buffer 跨越本列表的边界。
        // 一个 tensor 可能被多个 op 访问，而判断的结果只与这个 tensor 有关，所以每个 tensor 只判断一次
        if (checkedTensors.insert(tensor->GetMagic()).second) {
            const auto isExternal = [&](Operation* other) {
                return normalSet_.count(other) == 0 && !DependencyManager::IsOpAlloc(other);
            };
            const auto& producers = tensor->GetProducers();
            const auto& consumers = tensor->GetConsumers();
            buffer.liveIn = buffer.liveIn || std::any_of(producers.begin(), producers.end(), isExternal);
            buffer.liveOut = buffer.liveOut || std::any_of(consumers.begin(), consumers.end(), isExternal);
        }

        if (trackHazards) {
            AddMemoryDependencies(op, tensor, write, predecessors);
        }
    }
    (write ? opInfo.writes : opInfo.reads).assign(ids.begin(), ids.end());
    return SUCCESS;
}

void ScoreSort::AddMemoryDependencies(Operation* op, const LogicalTensorPtr& tensor, bool write, OpSet& predecessors)
{
    // 同一个 memId 被多个 op 使用时，这里保证它们在排序后保持原来的先后顺序。
    // 例如 op1 写 T1，op2 读 T1，op3 写 T2，T1 和 T2 的 memId 相同：
    // 处理 op3 时，它之前的访问是 op1（写）和 op2（读），于是补上 op1 → op3 和 op2 → op3 两条依赖。
    // T1 和 T2 是不同的 tensor，这两条依赖在 depManager 里不一定存在。
    // 两次都是读时先后顺序不影响结果，所以读操作只与之前的写操作比较，写操作与之前的读、写操作都比较。
    // 读、写分开保存之后，一个 buffer 被大量 op 读取时，不用每次都遍历全部历史访问
    AccessHistory& history = accesses_[tensor->memoryrange.memId];
    const auto check = [&](const std::vector<Access>& priorAccesses) {
        for (const auto& prior : priorAccesses) {
            if (prior.op == op) {
                continue; // 同一个 op 内部的访问
            }
            // 同一逻辑 tensor 沿用 DependencyManager 的依赖关系，不按列表顺序补边。
            if (tensor->GetMagic() == prior.tensor->GetMagic()) {
                continue;
            }
            // 两次访问的是同一个 raw tensor 的不同区间且不重叠时，用的不是同一块内存，不加依赖；
            // 其余情况无法确定互不影响，加依赖。
            const bool comparable = tensor->tensor->rawmagic == prior.tensor->tensor->rawmagic &&
                                    tensor->GetShape().size() == prior.tensor->GetShape().size();
            if (!comparable || tensor->Overlap(prior.tensor)) {
                predecessors.insert(prior.op);
            }
        }
    };
    if (write) {
        check(history.reads);
    }
    check(history.writes);
    (write ? history.writes : history.reads).push_back({op, tensor});
}

Status ScoreSort::CollectAllocs(std::unordered_map<Operation*, size_t>& rawRank,
                                std::unordered_map<int, Operation*>& allocs) const
{
    // 同一次回插的 alloc 按它们在函数 op 列表中的先后排列。只记录需要回插的 ALLOC，
    // 位置直接取函数已有的索引，不为整个函数建立顺序表
    const auto functionOps = function_.Operations(false);
    size_t appended = functionOps.size(); // 函数列表之外的 ALLOC 排在后面，按传入的先后编号
    for (auto* op : operations) {
        if (DependencyManager::IsOpAlloc(op)) {
            if (op->GetOOperands().size() != 1 ||
                !allocs.emplace(op->GetOutputOperand(0)->memoryrange.memId, op).second) {
                APASS_LOG_WARN_F(Elements::Operation,
                                 "ScoreSort: ALLOC[%d] must have exactly one output, and its memId must be unique.",
                                 op->GetOpMagic());
                return FAILED;
            }
            const auto position = functionOps.FindOpPosition(*op);
            rawRank.emplace(op, position.second ? static_cast<size_t>(position.first) : appended++);
        }
    }
    return SUCCESS;
}

Status ScoreSort::ReinsertAlloc(std::vector<Operation*>& output)
{
    std::unordered_map<Operation*, size_t> rawRank;
    std::unordered_map<int, Operation*> allocs;
    if (CollectAllocs(rawRank, allocs) != SUCCESS) {
        return FAILED;
    }
    if (orderedOps_.size() != operations.size() - allocs.size()) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: the ordered op count does not match the input.");
        return FAILED;
    }
    // 与上面收集 ALLOC 的条件保持一致，这里不按内存类型筛选：凡是输出被用到的 ALLOC 都要在第一次使用前回插
    const auto emit = [&](const LogicalTensors& tensors) {
        for (const auto& tensor : tensors) {
            if (!tensor) {
                continue;
            }
            const auto it = allocs.find(tensor->memoryrange.memId);
            if (it != allocs.end()) {
                output.push_back(it->second);
                allocs.erase(it);
            }
        }
    };
    const auto earlier = [&](Operation* lhs, Operation* rhs) { return rawRank.at(lhs) < rawRank.at(rhs); };
    output.clear();
    output.reserve(operations.size());
    for (auto* op : orderedOps_) {
        const auto begin = output.size();
        emit(op->GetOOperands());
        emit(op->GetIOperands());
        std::stable_sort(output.begin() + begin, output.end(), earlier);
        output.push_back(op);
    }
    if (!allocs.empty() || output.size() != operations.size()) {
        APASS_LOG_WARN_F(Elements::Operation,
                         "ScoreSort: failed to reinsert ALLOC, expected=%zu, actual=%zu, unusedAllocs=%zu.",
                         operations.size(), output.size(), allocs.size());
        return FAILED;
    }
    return CheckDependencyOrder(output);
}

Status ScoreSort::CheckDependencyOrder(const std::vector<Operation*>& output)
{
    std::unordered_set<Operation*> emitted;
    for (auto* op : output) {
        for (auto* pred : state_.depManager.GetPredecessors(op)) {
            if (emitted.count(pred) == 0) {
                APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: op[%d] appears before its predecessor[%d].",
                                 op->GetOpMagic(), pred->GetOpMagic());
                return FAILED;
            }
        }
        if (!emitted.insert(op).second) {
            APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: op[%d] appears twice.", op->GetOpMagic());
            return FAILED;
        }
    }
    return SUCCESS;
}

ScoreSort::OpList ScoreSort::TopologicalOrder() const
{
    std::unordered_map<Operation*, size_t> pending;
    OpList order;
    for (const auto& entry : predecessors_) {
        pending[entry.first] = entry.second.size();
        if (entry.second.empty()) {
            order.push_back(entry.first);
        }
    }
    for (size_t i = 0; i < order.size(); ++i) {
        for (auto* successor : successors_.at(order[i])) {
            if (--pending.at(successor) == 0) {
                order.push_back(successor);
            }
        }
    }
    return order;
}

Operation* ScoreSort::FindRoot(ClusterBuild& build, Operation* op)
{
    auto& parent = build.parent;
    while (parent.at(op) != op) {
        parent[op] = parent.at(parent.at(op)); // 查找过程中缩短路径，加快后续查找
        op = parent.at(op);
    }
    return op;
}

bool ScoreSort::HasAncestor(const ClusterBuild& build, Operation* op, Operation* ancestor)
{
    const size_t column = build.opIndex.at(ancestor);
    const std::vector<uint64_t>& row = build.ancestors[build.opIndex.at(op)];
    return (row[column / BITS_PER_WORD] & (uint64_t{1} << (column % BITS_PER_WORD))) != 0;
}

Status ScoreSort::GroupBranches(ClusterBuild& build) const
{
    build.topo = TopologicalOrder();
    if (build.topo.size() != ops_.size()) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: dependency graph has a cycle, ordered %zu of %zu ops.",
                         build.topo.size(), ops_.size());
        return FAILED;
    }
    // 并查集：有依赖或共享 buffer 的 op 归入同一分支
    for (const auto& entry : ops_) {
        build.parent[entry.first] = entry.first;
        build.opIndex.emplace(entry.first, build.opIndex.size());
    }
    // 祖先关系用位图保存，每个 op 一行，第 j 位为 1 表示 opIndex 中下标为 j 的 op 是它的祖先。
    // 按拓扑序由前驱的行按位或得到，比给每个 op 保存一份祖先列表省空间。
    const size_t words = (ops_.size() + BITS_PER_WORD - 1) / BITS_PER_WORD;
    build.ancestors.assign(ops_.size(), std::vector<uint64_t>(words, 0));
    std::unordered_map<int, Operation*> firstAccess; // buffer -> 拓扑序上第一个访问它的 op
    for (auto* op : build.topo) {
        std::vector<uint64_t>& row = build.ancestors[build.opIndex.at(op)];
        for (auto* pred : predecessors_.at(op)) {
            build.parent[FindRoot(build, op)] = FindRoot(build, pred);
            const std::vector<uint64_t>& predRow = build.ancestors[build.opIndex.at(pred)];
            for (size_t w = 0; w < words; ++w) {
                row[w] |= predRow[w];
            }
            const size_t column = build.opIndex.at(pred);
            row[column / BITS_PER_WORD] |= uint64_t{1} << (column % BITS_PER_WORD);
        }
        for (int memId : ops_.at(op).touched) {
            if (firstAccess.count(memId) == 0) {
                firstAccess[memId] = op;
            }
            build.parent[FindRoot(build, op)] = FindRoot(build, firstAccess.at(memId));
        }
    }
    return SUCCESS;
}

void ScoreSort::ComputeDepth(const OpList& topo)
{
    // 按拓扑序的逆序处理，轮到一个 op 时它的后继都已经算好
    for (auto op = topo.rbegin(); op != topo.rend(); ++op) {
        for (auto* successor : successors_.at(*op)) {
            ops_.at(*op).depth = std::max(ops_.at(*op).depth, 1 + ops_.at(successor).depth);
        }
        maxDepth_ = std::max(maxDepth_, ops_.at(*op).depth);
    }
    for (auto& entry : ops_) {
        for (size_t level = 0; level < parameters_.bands.size(); ++level) {
            entry.second.depthScores[level] = parameters_.bands[level].weights[0] * entry.second.depth / maxDepth_;
        }
    }
}

// 判断 op 能否与它的后继 successor 合并成一个簇：
// 后继只读 op 唯一写出的 buffer，并且两者之间夹不下其他 op
bool ScoreSort::CanMerge(Operation* op, Operation* successor, const ClusterBuild& build) const
{
    if (ops_.at(successor).reads != ops_.at(op).writes) {
        return false; // 后继读的不只是 op 写出的这一个 buffer
    }
    const OpList& predecessors = predecessors_.at(successor);
    const bool predecessorsSettled = std::all_of(predecessors.begin(), predecessors.end(), [&](Operation* pred) {
        return pred == op || HasAncestor(build, op, pred);
    });
    if (!predecessorsSettled) {
        return false; // 有其他 op 必须排在 op 和 successor 之间
    }
    const OpList& ownSuccessors = successors_.at(op);
    // 返回 false 表示 op 之后还有别的 op 需要先于 successor 执行
    return std::all_of(ownSuccessors.begin(), ownSuccessors.end(),
                       [&](Operation* other) { return other == successor || HasAncestor(build, other, successor); });
}

void ScoreSort::FindMerges(ClusterBuild& build) const
{
    for (auto* op : build.topo) {
        if (ops_.at(op).writes.size() != 1) {
            continue; // 合并要求 op 恰好写一个 buffer
        }
        for (auto* successor : successors_.at(op)) {
            if (CanMerge(op, successor, build)) {
                build.next[op] = successor;
                build.merged.insert(successor);
                break;
            }
        }
    }
}

void ScoreSort::CreateClusters(ClusterBuild& build)
{
    // 簇头按 op magic 升序，簇的编号即此后遍历和平票取先的顺序
    for (const auto& entry : ops_) {
        Operation* head = entry.first;
        if (build.merged.count(head) != 0) {
            continue;
        }
        Cluster cluster;
        cluster.id = static_cast<int>(clusters_.size());
        cluster.branch = FindRoot(build, head);
        for (Operation* op = head; op != nullptr;) {
            build.owner[op] = cluster.id;
            cluster.ops.push_back(op);
            const auto found = build.next.find(op);
            op = found == build.next.end() ? nullptr : found->second;
        }
        // 试算时只保存和恢复这些 buffer，所以取簇内所有 op 读写过的 buffer 的并集
        std::set<int> touched;
        for (auto* op : cluster.ops) {
            const MemIds& ids = ops_.at(op).touched;
            touched.insert(ids.begin(), ids.end());
        }
        cluster.touchedBuffers.assign(touched.begin(), touched.end());
        clusters_.push_back(std::move(cluster));
    }
}

void ScoreSort::CollectClusterDependencies(size_t clusterId, const ClusterBuild& build)
{
    std::set<int> deps; // 前驱簇的编号，升序去重
    for (auto* op : clusters_[clusterId].ops) {
        for (auto* pred : predecessors_.at(op)) {
            if (build.owner.at(pred) != static_cast<int>(clusterId)) {
                deps.insert(build.owner.at(pred));
            }
        }
    }
    clusters_[clusterId].predecessors.assign(deps.begin(), deps.end());
    for (int pred : deps) {
        clusterSuccs_[static_cast<size_t>(pred)].push_back(static_cast<int>(clusterId));
    }
}

Status ScoreSort::CheckClusterTopology()
{
    // 簇图由无环的 op 图归并而来，必然无环，这里只做校验
    std::vector<size_t> pending(clusters_.size());
    std::vector<int> queue;
    for (size_t c = 0; c < clusters_.size(); ++c) {
        pending[c] = clusters_[c].predecessors.size();
        if (pending[c] == 0) {
            queue.push_back(static_cast<int>(c));
        }
    }
    for (size_t i = 0; i < queue.size(); ++i) {
        for (int successor : clusterSuccs_[static_cast<size_t>(queue[i])]) {
            if (--pending[static_cast<size_t>(successor)] == 0) {
                queue.push_back(successor);
            }
        }
    }
    if (queue.size() != clusters_.size()) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: cluster graph has a cycle, ordered %zu of %zu clusters.",
                         queue.size(), clusters_.size());
        return FAILED;
    }
    return SUCCESS;
}

Status ScoreSort::LinkClusters(const ClusterBuild& build)
{
    // 汇总 op 之间的依赖，得到簇之间的依赖
    clusterSuccs_.assign(clusters_.size(), {});
    for (size_t c = 0; c < clusters_.size(); ++c) {
        CollectClusterDependencies(c, build);
    }
    return CheckClusterTopology();
}

Status ScoreSort::BuildClusters()
{
    ClusterBuild build;
    if (GroupBranches(build) != SUCCESS) {
        return FAILED;
    }
    ComputeDepth(build.topo);
    FindMerges(build);
    CreateClusters(build);
    return LinkClusters(build);
}

ScoreSort::State ScoreSort::InitialState() const
{
    State state;
    for (const auto& entry : buffers_) {
        const Buffer& buffer = entry.second;
        BufferState& runtime = state.buffers[entry.first];
        runtime.remaining = buffer.accesses;
        runtime.unread = buffer.readers;
        if (buffer.accesses != 0 && buffer.liveIn) {
            runtime.live = true;
            state.resident += buffer.bytes;
        }
    }
    for (const auto& entry : ops_) {
        state.unfinishedPreds[entry.first] = predecessors_.at(entry.first).size();
    }
    return state;
}

void ScoreSort::Advance(Operation* op, const OpInfo& info, Bytes peak, State& state) const
{
    // 输出先分配、输入后释放：先把新写出的 buffer 计入驻留，再释放末次访问的 buffer
    state.resident = peak;
    for (int memId : info.writes) {
        state.buffers.at(memId).live = true;
    }
    for (int memId : info.reads) {
        --state.buffers.at(memId).unread;
    }
    for (int memId : info.touched) {
        BufferState& buffer = state.buffers.at(memId);
        if (--buffer.remaining == 0 && !buffers_.at(memId).liveOut) {
            buffer.live = false;
            state.resident -= buffers_.at(memId).bytes;
        }
    }
    state.done.insert(op);
    for (auto* successor : successors_.at(op)) {
        --state.unfinishedPreds.at(successor);
    }
}

void ScoreSort::ResetCandidates()
{
    // 前驱簇已全部排入的簇记为 ready。每步只在 ready 的簇里选，不再扫描全部簇。
    ready_.clear();
    readyByBranch_.clear();
    pendingPreds_.resize(clusters_.size());
    for (size_t c = 0; c < clusters_.size(); ++c) {
        pendingPreds_[c] = clusters_[c].predecessors.size();
        if (pendingPreds_[c] == 0) {
            AddReady(static_cast<int>(c));
        }
    }
    branchLeft_.clear();
    for (const auto& cluster : clusters_) {
        ++branchLeft_[cluster.branch];
    }
    activeBranch_ = nullptr;
}

void ScoreSort::AddReady(int cluster)
{
    ready_.insert(cluster);
    readyByBranch_[clusters_[static_cast<size_t>(cluster)].branch].insert(cluster);
}

bool ScoreSort::SelectCluster(Trial& best, int& winner)
{
    // 没有锁定的分支时，候选是全部 ready 簇；否则只有该分支的 ready 簇。两者都按簇编号升序。
    const std::set<int>* candidates = &ready_;
    if (activeBranch_ != nullptr) {
        const auto found = readyByBranch_.find(activeBranch_);
        candidates = found != readyByBranch_.end() ? &found->second : nullptr;
    }
    if (candidates == nullptr) {
        return false;
    }
    bool hasBest = false;
    double bestScore = 0;
    for (int c : *candidates) {
        Trial trial;
        if (!Evaluate(clusters_[static_cast<size_t>(c)], schedState_, trial)) {
            continue;
        }
        // 得分完全相同时取先遍历到的簇，也就是编号较小的
        if (!hasBest || trial.score > bestScore) {
            hasBest = true;
            bestScore = trial.score;
            winner = c;
            best = trial;
        }
    }
    return hasBest;
}

void ScoreSort::CommitCluster(int winner, const Trial& best)
{
    const Cluster& cluster = clusters_[static_cast<size_t>(winner)];
    // 胜出的簇只推进状态，不重新打分。它的峰值和超额在试算时已经得到。
    ApplyCluster(cluster, schedState_);
    peak_ = std::max(peak_, best.peak);
    excess_ += best.excess;
    orderedOps_.insert(orderedOps_.end(), cluster.ops.begin(), cluster.ops.end());
    ready_.erase(winner);
    readyByBranch_.at(cluster.branch).erase(winner);
    for (int successor : clusterSuccs_[static_cast<size_t>(winner)]) {
        if (--pendingPreds_[static_cast<size_t>(successor)] == 0) {
            AddReady(successor);
        }
    }
    // 一个分支一旦开始，必须做完它的全部簇才能切换到其他分支
    if (--branchLeft_.at(cluster.branch) == 0) {
        activeBranch_ = nullptr;
    } else {
        activeBranch_ = cluster.branch;
    }
}

Status ScoreSort::RunSchedule()
{
    schedState_ = InitialState();
    peak_ = schedState_.resident;
    excess_ = 0;
    orderedOps_.clear();
    orderedOps_.reserve(ops_.size());
    ResetCandidates();
    APASS_LOG_INFO_F(Elements::Operation,
                     "ScoreSort: function=%s, taskLocal=%d, ops=%zu, buffers=%zu, clusters=%zu, branches=%zu, "
                     "UB capacity=%lld B.",
                     function_.GetRawName().c_str(), taskLocal_ ? 1 : 0, ops_.size(), buffers_.size(), clusters_.size(),
                     branchLeft_.size(), static_cast<long long>(capacity_));
    for (size_t step = 0; step < clusters_.size(); ++step) {
        Trial best;
        int winner = -1;
        if (!SelectCluster(best, winner)) {
            APASS_LOG_WARN_F(Elements::Operation,
                             "ScoreSort: no runnable cluster at step[%zu/%zu], activeBranch=%d, ready=%zu, "
                             "resident=%lld B.",
                             step, clusters_.size(), activeBranch_ != nullptr ? activeBranch_->GetOpMagic() : -1,
                             ready_.size(), static_cast<long long>(schedState_.resident));
            return FAILED;
        }
        APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: step[%zu] selected cluster[%d].", step, winner);
        CommitCluster(winner, best);
    }
    if (taskLocal_ && (schedState_.resident != 0 || std::any_of(schedState_.buffers.begin(), schedState_.buffers.end(),
                                                                [](const auto& entry) { return entry.second.live; }))) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: task-local schedule ends with %lld B of UB still resident.",
                         static_cast<long long>(schedState_.resident));
        return FAILED;
    }
    return SUCCESS;
}

Status ScoreSort::SimulateMemory(const OpList& order, Bytes& peak, Bytes& excess) const
{
    if (order.size() != ops_.size()) {
        APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: cannot simulate an order of %zu ops, expected %zu.",
                          order.size(), ops_.size());
        return FAILED;
    }
    State state = InitialState();
    peak = state.resident;
    excess = 0;
    for (auto* current : order) {
        const auto found = ops_.find(current);
        if (found == ops_.end()) {
            APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: cannot simulate the order, op[%d] is not modeled.",
                              current->GetOpMagic());
            return FAILED;
        }
        const OpInfo& info = found->second;
        if (state.done.count(current) != 0) {
            APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: cannot simulate the order, op[%d] appears twice.",
                              current->GetOpMagic());
            return FAILED;
        }
        for (int memId : info.reads) {
            if (!state.buffers.at(memId).live) {
                APASS_LOG_DEBUG_F(Elements::Operation,
                                  "ScoreSort: cannot simulate the order, op[%d] reads buffer[%d] before it is "
                                  "resident.",
                                  current->GetOpMagic(), memId);
                return FAILED;
            }
        }
        const Bytes opPeak = state.resident + AllocatedBytes(info, state);
        peak = std::max(peak, opPeak);
        excess += std::max<Bytes>(opPeak - capacity_, 0);
        Advance(current, info, opPeak, state);
    }
    return SUCCESS;
}

void ScoreSort::DumpClusters() const
{
    for (size_t i = 0; i < clusters_.size(); ++i) {
        const Cluster& cluster = clusters_[i];
        // 拼接字符串的函数只作为日志宏的参数出现，DEBUG 关闭时不会被调用
        APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: branch[%d] cluster[%d] preds=[%s] succs=[%s] ops=[%s].",
                          cluster.branch->GetOpMagic(), cluster.id, JoinIds(cluster.predecessors).c_str(),
                          JoinIds(clusterSuccs_[i]).c_str(), DescribeOps(cluster.ops).c_str());
    }
}

void ScoreSort::DumpOrder(const char* algorithm, const OpList& order) const
{
    APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: final order, algorithm=%s, ops=%zu.", algorithm, order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        APASS_LOG_DEBUG_F(Elements::Operation, "ScoreSort: order[%zu] op[%d] %s.", i, order[i]->GetOpMagic(),
                          order[i]->GetOpcodeStr().c_str());
    }
}

Status ScoreSort::BuildScoreOrder(std::vector<Operation*>& output)
{
    const OpList normal = GetOrdinaryOps(operations);
    // 遍历一次整个函数，完成两项判断。函数里含非 vec 算子，说明是 mix 函数。mix 函数里交给 Score 排序的
    // 只有切分出来的 AIV task，所以按 task 做局部计账：跨 task 共享的 buffer 在本 task 最后一次访问后不再计入，
    // 纯 vec 函数按整张图记账。是否有算子需要 SIMT 也按整个函数判断，与后调度一致
    bool taskLocal = false;
    bool requiresSimt = false;
    const std::string simtAttr = OP_ATTR_PREFIX + "requires_simt";
    for (auto& op : function_.Operations(false)) {
        taskLocal = taskLocal || !IsVecOp(&op);
        requiresSimt = requiresSimt || (op.HasAttribute(simtAttr) && op.GetBoolAttribute(simtAttr));
    }
    if (BuildModel(normal, taskLocal, requiresSimt) != SUCCESS) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: failed to model UB memory, falling back to PriorDFS.");
        return FAILED;
    }
    if (BuildClusters() != SUCCESS) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: failed to build clusters, falling back to PriorDFS.");
        return FAILED;
    }
    DumpClusters();
    if (RunSchedule() != SUCCESS) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: failed to schedule clusters, falling back to PriorDFS.");
        return FAILED;
    }
    if (ReinsertAlloc(output) != SUCCESS) {
        APASS_LOG_WARN_F(Elements::Operation, "ScoreSort: failed to reinsert ALLOCs, falling back to PriorDFS.");
        return FAILED;
    }
    return SUCCESS;
}

Status ScoreSort::SortByPriorDFS()
{
    PriorDFSSort prior(operations, function_);
    OptimizeSort& sorter = prior; // 通过基类访问，才能使用基类的受保护成员和私有虚函数
    LOG_SCOPE_BEGIN(tSortOps, Elements::Function, "ScoreSortPriorDFS");
    if (sorter.state_.Init(prior.operations) != SUCCESS) {
        LOG_SCOPE_END(tSortOps);
        APASS_LOG_ERROR_F(Elements::Operation, "ScoreSort: failed to initialize PriorDFS for %zu ops.",
                          prior.operations.size());
        return FAILED;
    }
    if (!prior.operations.empty() && sorter.DoSortOps() != SUCCESS) {
        LOG_SCOPE_END(tSortOps);
        APASS_LOG_ERROR_F(Elements::Operation, "ScoreSort: PriorDFS failed to produce a valid order.");
        return FAILED;
    }
    LOG_SCOPE_END(tSortOps);
    operations = prior.operations;
    return SUCCESS;
}

Status ScoreSort::DoSortOps()
{
    // Score 的模型只统计 UB。列表里含有非 vec 算子时模型不准确，直接使用 PriorDFS。
    if (!std::all_of(operations.begin(), operations.end(), IsVecOp)) {
        const size_t nonVec = std::count_if(operations.begin(), operations.end(),
                                            [](Operation* op) { return !IsVecOp(op); });
        APASS_LOG_INFO_F(Elements::Operation, "ScoreSort: %zu of %zu ops are not vec ops, use PriorDFS for this list.",
                         nonVec, operations.size());
        const Status status = SortByPriorDFS();
        if (status == SUCCESS) {
            DumpOrder("PriorDFS", operations);
        }
        return status;
    }
    // Score 的任何失败都不让排序失败：打日志后仍然使用 PriorDFS 的结果
    std::vector<Operation*> scoreOrder;
    const bool hasScore = BuildScoreOrder(scoreOrder) == SUCCESS;

    // Score 尚未改动 operations，PriorDFS 从同一个传入列表出发
    const Status status = SortByPriorDFS();
    if (status != SUCCESS) {
        return status;
    }
    const char* algorithm = "PriorDFS";
    if (hasScore) {
        Bytes priorPeak = 0;
        Bytes priorExcess = 0;
        if (SimulateMemory(GetOrdinaryOps(operations), priorPeak, priorExcess) != SUCCESS) {
            APASS_LOG_WARN_F(Elements::Operation,
                             "ScoreSort: failed to simulate the PriorDFS order, keep the PriorDFS order.");
        } else {
            // 只用累计超额比较。峰值仅供观察，不参与选择。Score 的峰值和超额在排序过程中已经得到
            const bool useScore = excess_ <= priorExcess;
            APASS_LOG_INFO_F(Elements::Operation,
                             "ScoreSort: UB capacity=%lld B, Score peak=%lld B, excess=%lld B, "
                             "PriorDFS peak=%lld B, excess=%lld B, selected=%s.",
                             static_cast<long long>(capacity_), static_cast<long long>(peak_),
                             static_cast<long long>(excess_), static_cast<long long>(priorPeak),
                             static_cast<long long>(priorExcess), useScore ? "Score" : "PriorDFS");
            if (useScore) {
                operations.swap(scoreOrder);
                algorithm = "Score";
            }
        }
    }
    DumpOrder(algorithm, operations);
    return SUCCESS;
}

} // namespace npu::tile_fwk
