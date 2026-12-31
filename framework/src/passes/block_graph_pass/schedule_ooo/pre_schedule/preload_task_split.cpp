/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "preload_task_split.h"

#include "task_splitter.h"

#include <algorithm>
#include <map>
#include <tuple>

#include "passes/pass_log/pass_log.h"

#include "passes/block_graph_pass/schedule_ooo/common/dep_manager.h"
#include "passes/pass_utils/reschedule_utils.h"

#ifndef MODULE_NAME
#define MODULE_NAME "CoreAssign"
#endif

namespace npu::tile_fwk {
namespace {

enum class Compute { OTHER, CUBE, VECTOR };

struct Anchor {
    int64_t unrollBand;
    Compute compute;
};

// 筛选计算候选；搬运和视图只参与依赖遍历，不充当阶段锚点。
Compute Classify(const Operation* op, ScheduleCoreType core)
{
    if (IsSkipOp(*op)) {
        return Compute::OTHER;
    }
    auto& manager = OpcodeManager::Inst();
    const auto opcode = op->GetOpcode();
    const auto& config = manager.GetTileOpCfg(opcode);
    if (core == ScheduleCoreType::AIC) {
        return RescheduleUtils::GetOpPipeType(op) == PipeType::PIPE_M ? Compute::CUBE : Compute::OTHER;
    }
    const auto kind = manager.GetOpCalcType(opcode);
    if (config.pipeIdStart_ == PipeType::PIPE_V && RescheduleUtils::GetOpPipeType(op) == PipeType::PIPE_V &&
        kind != OpCalcType::MOVE_IN && kind != OpCalcType::MOVE_LOCAL && kind != OpCalcType::MOVE_OUT) {
        return Compute::VECTOR;
    }
    return Compute::OTHER;
}

// 读取原始展开标签，不为缺标签的算子补写轮号。
std::vector<Anchor> BuildAnchors(const std::vector<Operation*>& ops, const std::vector<ScheduleCoreType>& cores)
{
    std::vector<Anchor> anchors;
    anchors.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto key = OpAttributeKey::unrollBranchId;
        const auto unrollBand = ops[i]->HasAttribute(key) ? ops[i]->GetIntAttribute(key) : -1;
        anchors.push_back({unrollBand, Classify(ops[i], cores[i])});
    }
    return anchors;
}

// 从阶段内的计算依赖投影分支，跨搬运连通、不跨出同一阶段。
void AssignStage(PreloadSplitPlan& plan, PreloadSplitGroup group, const std::vector<int>& ops, PipelineStageKind kind,
                 const PreloadOpAdjacency& outputs)
{
    std::map<int, std::vector<int>> links;
    for (int id : ops) {
        links.try_emplace(id);
    }
    const bool vectorStage = kind == PipelineStageKind::VECTOR;
    for (int id : ops) {
        auto& edges = links[id];
        if (!vectorStage) {
            edges = ops;
            break;
        }
        for (int next : outputs[id]) {
            if (links.count(next) != 0) {
                edges.push_back(next);
                links[next].push_back(id);
            }
        }
    }
    for (int id : ops) {
        if (plan.opGroups[id] >= 0) {
            continue;
        }
        const int groupId = static_cast<int>(plan.groups.size());
        plan.groups.push_back(group);
        std::vector<int> stack{id};
        plan.opGroups[id] = groupId;
        while (!stack.empty()) {
            const int member = stack.back();
            stack.pop_back();
            for (int next : links[member]) {
                if (plan.opGroups[next] < 0) {
                    plan.opGroups[next] = groupId;
                    stack.push_back(next);
                }
            }
        }
    }
}

// 收集有标签的计算副本；缺标签的 Cube 会让轮次不再可证实。
std::map<int64_t, std::vector<int>> CollectRounds(const std::vector<Anchor>& anchors)
{
    std::map<int64_t, std::vector<int>> rounds;
    for (size_t i = 0; i < anchors.size(); ++i) {
        if (anchors[i].compute == Compute::CUBE && anchors[i].unrollBand < 0) {
            return {};
        }
        if (anchors[i].compute != Compute::OTHER && anchors[i].unrollBand >= 0) {
            rounds[anchors[i].unrollBand].push_back(static_cast<int>(i));
        }
    }
    return rounds;
}

// 搬运归属只用于聚类和就绪队列排序，不增加计算节点或跨核依赖。
struct TransferPaths {
    const std::vector<Operation*>& ops;
    const std::vector<Anchor>& anchors;
    const PreloadOpAdjacency& inputs;
    const std::vector<ScheduleCoreType>& cores;
    PreloadOpAdjacency outputs;
    std::map<int, int> owners;

    // 已知标签约束轮次，缺标签的搬运沿真实依赖归属。
    bool CanBind(int move, int owner) const
    {
        const auto unrollBand = anchors[move].unrollBand;
        return cores[move] == cores[owner] && anchors[owner].unrollBand >= 0 &&
               (unrollBand < 0 || unrollBand == anchors[owner].unrollBand);
    }

    // 整条私有路径校验通过后再合并。
    void BindPath(const std::vector<int>& path, int owner)
    {
        for (int id : path) {
            const auto existing = owners.find(id);
            if (!CanBind(id, owner) || (existing != owners.end() && existing->second != owner)) {
                return;
            }
        }
        for (int id : path) {
            Bind(id, owner);
        }
    }

    // 同一搬运被不同计算节点认领时，交给原有共享输入逻辑。
    void Bind(int move, int owner)
    {
        if (!CanBind(move, owner)) {
            return;
        }
        auto [it, inserted] = owners.emplace(move, owner);
        if (!inserted && it->second != owner) {
            it->second = -1;
        }
    }

    // 只沿单一数据来源回溯，跳过分配节点，遇到歧义立即结束。
    int DataSource(int id) const
    {
        int source = -1;
        for (int pred : inputs[id]) {
            if (IsAllocOpCode(ops[pred]->GetOpcode())) {
                continue;
            }
            if (source >= 0) {
                return -1;
            }
            source = pred;
        }
        return source;
    }

    // 收集写回及其前置布局转换，到同轮的第一个计算生产者为止。
    void BindWriteback(int move, int consumer, Compute producer)
    {
        std::vector<int> path{move};
        std::unordered_set<int> seen{move};
        for (int id = DataSource(move); id >= 0 && seen.insert(id).second; id = DataSource(id)) {
            if (anchors[id].compute != Compute::OTHER) {
                if (anchors[id].compute == producer && anchors[id].unrollBand == anchors[consumer].unrollBand) {
                    for (int step : path) {
                        Bind(step, id);
                    }
                }
                return;
            }
            if (IsSkipOp(*ops[id])) {
                continue;
            }
            if (producer != Compute::VECTOR || !IsUbConversion(id)) {
                return;
            }
            path.push_back(id);
        }
    }

    // 只收集向 L1 写回路径上的 UB 内部转换。
    bool IsUbConversion(int id) const
    {
        const auto& in = ops[id]->GetIOperands();
        const auto& out = ops[id]->GetOOperands();
        return in.size() == 1 && out.size() == 1 && in.front()->GetMemoryTypeOriginal() == MemoryType::MEM_UB &&
               out.front()->GetMemoryTypeOriginal() == MemoryType::MEM_UB &&
               OpcodeManager::Inst().GetOpCalcType(ops[id]->GetOpcode()) == OpCalcType::MOVE_LOCAL;
    }

    // 按存储位置判断方向，私有操作数跟随消费端，跨核写回跟随生产端。
    void Visit(int id, int consumer)
    {
        const auto& in = ops[id]->GetIOperands();
        const auto& out = ops[id]->GetOOperands();
        if (in.empty() || out.empty() || IsSkipOp(*ops[id])) {
            return;
        }
        const auto src = in.front()->GetMemoryTypeOriginal();
        const auto dst = out.front()->GetMemoryTypeOriginal();
        if (anchors[consumer].compute == Compute::CUBE) {
            if (src == MemoryType::MEM_L1 &&
                (dst == MemoryType::MEM_L0A || dst == MemoryType::MEM_L0B || dst == MemoryType::MEM_BT)) {
                Bind(id, consumer);
            } else if (src == MemoryType::MEM_UB && dst == MemoryType::MEM_L1) {
                BindWriteback(id, consumer, Compute::VECTOR);
            }
        } else if (src == MemoryType::MEM_L0C && dst == MemoryType::MEM_UB) {
            BindWriteback(id, consumer, Compute::CUBE);
        }
    }
    // 搬运可能标为 OTHER，使用硬件管线识别；分配和计算均排除。
    bool IsUnaryTransfer(int id) const
    {
        const auto& op = *ops[id];
        const auto opcode = op.GetOpcode();
        if (anchors[id].compute != Compute::OTHER || IsAllocOpCode(opcode) || op.GetIOperands().size() != 1 ||
            op.GetOOperands().size() != 1) {
            return false;
        }
        const auto& manager = OpcodeManager::Inst();
        const auto kind = manager.GetOpCalcType(opcode);
        const auto pipe = manager.GetTileOpCfg(opcode).pipeIdStart_;
        return IsSkipOp(op) || kind == OpCalcType::MOVE_IN || kind == OpCalcType::MOVE_LOCAL ||
               kind == OpCalcType::MOVE_OUT || pipe == PipeType::PIPE_MTE2 || pipe == PipeType::PIPE_MTE3;
    }

    // 确认 L1 备料只服务一个 Cube，拒绝共享、跨核及轮次冲突。
    void BindPrivateL1(int input)
    {
        if (cores[input] != ScheduleCoreType::AIC || !IsUnaryTransfer(input) ||
            ops[input]->GetOOperands().front()->GetMemoryTypeOriginal() != MemoryType::MEM_L1) {
            return;
        }
        const auto source = ops[input]->GetIOperands().front()->GetMemoryTypeOriginal();
        if (source != MemoryType::MEM_DEVICE_DDR) {
            return;
        }
        std::vector<int> path{input};
        std::unordered_set<int> seen{input};
        int id = input;
        while (outputs[id].size() == 1) {
            id = *outputs[id].begin();
            if (cores[id] != cores[input] || !seen.insert(id).second) {
                return;
            }
            if (anchors[id].compute == Compute::CUBE) {
                BindPath(path, id);
                return;
            }
            if (!IsUnaryTransfer(id) ||
                ops[id]->GetIOperands().front()->GetMemoryTypeOriginal() != MemoryType::MEM_L1) {
                return;
            }
            const auto dest = ops[id]->GetOOperands().front()->GetMemoryTypeOriginal();
            if (dest != MemoryType::MEM_L1 && dest != MemoryType::MEM_L0A && dest != MemoryType::MEM_L0B &&
                dest != MemoryType::MEM_BT) {
                return;
            }
            path.push_back(id);
        }
    }

    // 从输出回溯无分叉搬运链，归入同核的唯一计算生产者。
    void BindOutputChain(int tail)
    {
        if (!outputs[tail].empty() || !IsUnaryTransfer(tail) ||
            ops[tail]->GetOOperands().front()->GetMemoryTypeOriginal() != MemoryType::MEM_DEVICE_DDR) {
            return;
        }
        std::vector<int> path{tail};
        std::unordered_set<int> seen{tail};
        for (int id = DataSource(tail); id >= 0 && seen.insert(id).second; id = DataSource(id)) {
            if (cores[id] != cores[tail]) {
                return;
            }
            if (anchors[id].compute != Compute::OTHER) {
                BindPath(path, id);
                return;
            }
            if (!IsUnaryTransfer(id) || outputs[id].size() != 1) {
                return;
            }
            path.push_back(id);
        }
    }
};

// 沿原图读取计算节点间的直接依赖，搬运和视图保留在原图。
PreloadOpAdjacency ProjectStageInputs(const std::vector<Operation*>& ops, const std::vector<Anchor>& anchors,
                                      const PreloadOpAdjacency& inputs, TransferPaths& paths)
{
    PreloadOpAdjacency projected(ops.size());
    std::vector<size_t> visited(ops.size(), ops.size());
    std::vector<bool> transit;
    for (const auto* op : ops) {
        const auto kind = OpcodeManager::Inst().GetOpCalcType(op->GetOpcode());
        transit.push_back(IsSkipOp(*op) || kind == OpCalcType::MOVE_IN || kind == OpCalcType::MOVE_OUT ||
                          kind == OpCalcType::MOVE_LOCAL);
    }
    for (size_t id = 0; id < ops.size(); ++id) {
        if (anchors[id].compute == Compute::OTHER || anchors[id].unrollBand < 0) {
            continue;
        }
        std::vector<int> pending(inputs[id].begin(), inputs[id].end());
        while (!pending.empty()) {
            const int src = pending.back();
            pending.pop_back();
            if (visited[src] == id) {
                continue;
            }
            visited[src] = id;
            if (anchors[src].compute != Compute::OTHER) {
                projected[id].insert(src);
            } else if (transit[src]) {
                paths.Visit(src, static_cast<int>(id));
                pending.insert(pending.end(), inputs[src].begin(), inputs[src].end());
            }
        }
    }
    return projected;
}

// 在同轮依赖上计算经过的资源切换次数。
std::vector<int> RankStageAnchors(const std::vector<int>& ids, const std::vector<Anchor>& anchors,
                                  const PreloadOpAdjacency& inputs, PreloadOpAdjacency& outputs,
                                  std::vector<int>& ranks)
{
    std::vector<int> pending(anchors.size());
    std::vector<int> order;
    for (int id : ids) {
        for (int src : inputs[id]) {
            if (anchors[src].unrollBand == anchors[id].unrollBand) {
                outputs[src].insert(id);
                ++pending[id];
            }
        }
        if (pending[id] == 0) {
            order.push_back(id);
        }
    }
    for (size_t index = 0; index < order.size(); ++index) {
        const int src = order[index];
        for (int dst : outputs[src]) {
            const int turn = anchors[src].compute != anchors[dst].compute;
            ranks[dst] = std::max(ranks[dst], ranks[src] + turn);
            if (--pending[dst] == 0) {
                order.push_back(dst);
            }
        }
    }
    return order;
}

using StageKey = std::tuple<int, Compute, std::set<int>>;

// 用异类消费者的位置区分处于同一深度的独立输入。
std::map<StageKey, std::vector<int>> GroupStageCandidates(const std::vector<int>& order,
                                                          const std::vector<Anchor>& anchors,
                                                          const PreloadOpAdjacency& outputs,
                                                          const std::vector<int>& ranks)
{
    std::map<StageKey, std::vector<int>> stages;
    PreloadOpAdjacency consumers(anchors.size());
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const int id = *it;
        for (int dst : outputs[id]) {
            if (anchors[id].compute == anchors[dst].compute) {
                consumers[id].insert(consumers[dst].begin(), consumers[dst].end());
            } else {
                consumers[id].insert(ranks[dst]);
            }
        }
        stages[{ranks[id], anchors[id].compute, consumers[id]}].push_back(id);
    }
    return stages;
}

// 建立数据消费者索引，再统一处理计算输入与输出侧的搬运归属。
void BindPrivateTransfers(TransferPaths& paths)
{
    paths.outputs.resize(paths.ops.size());
    for (size_t id = 0; id < paths.inputs.size(); ++id) {
        if (IsAllocOpCode(paths.ops[id]->GetOpcode())) {
            continue;
        }
        for (int src : paths.inputs[id]) {
            paths.outputs[src].insert(static_cast<int>(id));
        }
    }
    for (size_t id = 0; id < paths.ops.size(); ++id) {
        paths.BindPrivateL1(static_cast<int>(id));
        paths.BindOutputChain(static_cast<int>(id));
    }
}

using StageIndex = std::map<std::pair<int, Compute>, size_t>;

// 将本轮的阶段候选注册到跨轮布局，并记录阶段内的计算分支。
void AppendPipelineRound(PreloadSplitPlan& plan, int64_t unrollBand,
                         const std::map<StageKey, std::vector<int>>& candidates, const PreloadOpAdjacency& outputs,
                         const std::vector<Operation*>& ops, StageIndex& templateStages)
{
    auto& layout = plan.layout;
    PreloadPipelineRound round{unrollBand, {}};
    for (const auto& [key, members] : candidates) {
        const auto depth = std::get<0>(key);
        const auto compute = std::get<1>(key);
        const auto kind = compute == Compute::CUBE ? PipelineStageKind::CUBE : PipelineStageKind::VECTOR;
        const auto [it, inserted] = templateStages.emplace(std::make_pair(depth, compute), layout.stages.size());
        if (inserted) {
            layout.stages.push_back({kind, depth});
            for (auto& previous : layout.rounds) {
                previous.taskIds.resize(layout.stages.size());
            }
        }
        AssignStage(plan, {layout.rounds.size(), it->second}, members, kind, outputs);
        for (int id : members) {
            layout.computeAnchors.insert(ops[id]);
        }
    }
    round.taskIds.resize(layout.stages.size());
    layout.rounds.push_back(std::move(round));
}

} // namespace

// 根据动态阶段候选建立流水布局，不要求固定四阶段。
std::optional<PreloadSplitPlan> MatchPipelineTaskSplit(const std::vector<Operation*>& ops,
                                                       const std::vector<ScheduleCoreType>& cores,
                                                       const PreloadOpAdjacency& inputs)
{
    const auto anchors = BuildAnchors(ops, cores);
    const auto rounds = CollectRounds(anchors);
    if (rounds.size() < 2) {
        return std::nullopt;
    }
    TransferPaths paths{ops, anchors, inputs, cores, {}, {}};
    const auto projected = ProjectStageInputs(ops, anchors, inputs, paths);
    BindPrivateTransfers(paths);
    PreloadSplitPlan plan;
    for (const auto& [move, owner] : paths.owners) {
        if (owner >= 0 && cores[owner] == cores[move]) {
            plan.transfers[ops[owner]].push_back(ops[move]);
        }
    }
    plan.opGroups.assign(ops.size(), -1);
    StageIndex templateStages;
    for (const auto& [unrollBand, ids] : rounds) {
        PreloadOpAdjacency outputs(ops.size());
        std::vector<int> ranks(ops.size());
        const auto order = RankStageAnchors(ids, anchors, projected, outputs, ranks);
        // 每轮至少有一条真实的跨核计算依赖，首尾允许缺少阶段。
        if (order.size() != ids.size() || std::none_of(ids.begin(), ids.end(), [&](int id) { return ranks[id] > 0; })) {
            return std::nullopt;
        }
        const auto candidates = GroupStageCandidates(order, anchors, outputs, ranks);
        AppendPipelineRound(plan, unrollBand, candidates, outputs, ops, templateStages);
    }
    if (plan.layout.stages.empty()) {
        return std::nullopt;
    }
    return plan;
}

namespace {

// 同一簇允许合并同轮同阶段的分支。
bool CanSharePreloadTask(const std::vector<std::optional<PreloadSplitGroup>>& groups, int previous, int current)
{
    if (previous < 0 || previous == current) {
        return true;
    }
    const auto& lhs = groups[previous];
    const auto& rhs = groups[current];
    return lhs && rhs && lhs->round == rhs->round && lhs->stage == rhs->stage;
}

} // namespace

const char* PreloadSplitPlan::ValidateClusters(const std::vector<int>& clusterIds,
                                               const std::vector<ScheduleCoreType>& coreTypes,
                                               const std::vector<std::vector<int>>& sccResult) const
{
    std::vector<int> clusterGroups(coreTypes.size(), -1);
    for (size_t op = 0; op < opGroups.size(); ++op) {
        if (opGroups[op] >= 0) {
            int& group = clusterGroups[clusterIds[op]];
            if (!CanSharePreloadTask(groups, group, opGroups[op])) {
                return "stage_binding_conflict";
            }
            group = opGroups[op];
        }
    }
    for (const auto& component : sccResult) {
        int group = -1;
        for (int cluster : component) {
            if (coreTypes[cluster] != coreTypes[component.front()]) {
                return "mixed_core_cycle";
            }
            if (clusterGroups[cluster] < 0) {
                continue;
            }
            if (!CanSharePreloadTask(groups, group, clusterGroups[cluster])) {
                return "stage_binding_conflict";
            }
            group = clusterGroups[cluster];
        }
    }
    return nullptr;
}

// 按 CombineSCC 给出的真实 Task ID 绑定阶段，每个 Task 只记录一次。
void PreloadSplitPlan::BindTasks(const std::vector<int>& taskIds, size_t taskCount)
{
    std::vector<bool> bound(taskCount);
    for (size_t op = 0; op < opGroups.size(); ++op) {
        const int group = opGroups[op];
        const int task = taskIds[op];
        if (group < 0 || bound[task]) {
            continue;
        }
        bound[task] = true;
        const auto& stage = groups[group];
        if (stage) {
            layout.rounds[stage->round].taskIds[stage->stage].push_back(task);
        }
    }
}

namespace {

// 按识别出的阶段分支及搬运归属直接聚类，保持跨核边和各轮边界。
void UnionPreloadGroups(const TaskSplitter& graph, const PreloadSplitPlan& plan, DSUWithOrder& dsu)
{
    std::vector<int> groups = plan.opGroups;
    for (const auto& [anchor, moves] : plan.transfers) {
        const int group = groups[graph.opMagicToIdx_.at(anchor->GetOpMagic())];
        for (const auto* move : moves) {
            const int id = graph.opMagicToIdx_.at(move->GetOpMagic());
            if (groups[id] < 0) {
                groups[id] = group;
            }
        }
    }
    std::map<std::pair<int, ScheduleCoreType>, int> representative;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (groups[i] < 0) {
            continue;
        }
        const auto key = std::make_pair(groups[i], graph.opCoreTypes_[i]);
        const auto vertex = representative.emplace(key, static_cast<int>(i)).first;
        dsu.Union(vertex->second, static_cast<int>(i));
    }
}

// 私有 L0 的分配、写入和读取必须处于同一个 Cube Task。
void UnionPrivateL0(const TaskSplitter& graph, DSUWithOrder& dsu)
{
    std::unordered_map<int, int> firstUser;
    for (size_t i = 0; i < graph.opList_.size(); ++i) {
        if (graph.opCoreTypes_[i] != ScheduleCoreType::AIC) {
            continue;
        }
        const auto* op = graph.opList_[i];
        for (const auto* operands : {&op->GetIOperands(), &op->GetOOperands()}) {
            for (const auto& tensor : *operands) {
                const auto memory = tensor->GetMemoryTypeOriginal();
                if (memory != MemoryType::MEM_L0A && memory != MemoryType::MEM_L0B && memory != MemoryType::MEM_L0C) {
                    continue;
                }
                const int memId = tensor->memoryrange.memId;
                if (memId < 0) {
                    continue;
                }
                const auto first = firstUser.emplace(memId, static_cast<int>(i)).first;
                dsu.Union(first->second, static_cast<int>(i));
            }
        }
    }
}

// 使用通用建图和强连通分量接口，将手动划分结果转为 TaskGraph。
// 将最终簇编号转为原 TaskGraph 使用的算子成员索引。
void IndexPreloadTasks(TaskSplitter& graph, std::vector<int>& clusterIds, std::vector<std::set<int>>& inGraph,
                       std::vector<std::set<int>>& outGraph)
{
    graph.opIdxToTaskId_.swap(clusterIds);
    graph.inGraph_.swap(inGraph);
    graph.outGraph_.swap(outGraph);
    graph.taskCoreTypes_ = std::vector<ScheduleCoreType>(graph.inGraph_.size(), ScheduleCoreType::AIV);
    graph.taskIdToOps_.assign(graph.inGraph_.size(), {});
    for (size_t i = 0; i < graph.opList_.size(); i++) {
        int currTaskId = graph.opIdxToTaskId_[i];
        graph.taskIdToOps_[currTaskId].push_back(i);
        if (graph.opCoreTypes_[i] == ScheduleCoreType::AIC) {
            graph.taskCoreTypes_[currTaskId] = ScheduleCoreType::AIC;
        }
    }
    graph.taskGraph_ = graph.BuildTaskGraph();
    graph.ComputeTaskLevelBranches();
}

// 输出每轮的实际 Task ID，便于用计算图核对分支和切分边界。
void LogPreloadPipeline(const PreloadPipelineLayout& layout, size_t taskCount, const char* leafName, uint64_t programId)
{
    APASS_LOG_INFO_F(Elements::Operation,
                     "Pipeline task split applied: leaf=%s program=%llu rounds=%zu stages=%zu tasks=%zu.", leafName,
                     static_cast<unsigned long long>(programId), layout.rounds.size(), layout.stages.size(), taskCount);
    for (const auto& round : layout.rounds) {
        std::string summary;
        for (size_t stage = 0; stage < round.taskIds.size(); ++stage) {
            const auto kind = layout.stages[stage].kind == PipelineStageKind::CUBE ? 'C' : 'V';
            summary += " S" + std::to_string(stage) + "(" + kind + ")=[";
            for (int task : round.taskIds[stage]) {
                summary += std::to_string(task) + ",";
            }
            summary += "]";
        }
        APASS_LOG_INFO_F(Elements::Operation, "Preload task split round: leaf=%s program=%llu unrollBand=%lld%s.",
                         leafName, static_cast<unsigned long long>(programId), static_cast<long long>(round.unrollBand),
                         summary.c_str());
    }
}

} // namespace

std::optional<PreloadPipelineLayout> PreloadTaskSplitter::SplitGraph(const std::vector<Operation*>& ops,
                                                                     TaskSplitter& result, const char* leafName,
                                                                     uint64_t programId) const
{
    // 候选独占中间状态，确认边界后才交给调用方。
    TaskSplitter graph;
    graph.opList_ = ops;
    graph.BuildOpGraph();
    graph.BuildSameLayerConnectionWithBack();
    auto plan = MatchPipelineTaskSplit(ops, graph.opCoreTypes_, graph.opInGraph_);
    if (!plan) {
        APASS_LOG_INFO_F(Elements::Operation, "Preload task split fallback: leaf=%s reason=unsupported_topology.",
                         leafName);
        return std::nullopt;
    }
    DSUWithOrder dsu(static_cast<int>(ops.size()));
    UnionPreloadGroups(graph, *plan, dsu);
    UnionPrivateL0(graph, dsu);
    graph.UnionSameLayerConnections(dsu);
    graph.UnionCombineOps(dsu);
    graph.UnionIndexOutcastOps(dsu);
    graph.UnionByAtomicScope(dsu);
    std::unordered_map<int, int> rootToCluster;
    std::vector<ScheduleCoreType> cores;
    const int count = graph.CollectClusters(dsu, rootToCluster, cores);
    std::vector<int> ids(ops.size());
    graph.GetOpClusterIds(dsu, rootToCluster, ids);
    PreloadOpAdjacency inputs, outputs;
    graph.BuildInOutGraph(inputs, outputs, ids, count);
    std::vector<std::vector<int>> components;
    StrongConnectionComponentFinder().Find(inputs, outputs, components);
    if (const char* reason = plan->ValidateClusters(ids, cores, components)) {
        APASS_LOG_INFO_F(Elements::Operation, "Preload task split fallback: leaf=%s reason=%s.", leafName, reason);
        return std::nullopt;
    }
    graph.CombineSCC(ids, cores, inputs, outputs, components);
    plan->BindTasks(ids, inputs.size());
    IndexPreloadTasks(graph, ids, inputs, outputs);
    LogPreloadPipeline(plan->layout, graph.taskGraph_.tasks.size(), leafName, programId);
    result = std::move(graph);
    return std::move(plan->layout);
}

} // namespace npu::tile_fwk
