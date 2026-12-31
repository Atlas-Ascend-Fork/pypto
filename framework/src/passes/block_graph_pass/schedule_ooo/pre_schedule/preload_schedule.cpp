/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "preload_schedule.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <queue>

#include "passes/pass_log/pass_log.h"

#ifndef MODULE_NAME
#define MODULE_NAME "OoOSchedule"
#endif

namespace npu::tile_fwk {
namespace {

// 同一种计算资源上的组按 predecessor 串联，用于预排时判环。
struct TaskScheduleGroup {
    int predecessor;
    std::vector<int> tasks;
};

// 每个受控 Task 只属于一个组，计算锚点恰好匹配一次。
bool AddScheduleGroup(const TaskGraph& graph, const PreloadPipelineLayout& layout, const std::vector<int>& tasks,
                      int& previous, std::vector<bool>& controlled, std::unordered_set<Operation*>& pending,
                      std::vector<TaskScheduleGroup>& groups)
{
    if (tasks.empty()) {
        return true;
    }
    bool hasAnchor = false;
    for (int id : tasks) {
        if (controlled[id]) {
            return false;
        }
        controlled[id] = true;
        for (auto* op : graph.tasks[id].opList_) {
            if (layout.computeAnchors.count(op) == 0) {
                continue;
            }
            if (pending.erase(op) == 0) {
                return false;
            }
            hasAnchor = true;
        }
    }
    if (!hasAnchor) {
        return false;
    }
    groups.push_back({previous, tasks});
    previous = static_cast<int>(groups.size() - 1);
    return true;
}

// 找同一资源上最近的前序阶段，任一相邻深度有歧义时不补偿。
size_t FindUniquePreviousStage(const PreloadPipelineLayout& layout, size_t stage)
{
    const size_t stageCount = layout.stages.size();
    const auto& current = layout.stages[stage];
    size_t previous = stageCount;
    bool ambiguous = false;
    for (size_t i = 0; i < stageCount; ++i) {
        const auto& candidate = layout.stages[i];
        if (i == stage || candidate.kind != current.kind || candidate.depth > current.depth) {
            continue;
        }
        if (candidate.depth == current.depth) {
            return stageCount;
        }
        if (previous == stageCount || candidate.depth > layout.stages[previous].depth) {
            previous = i;
            ambiguous = false;
        } else if (candidate.depth == layout.stages[previous].depth) {
            ambiguous = true;
        }
    }
    return ambiguous ? stageCount : previous;
}

// 只压缩恰缺首轮的阶段，保留原轮次索引；前序阶段须覆盖每一轮。
std::vector<size_t> FindHeadGaps(const PreloadPipelineLayout& layout, size_t preload)
{
    std::vector<size_t> stages;
    if (preload == 0 || layout.rounds.size() < 2) {
        return stages;
    }
    for (size_t stage = 0; stage < layout.stages.size(); ++stage) {
        if (layout.stages[stage].depth < 2 || !layout.rounds.front().taskIds[stage].empty()) {
            continue;
        }
        const size_t previous = FindUniquePreviousStage(layout, stage);
        if (previous == layout.stages.size() || layout.rounds.front().taskIds[previous].empty()) {
            continue;
        }
        const auto isComplete = [&](const PreloadPipelineRound& round) {
            return !round.taskIds[stage].empty() && !round.taskIds[previous].empty();
        };
        if (std::all_of(layout.rounds.begin() + 1, layout.rounds.end(), isComplete)) {
            stages.push_back(stage);
        }
    }
    return stages;
}

// 每两个交替阶段构成一组，首组提前 N 轮，之后每组多延迟一步。
bool BuildScheduleGroups(const TaskGraph& graph, const PreloadPipelineLayout& layout, size_t preload,
                         const std::vector<size_t>& headGaps, std::vector<bool>& controlled,
                         std::vector<TaskScheduleGroup>& groups)
{
    const size_t rounds = layout.rounds.size();
    std::vector<size_t> delays;
    for (const auto& descriptor : layout.stages) {
        const size_t phase = static_cast<size_t>(descriptor.depth) / 2;
        delays.push_back(phase == 0 ? 0 : preload + phase - 1);
    }
    for (size_t stage : headGaps) {
        --delays[stage];
    }
    // 按深度稳定排序，保留原 Stage ID。
    std::vector<size_t> stageOrder(layout.stages.size());
    std::iota(stageOrder.begin(), stageOrder.end(), size_t{0});
    std::stable_sort(stageOrder.begin(), stageOrder.end(),
                     [&](size_t lhs, size_t rhs) { return layout.stages[lhs].depth < layout.stages[rhs].depth; });
    std::array<int, 2> previous{-1, -1};
    std::unordered_set<Operation*> pending = layout.computeAnchors;
    for (size_t tick = 0; tick < rounds + preload + layout.stages.size(); ++tick) {
        for (size_t stage : stageOrder) {
            const auto& descriptor = layout.stages[stage];
            const size_t delay = delays[stage];
            if (tick < delay || tick - delay >= rounds) {
                continue;
            }
            const auto& tasks = layout.rounds[tick - delay].taskIds[stage];
            const size_t resource = descriptor.kind == PipelineStageKind::CUBE ? 0 : 1;
            if (!AddScheduleGroup(graph, layout, tasks, previous[resource], controlled, pending, groups)) {
                return false;
            }
        }
    }
    return pending.empty() && !groups.empty();
}

struct PlanningGraph {
    std::vector<std::vector<int>> successors;
    std::vector<size_t> indegree;
};

// 用虚拟节点展开组间调度边，按真实依赖与全部调度边共同判环。
void AddGroupOrder(PlanningGraph& plan, const std::vector<TaskScheduleGroup>& groups)
{
    const size_t base = plan.successors.size();
    for (const auto& group : groups) {
        const int barrier = static_cast<int>(plan.successors.size());
        plan.successors.emplace_back();
        plan.indegree.push_back(group.tasks.size());
        for (int task : group.tasks) {
            if (group.predecessor >= 0) {
                plan.successors[base + group.predecessor].push_back(task);
                ++plan.indegree[task];
            }
            plan.successors[task].push_back(barrier);
        }
    }
}

// 从真实 Task 图和规划顺序取拓扑序；有环时不修改原调度状态。
std::vector<int> MakePlanningOrder(const TaskGraph& graph, const std::vector<TaskScheduleGroup>& groups)
{
    PlanningGraph plan;
    for (const auto& task : graph.tasks) {
        plan.successors.push_back(task.outTasks);
        plan.indegree.push_back(task.inTasks.size());
    }
    AddGroupOrder(plan, groups);
    std::queue<int> ready;
    for (size_t id = 0; id < plan.indegree.size(); ++id) {
        if (plan.indegree[id] == 0) {
            ready.push(static_cast<int>(id));
        }
    }
    std::vector<int> order;
    while (!ready.empty()) {
        const auto node = ready.front();
        ready.pop();
        if (static_cast<size_t>(node) < graph.tasks.size()) {
            order.push_back(node);
        }
        for (int next : plan.successors[node]) {
            if (--plan.indegree[next] == 0) {
                ready.push(next);
            }
        }
    }
    return order;
}

// 每次尝试从空计划开始，失败时由调用者决定是否恢复原预排。
bool TryBuildPlanningOrder(const TaskGraph& graph, const PreloadPipelineLayout& layout, size_t preload,
                           const std::vector<size_t>& headGaps, std::vector<bool>& controlled,
                           std::vector<TaskScheduleGroup>& groups, std::vector<int>& order)
{
    groups.clear();
    controlled.assign(graph.tasks.size(), false);
    if (!BuildScheduleGroups(graph, layout, preload, headGaps, controlled, groups)) {
        APASS_LOG_INFO_F(Elements::Operation, "Preload Task scheduling rejected: invalid groups.");
        return false;
    }
    order = MakePlanningOrder(graph, groups);
    if (order.size() != graph.tasks.size()) {
        APASS_LOG_INFO_F(Elements::Operation, "Preload Task scheduling rejected: group order cycle.");
        return false;
    }
    return true;
}

using CoreStartTimes = std::array<int, static_cast<size_t>(TargetCoreType::UNKNOWN)>;
using TimeSlots = std::unordered_map<TargetCoreType, std::vector<std::pair<int, int>>>;

struct Placement {
    TargetCoreType core;
    int index{-1};
    std::pair<int, int> interval;
};

// 选核时使用真实前驱和该核上一受控任务的结束时间。
Placement SelectPlacement(const TaskNode& task, TimeSlots& slots, int readyTime, const CoreStartTimes& limits,
                          TargetCoreType pinned, TargetCoreType affinity)
{
    auto locate = [&](TargetCoreType core) {
        Placement place{core, -1, {-1, -1}};
        const int earliest = std::max(readyTime, limits[static_cast<size_t>(core)]);
        CoreScheduler::FindEarliestSlot(slots.at(core), earliest, task.latency, place.index, place.interval);
        return place;
    };
    if (task.coreType == ScheduleCoreType::AIC) {
        return locate(TargetCoreType::AIC);
    }
    if (pinned != TargetCoreType::UNKNOWN) {
        return locate(pinned);
    }
    auto left = locate(TargetCoreType::AIV0);
    if (HasSingleAIVCore(Platform::Instance().GetSoc().GetNPUArch())) {
        return left;
    }
    auto right = locate(TargetCoreType::AIV1);
    if (left.index < 0) {
        return right;
    }
    if (right.index < 0 || left.interval.first < right.interval.first) {
        return left;
    }
    if (right.interval.first < left.interval.first || affinity == TargetCoreType::AIV1) {
        return right;
    }
    return left;
}

} // namespace

// 每个受控 Task 的选核下界由同核上一受控 Task 的结束时间决定。
bool PreloadScheduler::PlaceTasks(TaskGraph& taskGraph, const std::vector<int>& topoSeq,
                                  const std::vector<bool>& controlled)
{
    CoreStartTimes controlledEnd{};
    const CoreStartTimes unrestricted{};
    TimeSlots slots{{TargetCoreType::AIC, {{0, INT32_MAX}}},
                    {TargetCoreType::AIV0, {{0, INT32_MAX}}},
                    {TargetCoreType::AIV1, {{0, INT32_MAX}}}};
    coreScheduler_.AssignDualDstCandidates(taskGraph, topoSeq);
    std::unordered_map<int, TargetCoreType> vecBranchToCore;
    for (int taskId : topoSeq) {
        auto& task = taskGraph.tasks[taskId];
        int readyTime = 0;
        for (int prev : task.inTasks) {
            readyTime = std::max(readyTime, taskGraph.tasks[prev].endTimeCandidate);
        }
        const auto hintedCore = coreScheduler_.GetDualDstCandidate(task.vecBranchId);
        const auto pinnedCore = coreScheduler_.LookupPinnedAIVCore(task, vecBranchToCore);
        auto place = SelectPlacement(task, slots, readyTime, controlled[taskId] ? controlledEnd : unrestricted,
                                     pinnedCore, hintedCore);
        if (place.index < 0) {
            return false;
        }
        if (controlled[taskId]) {
            controlledEnd[static_cast<size_t>(place.core)] = place.interval.second;
        }
        if (task.vecBranchId >= 0 && task.coreType == ScheduleCoreType::AIV) {
            vecBranchToCore[task.vecBranchId] = place.core;
        }
        task.targetCoreTypeCandidate = place.core;
        task.startTimeCandidate = place.interval.first;
        task.endTimeCandidate = place.interval.second;
        CoreScheduler::UpdateInterval(slots.at(place.core), place.index, place.interval);
    }
    return true;
}

// 按组顺序安排 Task，冲突时回退到默认调度。
bool PreloadScheduler::Schedule(TaskGraph& graph, const PreloadPipelineLayout& layout, size_t preload)
{
    std::vector<TaskScheduleGroup> groups;
    std::vector<bool> controlled;
    std::vector<int> order;
    auto headGaps = FindHeadGaps(layout, preload);
    if (!TryBuildPlanningOrder(graph, layout, preload, headGaps, controlled, groups, order)) {
        if (headGaps.empty()) {
            return false;
        }
        APASS_LOG_INFO_F(Elements::Operation, "Preload head-gap compensation rejected: retrying original order.");
        headGaps.clear();
        if (!TryBuildPlanningOrder(graph, layout, preload, headGaps, controlled, groups, order)) {
            return false;
        }
    }
    graph.ClearSchedule();
    if (!PlaceTasks(graph, order, controlled)) {
        graph.ClearSchedule();
        APASS_LOG_INFO_F(Elements::Operation, "Preload Task scheduling rejected: no time slot.");
        return false;
    }
    graph.ApplyCandidateUnconditional();
    coreScheduler_.NormalizeSingleAIVBranches(graph);
    for (size_t stage : headGaps) {
        const auto& descriptor = layout.stages[stage];
        APASS_LOG_INFO_F(Elements::Operation,
                         "Preload head-gap compensation applied: N=%zu stage=%zu kind=%c depth=%d.", preload, stage,
                         descriptor.kind == PipelineStageKind::CUBE ? 'C' : 'V', descriptor.depth);
    }
    return true;
}

} // namespace npu::tile_fwk
