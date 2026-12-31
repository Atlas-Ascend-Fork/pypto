/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PASS_PRELOAD_TASK_SPLIT_H
#define PASS_PRELOAD_TASK_SPLIT_H

#include <array>
#include <cstdint>
#include <optional>

#include "core_assign.h"

namespace npu::tile_fwk {

enum class PipelineStageKind : uint8_t { CUBE, VECTOR };

struct PipelineStageDescriptor {
    PipelineStageKind kind;
    int depth;
};

struct PreloadPipelineRound {
    int64_t unrollBand;
    std::vector<std::vector<int>> taskIds;
};

struct PreloadPipelineLayout {
    std::vector<PipelineStageDescriptor> stages;
    std::vector<PreloadPipelineRound> rounds;
    std::unordered_set<Operation*> computeAnchors;
};

struct PreloadSplitGroup {
    size_t round;
    size_t stage;
};

struct PreloadSplitPlan {
    PreloadPipelineLayout layout;
    // 计算锚点对应的结果写回或私有操作数搬运。
    std::unordered_map<Operation*, std::vector<Operation*>> transfers;
    // 共享准备组只保护聚类边界，不属于任何计算轮次或阶段。
    std::vector<std::optional<PreloadSplitGroup>> groups;
    // 每个组是一个必须保留独立调度能力的分支；-1 表示未归属。
    std::vector<int> opGroups;

    // 同核强连通分量对应一个 Task；返回冲突原因，成功返回 nullptr。
    const char* ValidateClusters(const std::vector<int>& clusterIds, const std::vector<ScheduleCoreType>& coreTypes,
                                 const std::vector<std::vector<int>>& sccResult) const;
    void BindTasks(const std::vector<int>& taskIds, size_t taskCount);
};

class TaskSplitter;

class PreloadTaskSplitter {
public:
    // 识别并划分手动流水，成功后发布普通 TaskGraph 和阶段映射。
    std::optional<PreloadPipelineLayout> SplitGraph(const std::vector<Operation*>& ops, TaskSplitter& result,
                                                    const char* leafName, uint64_t programId) const;
};

using PreloadOpAdjacency = std::vector<std::set<int>>;

// 按同轮计算依赖识别动态阶段，不要求固定的阶段数量。
std::optional<PreloadSplitPlan> MatchPipelineTaskSplit(const std::vector<Operation*>& ops,
                                                       const std::vector<ScheduleCoreType>& coreTypes,
                                                       const PreloadOpAdjacency& inputs);

} // namespace npu::tile_fwk
#endif
