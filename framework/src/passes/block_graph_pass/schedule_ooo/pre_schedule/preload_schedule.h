/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PASS_PRELOAD_SCHEDULE_H
#define PASS_PRELOAD_SCHEDULE_H

#include <vector>

#include "core_assign.h"
#include "preload_task_split.h"

namespace npu::tile_fwk {

class PreloadScheduler {
public:
    // 按组生成 Task 排布。
    bool Schedule(TaskGraph& graph, const PreloadPipelineLayout& layout, size_t preload);

private:
    bool PlaceTasks(TaskGraph& graph, const std::vector<int>& order, const std::vector<bool>& controlled);
    CoreScheduler coreScheduler_;
};

} // namespace npu::tile_fwk
#endif
