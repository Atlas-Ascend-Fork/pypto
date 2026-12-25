/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file calendar_schedule.h
 * \brief Calendar-schedule host-side structures and validation.
 */

#ifndef MACHINE_RUNTIME_RUNNER_CALENDAR_SCHEDULE_H
#define MACHINE_RUNTIME_RUNNER_CALENDAR_SCHEDULE_H

#include <cstdint>
#include "interface/machine/device/tilefwk/aikernel_data.h"

namespace npu::tile_fwk::dynamic {

struct DynDeviceTask;    // defined in machine/utils/dynamic/device_task.h
struct DevAscendProgram; // defined in machine/utils/dynamic/dev_encode_program.h

// Correctness check of a loaded CalendarData (calendar_binary form) against the devtask it is
// about to drive: row-task validity and uniqueness, dangling waits, deadlock freedom and
// core-type affinity. Host-only: implemented in calendar_schedule.cpp, compiled into
// tile_fwk_runtime; never built into the AICPU ctrl-server (pypto_ctrl_server).
void CheckGraphCorrectness(DynDeviceTask* dyntask, const DevAscendProgram* devProg, const CalendarData& calendar,
                           uint32_t taskId);

} // namespace npu::tile_fwk::dynamic

#endif // MACHINE_RUNTIME_RUNNER_CALENDAR_SCHEDULE_H
