/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_CHECKS_PHASE_PHASE_STATE_MACHINE_CHECK_H_
#define PYPTO_PRO_SANITIZER_CHECKS_PHASE_PHASE_STATE_MACHINE_CHECK_H_

#include "pypto_pro/sanitizer/detection.h"

namespace pypto::sanitizer::checks::phase_state_machine {

struct Detection : Check {
    using Record = ir::PhaseAccessRecord;
    static constexpr const char* kName = "check_phase_state_machine";
    static constexpr Level kLevel = Level::Error;
    static constexpr uint32_t kOrder = 8;

    static ir::StmtPtr CollectPhase(CollectorContext& ctx, const ir::CallPtr& call, ir::PhaseOpKind kind,
                                    uint32_t accTileIdx, int32_t accSrcIdx);

    template <ir::PhaseOpKind Kind, uint32_t AccIndex, int32_t SourceIndex = -1>
    static ir::StmtPtr Collect(CollectorContext& ctx, const ir::CallPtr& call)
    {
        return CollectPhase(ctx, call, Kind, AccIndex, SourceIndex);
    }

    static constexpr std::array kCollectors = {
        Collector{"block.store", &Collect<ir::PhaseOpKind::Store, 1>, 2},
        Collector{"block.move", &Collect<ir::PhaseOpKind::Move, 1>, 2},
        Collector{"block.insert", &Collect<ir::PhaseOpKind::Insert, 1>, 2},
        Collector{"block.matmul", &Collect<ir::PhaseOpKind::Matmul, 0>, 2},
        Collector{"block.matmul_acc", &Collect<ir::PhaseOpKind::MatmulAcc, 0, 1>, 2},
        Collector{"block.matmul_mx", &Collect<ir::PhaseOpKind::MatmulMx, 0>, 2},
        Collector{"block.matmul_mx_acc", &Collect<ir::PhaseOpKind::MatmulMxAcc, 0, 1>, 2},
    };

    static std::vector<Finding> Run(const Records<Record>& records, const ReplayContext& ctx);
};

} // namespace pypto::sanitizer::checks::phase_state_machine

#endif // PYPTO_PRO_SANITIZER_CHECKS_PHASE_PHASE_STATE_MACHINE_CHECK_H_
