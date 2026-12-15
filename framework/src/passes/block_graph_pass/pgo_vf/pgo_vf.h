/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PASSES_BLOCK_GRAPH_PASS_PGO_VF_PGO_VF_H_
#define PASSES_BLOCK_GRAPH_PASS_PGO_VF_PGO_VF_H_

#include "interface/function/function.h"
#include "passes/pass_interface/pass.h"

namespace npu::tile_fwk {

bool IsPgoVfEnabled();

// PGOVF pass: the leaf lifecycle lives here - each block-graph leaf is split into the VF fusion
// groups VFFusionClusterIdentify stamped, each group view is fed through the plugin's full pass
// chain (PGOVFRun, see pgo_vf_api.h), and the chain's selected output is restored into the live
// leaf as one OP_CALL_SIMD_VF op per group (one group in, one VF op out; a group whose output the chain
// left unselected or unfitting keeps its original tile ops).
class PGOVF : public Pass {
public:
    PGOVF() : Pass("PGOVF")
    {
        SetSupportedArches({NPUArch::DAV_3510, NPUArch::DAV_3003, NPUArch::DAV_3113, NPUArch::DAV_9201});
    }
    ~PGOVF() override = default;

    Status RunOnFunction(Function& function) override;
};
} // namespace npu::tile_fwk
#endif // PASSES_BLOCK_GRAPH_PASS_PGO_VF_PGO_VF_H_
