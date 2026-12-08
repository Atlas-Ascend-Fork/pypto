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
 * \file codegen_op_cloudnpu.h
 * \brief
 */

#ifndef CODEGEN_OP_CLOUDNPU_H
#define CODEGEN_OP_CLOUDNPU_H

#include "codegen/npu/codegen_op_npu.h"
#include "codegen/npu/cce_split.h"

namespace npu::tile_fwk {

class CodeGenOpCloudNPU : public CodeGenOpNPU {
public:
    explicit CodeGenOpCloudNPU(const CodeGenOpNPUCtx& ctx);

    ~CodeGenOpCloudNPU() override = default;
    CceSplitRegion GetSplitRegion();

private:
    void GetGmParamIdx(const Operation& oper);
    std::string GenSimdVfCall() const;

    Function& subFunc_;
};
} // namespace npu::tile_fwk

#endif // CODEGEN_OP_CLOUDNPU_H
