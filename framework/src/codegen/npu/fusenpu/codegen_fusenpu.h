/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file codegen_fusenpu.h
 * \brief Codegen implementation for the fuse NPU architecture.
 */

#ifndef CODEGEN_FUSENPU_H
#define CODEGEN_FUSENPU_H

#include <sstream>
#include <string>
#include <utility>

#include "codegen/npu/codegen_npu.h"
#include "codegen/codegen_common.h"
#include "codegen_op_fusenpu.h"

namespace npu::tile_fwk {

class CodeGenFuseNpu : public CodeGenNPU {
public:
    explicit CodeGenFuseNpu(const CodeGenCtx& cctx) : CodeGenNPU(cctx) {};
    ~CodeGenFuseNpu() override = default;

    void GenCode(Function& topFunc) override;
    int CompileCCE(const CompileInfo& compileInfo, const std::string& compileOptions) const;

protected:
    void GenFuncBody(Function& subFunc, Function& topFunc, std::ostringstream& oss) override;

private:
    std::string GenFuncBodyBefore(const std::pair<uint64_t, Function*>& subFuncPair, Function& topFunc,
                                  CompileInfo& compileInfo) const;

    std::string GenFuncHeader(uint64_t programId, Function& subFunc, Function& topFunc, CompileInfo& compileInfo) const;

    void DumpCCE(const std::string& fileName, const std::string& code) const;

    void DoCompileCCE(const CompileInfo& compileInfo, const std::string& compileOptions) const;
    void BuildIncludes(std::ostringstream& oss) const override;
    void BuildLLVMParams(std::ostringstream& oss) const;

    std::string GetParamType(const Function& func) const;

    // Keeps the base two-argument overload visible, otherwise the unqualified call
    // GenDynParamForExpr(oss, func) in the derived class fails to resolve.
    using CodeGenNPU::GenDynParamForExpr;

    std::string GenDynParamForExpr(const npu::tile_fwk::Function& func) const;

    std::string GetIncludePathForCompileCCE() const;
};

} // namespace npu::tile_fwk

#endif // CODEGEN_FUSENPU_H
