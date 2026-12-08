/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file call_simd_vf_op_attribute.h
 * \brief Attribute of the PGO-VF fused op (OP_CALL_SIMD_VF): the expanded reg-base VF function
 * plus the tile-parameter bindings the codegen stage uses to emit the call site.
 */

#ifndef CALL_SIMD_VF_OP_ATTRIBUTE_H
#define CALL_SIMD_VF_OP_ATTRIBUTE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "interface/operation/attribute.h"
#include "ir/function.h"

namespace npu::tile_fwk {

class CallSimdVfOpAttribute : public OpAttribute {
public:
    enum class ParamKind { INPUT, OUTPUT };

    // One entry per VF-function tile parameter, in vfFunc_->params_ order.
    struct ParamBinding {
        int operandIndex{-1}; // INPUT: index into the op's iOperands; OUTPUT: index into its oOperands
        ParamKind kind{ParamKind::INPUT};
        std::vector<int> dynamicValidAxes; // physical view axes whose valid extent is not a constant >= 0
    };

    CallSimdVfOpAttribute(pypto::ir::FunctionPtr vfFunc, std::vector<ParamBinding> params,
                          std::vector<int> originalOpMagics, std::vector<std::string> originalOpCodes,
                          uint64_t irContentHash);

    std::string Dump() const override;
    // The VF callee in text-dump form with every line indented by `indent`: the function SSA
    // dump lists it in its VF_CALLEE section, next to the op summary it belongs to.
    std::string DumpCalleeIR(const std::string& indent) const;
    Json DumpDynJson() override;
    void LoadJson(const Json& attrJson) override;
    std::shared_ptr<OpAttribute> Clone() const override;

    const pypto::ir::FunctionPtr& GetVfFunc() const { return vfFunc_; }
    const std::string& GetCalleeName() const { return calleeName_; }
    const std::vector<ParamBinding>& GetParams() const { return params_; }
    const std::vector<int>& GetOriginalOpMagics() const { return originalOpMagics_; }
    const std::vector<std::string>& GetOriginalOpCodes() const { return originalOpCodes_; }
    uint64_t GetIrContentHash() const { return irContentHash_; }

    static const char* ParamKindStr(ParamKind kind);
    static uint64_t HashIrText(const std::string& irText);

private:
    // Immutable after construction: Clone shares the reference instead of deep-copying the IR.
    pypto::ir::FunctionPtr vfFunc_;
    std::string calleeName_;
    std::vector<ParamBinding> params_;
    std::vector<int> originalOpMagics_;
    std::vector<std::string> originalOpCodes_;
    uint64_t irContentHash_{0};
};
} // namespace npu::tile_fwk

#endif // CALL_SIMD_VF_OP_ATTRIBUTE_H
