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
 * \file vf_op_attribute.cpp
 * \brief Dump/serialize behavior of the PGO-VF fused op attribute.
 */

#include "interface/operation/vf_op_attribute.h"

#include <sstream>

#include "ir/transforms/io_text.h"
#include "tilefwk/tilefwk_error.h"

namespace npu::tile_fwk {

VFOpAttribute::VFOpAttribute(pypto::ir::FunctionPtr vfFunc, std::vector<ParamBinding> params,
                             std::vector<int> originalOpMagics, std::vector<std::string> originalOpCodes,
                             uint64_t irContentHash)
    : vfFunc_(std::move(vfFunc)),
      params_(std::move(params)),
      originalOpMagics_(std::move(originalOpMagics)),
      originalOpCodes_(std::move(originalOpCodes)),
      irContentHash_(irContentHash)
{
    FE_ASSERT(FeError::INVALID_PTR, vfFunc_ != nullptr) << "VFOpAttribute requires a non-null VF function";
    calleeName_ = vfFunc_->name_;
    if (irContentHash_ == 0) {
        irContentHash_ = HashIrText(pypto::ir::TextDump(vfFunc_));
    }
}

const char* VFOpAttribute::ParamKindStr(ParamKind kind)
{
    switch (kind) {
        case ParamKind::INPUT:
            return "INPUT";
        case ParamKind::OUTPUT:
            return "OUTPUT";
        default:
            return "UNKNOWN";
    }
}

// Stable FNV-1a over the IR text: cross-process identity for dumps and future cache keys.
uint64_t VFOpAttribute::HashIrText(const std::string& irText)
{
    uint64_t hash = 14695981039346656037ULL;
    for (char c : irText) {
        hash ^= static_cast<uint8_t>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string VFOpAttribute::Dump() const
{
    std::ostringstream oss;
    oss << "SIMD_VF(callee=" << calleeName_ << ", ir=0x" << std::hex << irContentHash_ << std::dec << ", ops=[";
    for (size_t i = 0; i < originalOpCodes_.size(); i++) {
        oss << ((i == 0) ? "" : ",") << originalOpCodes_[i];
    }
    oss << "])";
    return oss.str();
}

Json VFOpAttribute::DumpDynJson()
{
    Json res = Json::object();
    res["callee"] = calleeName_;
    res["ir_hash"] = irContentHash_;
    res["ir_text"] = pypto::ir::TextDump(vfFunc_);
    res["params"] = Json::array();
    for (const auto& binding : params_) {
        Json entry = Json::object();
        entry["operand_index"] = binding.operandIndex;
        entry["kind"] = ParamKindStr(binding.kind);
        entry["dynamic_valid_axes"] = binding.dynamicValidAxes;
        res["params"].push_back(entry);
    }
    res["orig_magics"] = originalOpMagics_;
    res["orig_opcodes"] = originalOpCodes_;
    return res;
}

void VFOpAttribute::LoadJson(const Json& attrJson)
{
    (void)attrJson;
    // Throw a catchable error: loaders fall back to re-expanding the OP_SIMD_VF function.
    TILEFWK_ERROR() << "VFOpAttribute LoadJson is not supported: an OP_SIMD_VF function must be re-expanded";
}

std::shared_ptr<OpAttribute> VFOpAttribute::Clone() const
{
    // vfFunc_ is immutable once built, so sharing the reference is a correct copy.
    return std::make_shared<VFOpAttribute>(vfFunc_, params_, originalOpMagics_, originalOpCodes_, irContentHash_);
}
} // namespace npu::tile_fwk
