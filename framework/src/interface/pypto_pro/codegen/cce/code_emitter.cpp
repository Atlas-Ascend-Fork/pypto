/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/cce/code_emitter.h"

#include <cstddef>
#include <string>

#include "backend/common/backend_utils.h"
#include "core/logging.h"
#include "pypto_pro/error.h"

namespace pypto {

namespace codegen {

void CodeEmitter::EmitLine(const std::string& line)
{
    if (debugLineInfo_ && !line.empty()) {
        const auto& span = pypto::pro::CurrentSpan();
        if (span.IsValid()) {
            buffer_ << "// line " << span.BeginLine() << " \""
                    << backend::debug_printf::EscapeStringLiteral(span.Filename()) << "\"\n";
        } else {
            buffer_ << "// line 0\n";
        }
    }
    if (!line.empty()) {
        buffer_ << GetIndent() << line;
    }
    buffer_ << "\n";
}

void CodeEmitter::IncreaseIndent() { indentLevel_++; }

void CodeEmitter::DecreaseIndent()
{
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, indentLevel_ > 0)
        << "Internal error: cannot decrease indent level below 0";
    indentLevel_--;
}

std::string CodeEmitter::GetCode() const { return buffer_.str(); }

void CodeEmitter::EmitRaw(const std::string& text) { buffer_ << text; }

void CodeEmitter::Clear()
{
    buffer_.str("");
    buffer_.clear();
    indentLevel_ = 0;
}

std::string CodeEmitter::GetIndent() const
{
    return std::string(static_cast<size_t>(indentLevel_ * kIndentSpaces), ' ');
}

} // namespace codegen

} // namespace pypto
