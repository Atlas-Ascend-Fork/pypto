/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_CODEGEN_UNIFIED_CODEGEN_H_
#define PYPTO_CODEGEN_UNIFIED_CODEGEN_H_

#include <string>

#include "ir/function.h"
#include "ir/program.h"
#include "ir/stmt.h"

namespace pypto {
namespace codegen {

std::string RenderIdentifier(const std::string& name);
std::string RenderUpperCase(const std::string& name);
std::string RenderString(const std::string& value);

void UnifiedCodeGenCpp(std::string& buffer, ir::ProgramPtr program);
void UnifiedCodeGenCpp(std::string& buffer, ir::FunctionPtr function);
void UnifiedCodeGenCpp(std::string& buffer, ir::StmtPtr stmt);

} // namespace codegen
} // namespace pypto

#endif // PYPTO_CODEGEN_UNIFIED_CODEGEN_H_
