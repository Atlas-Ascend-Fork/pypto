/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <unordered_map>
#include <vector>

#include "ir/function.h"

namespace pypto::ir {

/// Statement-level SSA bindings for a PyPTO Pro DSL function. Rebuild after rewriting its IR.
/// Parameters are entry values. Their uses are recorded without a defining statement.
class DefUseInfo {
public:
    using UseTable = std::unordered_map<const Var*, std::vector<StmtPtr>>;

    [[nodiscard]] const FunctionPtr& GetFunction() const { return function_; }
    /// Iterate all direct uses without visiting the IR operands again.
    [[nodiscard]] const UseTable& GetUseTable() const { return uses_; }

    /// Returns nullptr for parameters and variables without a defining statement.
    [[nodiscard]] StmtPtr GetDef(const Var* var) const;
    [[nodiscard]] StmtPtr GetDef(const VarPtr& var) const { return GetDef(var.get()); }

    /// Each direct user appears once, in statement traversal order.
    [[nodiscard]] const std::vector<StmtPtr>& GetUses(const Var* var) const;
    [[nodiscard]] const std::vector<StmtPtr>& GetUses(const VarPtr& var) const { return GetUses(var.get()); }

private:
    friend class DefUseAnalyzer;
    // Keep the IR alive for the pointer keys in both tables.
    FunctionPtr function_;
    std::unordered_map<const Var*, StmtPtr> defs_;
    UseTable uses_;
};

[[nodiscard]] DefUseInfo AnalyzeDefUse(const FunctionPtr& function);

} // namespace pypto::ir
