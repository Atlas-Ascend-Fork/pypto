/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef PYPTO_IR_TRANSFORMS_IO_TEXT_LOADER_SEMA_CHECKER_H_
#define PYPTO_IR_TRANSFORMS_IO_TEXT_LOADER_SEMA_CHECKER_H_

#include <set>
#include <string>
#include <vector>

#include "ir/transforms/base/visitor.h"

namespace pypto {
namespace ir {

class SemaChecker : public IRVisitor {
public:
    explicit SemaChecker(const FunctionPtr& func);

    std::string GetErrorMessage() const { return errorMessage_; }

private:
    std::set<std::string> defs_;
    std::set<std::string> uses_;
    std::string errorMessage_;

    void VisitFunction(const FunctionPtr& func) override;
    void VisitStmt_(const AssignStmtPtr& op) override;
    void VisitStmt_(const ForStmtPtr& op) override;
    void VisitStmt_(const IfStmtPtr& op) override;
    void VisitStmt_(const WhileStmtPtr& op) override;
    void VisitExpr_(const VarPtr& op) override;

    using IRVisitor::VisitExpr_;
    using IRVisitor::VisitStmt_;

    static void AddVarName(const ExprPtr& expr, std::set<std::string>& names);
    void AddReturnVars(const std::vector<VarPtr>& returnVars);
    void AddIterArgs(const std::vector<IterArgPtr>& iterArgs);
};

} // namespace ir
} // namespace pypto

#endif // PYPTO_IR_TRANSFORMS_IO_TEXT_LOADER_SEMA_CHECKER_H_
