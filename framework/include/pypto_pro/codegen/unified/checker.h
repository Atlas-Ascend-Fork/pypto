/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_CODEGEN_CHECKER_H_
#define PYPTO_CODEGEN_CHECKER_H_

#include <any>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ir/function.h"
#include "ir/program.h"
#include "ir/stmt.h"
#include "ir/type.h"

namespace pypto {
namespace codegen {

class UnifiedCodeGenChecker {
public:
    void CheckProgram(const ir::ProgramPtr& program);
    void CheckFunction(const ir::FunctionPtr& function);
    void CheckStmt(const ir::StmtPtr& stmt);

private:
    using KnownFunctions = std::map<std::string, ir::FunctionPtr>;

    struct LoopInfo {
        size_t iterCount = 0;
        size_t returnCount = 0;
        bool separateResults = false;
    };

    void CheckFunctionImpl(const ir::FunctionPtr& function);
    void CheckStmtImpl(const ir::StmtPtr& stmt);
    void CheckExpr(const ir::ExprPtr& expr);
    void CheckOperand(const ir::ExprPtr& expr);
    void CheckType(const ir::TypePtr& type) const;
    void CheckVar(const ir::VarPtr& var, const std::string& context);
    void CheckCall(const ir::CallPtr& call);
    void CheckVarExpr(const ir::ExprPtr& expr);
    void CheckConstIntExpr(const ir::ExprPtr& expr);
    void CheckConstFloatExpr(const ir::ExprPtr& expr);
    void CheckConstBoolExpr(const ir::ExprPtr& expr);
    void CheckConstStringExpr(const ir::ExprPtr& expr);
    void CheckInvalidExpr(const ir::ExprPtr& expr);
    void CheckCallExpr(const ir::ExprPtr& expr);
    void CheckMakeTupleExpr(const ir::ExprPtr& expr);
    void CheckGetItemExpr(const ir::ExprPtr& expr);
    void CheckBinaryExpr(const ir::ExprPtr& expr);
    void CheckUnaryExpr(const ir::ExprPtr& expr);
    void CheckAssignStmt(const ir::StmtPtr& stmt);
    void CheckSeqStmt(const ir::StmtPtr& stmt);
    void CheckIfStmt(const ir::StmtPtr& stmt);
    void CheckForStmt(const ir::StmtPtr& stmt);
    void CheckWhileStmt(const ir::StmtPtr& stmt);
    void CheckBreakStmt(const ir::StmtPtr& stmt);
    void CheckContinueStmt(const ir::StmtPtr& stmt);
    void CheckReturnStmt(const ir::StmtPtr& stmt);
    void CheckYieldStmt(const ir::StmtPtr& stmt);
    [[noreturn]] void CheckUnsupportedStmt(const ir::StmtPtr& stmt);
    void CheckReturnTypes(const ir::FunctionPtr& function) const;
    void CheckParams(const ir::FunctionPtr& function);
    void CheckFunctionAttrs(const ir::FunctionPtr& function) const;
    void CheckKwargs(const ir::CallPtr& call) const;
    void CheckAttrs(const std::vector<std::pair<std::string, std::any>>& attrs) const;
    void CheckYieldCount(const std::vector<ir::VarPtr>& returnVars) const;
    ir::FunctionPtr ResolveCallCallee(const ir::CallPtr& call) const;

    const KnownFunctions* knownFunctions_ = nullptr;
    ir::FunctionType currentFunctionType_ = ir::FunctionType::OPAQUE;
    std::vector<LoopInfo> loops_;
    std::optional<size_t> pendingYield_;
    bool yieldAllowed_ = false;
    bool allowInvalid_ = false;
    std::unordered_set<const ir::Var*> seenVars_;
    std::unordered_map<std::string, const ir::Var*> varNames_;
};

} // namespace codegen
} // namespace pypto

#endif // PYPTO_CODEGEN_CHECKER_H_
