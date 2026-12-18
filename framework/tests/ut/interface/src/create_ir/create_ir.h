/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_TESTS_UT_INTERFACE_CREATE_IR_H_
#define PYPTO_TESTS_UT_INTERFACE_CREATE_IR_H_

#include "ir/function.h"
#include "ir/program.h"
#include "ir/stmt.h"

namespace pypto {
namespace test {
namespace create_ir {

ir::FunctionPtr CreateScalarFunction();
ir::ProgramPtr CreateTwoFunctionProgram();
ir::FunctionPtr CreateTileAddFunction();
ir::FunctionPtr CreateGetBlockIdxFunction();
ir::FunctionPtr CreateCastFunction();
ir::FunctionPtr CreateTupleGetItemFunction();
ir::FunctionPtr CreateIfFunction();
ir::FunctionPtr CreateNonLeafIfFunction();
ir::FunctionPtr CreateForFunction();
ir::FunctionPtr CreateWhileFunction();
ir::FunctionPtr CreateNonLeafWhileFunction();
ir::ProgramPtr CreateUserCallProgram();
ir::FunctionPtr CreateParameterTypesFunction();
ir::FunctionPtr CreateScalarAssignFunction();
ir::FunctionPtr CreateTileAliasFunction();
ir::FunctionPtr CreateVoidCallFunction();
ir::FunctionPtr CreateProBareVariableFunction();
ir::FunctionPtr CreateProDynamicSymbolFunction();
ir::FunctionPtr CreateProUndefinedNameFunction();
ir::FunctionPtr CreateNestedExpressionFunction();
ir::FunctionPtr CreateIllegalSectionFunction();
ir::FunctionPtr CreateIllegalScalarOpFunction();
ir::FunctionPtr CreateIllegalTensorOpFunction();
ir::FunctionPtr CreateScalarOpsFunction();
ir::FunctionPtr CreateAttributeRenderingFunction();
ir::FunctionPtr CreateGetTileValidShapeFunction();
ir::FunctionPtr CreateCoverageTypesFunction();
ir::FunctionPtr CreateCoverageReturnTypesFunction();
ir::FunctionPtr CreateCoverageSimtVfLocalsFunction();
ir::FunctionPtr CreateCoverageAttrsFunction();
ir::FunctionPtr CreateCoverageExprsFunction();
ir::FunctionPtr CreateIoTextSyntaxCoverageFunction();
ir::FunctionPtr CreateVoidReturnFunction();
ir::StmtPtr CreateStandaloneAssignStmt();
ir::FunctionPtr CreateSimtVfFunction();
ir::ProgramPtr CreateSimtCalleeProgram();
ir::FunctionPtr CreateSimdVfFunction();
ir::FunctionPtr CreateSimdTileVfFunction();
ir::ProgramPtr CreateSimdVfProgram();
ir::ProgramPtr CreateSimdVfOneValidProgram();
ir::ProgramPtr CreateSimdVfBothValidProgram();
ir::ProgramPtr CreateSimdVfRowValidProgram();
ir::ProgramPtr CreateSimdVfExprValidProgram();
ir::ProgramPtr CreateSimdVfBothExprValidProgram();
ir::FunctionPtr CreateIllegalSimtVfMissingThreadsFunction();
ir::FunctionPtr CreateIllegalSimtRegParamFunction();
ir::FunctionPtr CreateIllegalSimdVfTilePhiFunction();
ir::FunctionPtr CreateIllegalYieldOutsideIfFunction();
ir::FunctionPtr CreateIllegalYieldNotLastFunction();
ir::FunctionPtr CreateIllegalYieldOneBranchFunction();
ir::FunctionPtr CreateIllegalConflictingVarNamesFunction();
ir::FunctionPtr CreateIllegalNonScalarNestedCallFunction();
ir::FunctionPtr CreateIllegalMultipleTargetsNonCallFunction();
ir::FunctionPtr CreateIllegalEmptyTargetNonCallFunction();
ir::FunctionPtr CreateIllegalDynamicTileShapeFunction();
ir::FunctionPtr CreateIllegalDynamicMutexTileShapeFunction();
ir::FunctionPtr CreateIllegalNon2DTileShapeFunction();
ir::FunctionPtr CreateIllegalNon2DMutexTileShapeFunction();
ir::FunctionPtr CreateIllegalSimtCalleeReturnTupleFunction();
ir::FunctionPtr CreateIllegalSimtVfReturnValueFunction();
ir::FunctionPtr CreateIllegalValuelessParamFunction();

} // namespace create_ir
} // namespace test
} // namespace pypto

#endif // PYPTO_TESTS_UT_INTERFACE_CREATE_IR_H_
