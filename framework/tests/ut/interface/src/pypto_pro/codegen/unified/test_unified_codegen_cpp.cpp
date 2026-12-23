/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "create_ir/create_ir.h"
#include "interface/utils/string_utils.h"
#include "ir/transforms/io_text.h"
#include "codegen/unified/unified_codegen.h"
#include "utils/file_utils.h"

namespace pypto {
namespace codegen {
namespace {

using namespace pypto::test::create_ir;

namespace fs = std::filesystem;

struct UcgStdCase {
    std::string fileName;
    ir::FunctionPtr (*createFunction)() = nullptr;
    ir::ProgramPtr (*createProgram)() = nullptr;
};

struct UcgInvalidCase {
    std::string fileName;
    ir::FunctionPtr (*createFunction)() = nullptr;
};

void TestStdUcg(const std::string& dataDirName, std::vector<UcgStdCase>& cases)
{
    const fs::path dataDir = fs::path(UCG_TEST_DATA_DIR) / dataDirName;
    const bool updateGolden = std::getenv("PYPTO_UCG_UPDATE_GOLDEN") != nullptr;
    for (auto& testCase : cases) {
        SCOPED_TRACE(testCase.fileName);
        ASSERT_TRUE(testCase.createFunction != nullptr || testCase.createProgram != nullptr);

        const std::string dumpedIr = testCase.createFunction != nullptr ?
                                         ir::TextDump(ir::IRNodePtr(testCase.createFunction())) :
                                         ir::TextDump(ir::IRNodePtr(testCase.createProgram()));
        std::string generated;
        if (testCase.createFunction != nullptr) {
            UnifiedCodeGenCpp(generated, testCase.createFunction());
        } else {
            UnifiedCodeGenCpp(generated, testCase.createProgram());
        }

        const fs::path irPath = dataDir / ("std." + testCase.fileName + ".pypto");
        const fs::path codePath = dataDir / ("std." + testCase.fileName + ".ucg.cce");
        if (updateGolden) {
            fs::create_directories(dataDir);
            npu::tile_fwk::SaveTextFile(irPath.string(), dumpedIr);
            npu::tile_fwk::SaveTextFile(codePath.string(), generated);
        }

        ASSERT_TRUE(fs::exists(irPath)) << "Missing golden file: " << irPath
                                        << ". Set PYPTO_UCG_UPDATE_GOLDEN=1 to regenerate.";
        EXPECT_EQ(npu::tile_fwk::StringUtils::TrimTrailing(npu::tile_fwk::LoadTextFile(irPath.string())),
                  npu::tile_fwk::StringUtils::TrimTrailing(dumpedIr))
            << "IR mismatch for " << irPath;

        ASSERT_TRUE(fs::exists(codePath))
            << "Missing golden file: " << codePath << ". Set PYPTO_UCG_UPDATE_GOLDEN=1 to regenerate.";
        EXPECT_EQ(npu::tile_fwk::StringUtils::TrimTrailing(npu::tile_fwk::LoadTextFile(codePath.string())),
                  npu::tile_fwk::StringUtils::TrimTrailing(generated))
            << "Codegen mismatch for " << codePath;
    }
}

void TestInvalidUcg(const std::string& dataDirName, std::vector<UcgInvalidCase>& cases)
{
    const fs::path dataDir = fs::path(UCG_TEST_DATA_DIR) / dataDirName;
    const bool updateGolden = std::getenv("PYPTO_UCG_UPDATE_GOLDEN") != nullptr;
    for (auto& testCase : cases) {
        SCOPED_TRACE(testCase.fileName);
        ASSERT_TRUE(testCase.createFunction != nullptr);

        const std::string dumpedIr = ir::TextDump(ir::IRNodePtr(testCase.createFunction()));
        const fs::path irPath = dataDir / ("invalid." + testCase.fileName + ".pypto");
        if (updateGolden) {
            fs::create_directories(dataDir);
            npu::tile_fwk::SaveTextFile(irPath.string(), dumpedIr);
        }

        ASSERT_TRUE(fs::exists(irPath)) << "Missing golden file: " << irPath
                                        << ". Set PYPTO_UCG_UPDATE_GOLDEN=1 to regenerate.";
        EXPECT_EQ(npu::tile_fwk::StringUtils::TrimTrailing(npu::tile_fwk::LoadTextFile(irPath.string())),
                  npu::tile_fwk::StringUtils::TrimTrailing(dumpedIr))
            << "IR mismatch for " << irPath;

        std::string output;
        EXPECT_THROW(UnifiedCodeGenCpp(output, testCase.createFunction()), std::exception);
    }
}

TEST(UnifiedCodeGenCppTest, RenderAttrMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"render_attr_attribute_rendering", &CreateAttributeRenderingFunction, nullptr},
        {"render_attr_coverage", &CreateCoverageAttrsFunction, nullptr},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, RenderTypeMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"render_type_parameter_types", &CreateParameterTypesFunction, nullptr},
        {"render_type_coverage", &CreateCoverageTypesFunction, nullptr},
        {"render_type_return_types", &CreateCoverageReturnTypesFunction, nullptr},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, RenderExprMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"render_expr_scalar", &CreateScalarFunction, nullptr},
        {"render_expr_tuple_get_item", &CreateTupleGetItemFunction, nullptr},
        {"render_expr_nested", &CreateNestedExpressionFunction, nullptr},
        {"render_expr_scalar_ops", &CreateScalarOpsFunction, nullptr},
        {"render_expr_coverage", &CreateCoverageExprsFunction, nullptr},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, EmitStmtMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"emit_stmt_tile_add", &CreateTileAddFunction, nullptr},
        {"emit_stmt_if", &CreateIfFunction, nullptr},
        {"emit_stmt_non_leaf_if", &CreateNonLeafIfFunction, nullptr},
        {"emit_stmt_for", &CreateForFunction, nullptr},
        {"emit_stmt_while", &CreateWhileFunction, nullptr},
        {"emit_stmt_non_leaf_while", &CreateNonLeafWhileFunction, nullptr},
        {"emit_stmt_scalar_assign", &CreateScalarAssignFunction, nullptr},
        {"emit_stmt_tile_alias", &CreateTileAliasFunction, nullptr},
        {"emit_stmt_void_call", &CreateVoidCallFunction, nullptr},
        {"emit_stmt_tile_valid_shape", &CreateGetTileValidShapeFunction, nullptr},
        {"emit_stmt_void_return", &CreateVoidReturnFunction, nullptr},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, EmitFunctionMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"emit_function_get_block_idx", &CreateGetBlockIdxFunction, nullptr},
        {"emit_function_cast", &CreateCastFunction, nullptr},
        {"emit_function_simt_vf_locals", &CreateCoverageSimtVfLocalsFunction, nullptr},
        {"emit_function_simt_vf", &CreateSimtVfFunction, nullptr},
        {"emit_function_simd_vf", &CreateSimdVfFunction, nullptr},
        {"emit_function_simd_tile_vf", &CreateSimdTileVfFunction, nullptr},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, EmitProgramMatchesGoldenFile)
{
    std::vector<UcgStdCase> cases{
        {"emit_program_two_function", nullptr, &CreateTwoFunctionProgram},
        {"emit_program_user_call", nullptr, &CreateUserCallProgram},
        {"emit_program_simt_callee", nullptr, &CreateSimtCalleeProgram},
        {"emit_program_simd_vf", nullptr, &CreateSimdVfProgram},
        {"emit_program_simd_vf_one_valid", nullptr, &CreateSimdVfOneValidProgram},
        {"emit_program_simd_vf_both_valid", nullptr, &CreateSimdVfBothValidProgram},
        {"emit_program_simd_vf_row_valid", nullptr, &CreateSimdVfRowValidProgram},
        {"emit_program_simd_vf_expr_valid", nullptr, &CreateSimdVfExprValidProgram},
        {"emit_program_simd_vf_both_expr_valid", nullptr, &CreateSimdVfBothExprValidProgram},
    };
    TestStdUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, InvalidIrMatchesGoldenFile)
{
    std::vector<UcgInvalidCase> cases{
        {"check_unsupported_stmt_scalar_op", &CreateIllegalScalarOpFunction},
        {"check_unsupported_stmt_tensor_op", &CreateIllegalTensorOpFunction},
        {"check_unsupported_stmt_section", &CreateIllegalSectionFunction},
        {"check_function_attrs_missing_threads", &CreateIllegalSimtVfMissingThreadsFunction},
        {"check_params_simt_reg", &CreateIllegalSimtRegParamFunction},
        {"check_if_stmt_simd_tile_phi", &CreateIllegalSimdVfTilePhiFunction},
        {"check_yield_stmt_outside_if", &CreateIllegalYieldOutsideIfFunction},
        {"check_seq_stmt_yield_not_last", &CreateIllegalYieldNotLastFunction},
        {"check_if_stmt_yield_one_branch", &CreateIllegalYieldOneBranchFunction},
        {"check_var_conflict", &CreateIllegalConflictingVarNamesFunction},
        {"check_call_non_scalar_nested", &CreateIllegalNonScalarNestedCallFunction},
        {"check_assign_stmt_multiple_non_call", &CreateIllegalMultipleTargetsNonCallFunction},
        {"check_assign_stmt_empty_non_call", &CreateIllegalEmptyTargetNonCallFunction},
        {"check_type_dynamic_tile_shape", &CreateIllegalDynamicTileShapeFunction},
        {"check_type_dynamic_mutex_shape", &CreateIllegalDynamicMutexTileShapeFunction},
        {"check_type_non2d_tile", &CreateIllegalNon2DTileShapeFunction},
        {"check_type_non2d_mutex", &CreateIllegalNon2DMutexTileShapeFunction},
        {"check_return_types_simt_tuple", &CreateIllegalSimtCalleeReturnTupleFunction},
        {"check_return_types_simt_vf", &CreateIllegalSimtVfReturnValueFunction},
        {"check_params_valueless", &CreateIllegalValuelessParamFunction},
    };
    TestInvalidUcg("test_unified_codegen_cpp_data", cases);
}

TEST(UnifiedCodeGenCppTest, StandaloneStatement)
{
    std::string output;
    UnifiedCodeGenCpp(output, CreateStandaloneAssignStmt());
    EXPECT_NE(output.find("int32_t z;"), std::string::npos);
    EXPECT_NE(output.find("PYPTO_ASSIGN(z, PYPTO_SCALAR_ADD(x, y));"), std::string::npos);
}

TEST(UnifiedCodeGenCppTest, IfYieldInvalidIsIgnored)
{
    auto cond = std::make_shared<const ir::Var>("c", std::make_shared<const ir::ScalarType>(ir::DataType::BOOL),
                                                ir::Span::Unknown());
    auto y = std::make_shared<const ir::Var>("y", std::make_shared<const ir::ScalarType>(ir::DataType::INT32),
                                             ir::Span::Unknown());
    auto thenBody = std::make_shared<const ir::YieldStmt>(
        std::vector<ir::ExprPtr>{std::make_shared<const ir::ConstInt>(1, ir::DataType::INT32, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto elseBody = std::make_shared<const ir::YieldStmt>(
        std::vector<ir::ExprPtr>{std::make_shared<const ir::InvalidExpr>(ir::Span::Unknown())}, ir::Span::Unknown());
    auto ifStmt = std::make_shared<const ir::IfStmt>(cond, thenBody, elseBody, std::vector<ir::VarPtr>{y},
                                                     ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            ifStmt, std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{y}, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto function = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{cond},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown());

    std::string output;
    UnifiedCodeGenCpp(output, function);
    EXPECT_NE(output.find("if (c) {"), std::string::npos);
    EXPECT_NE(output.find("y = 1;"), std::string::npos);
    EXPECT_EQ(output.find("invalid"), std::string::npos);
}

TEST(UnifiedCodeGenCppTest, InvalidExprOutsideYieldIsRejected)
{
    auto invalid = std::make_shared<const ir::InvalidExpr>(ir::Span::Unknown());
    auto body = std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{invalid}, ir::Span::Unknown());
    auto function = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown());

    std::string output;
    try {
        UnifiedCodeGenCpp(output, function);
        FAIL() << "expected InvalidExpr outside if yield to be rejected";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("invalid expression is only allowed in if yield"), std::string::npos);
    }
}

} // namespace
} // namespace codegen
} // namespace pypto
