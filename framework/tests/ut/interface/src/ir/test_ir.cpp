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
 * \file test_ir.cpp
 * \brief Unit tests for IRCHECK macros, structural comparison, and scalar/pipe type conversions
 */

#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "core/dtype.h"
#include "core/ir_error.h"
#include "core/logging.h"
#include "ir/core.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/pipe.h"
#include "ir/scalar_expr.h"
#include "ir/stmt.h"
#include "ir/transforms/structural_comparison.h"
#include "ir/type.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace ir {

// Helper: shorthand for constructing shared ScalarType
static TypePtr Scalar(DataType dt) { return std::make_shared<ScalarType>(dt); }

// ============================================================================
// IRCHECK / INTERNAL_CHECK Tests
// ============================================================================

class IRCheckTest : public testing::Test {};

TEST_F(IRCheckTest, TestCheckPass) { IRCHECK(true) << "should not throw"; }

TEST_F(IRCheckTest, TestCheckFail) { ASSERT_THROW(IRCHECK(false) << "test check message", ValueError); }

TEST_F(IRCheckTest, TestInternalCheckPass) { INTERNAL_CHECK(true) << "should not throw"; }

TEST_F(IRCheckTest, TestInternalCheckFail)
{
    ASSERT_THROW(INTERNAL_CHECK(false) << "test internal check message", InternalError);
}

// ============================================================================
// Structural Hash / Equal Tests
// ============================================================================

class IRStructuralTest : public testing::Test {
protected:
    Span sp = Span("test", 1, 1);
};

TEST_F(IRStructuralTest, TestStringLiteralEqualAndHash)
{
    auto a = std::make_shared<ConstStringLiteral>("a=%d\n", sp);
    auto b = std::make_shared<ConstStringLiteral>("a=%d\n", sp);
    auto c = std::make_shared<ConstStringLiteral>("a=%f\n", sp);
    auto na = std::static_pointer_cast<const IRNode>(a);
    auto nb = std::static_pointer_cast<const IRNode>(b);
    auto nc = std::static_pointer_cast<const IRNode>(c);
    ASSERT_TRUE(structural_equal(na, nb));
    ASSERT_EQ(structural_hash(na), structural_hash(nb));
    ASSERT_FALSE(structural_equal(na, nc));
}

TEST_F(IRStructuralTest, TestHashIgnoresSpan)
{
    auto a = std::make_shared<Var>("x", Scalar(DataType::INT32), Span("file_a", 1, 1));
    auto b = std::make_shared<Var>("x", Scalar(DataType::INT32), Span("file_b", 99, 99));
    ASSERT_EQ(structural_hash(std::static_pointer_cast<const IRNode>(a)),
              structural_hash(std::static_pointer_cast<const IRNode>(b)));
}

TEST_F(IRStructuralTest, TestEqualIdenticalNodes)
{
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    auto b = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    ASSERT_TRUE(structural_equal(std::static_pointer_cast<const IRNode>(a), std::static_pointer_cast<const IRNode>(b)));
}

TEST_F(IRStructuralTest, TestEqualDifferentNodes)
{
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    auto b = std::make_shared<ConstInt>(99, DataType::INT32, sp);
    ASSERT_FALSE(
        structural_equal(std::static_pointer_cast<const IRNode>(a), std::static_pointer_cast<const IRNode>(b)));
}

TEST_F(IRStructuralTest, TestEqualIgnoresSpan)
{
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, Span("f1", 1, 1));
    auto b = std::make_shared<ConstInt>(42, DataType::INT32, Span("f2", 99, 99));
    ASSERT_TRUE(structural_equal(std::static_pointer_cast<const IRNode>(a), std::static_pointer_cast<const IRNode>(b)));
}

TEST_F(IRStructuralTest, TestEqualAutoMapping)
{
    auto x = std::make_shared<Var>("x", Scalar(DataType::INT32), sp);
    auto y = std::make_shared<Var>("y", Scalar(DataType::INT32), sp);
    auto one = std::make_shared<ConstInt>(1, DataType::INT32, sp);

    auto exprX = std::make_shared<Add>(x, one, DataType::INT32, sp);
    auto exprY = std::make_shared<Add>(y, one, DataType::INT32, sp);

    ASSERT_FALSE(structural_equal(std::static_pointer_cast<const IRNode>(exprX),
                                  std::static_pointer_cast<const IRNode>(exprY), false));
    ASSERT_TRUE(structural_equal(std::static_pointer_cast<const IRNode>(exprX),
                                 std::static_pointer_cast<const IRNode>(exprY), true));
}

TEST_F(IRStructuralTest, TestHashAutoMapping)
{
    auto x = std::make_shared<Var>("x", Scalar(DataType::INT32), sp);
    auto y = std::make_shared<Var>("y", Scalar(DataType::INT32), sp);

    ASSERT_NE(structural_hash(std::static_pointer_cast<const IRNode>(x), false),
              structural_hash(std::static_pointer_cast<const IRNode>(y), false));
    ASSERT_EQ(structural_hash(std::static_pointer_cast<const IRNode>(x), true),
              structural_hash(std::static_pointer_cast<const IRNode>(y), true));
}

TEST_F(IRStructuralTest, TestAssertStructuralEqualPass)
{
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    auto b = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    ASSERT_NO_THROW(
        assert_structural_equal(std::static_pointer_cast<const IRNode>(a), std::static_pointer_cast<const IRNode>(b)));
}

TEST_F(IRStructuralTest, TestAssertStructuralEqualFail)
{
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    auto b = std::make_shared<ConstInt>(99, DataType::INT32, sp);
    ASSERT_THROW(
        assert_structural_equal(std::static_pointer_cast<const IRNode>(a), std::static_pointer_cast<const IRNode>(b)),
        npu::tile_fwk::Error);
}

TEST_F(IRStructuralTest, TestHashType)
{
    auto t1 = std::make_shared<ScalarType>(DataType::INT32);
    auto t2 = std::make_shared<ScalarType>(DataType::INT32);
    auto t3 = std::make_shared<ScalarType>(DataType::FP32);

    ASSERT_EQ(structural_hash(t1), structural_hash(t2));
    ASSERT_NE(structural_hash(t1), structural_hash(t3));
}

TEST_F(IRStructuralTest, TestEqualType)
{
    auto t1 = std::make_shared<ScalarType>(DataType::INT32);
    auto t2 = std::make_shared<ScalarType>(DataType::INT32);
    auto t3 = std::make_shared<ScalarType>(DataType::FP32);

    ASSERT_TRUE(structural_equal(t1, t2));
    ASSERT_FALSE(structural_equal(t1, t3));
}

TEST_F(IRStructuralTest, TestAssertStructuralEqualTypePass)
{
    auto t1 = std::make_shared<ScalarType>(DataType::INT32);
    auto t2 = std::make_shared<ScalarType>(DataType::INT32);
    ASSERT_NO_THROW(assert_structural_equal(t1, t2));
}

TEST_F(IRStructuralTest, TestAssertStructuralEqualTypeFail)
{
    auto t1 = std::make_shared<ScalarType>(DataType::INT32);
    auto t2 = std::make_shared<ScalarType>(DataType::FP32);
    ASSERT_THROW(assert_structural_equal(t1, t2), npu::tile_fwk::Error);
}

TEST_F(IRStructuralTest, TestEqualComplexExpressions)
{
    auto a = std::make_shared<ConstInt>(1, DataType::INT32, sp);
    auto b = std::make_shared<ConstInt>(2, DataType::INT32, sp);
    auto add1 = std::make_shared<Add>(a, b, DataType::INT32, sp);
    auto add2 = std::make_shared<Add>(a, b, DataType::INT32, sp);
    auto sub1 = std::make_shared<Sub>(a, b, DataType::INT32, sp);

    ASSERT_TRUE(
        structural_equal(std::static_pointer_cast<const IRNode>(add1), std::static_pointer_cast<const IRNode>(add2)));
    ASSERT_FALSE(
        structural_equal(std::static_pointer_cast<const IRNode>(add1), std::static_pointer_cast<const IRNode>(sub1)));
}

TEST_F(IRStructuralTest, TestEqualNestedStatements)
{
    auto x = std::make_shared<Var>("x", Scalar(DataType::INT32), sp);
    auto val = std::make_shared<ConstInt>(42, DataType::INT32, sp);
    auto assign = std::make_shared<AssignStmt>(std::vector<VarPtr>{x}, val, sp);

    auto seq1 = std::make_shared<SeqStmts>(std::vector<StmtPtr>{assign}, sp);
    auto seq2 = std::make_shared<SeqStmts>(std::vector<StmtPtr>{assign}, sp);

    ASSERT_TRUE(
        structural_equal(std::static_pointer_cast<const IRNode>(seq1), std::static_pointer_cast<const IRNode>(seq2)));
}

// ============================================================================
// FunctionType conversion tests
// ============================================================================

TEST_F(IRCheckTest, TestFunctionTypeToString)
{
    ASSERT_EQ(FunctionTypeToString(FunctionType::OPAQUE), "Opaque");
    ASSERT_EQ(FunctionTypeToString(FunctionType::ORCHESTRATION), "Orchestration");
    ASSERT_EQ(FunctionTypeToString(FunctionType::IN_CORE), "InCore");
    ASSERT_EQ(FunctionTypeToString(FunctionType::HELPER), "Helper");
    ASSERT_EQ(FunctionTypeToString(FunctionType::SIMT_VF), "SimtVF");
    ASSERT_EQ(FunctionTypeToString(FunctionType::SIMT_CALLEE), "SimtCallee");
    ASSERT_EQ(FunctionTypeToString(FunctionType::SIMT_KERNEL), "SimtKernel");
    ASSERT_EQ(FunctionTypeToString(FunctionType::AICPU_KERNEL), "AicpuKernel");
    ASSERT_EQ(FunctionTypeToString(static_cast<FunctionType>(999)), "Unknown");
}

TEST_F(IRCheckTest, TestStringToFunctionType)
{
    ASSERT_EQ(StringToFunctionType("Opaque").value(), FunctionType::OPAQUE);
    ASSERT_EQ(StringToFunctionType("Orchestration").value(), FunctionType::ORCHESTRATION);
    ASSERT_EQ(StringToFunctionType("InCore").value(), FunctionType::IN_CORE);
    ASSERT_EQ(StringToFunctionType("Helper").value(), FunctionType::HELPER);
    ASSERT_EQ(StringToFunctionType("SimtVF").value(), FunctionType::SIMT_VF);
    ASSERT_EQ(StringToFunctionType("SimtCallee").value(), FunctionType::SIMT_CALLEE);
    ASSERT_EQ(StringToFunctionType("SimtKernel").value(), FunctionType::SIMT_KERNEL);
    ASSERT_EQ(StringToFunctionType("AicpuKernel").value(), FunctionType::AICPU_KERNEL);
    ASSERT_FALSE(StringToFunctionType("Invalid").has_value());
}

TEST_F(IRCheckTest, TestPipeTypeToString)
{
    ASSERT_EQ(PipeTypeToString(PipeType::MTE1), "MTE1");
    ASSERT_EQ(PipeTypeToString(PipeType::MTE2), "MTE2");
    ASSERT_EQ(PipeTypeToString(PipeType::MTE3), "MTE3");
    ASSERT_EQ(PipeTypeToString(PipeType::M), "M");
    ASSERT_EQ(PipeTypeToString(PipeType::V), "V");
    ASSERT_EQ(PipeTypeToString(PipeType::S), "S");
    ASSERT_EQ(PipeTypeToString(PipeType::FIX), "FIX");
    ASSERT_EQ(PipeTypeToString(PipeType::ALL), "ALL");
    ASSERT_THROW(PipeTypeToString(static_cast<PipeType>(999)), TypeError);
}

} // namespace ir
} // namespace pypto
