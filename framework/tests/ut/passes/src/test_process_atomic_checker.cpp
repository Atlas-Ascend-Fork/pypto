/**

Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

/*!

\file test_process_atomic_checker.cpp
\brief Unit test for ProcessAtomic pass checker
*/
#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include "interface/configs/config_manager.h"
#include "interface/function/function.h"
#include "interface/inner/tilefwk.h"
#include "interface/operation/opcode.h"
#include "interface/tensor/irbuilder.h"
#include "passes/tile_graph_pass/graph_optimization/process_atomic.h"
#include "tilefwk/tilefwk.h"

using namespace npu::tile_fwk;
namespace npu {
namespace tile_fwk {
class TestProcessAtomicChecker : public ::testing::Test {
public:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_EXECUTE_GRAPH);
        config::SetHostConfig(KEY_STRATEGY, "ProcessAtomicCheckerTestStrategy");
        config::SetPlatformConfig(KEY_ENABLE_COST_MODEL, false);
    }
    void TearDown() override {}
};

/*
t1{16,16}, t2{16,16} -> A_MUL_B -> o1{16,16}, o2{16,16}
An A_MUL_B op must have exactly one output. This op has two, so PreCheck reports the
actual output num and fails.
*/
TEST_F(TestProcessAtomicChecker, MulOpWithTwoOutputsFailsPreCheck)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestMulOpTwoOutputs",
                                                      "TestMulOpTwoOutputs", nullptr);
    ASSERT_TRUE(currFunctionPtr != nullptr);
    std::vector<int64_t> shape = {16, 16};
    auto t1 = IRBuilder().CreateTensorVar(DT_FP32, shape);
    auto t2 = IRBuilder().CreateTensorVar(DT_FP32, shape);
    auto o1 = IRBuilder().CreateTensorVar(DT_FP32, shape);
    auto o2 = IRBuilder().CreateTensorVar(DT_FP32, shape);
    IRBuilder().CreateTensorOpStmt(*currFunctionPtr, Opcode::OP_A_MUL_B, {t1, t2}, {o1, o2});
    currFunctionPtr->inCasts_.push_back(t1);
    currFunctionPtr->inCasts_.push_back(t2);
    currFunctionPtr->outCasts_.push_back(o1);
    currFunctionPtr->outCasts_.push_back(o2);

    ProcessAtomic processAtomic;
    EXPECT_EQ(processAtomic.PreCheck(*currFunctionPtr), FAILED);
}
} // namespace tile_fwk
} // namespace npu
