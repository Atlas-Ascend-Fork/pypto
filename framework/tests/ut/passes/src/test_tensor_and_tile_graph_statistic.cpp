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
 * \file test_expand_function.cpp
 * \brief Unit test for ExpandFunction pass.
 */

#include <gtest/gtest.h>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>

#include "interface/program/tilefwk_program.h"
#include "interface/function/function.h"
#include "passes/statistics/tensor_and_tile_graph_statistic.h"
#include "tilefwk/error_manager.h"
#include "computational_graph_builder.h"
#include "interface/tensor/irbuilder.h"
#include "symbolic_scalar_test_utils.h"

using json = nlohmann::json;
namespace npu::tile_fwk {

Status CalRedundantCopy(Function& function, json& report);

TEST(GraphStatisticsTest, IgnoresCopyInWithSymbolicShapeOrOffset)
{
    Function function(Program::GetInstance(), "symbolic_copy", "symbolic_copy", nullptr);
    ComputationalGraphBuilder graph(&function);
    ASSERT_TRUE(graph.AddTensors(DT_FP32, {16}, {"input", "first", "second", "third"}));
    ASSERT_TRUE(graph.AddOp(Opcode::OP_COPY_IN, {"input"}, {"first"}, "static_copy"));
    const auto shape = OpImmediate::Specified({16});
    const auto offset = OpImmediate::Specified({0});
    const std::vector<OpImmediate> symbolic{OpImmediate(CreateTestScalarVar("dimension"))};
    graph.GetOp("static_copy")->SetOpAttribute(std::make_shared<CopyOpAttribute>(offset, MEM_UB, shape, shape));
    json baseline;
    ASSERT_EQ(CalRedundantCopy(function, baseline), SUCCESS);
    ASSERT_TRUE(graph.AddOp(Opcode::OP_COPY_IN, {"input"}, {"second"}, "dynamic_shape"));
    ASSERT_TRUE(graph.AddOp(Opcode::OP_COPY_IN, {"input"}, {"third"}, "dynamic_offset"));
    graph.GetOp("dynamic_shape")->SetOpAttribute(std::make_shared<CopyOpAttribute>(offset, MEM_UB, symbolic, shape));
    graph.GetOp("dynamic_offset")->SetOpAttribute(std::make_shared<CopyOpAttribute>(symbolic, MEM_UB, shape, shape));
    json report;
    ASSERT_EQ(CalRedundantCopy(function, report), SUCCESS);
    EXPECT_EQ(report.at("redundantCopyCount(Bytes)"), baseline.at("redundantCopyCount(Bytes)"));
}

using LogStrategy = std::function<void(Function&)>;
void Strategy_PeakMemory(Function& func)
{
    func.SetFunctionType(FunctionType::DYNAMIC);
    json j;
    CalcOperatorInfo(func, j);
}

void Strategy_CreateDirFailed(Function& func) { HealthCheckTileGraph(func, "/invalid/readonly/path", ""); }

void Strategy_OpenFileFailed(Function& func) { HealthCheckTileGraph(func, "./", ""); }

void Strategy_AllRemainingLogs(Function& func)
{
    HealthCheckTileGraph(func, "./", "test");
    HealthCheckTensorGraph(func, "./", "test");
}

TEST(AllLogsCover, LOG01_PeakMemory)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "test", "test", nullptr);
    Strategy_PeakMemory(*func);
}

TEST(AllLogsCover, LOG02_CreateDirFailed)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "test", "test", nullptr);
    Strategy_CreateDirFailed(*func);
}

TEST(AllLogsCover, LOG03_OpenFileFailed)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "test", "test", nullptr);
    Strategy_OpenFileFailed(*func);
}

TEST(AllLogsCover, LOG04_TO_12_ALL)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "test", "test", nullptr);
    Strategy_AllRemainingLogs(*func);
}
} // namespace npu::tile_fwk
namespace npu {
namespace tile_fwk {

// tensor_and_tile_graph_statistic.cpp 内的自由函数(外部链接), 补充声明后直接验证
Status CheckTileShapeAIC(Operation* op, std::vector<int>& res);

// 覆盖 CheckTileShapeAIC 的输入 shape 维数不是 2 的日志分支
TEST(AllLogsCover, LOG10_CheckTileShapeAICInvalidShapeDim)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "aic_shape_dim", "aic_shape_dim", nullptr);
    ComputationalGraphBuilder graph(func.get());
    ASSERT_TRUE(graph.AddTensor(DT_FP16, {2, 2, 2}, "mat_a"));
    ASSERT_TRUE(graph.AddTensor(DT_FP16, {2, 2, 2}, "mat_b"));
    ASSERT_TRUE(graph.AddTensor(DT_FP32, {2, 2, 2}, "mat_c"));
    ASSERT_TRUE(graph.AddOp(Opcode::OP_A_MUL_B, {"mat_a", "mat_b"}, {"mat_c"}, "mul"));

    std::vector<int> res;
    EXPECT_EQ(CheckTileShapeAIC(graph.GetOp("mul"), res), FAILED);
}

// 覆盖 HealthCheckTileGraph 的 CalRedundantCopy 失败分支(评审修复的 WARN + 报告标注):
// COPY_IN 无属性时 CalRedundantCopy 返回 FAILED, 日志降级为 WARN 且报告 JSON 写入 redundantCopyStatus
TEST(AllLogsCover, LOG11_HealthCheckTileGraphAnnotatesMissingRedundantCopy)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "test", "test", nullptr);
    const std::vector<int64_t> shape = {8, 8};
    auto gm = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto ub = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    // 用裸 IRBuilder 构造 COPY_IN 且不设置 op 属性(builder 会默认挂 CopyOpAttribute),
    // 触发 CalRedundantCopy 的 "attr is nullptr" 失败分支
    IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_COPY_IN, {gm}, {ub});

    ErrorManager::Instance().OutputErrorMessage(true);
    HealthCheckTileGraph(*func, "./", "ut_missing_redundant");
    std::string errMsg;
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("COPYIN op attr is nullptr, CalRedundantCopy failed!"), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(true);
}

} // namespace tile_fwk
} // namespace npu
