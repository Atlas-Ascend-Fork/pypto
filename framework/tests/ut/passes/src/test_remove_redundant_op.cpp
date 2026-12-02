/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_remove_redundant_op.cpp
 * \brief Unit test for RemoveRedundantOp pass.
 */

#include "gtest/gtest.h"
#include "symbolic_scalar_test_utils.h"
#include "tilefwk/tilefwk_op.h"
#include "interface/function/function.h"
#include "tilefwk/tilefwk.h"
#include "interface/inner/tilefwk.h"
#include "passes/pass_mgr/pass_manager.h"
#include "interface/configs/config_manager.h"
#include "ut_json/ut_json_tool.h"
#include "passes/tile_graph_pass/graph_optimization/remove_redundant_op.h"
#include "passes/pass_check/remove_redundant_op_checker.h"
#include "computational_graph_builder.h"
#include "interface/operation/attribute.h"
#include <fstream>
#include <vector>
#include <string>
#include "interface/tensor/irbuilder.h"

using namespace npu::tile_fwk;

void PrintGraphInfoRemoveRedundantOp(Function* func)
{
    std::cout << "func->Operations().size() = " << func->Operations().size() << std::endl;
    for (auto& op : func->Operations()) {
        std::cout << "Op:" << op.GetOpMagic() << " " << op.GetOpcodeStr() << std::endl;
        std::cout << "input operation:";
        for (const std::shared_ptr<LogicalTensor>& input_tensor : op.GetIOperands()) {
            for (const auto& item_op : input_tensor->GetProducers()) {
                std::cout << "(" << item_op->opmagic << ", " << item_op->GetOpcodeStr() << ") ";
            }
        }
        std::cout << std::endl << "output operation:";
        for (const std::shared_ptr<LogicalTensor>& output_tensor : op.GetOOperands()) {
            for (const auto& item_op : output_tensor->GetConsumers()) {
                std::cout << "(" << item_op->opmagic << ", " << item_op->GetOpcodeStr() << ") ";
            }
        }
        std::cout << std::endl;
    }
}

void SetUpPassStrategy()
{
    PassManager& passManager = PassManager::Instance();
    passManager.RegisterStrategy("RemoveRedundantOpTestStrategy",
                                 {
                                     {"RemoveRedundantReshape", PassName::REMOVE_REDUNDANT_RESHAPE},
                                     {"InferMemoryConflict", PassName::INFER_MEMORY_CONFLICT},
                                     {"ExpandFunction", PassName::EXPAND_FUNCTION},
                                     {"DuplicateOp", PassName::DUPLICATE_OP},
                                     {"MergeViewAssemble", PassName::MERGE_VIEW_ASSEMBLE},
                                     {"SplitLargeFanoutTensor", PassName::SPLIT_LARGE_FANOUT_TENSOR},
                                     {"SplitReshape", PassName::SPLIT_RESHAPE},
                                     {"AssignMemoryType", PassName::ASSIGN_MEMORY_TYPE},
                                 });
}

class RemoveRedundantOpTest : public testing::Test {
public:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_EXECUTE_GRAPH);
        config::SetHostConfig(KEY_STRATEGY, "RemoveRedundantOpTestStrategy");
        config::SetPlatformConfig(KEY_ENABLE_COST_MODEL, false);
    }
    void TearDown() override {}
};

TEST_F(RemoveRedundantOpTest, TestIntermediateOutcast)
{
    config::SetHostOption(COMPILE_STAGE, CS_EXECUTE_GRAPH);
    int bs = 1;
    int n = 32;
    int d = 128;
    std::vector<int64_t> shape{bs, n, d};
    std::vector<int64_t> resShape{bs, n, d};
    SetUpPassStrategy();
    ConfigManager::Instance();

    Tensor input(DataType::DT_FP32, shape, "input");
    Tensor output(DataType::DT_FP32, resShape, "res");
    Tensor output_add(DataType::DT_FP32, resShape, "res_add");
    config::SetBuildStatic(true);
    FUNCTION("RemoveRedundantOpFunction", {input, output, output_add})
    {
        TileShape::Current().SetVecTile(1, 32, 128);
        output = Transpose(input, {0, 1});
        TileShape::Current().SetVecTile(8, 1, 128);
        output_add = Add(output, Element(DataType::DT_FP32, 0.0));
    }

    Function* func = Program::GetInstance().GetFunctionByRawName("TENSOR_RemoveRedundantOpFunction");
    npu::tile_fwk::RemoveRedundantOp removeRedundantOp;
    auto oriOpList = func->Operations(true);
    // The legacy stopper retains the intermediate Assemble; its tiled readers become SLICE ops.
    EXPECT_EQ(oriOpList.size(), 16) << "Before the Pass, there should be 16 operations";
    int ori_view_count = 0;
    int ori_assemble_count = 0;
    for (auto& op : oriOpList) {
        if (op.GetOpcode() == Opcode::OP_VIEW) {
            ori_view_count += 1;
        } else if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            ori_assemble_count += 1;
        }
    }
    EXPECT_EQ(ori_view_count, 0) << "There should be 0 VIEW ops before RemoveRedundantOp";
    EXPECT_EQ(ori_assemble_count, 2) << "There should be 2 ASSEMBLE ops before RemoveRedundantOp";
    EXPECT_EQ(removeRedundantOp.PreCheck(*func), SUCCESS);
    EXPECT_EQ(removeRedundantOp.RunOnFunction(*func), SUCCESS);
    EXPECT_EQ(removeRedundantOp.PostCheck(*func), SUCCESS);
    PrintGraphInfoRemoveRedundantOp(func);
    // ================== Verify the effect of the Pass ==================
    auto updated_operations = func->Operations(true);
    int opSize = 15;
    EXPECT_EQ(updated_operations.size(), opSize) << "After the Pass, there should be 15 operations";
    EXPECT_EQ(updated_operations[0].GetOpcode(), Opcode::OP_SLICE) << "The first operation should be SILCE";
    int view_count = 0;
    int assemble_count = 0;

    for (auto& op : updated_operations) {
        if (op.GetOpcode() == Opcode::OP_VIEW) {
            view_count += 1;
        } else if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            assemble_count += 1;
        }
    }
    EXPECT_EQ(view_count, 0) << "There should be 0 VIEW ops after RemoveRedundantOp";
    EXPECT_EQ(assemble_count, 1) << "There should be 1 Assemble op after RemoveRedundantOp";
    const auto& outcasts = func->GetOutcast();
    ASSERT_GE(outcasts.size(), 2U);
    ASSERT_EQ(outcasts[0]->GetProducers().size(), 1U);
    // Keep the outcast ASSEMBLE when its input also feeds internal consumers.
    const auto* outcastAssemble = *outcasts[0]->GetProducers().begin();
    EXPECT_EQ(outcastAssemble->GetOpcode(), Opcode::OP_ASSEMBLE);
    ASSERT_EQ(outcastAssemble->GetIOperands().size(), 1U);
    EXPECT_GT(outcastAssemble->GetIOperands().front()->GetConsumers().size(), 1U);
    EXPECT_TRUE(outcasts[0]->GetConsumers().empty());
    const auto& validShape = outcasts[0]->GetDynValidShape();
    ASSERT_EQ(validShape.size(), resShape.size());
    EXPECT_EQ(validShape[0].Simplify().Concrete(), n);
    EXPECT_EQ(validShape[1].Simplify().Concrete(), bs);
    EXPECT_EQ(validShape[2].Simplify().Concrete(), d);
}

TEST_F(RemoveRedundantOpTest, TestInternalAssembleView)
{
    config::SetHostOption(COMPILE_STAGE, CS_EXECUTE_GRAPH);
    int bs = 4;
    int n = 32;
    int d = 128;
    std::vector<int64_t> shape{bs, n, d};
    std::vector<int64_t> resShape{bs, n, d};
    SetUpPassStrategy();
    ConfigManager::Instance();

    Tensor input(DataType::DT_FP32, shape, "input");
    Tensor output(DataType::DT_FP32, resShape, "res");
    config::SetBuildStatic(true);
    FUNCTION("RemoveRedundantOpFunction", {input, output})
    {
        TileShape::Current().SetVecTile(1, 32, 128);
        auto tmp = Transpose(input, {0, 1}); // [32, 4, 128]
        TileShape::Current().SetVecTile(8, 1, 64);
        output = Add(tmp, Element(DataType::DT_FP32, 3.0));
    }

    Function* func = Program::GetInstance().GetFunctionByRawName("TENSOR_RemoveRedundantOpFunction");
    npu::tile_fwk::RemoveRedundantOp removeRedundantOp;
    removeRedundantOp.PreCheck(*func);
    removeRedundantOp.RunOnFunction(*func);
    removeRedundantOp.PostCheck(*func);
    PrintGraphInfoRemoveRedundantOp(func);
    // ================== Verify the effect of the Pass ==================
    auto updated_operations = func->Operations(true);
    int view_count = 0;
    int assemble_count = 0;

    for (auto& op : updated_operations) {
        if (op.GetOpcode() == Opcode::OP_VIEW) {
            view_count += 1;
        } else if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            assemble_count += 1;
        }
    }
    EXPECT_EQ(view_count, 32) << "VIEW op should be removed in RemoveRedundantOp";
    EXPECT_EQ(assemble_count, 0) << "ASSEMBLE op should be removed in RemoveRedundantOp";
}

std::shared_ptr<Function> SetUpParallelAssembleWithReshapeGraph()
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "ProcessRedundantOpParallelAssembleWithReshape",
                                           "ProcessRedundantOpParallelAssembleWithReshape", nullptr);

    std::vector<int64_t> inputShape = {32, 128};
    std::vector<int64_t> outputShape1 = {64, 128};
    std::vector<int64_t> outputShape2 = {32, 128};

    auto oriInput = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inputShape,
                                                               CreateTestConstIntVector(inputShape));
    oriInput->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto sharedInput = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inputShape,
                                                                  CreateTestConstIntVector(inputShape));
    sharedInput->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto anotherInput = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inputShape,
                                                                   CreateTestConstIntVector(inputShape));
    anotherInput->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto outputA = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, outputShape1,
                                                              CreateTestConstIntVector(outputShape1));
    outputA->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto outputB = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, outputShape2,
                                                              CreateTestConstIntVector(outputShape2));
    outputB->SetMemoryTypeBoth(MemoryType::MEM_UB, true);

    IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ADDS, {oriInput}, {sharedInput});
    IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ADDS, {oriInput}, {anotherInput});

    auto& assemble1 = IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ASSEMBLE, {anotherInput}, {outputA});
    assemble1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(std::vector<int64_t>{0, 0}));
    auto& assemble2 = IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ASSEMBLE, {sharedInput}, {outputA});
    assemble2.SetOpAttribute(std::make_shared<AssembleOpAttribute>(std::vector<int64_t>{32, 0}));
    auto& assemble3 = IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ASSEMBLE, {sharedInput}, {outputB});
    assemble3.SetOpAttribute(std::make_shared<AssembleOpAttribute>(std::vector<int64_t>{0, 0}));

    std::vector<int64_t> reshapeShape = {4096};
    auto reshapeOut = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, reshapeShape,
                                                                 CreateTestConstIntVector(reshapeShape));
    reshapeOut->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_RESHAPE, {outputB}, {reshapeOut});

    func->inCasts_.push_back(oriInput);
    func->outCasts_.push_back(outputA);
    func->outCasts_.push_back(reshapeOut);
    return func;
}

TEST_F(RemoveRedundantOpTest, ProcessParallelAssembleWithReshape)
{
    auto currFunctionPtr = SetUpParallelAssembleWithReshapeGraph();
    EXPECT_TRUE(currFunctionPtr != nullptr);

    Function* func = currFunctionPtr.get();
    EXPECT_NE(func, nullptr);

    auto oriOpList = func->Operations(true);
    int oriAssembleCount = 0;
    for (auto& op : oriOpList) {
        if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            oriAssembleCount++;
        }
    }
    EXPECT_EQ(oriAssembleCount, 3) << "Should have 3 ASSEMBLE ops before pass";

    RemoveRedundantOp removeRedundantOp;
    removeRedundantOp.PreCheck(*func);
    removeRedundantOp.RunOnFunction(*func);
    removeRedundantOp.PostCheck(*func);

    auto updatedOps = func->Operations(true);
    int newAssembleCount = 0;
    for (auto& op : updatedOps) {
        if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            newAssembleCount++;
        }
    }
    EXPECT_EQ(newAssembleCount, 2) << "Only ASSEMBLE ops sharing the same output producer group should be preserved";
}

// A trivially removable reshape (equal input/output shapes) that consumes an external token and has no
// external data consumers cannot migrate its token dependency, so MoveTokenDependencyBeforeRemoveOp refuses
// the removal ("Moving token dependency before removing op[%d] would be invalid.") and keeps the reshape.
TEST_F(RemoveRedundantOpTest, ReshapeWithUnmigratableTokenKeptInPlace)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TokenReshapeKeptInPlace", "TokenReshapeKeptInPlace",
                                           nullptr);
    ASSERT_TRUE(func != nullptr);

    std::vector<int64_t> shape = {32, 128};
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto mid = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    mid->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto out = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    out->SetMemoryTypeBoth(MemoryType::MEM_UB, true);

    auto& producer = IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_ADDS, {incast}, {mid});
    auto& reshape = IRBuilder().CreateTensorOpStmt(*func, Opcode::OP_RESHAPE, {mid}, {out});

    func->inCasts_.push_back(incast);
    func->outCasts_.push_back(out);

    // Token produced by the ADDS op and consumed by the reshape; the reshape output (outcast) has no data
    // consumers, so migrating the token to consumers is impossible.
    auto token = IRBuilder().CreateTokenVar(ir::Span::Unknown());
    producer.result_token_ = {token};
    func->GetVarDependency().AddProducer(token, std::static_pointer_cast<const ir::Stmt>(producer.shared_from_this()));
    reshape.tokens_ = {token};
    func->GetVarDependency().AddConsumer(token, std::static_pointer_cast<const ir::Stmt>(reshape.shared_from_this()));

    RemoveRedundantOp removeRedundantOp;
    EXPECT_EQ(removeRedundantOp.RunOnFunction(*func), SUCCESS);

    // in->shape == out->shape makes ProcessReshape mark the reshape removable; the only way it survives is
    // MoveTokenDependencyBeforeRemoveOp returning false (token consumer with no external consumers).
    EXPECT_FALSE(reshape.IsDeleted());
    ASSERT_EQ(out->GetProducers().size(), 1U);
    EXPECT_EQ(*out->GetProducers().begin(), &reshape);
    EXPECT_EQ(reshape.GetIOperands().front(), mid);
}

// 覆盖 RemoveRedundantOpChecker::PostCheckAssemble 的同 shape/内存类型冗余检查失败日志分支
TEST_F(RemoveRedundantOpTest, PostCheckAssembleReportsEqualInOutShape)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "AssembleEqualShape", "AssembleEqualShape",
                                               nullptr);
    const Shape shape = {8, 8};
    auto input = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto midTensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto output = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    input->SetMemoryTypeOriginal(MemoryType::MEM_DEVICE_DDR, true);
    midTensor->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    output->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    // COPY_IN 为 input 提供生产者, 使第一个 ASSEMBLE 通过 producer 检查
    auto& copyIn = IRBuilder().CreateTensorOpStmt(*function, Opcode::OP_COPY_IN, {input}, {midTensor});
    (void)copyIn;
    copyIn.UpdateSubgraphID(0);
    auto& assemble = IRBuilder().CreateTensorOpStmt(*function, Opcode::OP_ASSEMBLE, {midTensor}, {output});
    assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, Offset{0, 0}));
    assemble.UpdateSubgraphID(0);
    function->inCasts_.push_back(input);
    function->outCasts_.push_back(output);

    RemoveRedundantOpChecker checker;
    EXPECT_EQ(checker.DoPostCheck(*function), FAILED);
}
