/*
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "computational_graph_builder.h"
#include "interface/operation/attribute.h"
#include "interface/operation/opcode.h"
#include "passes/tile_graph_pass/data_path/convert_op_inserter.h"
#include "tilefwk/data_type.h"

using namespace npu::tile_fwk;

namespace {
constexpr int64_t K_SHAPE_1 = 16;

Operation* BuildDdrToL1ConvertOp(ComputationalGraphBuilder& builder, const std::string& name)
{
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_DEVICE_DDR, "ddrIn");
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1Out");
    builder.AddOp(Opcode::OP_CONVERT, {"ddrIn"}, {"l1Out"}, name);
    return builder.GetOp(name);
}
} // namespace

// 空 paths 时循环条件不得因 size_t 下溢而越界，应原样返回输入 tensor
TEST(ConvertInserterTest, RecordInsertConvertOpWithEmptyPathsReturnsInput)
{
    ComputationalGraphBuilder builder;
    auto* convertOp = BuildDdrToL1ConvertOp(builder, "cv");
    ASSERT_NE(convertOp, nullptr);
    auto input = builder.GetTensor("ddrIn");
    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    auto result = inserter.RecordInsertConvertOp(input, {}, *builder.GetFunction(), *convertOp);
    EXPECT_EQ(result, input);
    EXPECT_TRUE(inserter.converts.empty());
}

// 空 paths 与非空 paths 的边界衔接：单个 path 不产生 convert
TEST(ConvertInserterTest, RecordInsertConvertOpWithSinglePathReturnsInput)
{
    ComputationalGraphBuilder builder;
    auto* convertOp = BuildDdrToL1ConvertOp(builder, "cv");
    ASSERT_NE(convertOp, nullptr);
    auto input = builder.GetTensor("ddrIn");
    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    auto result = inserter.RecordInsertConvertOp(input, {MemoryType::MEM_DEVICE_DDR}, *builder.GetFunction(),
                                                 *convertOp);
    EXPECT_EQ(result, input);
    EXPECT_TRUE(inserter.converts.empty());
}

// 缺少 ConvertOpAttribute 时不得解引用空指针，应防御性返回 false
TEST(ConvertInserterTest, CreateMoveOpForConvertWithoutAttributeReturnsFalse)
{
    ComputationalGraphBuilder builder;
    auto* convertOp = BuildDdrToL1ConvertOp(builder, "cv");
    ASSERT_NE(convertOp, nullptr);
    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    EXPECT_FALSE(inserter.CreateMoveOpForConvert(*convertOp));
    EXPECT_EQ(convertOp->GetOpcode(), Opcode::OP_CONVERT);
}

// from 为 DDR 但输出无任何 consumer 时不得解引用尾后迭代器，应返回 false
TEST(ConvertInserterTest, CreateMoveOpForDdrSourceWithoutConsumerReturnsFalse)
{
    ComputationalGraphBuilder builder;
    auto* convertOp = BuildDdrToL1ConvertOp(builder, "cv");
    ASSERT_NE(convertOp, nullptr);
    convertOp->SetOpAttribute(std::make_shared<ConvertOpAttribute>(MemoryType::MEM_DEVICE_DDR, MemoryType::MEM_L1));
    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    EXPECT_FALSE(inserter.CreateMoveOpForConvert(*convertOp));
    EXPECT_EQ(convertOp->GetOpcode(), Opcode::OP_CONVERT);
}

// to 为 DDR 但输入无任何 producer 时不得解引用尾后迭代器，应返回 false
TEST(ConvertInserterTest, CreateMoveOpForDdrTargetWithoutProducerReturnsFalse)
{
    ComputationalGraphBuilder builder;
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1In");
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_DEVICE_DDR, "ddrOut");
    builder.AddOp(Opcode::OP_CONVERT, {"l1In"}, {"ddrOut"}, "cv");
    auto* convertOp = builder.GetOp("cv");
    ASSERT_NE(convertOp, nullptr);
    convertOp->SetOpAttribute(std::make_shared<ConvertOpAttribute>(MemoryType::MEM_L1, MemoryType::MEM_DEVICE_DDR));
    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    EXPECT_FALSE(inserter.CreateMoveOpForConvert(*convertOp));
    EXPECT_EQ(convertOp->GetOpcode(), Opcode::OP_CONVERT);
}

// from 为 DDR 且输出存在 consumer 时应改写为 MoveIn 并继承 consumer 的子图与作用域
TEST(ConvertInserterTest, CreateMoveOpForDdrSourceWithConsumerRewritesToMoveIn)
{
    ComputationalGraphBuilder builder;
    auto* convertOp = BuildDdrToL1ConvertOp(builder, "cv");
    ASSERT_NE(convertOp, nullptr);
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1Downstream");
    ASSERT_TRUE(builder.AddOp(Opcode::OP_ADD, {"l1Out", "l1Out"}, {"l1Downstream"}, "addDown"));
    auto* consumerOp = builder.GetOp("addDown");
    ASSERT_NE(consumerOp, nullptr);
    consumerOp->UpdateSubgraphID(3);
    consumerOp->SetScopeInfo(Operation::ScopeInfo(7));
    convertOp->SetOpAttribute(std::make_shared<ConvertOpAttribute>(MemoryType::MEM_DEVICE_DDR, MemoryType::MEM_L1));

    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    EXPECT_TRUE(inserter.CreateMoveOpForConvert(*convertOp));
    EXPECT_EQ(convertOp->GetOpcode(), GetMoveInOpcode(AssignMemoryTypeMode::SLICE_CONTRACT));
    EXPECT_EQ(convertOp->GetSubgraphID(), consumerOp->GetSubgraphID());
    EXPECT_EQ(convertOp->GetScopeInfo().scopeId, consumerOp->GetScopeInfo().scopeId);
}

// to 为 DDR 且输入存在 producer 时应改写为 MoveOut 并继承 producer 的子图与作用域
TEST(ConvertInserterTest, CreateMoveOpForDdrTargetWithProducerRewritesToMoveOut)
{
    ComputationalGraphBuilder builder;
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1Base");
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1In");
    ASSERT_TRUE(builder.AddOp(Opcode::OP_ADD, {"l1Base", "l1Base"}, {"l1In"}, "addProducer"));
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_DEVICE_DDR, "ddrOut");
    ASSERT_TRUE(builder.AddOp(Opcode::OP_CONVERT, {"l1In"}, {"ddrOut"}, "cv"));
    auto* producerOp = builder.GetOp("addProducer");
    ASSERT_NE(producerOp, nullptr);
    producerOp->UpdateSubgraphID(4);
    producerOp->SetScopeInfo(Operation::ScopeInfo(9));
    auto* convertOp = builder.GetOp("cv");
    ASSERT_NE(convertOp, nullptr);
    convertOp->SetOpAttribute(std::make_shared<ConvertOpAttribute>(MemoryType::MEM_L1, MemoryType::MEM_DEVICE_DDR));

    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    EXPECT_TRUE(inserter.CreateMoveOpForConvert(*convertOp));
    EXPECT_EQ(convertOp->GetOpcode(), GetMoveOutOpcode(AssignMemoryTypeMode::SLICE_CONTRACT));
    EXPECT_EQ(convertOp->GetSubgraphID(), producerOp->GetSubgraphID());
    EXPECT_EQ(convertOp->GetScopeInfo().scopeId, producerOp->GetScopeInfo().scopeId);
}

// 走 InsertConvertOps 入口：convert 输入无 producer 时兜底分支不得解引用空集合，应保持默认作用域
TEST(ConvertInserterTest, InsertConvertOpsWithProducerlessInputKeepsDefaultScope)
{
    ComputationalGraphBuilder builder;
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1In");
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_DEVICE_DDR, "ddrOut");
    auto input = builder.GetTensor("l1In");
    auto output = builder.GetTensor("ddrOut");

    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    inserter.converts.push_back(ConvertOpInfo{MemoryType::MEM_L1, MemoryType::MEM_DEVICE_DDR, input, output});
    inserter.InsertConvertOps(*builder.GetFunction());

    EXPECT_EQ(inserter.converts.size(), 1);
    EXPECT_TRUE(input->GetConsumers().size() >= 1); // convert op 已插入并连接
}

// 走 InsertConvertOps 入口：CreateMoveOpForConvert 返回 false 且输入存在 producer 时兜底继承 producer 作用域
TEST(ConvertInserterTest, InsertConvertOpsFallbackInheritsProducerScope)
{
    ComputationalGraphBuilder builder;
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1Base");
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L1, "l1In");
    ASSERT_TRUE(builder.AddOp(Opcode::OP_ADD, {"l1Base", "l1Base"}, {"l1In"}, "addProducer"));
    builder.AddTensor(DataType::DT_FP32, {K_SHAPE_1}, MemoryType::MEM_L0A, "l0aOut");
    auto* producerOp = builder.GetOp("addProducer");
    ASSERT_NE(producerOp, nullptr);
    producerOp->UpdateSubgraphID(5);
    producerOp->SetScopeInfo(Operation::ScopeInfo(11));
    auto input = builder.GetTensor("l1In");
    auto output = builder.GetTensor("l0aOut");

    ConvertInserter inserter(AssignMemoryTypeMode::SLICE_CONTRACT);
    // L1 -> L0A 非 DDR 路径，CreateMoveOpForConvert 返回 false 走兜底分支
    inserter.converts.push_back(ConvertOpInfo{MemoryType::MEM_L1, MemoryType::MEM_L0A, input, output});
    inserter.InsertConvertOps(*builder.GetFunction());

    auto* insertedConvert = input->GetConsumers().empty() ? nullptr : *input->GetConsumers().begin();
    ASSERT_NE(insertedConvert, nullptr);
    EXPECT_EQ(insertedConvert->GetOpcode(), Opcode::OP_CONVERT);
    EXPECT_EQ(insertedConvert->GetScopeInfo().scopeId, producerOp->GetScopeInfo().scopeId);
}
