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
 * \file test_replace_tensor.cpp
 * \brief Unit test for ReplaceTensor pass.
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
#include "passes/tile_graph_pass/graph_constraint/replace_tensor.h"
#include "passes/tile_graph_pass/graph_constraint/replace_tensor_hub.h"
#include <algorithm>
#include <fstream>
#include <vector>
#include <string>
#include "computational_graph_builder.h"
#include "interface/tensor/irbuilder.h"
#include "passes/pass_check/replace_tensor_checker.h"

namespace npu {
namespace tile_fwk {
static const uint32_t kNumZero = 0u;
static const uint32_t kNumOne = 1u;
static const uint32_t kNumTwo = 2u;
static const uint32_t kNumThree = 3u;
static const uint32_t kNumFour = 4u;
static const uint32_t kNumFive = 5u;
static const uint32_t kNumSix = 6u;
static const uint32_t kNumEight = 8u;
static const uint32_t kNumTwelve = 12u;
static const uint32_t kNumSixteen = 16u;

namespace {
ir::StmtPtr ToStmt(const Operation& op) { return std::static_pointer_cast<const ir::Stmt>(op.shared_from_this()); }

void CheckTokenDependencies(Function& function)
{
    const auto& dependency = function.GetVarDependency();
    for (auto& op : function.Operations(false)) {
        if (!op.result_token_.empty()) {
            EXPECT_TRUE(dependency.HasProducer(op.result_token_.front(), ToStmt(op)));
        }
        for (const auto& token : op.tokens_) {
            EXPECT_TRUE(dependency.HasConsumer(token, ToStmt(op)));
        }
    }
    for (const auto& [token, entry] : dependency.GetAllDependencies()) {
        EXPECT_FALSE(entry.producers.empty());
        EXPECT_FALSE(entry.consumers.empty());
        for (const auto& producerStmt : entry.producers) {
            auto* producer = static_cast<Operation*>(const_cast<ir::Stmt*>(producerStmt.get()));
            ASSERT_NE(producer, nullptr);
            EXPECT_EQ(producer->result_token_.front(), token);
        }
        for (const auto& consumerStmt : entry.consumers) {
            auto* consumer = static_cast<Operation*>(const_cast<ir::Stmt*>(consumerStmt.get()));
            ASSERT_NE(consumer, nullptr);
            EXPECT_TRUE(std::find(consumer->tokens_.begin(), consumer->tokens_.end(), token) !=
                        consumer->tokens_.end());
        }
    }
}

struct TokenRawReuseGraph {
    std::shared_ptr<Function> function;
    Operation* reshape2{nullptr};
    Operation* assemble1{nullptr};
    Operation* assemble2{nullptr};
    Operation* exp1{nullptr};
    Operation* exp2{nullptr};
    Operation* exp3{nullptr};
    Operation* copyInOp2{nullptr};
};

TokenRawReuseGraph BuildTokenRawReuseGraph(const std::string& name, bool reshapeBeforeExp1, bool exp2BeforeView)
{
    TokenRawReuseGraph graph;
    graph.function = std::make_shared<Function>(Program::GetInstance(), name, name, nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto sharedRaw = std::make_shared<RawTensor>(DT_FP32, shape);

    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        auto tensor = IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };
    auto makeUniqueTensor = [&]() { return makeTensor(std::make_shared<RawTensor>(DT_FP32, shape)); };
    auto makeIncast = [&]() {
        auto tensor = makeUniqueTensor();
        graph.function->inCasts_.push_back(tensor);
        return tensor;
    };
    auto addCopyOut = [&](const LogicalTensorPtr& input) {
        auto outcast = makeUniqueTensor();
        PassOperationUtils::AddOperation(*graph.function, Opcode::OP_COPY_OUT, {input}, {outcast});
        graph.function->outCasts_.push_back(outcast);
    };

    auto incast1 = makeIncast();
    auto copyIn1 = makeUniqueTensor();
    PassOperationUtils::AddOperation(*graph.function, Opcode::OP_COPY_IN, {incast1}, {copyIn1});
    auto reshape1Out = makeUniqueTensor();
    PassOperationUtils::AddOperation(*graph.function, Opcode::OP_RESHAPE, {copyIn1}, {reshape1Out});
    graph.assemble1 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_ASSEMBLE, {reshape1Out},
                                                        {makeTensor(sharedRaw)});
    graph.assemble1->SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset));

    LogicalTensorPtr branch1Out = graph.assemble1->GetOutputOperand(0);
    LogicalTensorPtr branch1Final = branch1Out;
    if (reshapeBeforeExp1) {
        auto reshape2Out = makeUniqueTensor();
        graph.reshape2 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_RESHAPE, {branch1Out},
                                                           {reshape2Out});
        branch1Final = reshape2Out;
    }
    graph.exp1 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_EXP, {branch1Final},
                                                   {makeUniqueTensor()});
    addCopyOut(graph.exp1->GetOutputOperand(0));

    auto incast2 = makeIncast();
    auto copyIn2 = makeUniqueTensor();
    graph.copyInOp2 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_COPY_IN, {incast2}, {copyIn2});
    LogicalTensorPtr branch2Input = copyIn2;
    if (exp2BeforeView) {
        graph.exp2 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_EXP, {copyIn2},
                                                       {makeUniqueTensor()});
        branch2Input = graph.exp2->GetOutputOperand(0);
    }
    auto viewOut = makeUniqueTensor();
    auto& view = PassOperationUtils::AddOperation(*graph.function, Opcode::OP_VIEW, {branch2Input}, {viewOut});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset));
    graph.assemble2 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_ASSEMBLE, {viewOut},
                                                        {makeTensor(sharedRaw)});
    graph.assemble2->SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset));

    graph.exp3 = &PassOperationUtils::AddOperation(*graph.function, Opcode::OP_EXP,
                                                   {graph.assemble2->GetOutputOperand(0)}, {makeUniqueTensor()});
    addCopyOut(graph.exp3->GetOutputOperand(0));
    return graph;
}
} // namespace

class ReplaceTensorTest : public testing::Test {
public:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
    }

    void TearDown() override {}

protected:
    enum class SharedAssembleTokenRejection { DifferentOutputs, MultipleWrites, ReverseDependency };

    struct SharedAssembleWriteGraph {
        Operation& firstWrite;
        Operation& secondWrite;
        Operation& firstAssemble;
        Operation& secondAssemble;
    };

    static SharedAssembleWriteGraph BuildSharedAssembleWriteGraph(Function& function, IRBuilder& builder,
                                                                  SharedAssembleTokenRejection rejection);
    void CheckSharedAssembleWriteTokenRejected(SharedAssembleTokenRejection rejection);
};

TEST_F(ReplaceTensorTest, RawMagicIndexTracksRepeatedSiblingMigration)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "SiblingMigration", "SiblingMigration", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto rawA = std::make_shared<RawTensor>(DT_FP32, shape);
    auto rawB = std::make_shared<RawTensor>(DT_FP32, shape);
    auto rawC = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        return IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
    };
    auto first = makeTensor(rawA);
    auto sibling = makeTensor(rawA);
    auto existing = makeTensor(rawB);
    auto output = makeTensor(rawC);
    function->inCasts_ = {first, sibling};
    function->outCasts_ = {output};
    PassOperationUtils::AddOperation(*function, Opcode::OP_ABS, {existing}, {output});

    ReplaceTensor pass;
    pass.BuildRawMagicTensorIndex(*function);
    auto checkIndex = [&]() {
        for (const auto& raw : {rawA, rawB, rawC}) {
            EXPECT_EQ(pass.rawMagicTensors_[raw->rawmagic], GraphUtils::GetTensorsByRawMagic(*function, raw->rawmagic));
        }
    };
    checkIndex();
    pass.SetRawTensor(first, rawB);
    pass.SyncSiblingAssembleOutput(*function, first, rawA->rawmagic);
    EXPECT_EQ(sibling->tensor, rawB);
    EXPECT_EQ(pass.backRoots.size(), 1U);
    checkIndex();

    pass.SetRawTensor(first, rawC);
    pass.SyncSiblingAssembleOutput(*function, first, rawB->rawmagic);
    EXPECT_EQ(sibling->tensor, rawC);
    EXPECT_EQ(existing->tensor, rawC);
    EXPECT_EQ(pass.backRoots.size(), 3U);
    EXPECT_EQ(pass.forRoots.size(), 3U);
    checkIndex();

    Function another(Program::GetInstance(), "OtherFunction", "OtherFunction", nullptr);
    another.inCasts_ = {makeTensor(rawA)};
    pass.BuildRawMagicTensorIndex(another);
    ASSERT_EQ(pass.rawMagicTensors_.size(), 1U);
    EXPECT_EQ(pass.rawMagicTensors_.at(rawA->rawmagic), GraphUtils::GetTensorsByRawMagic(another, rawA->rawmagic));
}

TEST_F(ReplaceTensorTest, UniteTensorSkipsAssembleOutputWithoutRawTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "NullRawAssemble", "NullRawAssemble", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto rawA = std::make_shared<RawTensor>(DT_FP32, shape);
    auto rawB = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        return IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
    };
    auto assembleIn = makeTensor(rawA);
    auto assembleOut = makeTensor(rawB);
    auto output = makeTensor(rawA);
    function->inCasts_ = {assembleIn};
    function->outCasts_ = {output};
    PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {assembleIn}, {assembleOut});
    PassOperationUtils::AddOperation(*function, Opcode::OP_ABS, {assembleOut}, {output});
    // 构图完成后解除assemble输出的raw绑定, 模拟尚未绑定raw tensor的半构建状态
    assembleOut->tensor = nullptr;

    ReplaceTensor pass;
    pass.BuildRawMagicTensorIndex(*function);
    EXPECT_EQ(pass.rawMagicTensors_.find(rawB->rawmagic), pass.rawMagicTensors_.end());
    auto group = pass.rawMagicTensors_.find(rawA->rawmagic);
    ASSERT_NE(group, pass.rawMagicTensors_.end());
    EXPECT_EQ(group->second.count(assembleOut), 0U);
    auto tensorToOrderIndex = pass.BuildTensorOrderIndexMap(*function);
    UnionFind uf(tensorToOrderIndex);
    EXPECT_NO_THROW(pass.UniteTensor(*function, uf));
    // assemble自身的inplace union不受空raw兄弟守卫影响
    EXPECT_EQ(uf.Find(assembleOut), uf.Find(assembleIn));

    assembleOut->tensor = rawB;
    EXPECT_NO_THROW(pass.UniteTensor(*function, uf));
}

TEST_F(ReplaceTensorTest, TestViewAssemble)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestViewAssemble", "TestViewAssemble",
                                                      nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> assRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> assRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape1,
                                                               CreateTestConstIntVector(shape1));
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset1, shape1,
                                                               CreateTestConstIntVector(shape1));
    auto copyOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    auto copyOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    auto assOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(assRawTensor0, offset0, shape1,
                                                              CreateTestConstIntVector(shape1));
    auto assOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(assRawTensor1, offset1, shape1,
                                                              CreateTestConstIntVector(shape1));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset0, shape,
                                                              CreateTestConstIntVector(shape));
    /*       Init Graph
                /————> view0 ————> copy ————> assemble \
        incast -                                        - outcast
                \————> view1 ————> copy ————> assemble /
    */
    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& copyInOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {viewOut0}, {copyOut0});
    auto& copyInOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {viewOut1}, {copyOut1});
    auto copyInAttr0 = std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(offset0), copyOut0->GetMemoryTypeOriginal(), OpImmediate::Specified(shape1),
        OpImmediate::Specified(shape1));
    auto copyInAttr1 = std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(offset0), copyOut1->GetMemoryTypeOriginal(), OpImmediate::Specified(shape1),
        OpImmediate::Specified(shape1));
    copyInOp0.SetOpAttribute(copyInAttr0);
    copyInOp1.SetOpAttribute(copyInAttr1);
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copyOut0}, {assOut0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copyOut1}, {assOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {assOut0}, {outcast});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {assOut1}, {outcast});
    // Init Attribute
    auto viewAttr0 = std::make_shared<ViewOpAttribute>(offset0);
    auto viewAttr1 = std::make_shared<ViewOpAttribute>(offset1);
    auto assAttr0 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0);
    auto assAttr1 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1);
    viewOp0.SetOpAttribute(viewAttr0);
    viewOp1.SetOpAttribute(viewAttr1);
    assOp0.SetOpAttribute(assAttr0);
    assOp1.SetOpAttribute(assAttr1);
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(incast->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(incast->GetRawMagic(), viewOut1->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), assOut0->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), assOut1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestReshape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestReshape", "TestReshape", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumOne, kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumZero, kNumZero};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, shape1);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto reshape0 = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    auto reshape1 = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset1, shape1,
                                                               CreateTestConstIntVector(shape1));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    /* Init Graph
        incast -> CopyIn -> Reshape -> CopyOut -> outCast
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {reshape0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_RESHAPE, {reshape0}, {reshape1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {reshape1}, {outcast});
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(reshape0->GetRawMagic(), reshape1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, DdrViewReshapeFanoutSharesProducerStorage)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "DdrReshapeFanout", "DdrReshapeFanout", nullptr);
    std::vector<int64_t> shape = {1, 128};
    std::vector<int64_t> reshapeShape = {1, 1, 128};
    Offset offset(shape.size(), 0);
    Offset reshapeOffset(reshapeShape.size(), 0);
    auto makeTensor = [](const Shape& tensorShape, MemoryType memoryType) {
        auto tensor = IRBuilder().CreateTensorVar(DT_FP32, tensorShape, CreateTestConstIntVector(tensorShape));
        tensor->SetMemoryTypeBoth(memoryType, true);
        return tensor;
    };
    auto source = makeTensor(shape, MEM_UB);
    auto copyOut = makeTensor(shape, MEM_DEVICE_DDR);
    auto& copyOutOp = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {source}, {copyOut});
    copyOutOp.UpdateSubgraphID(0);
    copyOutOp.SetOpAttribute(std::make_shared<CopyOpAttribute>(
        MEM_UB, OpImmediate::Specified(offset), OpImmediate::Specified(shape), OpImmediate::Specified(shape)));

    LogicalTensors views;
    LogicalTensors reshapes;
    for (int branch = 0; branch < 5; ++branch) {
        auto view = makeTensor(shape, MEM_DEVICE_DDR);
        auto reshape = makeTensor(reshapeShape, MEM_DEVICE_DDR);
        auto copyIn = makeTensor(reshapeShape, MEM_UB);
        auto& viewOp = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {copyOut}, {view});
        viewOp.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset));
        viewOp.UpdateSubgraphID(0);
        auto& reshapeOp = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {view}, {reshape});
        reshapeOp.UpdateSubgraphID(0);
        auto& copyInOp = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {reshape}, {copyIn});
        copyInOp.SetOpAttribute(std::make_shared<CopyOpAttribute>(OpImmediate::Specified(reshapeOffset), MEM_UB,
                                                                  OpImmediate::Specified(reshapeShape),
                                                                  OpImmediate::Specified(reshapeShape)));
        copyInOp.UpdateSubgraphID(branch + 1);
        views.push_back(view);
        reshapes.push_back(reshape);
    }

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*function), SUCCESS);
    for (size_t branch = 0; branch < views.size(); ++branch) {
        EXPECT_EQ(views[branch]->GetRawMagic(), copyOut->GetRawMagic());
        EXPECT_EQ(reshapes[branch]->GetRawMagic(), copyOut->GetRawMagic());
        EXPECT_EQ(reshapes[branch]->GetShape(), reshapeShape);
    }
    EXPECT_EQ(copyOut->GetRawTensor()->GetRawShape(), shape);
    EXPECT_EQ(pass.PostCheck(*function), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestIndexOutCast)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestIndexOutCast", "TestIndexOutCast",
                                                      nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    // init LogicalTensor
    auto inTensor0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto inTensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto inTensor2 = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                                CreateTestConstIntVector(shape));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset0, shape,
                                                              CreateTestConstIntVector(shape));
    /* Init Graph
        incast -> Index_OutCast -> outCast
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_INDEX_OUTCAST, {inTensor0, inTensor1, inTensor2},
                                     {outcast});
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(inTensor2);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_NE(inTensor2->GetRawMagic(), outcast->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, ForwardIndexPutUpdatesCopyInOffset)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "ForwardIndexPutUpdatesCopyInOffset",
                                                      "ForwardIndexPutUpdatesCopyInOffset", nullptr);
    ASSERT_NE(currFunctionPtr, nullptr);

    std::vector<int64_t> shape = {kNumFour, kNumFour};
    std::vector<int64_t> indexShape = {kNumFour};
    Offset rootOffset = {kNumFour, kNumZero};
    Offset originalOffset = {kNumZero, kNumZero};
    Offset copyInFromOffset = {kNumOne, kNumTwo};

    auto rootTensor = IRBuilder().CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, shape), rootOffset, shape,
                                                  CreateTestConstIntVector(shape));
    auto values = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto indexPutOutput = IRBuilder().CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, shape), originalOffset,
                                                      shape, CreateTestConstIntVector(shape));
    auto copyInOutput = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));

    auto& indexPut = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_INDEX_PUT,
                                                      {rootTensor, values, indices}, {indexPutOutput});
    indexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    auto& copyIn = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {indexPutOutput},
                                                    {copyInOutput});
    copyIn.SetOpAttribute(std::make_shared<CopyOpAttribute>(OpImmediate::Specified(copyInFromOffset), MEM_UB,
                                                            OpImmediate::Specified(shape),
                                                            OpImmediate::Specified(shape)));

    ReplaceTensor pass;
    EXPECT_EQ(pass.ForwardInputIdx(&indexPut, rootTensor, *currFunctionPtr), SUCCESS);
    EXPECT_EQ(indexPutOutput->GetOffset(), rootOffset);

    auto copyInAttr = std::dynamic_pointer_cast<CopyOpAttribute>(copyIn.GetOpAttribute());
    ASSERT_NE(copyInAttr, nullptr);
    EXPECT_EQ(OpImmediate::ToSpecified(copyInAttr->GetFromOffset()), CreateTestConstIntVector({kNumFive, kNumTwo}));
}

TEST_F(ReplaceTensorTest, BackwardInputIdxRebasesCopyOutToOffset)
{
    Function function(Program::GetInstance(), "BackwardInputIdxRebasesCopyOut", "BackwardInputIdxRebasesCopyOut",
                      nullptr);
    const std::vector<int64_t> tileShape = {kNumFour, kNumFour};
    const std::vector<int64_t> indexShape = {kNumFour};
    const std::vector<int64_t> inRawShape = {kNumEight, kNumEight};
    const std::vector<int64_t> outRawShape = {kNumSixteen, kNumSixteen};
    const Offset inOffset = {kNumOne, kNumTwo};
    const Offset rootOffset = {kNumThree, kNumFive};
    const Offset initialToOffset = {kNumOne, kNumThree};
    const std::vector<int64_t> expectedToOffset = {kNumThree, kNumSix};
    IRBuilder builder;
    // graph: source(UB) --OP_COPY_OUT--> inTensor(DDR) --OP_INDEX_ADD(inplaceIdx=0)--> outTensor(DDR)
    auto source = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    source->SetMemoryTypeBoth(MEM_UB, true);
    auto inTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, inRawShape), inOffset, tileShape,
                                            CreateTestConstIntVector(tileShape));
    inTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, outRawShape), rootOffset, tileShape,
                                             CreateTestConstIntVector(tileShape));
    outTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto values = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    auto indices = builder.CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto tmpTensor = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));

    auto& copyOut = PassOperationUtils::AddOperation(function, Opcode::OP_COPY_OUT, {source}, {inTensor});
    auto copyOutAttr = std::make_shared<CopyOpAttribute>(MEM_UB, OpImmediate::Specified(initialToOffset),
                                                         OpImmediate::Specified(tileShape),
                                                         OpImmediate::Specified(inRawShape));
    copyOut.SetOpAttribute(copyOutAttr);
    auto& indexAdd = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_ADD, {inTensor, values, indices},
                                                      {outTensor, tmpTensor});
    indexAdd.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.BackwardInputIdx(&indexAdd, outTensor, function), SUCCESS);

    EXPECT_EQ(inTensor->tensor, outTensor->tensor);
    EXPECT_EQ(inTensor->GetOffset(), rootOffset);
    EXPECT_EQ(OpImmediate::ToSpecified(copyOutAttr->GetToOffset()), CreateTestConstIntVector(expectedToOffset));
    EXPECT_EQ(OpImmediate::ToSpecified(copyOutAttr->GetRawShape()), outTensor->tensor->GetDynRawShape());
}

TEST_F(ReplaceTensorTest, BackwardInputIdxFailsWhenCopyOutToOffsetRankMismatched)
{
    Function function(Program::GetInstance(), "BackwardInputIdxRankMismatch", "BackwardInputIdxRankMismatch", nullptr);
    const std::vector<int64_t> tileShape = {kNumFour, kNumFour};
    const std::vector<int64_t> indexShape = {kNumFour};
    const Offset inOffset = {kNumOne, kNumTwo};
    const Offset rootOffset = {kNumThree, kNumFive};
    IRBuilder builder;
    auto source = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    source->SetMemoryTypeBoth(MEM_UB, true);
    auto inTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, tileShape), inOffset, tileShape,
                                            CreateTestConstIntVector(tileShape));
    inTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, tileShape), rootOffset, tileShape,
                                             CreateTestConstIntVector(tileShape));
    outTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto values = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    auto indices = builder.CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto tmpTensor = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));

    auto& copyOut = PassOperationUtils::AddOperation(function, Opcode::OP_COPY_OUT, {source}, {inTensor});
    // toOffset 维度(1)与 inTensor offset 维度(2)不一致, 属性校验失败
    copyOut.SetOpAttribute(std::make_shared<CopyOpAttribute>(MEM_UB, OpImmediate::Specified(Offset{kNumOne}),
                                                             OpImmediate::Specified(tileShape),
                                                             OpImmediate::Specified(tileShape)));
    auto& indexAdd = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_ADD, {inTensor, values, indices},
                                                      {outTensor, tmpTensor});
    indexAdd.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.BackwardInputIdx(&indexAdd, outTensor, function), FAILED);
    // 校验已前置: 失败时 inTensor 未被 rebase, 不留半改状态
    EXPECT_NE(inTensor->tensor, outTensor->tensor);
    EXPECT_EQ(inTensor->GetOffset(), inOffset);
}

TEST_F(ReplaceTensorTest, BackwardInputIdxSkipsWhenCopyOutAttrMissing)
{
    Function function(Program::GetInstance(), "BackwardInputIdxAttrMissing", "BackwardInputIdxAttrMissing", nullptr);
    const std::vector<int64_t> tileShape = {kNumFour, kNumFour};
    const std::vector<int64_t> indexShape = {kNumFour};
    const Offset inOffset = {kNumOne, kNumTwo};
    const Offset rootOffset = {kNumThree, kNumFive};
    IRBuilder builder;
    auto source = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    source->SetMemoryTypeBoth(MEM_UB, true);
    auto inTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, tileShape), inOffset, tileShape,
                                            CreateTestConstIntVector(tileShape));
    inTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, tileShape), rootOffset, tileShape,
                                             CreateTestConstIntVector(tileShape));
    outTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto values = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    auto indices = builder.CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto tmpTensor = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));

    // COPY_OUT 未设置 CopyOpAttribute, 按既有约定记日志并跳过该 producer, rebase 照常执行
    PassOperationUtils::AddOperation(function, Opcode::OP_COPY_OUT, {source}, {inTensor});
    auto& indexAdd = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_ADD, {inTensor, values, indices},
                                                      {outTensor, tmpTensor});
    indexAdd.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.BackwardInputIdx(&indexAdd, outTensor, function), SUCCESS);
    EXPECT_EQ(inTensor->tensor, outTensor->tensor);
    EXPECT_EQ(inTensor->GetOffset(), rootOffset);
}

TEST_F(ReplaceTensorTest, BackwardInputIdxSkipsNonCopyOutProducers)
{
    Function function(Program::GetInstance(), "BackwardInputIdxNonCopyOut", "BackwardInputIdxNonCopyOut", nullptr);
    const std::vector<int64_t> tileShape = {kNumFour, kNumFour};
    const std::vector<int64_t> indexShape = {kNumFour};
    const std::vector<int64_t> inRawShape = {kNumEight, kNumEight};
    const std::vector<int64_t> outRawShape = {kNumSixteen, kNumSixteen};
    const Offset inOffset = {kNumOne, kNumTwo};
    const Offset rootOffset = {kNumThree, kNumFive};
    const Offset initialToOffset = {kNumOne, kNumThree};
    const std::vector<int64_t> expectedToOffset = {kNumThree, kNumSix};
    IRBuilder builder;
    // graph: values --OP_COPY_IN--> inTensor(DDR) --OP_INDEX_ADD(inplaceIdx=0)--> outTensor(DDR)
    //        source(UB) --OP_COPY_OUT--> inTensor
    auto source = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    source->SetMemoryTypeBoth(MEM_UB, true);
    auto inTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, inRawShape), inOffset, tileShape,
                                            CreateTestConstIntVector(tileShape));
    inTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outTensor = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, outRawShape), rootOffset, tileShape,
                                             CreateTestConstIntVector(tileShape));
    outTensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto values = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    auto indices = builder.CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto tmpTensor = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));

    // 非 COPY_OUT producer 不参与 toOffset 重定向, 但不影响 COPY_OUT 的重定向
    PassOperationUtils::AddOperation(function, Opcode::OP_COPY_IN, {values}, {inTensor});
    auto& copyOut = PassOperationUtils::AddOperation(function, Opcode::OP_COPY_OUT, {source}, {inTensor});
    auto copyOutAttr = std::make_shared<CopyOpAttribute>(MEM_UB, OpImmediate::Specified(initialToOffset),
                                                         OpImmediate::Specified(tileShape),
                                                         OpImmediate::Specified(inRawShape));
    copyOut.SetOpAttribute(copyOutAttr);
    auto& indexAdd = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_ADD, {inTensor, values, indices},
                                                      {outTensor, tmpTensor});
    indexAdd.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.BackwardInputIdx(&indexAdd, outTensor, function), SUCCESS);

    EXPECT_EQ(inTensor->tensor, outTensor->tensor);
    EXPECT_EQ(inTensor->GetOffset(), rootOffset);
    EXPECT_EQ(OpImmediate::ToSpecified(copyOutAttr->GetToOffset()), CreateTestConstIntVector(expectedToOffset));
}

TEST_F(ReplaceTensorTest, ForwardViewRebasesDdrCopyIn)
{
    Function function(Program::GetInstance(), "ForwardViewRebasesDdrCopyIn", "ForwardViewRebasesDdrCopyIn", nullptr);
    const std::vector<int64_t> rawShape = {16, 16};
    const std::vector<int64_t> inputShape = {8, 8};
    const std::vector<int64_t> tileShape = {4, 4};
    const Offset inputOffset = {4, 2};
    const Offset viewOffset = {2, 1};
    const Offset zeroOffset = {0, 0};
    const Offset expectedOffset = {6, 3};
    IRBuilder builder;
    auto root = builder.CreateTensorVar(std::make_shared<RawTensor>(DT_FP32, rawShape), inputOffset, inputShape,
                                        CreateTestConstIntVector(inputShape));
    auto viewOut = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    auto copyInOut = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
    root->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    viewOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    copyInOut->SetMemoryTypeBoth(MEM_UB, true);
    function.inCasts_ = {root};

    auto& view = PassOperationUtils::AddOperation(function, Opcode::OP_VIEW, {root}, {viewOut});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(viewOffset, MEM_DEVICE_DDR));
    auto& copyIn = PassOperationUtils::AddOperation(function, Opcode::OP_COPY_IN, {viewOut}, {copyInOut});
    auto copyAttr = std::make_shared<CopyOpAttribute>(OpImmediate::Specified(zeroOffset), MEM_UB,
                                                      OpImmediate::Specified(tileShape),
                                                      OpImmediate::Specified(tileShape));
    copyIn.SetOpAttribute(copyAttr);

    ReplaceTensor pass;
    pass.BuildRawMagicTensorIndex(function);
    ASSERT_EQ(pass.ForwardView(&view, root, function), SUCCESS);
    EXPECT_EQ(viewOut->GetRawTensor(), root->GetRawTensor());
    EXPECT_EQ(viewOut->GetOffset(), expectedOffset);
    EXPECT_EQ(OpImmediate::ToSpecified(copyAttr->GetFromOffset()), CreateTestConstIntVector(expectedOffset));
    EXPECT_EQ(OpImmediate::ToSpecified(copyAttr->GetRawShape()), CreateTestConstIntVector(rawShape));
    EXPECT_TRUE(copyIn.HasAttr(COPY_IN_VIEW_OFFSET_ABSORBED));

    ASSERT_EQ(pass.UpdateCopyInAttr(&copyIn), SUCCESS);
    EXPECT_EQ(OpImmediate::ToSpecified(copyAttr->GetFromOffset()), CreateTestConstIntVector(expectedOffset));
}

TEST_F(ReplaceTensorTest, ForwardViewRebasesTransposeMoveInInput)
{
    Function function(Program::GetInstance(), "RebaseTransposeMoveIn", "RebaseTransposeMoveIn", nullptr);
    const std::vector<int64_t> rawShape = {4, 8, 16, 16};
    const std::vector<int64_t> viewShape = {2, 3, 4, 16};
    const std::vector<int64_t> moveInShape = {2, 4, 3, 16};
    const Offset viewOffset = {1, 2, 3, 0};
    const std::vector<int> transposeAxes = {1, 2};
    IRBuilder builder;
    auto root = builder.CreateTensorVar(DT_FP16, rawShape, CreateTestConstIntVector(rawShape));
    auto viewOut = builder.CreateTensorVar(DT_FP16, viewShape, CreateTestConstIntVector(viewShape));
    auto moveInOut = builder.CreateTensorVar(DT_FP16, moveInShape, CreateTestConstIntVector(moveInShape));
    root->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    viewOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    moveInOut->SetMemoryTypeBoth(MEM_UB, true);
    function.inCasts_ = {root};

    auto& view = builder.CreateTensorOpStmt(function, Opcode::OP_VIEW, {root}, {viewOut});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(viewOffset, MEM_DEVICE_DDR));
    auto& moveIn = builder.CreateTensorOpStmt(function, Opcode::OP_TRANSPOSE_MOVEIN, {viewOut}, {moveInOut});
    moveIn.SetAttribute(OP_ATTR_PREFIX + "shape", transposeAxes);

    ReplaceTensor pass;
    pass.BuildRawMagicTensorIndex(function);
    ASSERT_EQ(pass.ForwardView(&view, root, function), SUCCESS);
    EXPECT_EQ(moveIn.GetInputOperand(0)->GetRawTensor(), root->GetRawTensor());
    EXPECT_EQ(moveIn.GetInputOperand(0)->GetOffset(), viewOffset);
    EXPECT_EQ(moveIn.GetVectorIntAttribute<int>(OP_ATTR_PREFIX + "shape"), transposeAxes);
    EXPECT_FALSE(moveIn.HasAttr(COPY_IN_VIEW_OFFSET_ABSORBED));
}

TEST_F(ReplaceTensorTest, TestViewType)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestViewType", "TestViewType", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumTwo};
    std::vector<int64_t> shape1 = {kNumOne, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumZero};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_INT8, shape);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, shape1);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_INT8, shape, CreateTestConstIntVector(shape));
    auto viewType0 = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                                CreateTestConstIntVector(shape));
    auto viewType1 = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset1, shape1,
                                                                CreateTestConstIntVector(shape1));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    /* Init Graph
        incast -> CopyIn -> ViewType -> CopyOut -> outCast
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {viewType0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW_TYPE, {viewType0}, {viewType1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {viewType1}, {outcast});
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(viewType0->GetRawMagic(), viewType1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, PreCheckRejectsConsecutiveViews)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "PreCheckRejectsConsecutiveViews",
                                                      "PreCheckRejectsConsecutiveViews", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};

    auto tensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tensor2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tensor3 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));

    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {tensor1}, {tensor2});
    auto& viewOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {tensor2}, {tensor3});
    viewOp1.UpdateSubgraphID(0);
    viewOp2.UpdateSubgraphID(0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.PreCheck(*currFunctionPtr), FAILED);
}

TEST_F(ReplaceTensorTest, PreCheckAcceptsViewBeforeAssemble)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "PreCheckAcceptsViewBeforeAssemble",
                                                      "PreCheckAcceptsViewBeforeAssemble", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};

    auto tensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tensor2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tensor3 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));

    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {tensor1}, {tensor2});
    auto& assembleOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {tensor2}, {tensor3});
    viewOp1.UpdateSubgraphID(0);
    assembleOp.UpdateSubgraphID(0);

    ReplaceTensor pass;
    EXPECT_EQ(pass.PreCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestPreCheck_FailNoSubgraphID)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestPreCheck_FailNoSubgraphID",
                                                      "TestPreCheck_FailNoSubgraphID", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};

    auto tensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tensor2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));

    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {tensor1}, {tensor2});
    // 不设置subgraph ID

    ReplaceTensor pass;
    Status result = pass.PreCheck(*currFunctionPtr);
    EXPECT_EQ(result, FAILED);
}

/*
            /————> copy ————> view ————> viewtype ————> assemble \
    incast -                                                      - outcast
            \————> copy ————> view ————> viewtype ————> assemble /
*/
TEST_F(ReplaceTensorTest, TestBackView)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestViewAssemble", "TestViewAssemble",
                                                      nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    // init RawTensor
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> viewTypeRaw0 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> viewTypeRaw1 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> assRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> assRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape1);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto copy0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    auto copy1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    auto viewIn0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape1,
                                                              CreateTestConstIntVector(shape1));
    auto viewIn1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset0, shape1,
                                                              CreateTestConstIntVector(shape1));
    auto viewTypeIn0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewTypeRaw0, offset0, shape1,
                                                                  CreateTestConstIntVector(shape1));
    auto viewTypeIn1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewTypeRaw1, offset0, shape1,
                                                                  CreateTestConstIntVector(shape1));
    auto assIn0 = npu::tile_fwk::IRBuilder().CreateTensorVar(assRawTensor0, offset0, shape1,
                                                             CreateTestConstIntVector(shape1));
    auto assIn1 = npu::tile_fwk::IRBuilder().CreateTensorVar(assRawTensor1, offset1, shape1,
                                                             CreateTestConstIntVector(shape1));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset0, shape,
                                                              CreateTestConstIntVector(shape));
    // Init Graph
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copy0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copy1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copy0}, {viewIn0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copy1}, {viewIn1});
    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {viewIn0}, {viewTypeIn0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {viewIn1}, {viewTypeIn1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW_TYPE, {viewTypeIn0}, {assIn0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW_TYPE, {viewTypeIn1}, {assIn1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {assIn0}, {outcast});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {assIn1}, {outcast});
    // Init Attribute
    auto view_Attr0 = std::make_shared<ViewOpAttribute>(offset0);
    auto view_Attr1 = std::make_shared<ViewOpAttribute>(offset1);
    auto ass_Attr0 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0);
    auto ass_Attr1 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1);
    viewOp0.SetOpAttribute(view_Attr0);
    viewOp1.SetOpAttribute(view_Attr1);
    assOp0.SetOpAttribute(ass_Attr0);
    assOp1.SetOpAttribute(ass_Attr1);
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(outcast->GetRawMagic(), assIn0->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), assIn1->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), viewTypeIn0->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), viewTypeIn1->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), viewIn0->GetRawMagic());
    EXPECT_EQ(outcast->GetRawMagic(), viewIn1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestViewPreservesLargerInputRawShape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestViewPreservesLargerInputRawShape",
                                                      "TestViewPreservesLargerInputRawShape", nullptr);
    ASSERT_NE(currFunctionPtr, nullptr);

    std::vector<int64_t> inputShape = {kNumSix, kNumSixteen};
    std::vector<int64_t> viewShape = {kNumTwo, kNumSixteen};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto source = IRBuilder().CreateTensorVar(DT_FP32, inputShape, CreateTestConstIntVector(inputShape));
    source->SetMemoryTypeBoth(MEM_UB, true);
    auto viewInputRaw = std::make_shared<RawTensor>(DT_FP32, inputShape);
    auto viewOutputRaw = std::make_shared<RawTensor>(DT_FP32, viewShape);
    auto viewInput = IRBuilder().CreateTensorVar(viewInputRaw, offset, inputShape,
                                                 CreateTestConstIntVector(inputShape));
    auto viewOutput = IRBuilder().CreateTensorVar(viewOutputRaw, offset, viewShape,
                                                  CreateTestConstIntVector(viewShape));
    viewInput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    viewOutput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto copyInOutput = IRBuilder().CreateTensorVar(DT_FP32, viewShape, CreateTestConstIntVector(viewShape));
    copyInOutput->SetMemoryTypeBoth(MEM_UB, true);

    auto& copyOutOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {source}, {viewInput});
    auto& viewOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {viewInput}, {viewOutput});
    auto& copyInOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {viewOutput},
                                                      {copyInOutput});
    copyOutOp.UpdateSubgraphID(1);
    viewOp.UpdateSubgraphID(1);
    copyInOp.UpdateSubgraphID(2);

    copyOutOp.SetOpAttribute(std::make_shared<CopyOpAttribute>(MEM_UB, OpImmediate::Specified(offset),
                                                               OpImmediate::Specified(inputShape),
                                                               OpImmediate::Specified(inputShape)));
    viewOp.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset));
    copyInOp.SetOpAttribute(std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(offset), MEM_UB, OpImmediate::Specified(viewShape), OpImmediate::Specified(viewShape)));

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    EXPECT_EQ(viewInput->GetRawTensor(), viewInputRaw);
    EXPECT_EQ(viewOutput->GetRawTensor(), viewInputRaw);
    EXPECT_EQ(viewOutput->GetRawTensor()->GetRawShape(), inputShape);
}

TEST_F(ReplaceTensorTest, TestProcessHubAssembleOp_Success)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestProcessHubAssembleOp_Success",
                                                      "TestProcessHubAssembleOp_Success", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    // 准备HUB-ASSEMBLE-OUTCAST链
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};

    // 创建共享的raw tensor
    std::shared_ptr<RawTensor> rawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    // 创建HUB操作相关张量
    auto hubInput = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape,
                                                               CreateTestConstIntVector(shape));
    auto hubOutput = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape,
                                                                CreateTestConstIntVector(shape));

    // 创建ASSEMBLE操作相关张量
    auto assembleOutput = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape,
                                                                     CreateTestConstIntVector(shape));

    // 设置内存类型
    hubInput->SetMemoryTypeOriginal(MEM_DEVICE_DDR, true);
    hubOutput->SetMemoryTypeOriginal(MEM_DEVICE_DDR, true);
    assembleOutput->SetMemoryTypeOriginal(MEM_DEVICE_DDR, true);

    // 创建操作
    auto& hubOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_HUB, {hubInput}, {hubOutput});
    auto& assembleOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {hubOutput},
                                                        {assembleOutput});

    // 设置操作连接
    hubOutput->AddConsumer(&assembleOp);

    // 设置ASSEMBLE属性
    auto assembleAttr = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset);
    assembleOp.SetOpAttribute(assembleAttr);

    // 将assembleOutput设置为outcast
    currFunctionPtr->outCasts_.push_back(assembleOutput);

    ReplaceTensorHub hubProcessor;
    hubProcessor.ProcessAssemble(*currFunctionPtr, hubOp, assembleOp, hubInput, hubOutput);

    // 验证hubInput和hubOutput共享了assembleOutput的tensor
    EXPECT_EQ(hubInput->GetRawTensor(), assembleOutput->GetRawTensor());
    EXPECT_EQ(hubOutput->GetRawTensor(), assembleOutput->GetRawTensor());
}

TEST_F(ReplaceTensorTest, TestProcessHubOpUpdateCopyOutRawShape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestProcessHubOpUpdateCopyOutRawShape",
                                                      "TestProcessHubOpUpdateCopyOutRawShape", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> fullShape = {kNumEight, kNumEight};
    std::vector<int64_t> partShape = {kNumFour, kNumEight};
    std::vector<int64_t> copyToOffset = {kNumOne, kNumZero};
    std::vector<int64_t> hubOffset = {kNumTwo, kNumZero};

    auto fullRawTensor = std::make_shared<RawTensor>(DT_FP32, fullShape);
    auto copyIn = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, partShape, CreateTestConstIntVector(partShape));
    copyIn->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto hubInput = npu::tile_fwk::IRBuilder().CreateTensorVar(fullRawTensor, hubOffset, partShape,
                                                               CreateTestConstIntVector(partShape));
    hubInput->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    auto hubOutput = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, partShape,
                                                                CreateTestConstIntVector(partShape));
    hubOutput->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);

    auto& copyOutOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copyIn}, {hubInput});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_HUB, {hubInput}, {hubOutput});

    auto copyOutAttr = std::make_shared<CopyOpAttribute>(MemoryType::MEM_UB, OpImmediate::Specified(copyToOffset),
                                                         OpImmediate::Specified(partShape),
                                                         OpImmediate::Specified(partShape));
    copyOutOp.SetOpAttribute(copyOutAttr);

    ReplaceTensorHub hubProcessor;
    hubProcessor.Process(*currFunctionPtr);
    EXPECT_EQ(OpImmediate::ToSpecified(copyOutAttr->GetToOffset()), CreateTestConstIntVector({kNumThree, kNumZero}));
    EXPECT_EQ(OpImmediate::ToSpecified(copyOutAttr->GetRawShape()), CreateTestConstIntVector(fullShape));
}

TEST_F(ReplaceTensorTest, TestA_MULACC_B)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestProcessHubAssembleOp_BrokenChain",
                                                      "TestProcessHubAssembleOp_BrokenChain", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> mulAccshape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, mulAccshape);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, mulAccshape);
    // init LogicalTensor
    auto inTensor0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto inTensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto mulAccIn = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, mulAccshape,
                                                               CreateTestConstIntVector(mulAccshape));
    auto mulAccOut = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset0, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto outTensor = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    /* Init Graph
        incast -> Index_OutCast -> mulAccOut-> op
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MULACC_B, {inTensor0, inTensor1, mulAccIn},
                                     {mulAccOut});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {mulAccOut}, {outTensor});
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(mulAccIn);
    currFunctionPtr->outCasts_.push_back(outTensor);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(mulAccIn->GetRawMagic(), mulAccOut->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestSameAssembleOut)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestSameAssembleOut",
                                                      "TestSameAssembleOut", nullptr);
    EXPECT_NE(currFunctionPtr, nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    // init RawTensor
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> copyInRawTensor = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> outRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> outRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto copyInOut = npu::tile_fwk::IRBuilder().CreateTensorVar(copyInRawTensor, offset0, shape1,
                                                                CreateTestConstIntVector(shape1));
    copyInOut->SetMemoryTypeBoth(MEM_UB, true);
    auto outcast0 = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    outcast0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outcast1 = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor1, offset0, shape1,
                                                               CreateTestConstIntVector(shape1));
    outcast1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    /*       Init Graph
                            /—————> assemble -outcast1
                             /————> assemble \
        incast ————> copyIn -                 - outcast0
                             \————> assemble /
    */
    auto& copyInOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copyInOut});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyInOut}, {outcast0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyInOut}, {outcast0});
    auto& assOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyInOut}, {outcast1});
    // Init Attribute
    auto copyInAttr = std::make_shared<CopyOpAttribute>(OpImmediate::Specified(offset0), MEM_UB,
                                                        OpImmediate::Specified(shape), OpImmediate::Specified(shape));
    auto assAttr0 = std::make_shared<AssembleOpAttribute>(MEM_UB, offset0);
    auto assAttr1 = std::make_shared<AssembleOpAttribute>(MEM_UB, offset1);
    auto assAttr2 = std::make_shared<AssembleOpAttribute>(MEM_UB, offset0);
    copyInOp.SetOpAttribute(copyInAttr);
    assOp0.SetOpAttribute(assAttr0);
    assOp1.SetOpAttribute(assAttr1);
    assOp2.SetOpAttribute(assAttr2);
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast0);
    currFunctionPtr->outCasts_.push_back(outcast1);
    int opSumBefore = currFunctionPtr->Operations().size();
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(currFunctionPtr->Operations().size(), opSumBefore + 6);
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, TestNotInplaceReshape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestNotInplaceReshape",
                                                      "TestNotInplaceReshape", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    // Prepare the graph
    std::vector<int64_t> shape = {kNumFour, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> shape2 = {kNumFour, kNumFour};
    std::vector<int64_t> shape3 = {kNumOne, kNumFour, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    // init RawTensor
    std::shared_ptr<RawTensor> reshapeRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    // init LogicalTensor
    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto reshapeOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(reshapeRawTensor0, offset0, shape1,
                                                                  CreateTestConstIntVector(shape1));
    auto viewOut = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor, offset0, shape2,
                                                              CreateTestConstIntVector(shape2));
    auto outcast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape3, CreateTestConstIntVector(shape3));
    /* Init Graph
        incast0 -> Reshape -> View -> Reshape -> outcast
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_RESHAPE, {incast}, {reshapeOut0});
    auto& viewOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {reshapeOut0}, {viewOut});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_RESHAPE, {viewOut}, {outcast});

    auto view_Attr = std::make_shared<ViewOpAttribute>(offset0, MEM_DEVICE_DDR);
    viewOp.SetOpAttribute(view_Attr);
    // Run the Pass
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_NE(viewOut->GetRawMagic(), outcast->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

TEST_F(ReplaceTensorTest, UpdateCopyInAttrAfterBackAssemble)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "UpdateCopyInAttrAfterBackAssemble",
                                                      "UpdateCopyInAttrAfterBackAssemble", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    // Prepare the graph
    std::vector<int64_t> inshape = {4, 4};
    std::vector<int64_t> outshape1 = {8, 4};
    std::vector<int64_t> outshape2 = {2, 4};

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inshape, CreateTestConstIntVector(inshape));
    incast->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    auto copyInout1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inshape, CreateTestConstIntVector(inshape));
    copyInout1->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto copyOutout1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inshape, CreateTestConstIntVector(inshape));
    copyOutout1->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    auto copyInout2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, inshape, CreateTestConstIntVector(inshape));
    copyInout2->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
    auto outcast1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, outshape1, CreateTestConstIntVector(outshape1));
    outcast1->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    auto outcast2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, outshape2, CreateTestConstIntVector(outshape2));
    outcast2->SetMemoryTypeBoth(MemoryType::MEM_DEVICE_DDR, true);
    /* Init Graph
        incast -- CopyIn -- copyInout1 -- CopyOut -- copyOutOut1 -- Assemble -- outcast1
                                                                 -- CopyIn   -- copyInout2 -- CopyOut -- outcast2
    */
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copyInout1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copyInout1}, {copyOutout1});
    auto& assembleOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyOutout1},
                                                        {outcast1});
    auto& copyInOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {copyOutout1},
                                                      {copyInout2});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {copyInout2}, {outcast2});

    Offset assembleToOffset = {4, 0};
    auto assembleOpAttribute = std::make_shared<AssembleOpAttribute>(assembleToOffset,
                                                                     CreateTestConstIntVector(assembleToOffset));
    assembleOp.SetOpAttribute(assembleOpAttribute);
    Offset copyIn2FromOffset = {2, 0};
    auto copyInOpAttribute = std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(copyIn2FromOffset), MEM_UB, OpImmediate::Specified(copyInout2->GetShape()),
        OpImmediate::Specified(copyInout2->tensor->GetDynRawShape()),
        OpImmediate::Specified(copyInout2->GetDynValidShape()));
    copyInOp.SetOpAttribute(copyInOpAttribute);

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast1);
    currFunctionPtr->outCasts_.push_back(outcast2);

    ReplaceTensor replaceTensorPass;
    int opSumBefore = currFunctionPtr->Operations().size();
    replaceTensorPass.RunOnFunction(*currFunctionPtr);
    int opSumExpAfter = opSumBefore + 2;
    EXPECT_EQ(replaceTensorPass.PostCheck(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(currFunctionPtr->Operations().size(), opSumExpAfter);
}

/*
 * 验证场景：SHMEM_WAIT_UNTIL 的输出 tensor 被多个 ASSEMBLE 消费且输出到不同 outcast 时，
 * ReplaceTensor 不插入 COPY_IN/COPY_OUT。
 */
TEST_F(ReplaceTensorTest, TestShmemWaitUntilWithDiffAssembleOut)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestShmemWaitUntilAssemble",
                                                      "TestShmemWaitUntilAssemble", nullptr);
    EXPECT_NE(currFunctionPtr, nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    std::shared_ptr<RawTensor> inRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> inRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> shmemRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> outRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> outRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    auto incast0 = std::make_shared<LogicalTensor>(*currFunctionPtr, inRawTensor0, offset0, shape);
    incast0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto incast1 = std::make_shared<LogicalTensor>(*currFunctionPtr, inRawTensor1, offset0, shape);
    incast1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto shmemOut = std::make_shared<LogicalTensor>(*currFunctionPtr, shmemRawTensor, offset0, shape);
    shmemOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outcast0 = std::make_shared<LogicalTensor>(*currFunctionPtr, outRawTensor0, offset0, shape);
    outcast0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outcast1 = std::make_shared<LogicalTensor>(*currFunctionPtr, outRawTensor1, offset1, shape1);
    outcast1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_SHMEM_WAIT_UNTIL, {incast0, incast1}, {shmemOut});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {shmemOut}, {outcast0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {shmemOut}, {outcast1});
    auto assAttr0 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0);
    auto assAttr1 = std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1);
    assOp0.SetOpAttribute(assAttr0);
    assOp1.SetOpAttribute(assAttr1);
    currFunctionPtr->inCasts_.push_back(incast0);
    currFunctionPtr->inCasts_.push_back(incast1);
    currFunctionPtr->outCasts_.push_back(outcast0);
    currFunctionPtr->outCasts_.push_back(outcast1);
    ReplaceTensor pass;
    int opSumBefore = currFunctionPtr->Operations().size();
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(currFunctionPtr->Operations().size(), opSumBefore);
    for (auto& op : currFunctionPtr->Operations()) {
        EXPECT_TRUE(op.GetOpcode() != Opcode::OP_COPY_IN && op.GetOpcode() != Opcode::OP_COPY_OUT);
    }
    EXPECT_EQ(shmemOut->GetRawMagic(), outcast0->GetRawMagic());
    EXPECT_EQ(shmemOut->GetRawMagic(), outcast1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

// 场景：L0C2UB copy 携带非零 fromOffset，下游 assemble 又携带 toOffset，
// 源与目的同时携带偏移无法折叠，pass 应报错返回 FAILED
TEST_F(ReplaceTensorTest, FoldL0C2UBCopyOffsetSrcDstConflictFail)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "FoldL0C2UBOffsetConflict",
                                                      "FoldL0C2UBOffsetConflict", nullptr);
    ASSERT_TRUE(currFunctionPtr != nullptr);
    const std::vector<int64_t> l0cShape = {64, 128};
    const std::vector<int64_t> bigShape = {128, 128};
    const std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    const std::vector<int64_t> srcOffset = {kNumZero, 32};
    const std::vector<int64_t> dstOffset = {kNumZero, 64};

    auto l0a = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0cRaw = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0c = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw, offset0, l0cShape,
                                                          CreateTestConstIntVector(l0cShape));
    l0c->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    auto ub = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    ub->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto ubBigRaw = std::make_shared<RawTensor>(DT_FP32, bigShape);
    auto ubBig = npu::tile_fwk::IRBuilder().CreateTensorVar(ubBigRaw, offset0, bigShape,
                                                            CreateTestConstIntVector(bigShape));
    ubBig->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto mulIn = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));
    auto mulOut = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));

    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a, l0b}, {l0c});
    auto& copyOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c}, {ub});
    auto& assOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub}, {ubBig});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_MUL, {ubBig, mulIn}, {mulOut});

    // copy 携带非零 fromOffset [0,32]（其余属性与 GenerateMoveOp 产物对齐）
    auto copyAttr = std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(srcOffset), MemoryType::MEM_UB, OpImmediate::Specified(l0cShape),
        OpImmediate::Specified(l0cShape), OpImmediate::Specified(CreateTestConstIntVector(l0cShape)));
    copyAttr->SetToOffset(OpImmediate::Specified(offset0));
    copyOp.SetOpAttribute(copyAttr);
    copyOp.SetAttribute(OpAttributeKey::localCopyLocalMode, static_cast<int64_t>(Matrix::CopyMode::EXTRACT));
    // assemble 携带非零 toOffset [0,64]
    assOp.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, dstOffset));

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), FAILED);
}

// 场景：两个 matmul 结果经 L0C_COPY_UB(EXTRACT) 搬到 UB，各自 ASSEMBLE 到同一个大 tensor 供 MUL 使用。
// ASSEMBLE toOffset 非零([0,64])且 copy fromOffset 全零 → 折叠为 INSERT 并携带 toOffset；
// ASSEMBLE toOffset 全零([0,0]) → 维持 EXTRACT 不动作（参考 chunk_kda tensor 520 计算路径）
TEST_F(ReplaceTensorTest, FoldL0C2UBCopyOffsetForDualAssemble)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "FoldL0C2UBCopyOffset",
                                                      "FoldL0C2UBCopyOffset", nullptr);
    ASSERT_TRUE(currFunctionPtr != nullptr);
    const std::vector<int64_t> l0cShape = {64, 128};
    const std::vector<int64_t> bigShape = {128, 128};
    const std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    const std::vector<int64_t> offset1 = {kNumZero, 64};

    // l0a/l0b 输入与两路 matmul 的 L0C 输出
    auto l0a1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0a2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0cRaw1 = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0cRaw2 = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0c1 = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw1, offset0, l0cShape,
                                                           CreateTestConstIntVector(l0cShape));
    auto l0c2 = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw2, offset0, l0cShape,
                                                           CreateTestConstIntVector(l0cShape));
    l0c1->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    l0c2->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    // L0C2UB copy 输出的 UB 小 tensor
    auto ub1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto ub2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    ub1->SetMemoryTypeBoth(MemoryType::MEM_UB);
    ub2->SetMemoryTypeBoth(MemoryType::MEM_UB);
    // assemble 汇聚的大 UB tensor 与 MUL 侧
    auto ubBigRaw = std::make_shared<RawTensor>(DT_FP32, bigShape);
    auto ubBig = npu::tile_fwk::IRBuilder().CreateTensorVar(ubBigRaw, offset0, bigShape,
                                                            CreateTestConstIntVector(bigShape));
    ubBig->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto mulIn = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));
    auto mulOut = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));

    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a1, l0b1}, {l0c1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a2, l0b2}, {l0c2});
    auto& copyOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c1}, {ub1});
    auto& copyOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c2}, {ub2});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub1}, {ubBig});
    auto& assOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub2}, {ubBig});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_MUL, {ubBig, mulIn}, {mulOut});

    // copy 属性对齐 GenerateMoveOp::SetL0C2UBCopyAttr 产物：EXTRACT + 零 toOffset
    auto makeCopyAttr = [&l0cShape, &offset0](Operation& op) {
        auto attr = std::make_shared<CopyOpAttribute>(
            OpImmediate::Specified(offset0), MemoryType::MEM_UB, OpImmediate::Specified(l0cShape),
            OpImmediate::Specified(l0cShape), OpImmediate::Specified(CreateTestConstIntVector(l0cShape)));
        attr->SetToOffset(OpImmediate::Specified(offset0));
        op.SetOpAttribute(attr);
        op.SetAttr(OpAttributeKey::localCopyLocalMode, static_cast<int64_t>(Matrix::CopyMode::EXTRACT));
    };
    makeCopyAttr(copyOp1);
    makeCopyAttr(copyOp2);
    // assemble1 写大 tensor 偏移 [0,64]，assemble2 写 [0,0]
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, offset1));
    assOp2.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, offset0));
    const auto assOp1Magic = assOp1.GetOpMagic();
    const auto assOp2Magic = assOp2.GetOpMagic();

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // toOffset 非零分支：折叠为 INSERT，copy toOffset 携带 assemble 偏移
    EXPECT_EQ(copyOp1.GetIntAttribute(OpAttributeKey::localCopyLocalMode),
              static_cast<int64_t>(Matrix::CopyMode::INSERT));
    auto foldedAttr = std::dynamic_pointer_cast<CopyOpAttribute>(copyOp1.GetOpAttribute());
    ASSERT_NE(foldedAttr, nullptr);
    const auto& foldedToOffset = foldedAttr->GetToOffset();
    ASSERT_EQ(foldedToOffset.size(), offset1.size());
    for (size_t i = 0; i < offset1.size(); i++) {
        EXPECT_EQ(foldedToOffset[i].GetSpecifiedValue().Raw()->GetImmediateValue(), offset1[i]);
    }
    // toOffset 全零分支：也折叠为 INSERT，直接写入原 Assemble 输出
    EXPECT_EQ(copyOp2.GetIntAttribute(OpAttributeKey::localCopyLocalMode),
              static_cast<int64_t>(Matrix::CopyMode::INSERT));
    auto foldedAttr2 = std::dynamic_pointer_cast<CopyOpAttribute>(copyOp2.GetOpAttribute());
    ASSERT_NE(foldedAttr2, nullptr);
    const auto& foldedToOffset2 = foldedAttr2->GetToOffset();
    for (size_t i = 0; i < offset0.size(); i++) {
        EXPECT_EQ(foldedToOffset2[i].GetSpecifiedValue().Raw()->GetImmediateValue(), offset0[i]);
    }

    bool assemble1Present = false;
    bool assemble2Present = false;
    for (const auto& op : currFunctionPtr->Operations()) {
        assemble1Present = assemble1Present || op.GetOpMagic() == assOp1Magic;
        assemble2Present = assemble2Present || op.GetOpMagic() == assOp2Magic;
    }
    EXPECT_FALSE(assemble1Present);
    EXPECT_FALSE(assemble2Present);
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

// Dual assemble L0C2UB fold: output tensor's dynValidShape must stay [128,128] (not [64,128]).
// The dynValidShape assertion is deterministic. The traversal-snapshot fix is exercised here,
// but iterator invalidation is UB: it only manifests deterministically under ASan/debug builds.
TEST_F(ReplaceTensorTest, FoldL0C2UBCopyOffsetPreservesAssembledValidShape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "FoldPreserveValidShape",
                                                      "FoldPreserveValidShape", nullptr);
    ASSERT_TRUE(currFunctionPtr != nullptr);
    const std::vector<int64_t> l0cShape = {64, 128};
    const std::vector<int64_t> bigShape = {128, 128};
    const std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    const std::vector<int64_t> offset1 = {kNumZero, 64};

    auto l0a1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0a2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0cRaw1 = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0cRaw2 = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0c1 = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw1, offset0, l0cShape,
                                                           CreateTestConstIntVector(l0cShape));
    auto l0c2 = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw2, offset0, l0cShape,
                                                           CreateTestConstIntVector(l0cShape));
    l0c1->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    l0c2->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    auto ub1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto ub2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    ub1->SetMemoryTypeBoth(MemoryType::MEM_UB);
    ub2->SetMemoryTypeBoth(MemoryType::MEM_UB);
    ub1->UpdateDynValidShape(CreateTestConstIntVector(l0cShape));
    ub2->UpdateDynValidShape(CreateTestConstIntVector(l0cShape));
    auto ubBigRaw = std::make_shared<RawTensor>(DT_FP32, bigShape);
    auto ubBig = npu::tile_fwk::IRBuilder().CreateTensorVar(ubBigRaw, offset0, bigShape,
                                                            CreateTestConstIntVector(bigShape));
    ubBig->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto mulIn = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));
    auto mulOut = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));

    // 构图：A_MUL_B → L0C_COPY_UB → ASSEMBLE(×2, 不同 toOffset) → 大 tensor → MUL
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a1, l0b1}, {l0c1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a2, l0b2}, {l0c2});
    auto& copyOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c1}, {ub1});
    auto& copyOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c2}, {ub2});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub1}, {ubBig});
    auto& assOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub2}, {ubBig});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_MUL, {ubBig, mulIn}, {mulOut});

    // AddOperation(OP_ASSEMBLE) 触发 InferShape 会强制覆盖输出的 dynValidShape 为输入形状,
    // 必须在所有 AddOperation 之后再设置 assemble 输出的正确有效形状(多块并集)
    ubBig->UpdateDynValidShape(CreateTestConstIntVector(bigShape));

    auto makeCopyAttr = [&l0cShape, &offset0](Operation& op) {
        auto attr = std::make_shared<CopyOpAttribute>(
            OpImmediate::Specified(offset0), MemoryType::MEM_UB, OpImmediate::Specified(l0cShape),
            OpImmediate::Specified(l0cShape), OpImmediate::Specified(CreateTestConstIntVector(l0cShape)));
        attr->SetToOffset(OpImmediate::Specified(offset0));
        op.SetOpAttribute(attr);
        op.SetAttr(OpAttributeKey::localCopyLocalMode, static_cast<int64_t>(Matrix::CopyMode::EXTRACT));
    };
    makeCopyAttr(copyOp1);
    makeCopyAttr(copyOp2);
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, offset1));
    assOp2.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, offset0));
    const auto assOp1Magic = assOp1.GetOpMagic();
    const auto assOp2Magic = assOp2.GetOpMagic();

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    bool assemble1Present = false;
    bool assemble2Present = false;
    for (const auto& op : currFunctionPtr->Operations()) {
        assemble1Present = assemble1Present || op.GetOpMagic() == assOp1Magic;
        assemble2Present = assemble2Present || op.GetOpMagic() == assOp2Magic;
    }
    EXPECT_FALSE(assemble1Present);
    EXPECT_FALSE(assemble2Present);
    EXPECT_EQ(copyOp1.GetIntAttribute(OpAttributeKey::localCopyLocalMode),
              static_cast<int64_t>(Matrix::CopyMode::INSERT));
    EXPECT_EQ(copyOp2.GetIntAttribute(OpAttributeKey::localCopyLocalMode),
              static_cast<int64_t>(Matrix::CopyMode::INSERT));

    const auto& bigValid = ubBig->GetDynValidShape();
    ASSERT_EQ(bigValid.size(), bigShape.size());
    for (size_t i = 0; i < bigShape.size(); i++) {
        ASSERT_TRUE(bigValid[i].ConcreteValid());
        EXPECT_EQ(bigValid[i].Concrete(), bigShape[i]);
    }
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

// 场景：copy 输出同时被 ASSEMBLE 和普通算子（MUL）消费，consumers 非唯一触发跳过守卫
TEST_F(ReplaceTensorTest, FoldL0C2UBCopyOffsetSkipForMultiConsumer)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "FoldL0C2UBSkipMultiCons",
                                                      "FoldL0C2UBSkipMultiCons", nullptr);
    ASSERT_TRUE(currFunctionPtr != nullptr);
    const std::vector<int64_t> l0cShape = {64, 128};
    const std::vector<int64_t> bigShape = {128, 128};
    const std::vector<int64_t> offset0 = {kNumZero, kNumZero};

    auto l0a = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0b = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto l0cRaw = std::make_shared<RawTensor>(DT_FP32, l0cShape);
    auto l0c = npu::tile_fwk::IRBuilder().CreateTensorVar(l0cRaw, offset0, l0cShape,
                                                          CreateTestConstIntVector(l0cShape));
    l0c->SetMemoryTypeBoth(MemoryType::MEM_L0C);
    auto ub = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    ub->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto ubBigRaw = std::make_shared<RawTensor>(DT_FP32, bigShape);
    auto ubBig = npu::tile_fwk::IRBuilder().CreateTensorVar(ubBigRaw, offset0, bigShape,
                                                            CreateTestConstIntVector(bigShape));
    ubBig->SetMemoryTypeBoth(MemoryType::MEM_UB);
    auto mulIn = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));
    auto mulOut = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, bigShape, CreateTestConstIntVector(bigShape));
    auto mulIn2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));
    auto mulOut2 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, l0cShape, CreateTestConstIntVector(l0cShape));

    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MUL_B, {l0a, l0b}, {l0c});
    auto& copyOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_L0C_COPY_UB, {l0c}, {ub});
    auto& assOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {ub}, {ubBig});
    // copy 输出同时被普通算子直接消费：fold 改写 toOffset 会使其读错位
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_MUL, {ub, mulIn2}, {mulOut2});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_MUL, {ubBig, mulIn}, {mulOut});

    auto copyAttr = std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(offset0), MemoryType::MEM_UB, OpImmediate::Specified(l0cShape),
        OpImmediate::Specified(l0cShape), OpImmediate::Specified(CreateTestConstIntVector(l0cShape)));
    copyAttr->SetToOffset(OpImmediate::Specified(offset0));
    copyOp.SetOpAttribute(copyAttr);
    copyOp.SetAttribute(OpAttributeKey::localCopyLocalMode, static_cast<int64_t>(Matrix::CopyMode::EXTRACT));
    assOp.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, offset0));

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // consumers 非唯一跳过折叠：copy 维持 EXTRACT，toOffset 保持全零不被覆盖
    EXPECT_EQ(copyOp.GetIntAttribute(OpAttributeKey::localCopyLocalMode),
              static_cast<int64_t>(Matrix::CopyMode::EXTRACT));
    auto skipAttr = std::dynamic_pointer_cast<CopyOpAttribute>(copyOp.GetOpAttribute());
    ASSERT_NE(skipAttr, nullptr);
    const auto& skipToOffset = skipAttr->GetToOffset();
    for (size_t i = 0; i < offset0.size(); i++) {
        EXPECT_EQ(skipToOffset[i].GetSpecifiedValue().Raw()->GetImmediateValue(), offset0[i]);
    }
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * A5(DAV_3510)场景下A_MULACC_B支持最多5个输入
 */
TEST_F(ReplaceTensorTest, TestA_MULACC_B_5Inputs_A5)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestA_MULACC_B_5Inputs_A5",
                                                      "TestA_MULACC_B_5Inputs_A5", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);
    std::vector<int64_t> mulAccshape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, mulAccshape);
    std::shared_ptr<RawTensor> outRawTensor = std::make_shared<RawTensor>(DT_FP32, mulAccshape);
    auto inTensor0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto inTensor1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto mulAccIn = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, mulAccshape,
                                                               CreateTestConstIntVector(mulAccshape));
    auto bias = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape, CreateTestConstIntVector(mulAccshape));
    auto deqScale = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                               CreateTestConstIntVector(mulAccshape));
    auto mulAccOut = npu::tile_fwk::IRBuilder().CreateTensorVar(outRawTensor, offset0, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    auto outTensor = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, mulAccshape,
                                                                CreateTestConstIntVector(mulAccshape));
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_A_MULACC_B,
                                     {inTensor0, inTensor1, mulAccIn, bias, deqScale}, {mulAccOut});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {mulAccOut}, {outTensor});
    ReplaceTensor pass;
    currFunctionPtr->inCasts_.insert(currFunctionPtr->inCasts_.end(), {inTensor0, inTensor1, mulAccIn, bias, deqScale});
    currFunctionPtr->outCasts_.push_back(outTensor);
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    EXPECT_EQ(mulAccIn->GetRawMagic(), mulAccOut->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_UNKNOWN);
}

/*
 * 新图表达: 两个assemble写入两个不同logical tensor(共享同一rawMagic), 验证pass后
 * 两个输出及对应输入的rawMagic统一到同一地址。
 *
 * 旧图: incast -> view0 -> copy0 -> assemble0 -> outcast (共享)
 *                       -> view1 -> copy1 -> assemble1 -> outcast (共享)
 *
 * 新图: incast -> view0 -> copy0 -> assemble0 -> out0 (rawMagic=R)
 *                       -> view1 -> copy1 -> assemble1 -> out1 (rawMagic=R)
 *       out0 和 out1 共享同一 rawMagic, 但为不同 logical tensor
 */
TEST_F(ReplaceTensorTest, TestMultiAssembleSameRawMagic)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestMultiAssembleSameRawMagic",
                                                      "TestMultiAssembleSameRawMagic", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    // 新图表达: out0和out1共享同一rawMagic
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset1, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape,
                                                           CreateTestConstIntVector(shape));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape,
                                                           CreateTestConstIntVector(shape));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut0}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut1}, {out1});

    viewOp0.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    viewOp1.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset1));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(out0);
    currFunctionPtr->outCasts_.push_back(out1);

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // 两个输出应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    // assemble 输入也应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(out0->GetRawMagic(), viewOut1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 新图表达: 两个assemble写共享rawMagic的不同logical tensor, 同一输入,
 * 且两个assemble的offset不同(写同一地址的不同位置)。
 * 验证 FindNeedToCopyAssemble 用 rawMagic 比较后不会误插入copy
 * (旧逻辑用 magic 比较会误判输出不同而插入copy)。
 *
 * Graph:
 *                                 /————> Assemble(offset0) -> out0 (rawMagic R, offset0)
 *   incast -> CopyIn -> copyInOut
 *                                 \————> Assemble(offset1) -> out1 (rawMagic R, offset1)
 *   out0 和 out1 共享同一 rawMagic, 但为不同 logical tensor (offset不同)
 */
TEST_F(ReplaceTensorTest, TestMultiAssembleSameInputNoExtraCopy)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestMultiAssembleNoCopy",
                                                      "TestMultiAssembleNoCopy", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumEight, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};
    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> copyInRawTensor = std::make_shared<RawTensor>(DT_FP32, shape1);
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto copyInOut = npu::tile_fwk::IRBuilder().CreateTensorVar(copyInRawTensor, offset0, shape1,
                                                                CreateTestConstIntVector(shape1));
    copyInOut->SetMemoryTypeBoth(MEM_UB, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape1,
                                                           CreateTestConstIntVector(shape1));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape1,
                                                           CreateTestConstIntVector(shape1));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    auto& copyInOp = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copyInOut});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyInOut}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {copyInOut}, {out1});

    copyInOp.SetOpAttribute(std::make_shared<CopyOpAttribute>(
        OpImmediate::Specified(offset0), MEM_UB, OpImmediate::Specified(shape), OpImmediate::Specified(shape)));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, offset1));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(out0);
    currFunctionPtr->outCasts_.push_back(out1);

    int opSumBefore = currFunctionPtr->Operations().size();
    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);
    // 两个assemble输出共享rawMagic(同一地址), 不应误插入copy
    EXPECT_EQ(currFunctionPtr->Operations().size(), opSumBefore) << "同rawMagic的assemble输出不应触发额外copy插入";
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 新图表达: 两个assemble写入两个不同logical tensor(共享同一rawMagic), assemble输出后接reshape。
 * 验证backward处理reshape时, SyncSiblingAssembleOutput 能同步兄弟logicaltensor并继续遍历。
 *
 * Graph:
 *   incast -> view0 -> assemble0 -> out0 (rawMagic R) -> reshape -> reshapeOut -> copyOut -> outcast0
 *         -> view1 -> assemble1 -> out1 (rawMagic R) -> outcast1
 *   out0 和 out1 共享同一 rawMagic, 但为不同 logical tensor
 *
 * 当 backward 从 reshapeOut 处理 reshape 时, out0 被更新, 需同步 out1 (兄弟),
 * 使 out1 的 producer (assemble1) 也被 backward 处理。
 */
TEST_F(ReplaceTensorTest, TestSyncSiblingAssembleOutputReshape)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestSyncSiblingReshape",
                                                      "TestSyncSiblingReshape", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumSixteen, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};

    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    // 新图表达: out0和out1共享同一rawMagic(同一RawTensor对象)
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> reshapeRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset1, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape,
                                                           CreateTestConstIntVector(shape));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape,
                                                           CreateTestConstIntVector(shape));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    // reshape 输入输出共享同一 rawMagic 才会 inplace, reshapeOut 不是 outcast
    auto reshapeOut = npu::tile_fwk::IRBuilder().CreateTensorVar(reshapeRawTensor, offset0, shape1,
                                                                 CreateTestConstIntVector(shape1));
    reshapeOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outcast0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    outcast0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut0}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut1}, {out1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_RESHAPE, {out0}, {reshapeOut});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {reshapeOut}, {outcast0});

    viewOp0.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    viewOp1.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset1));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast0);
    currFunctionPtr->outCasts_.push_back(out1);

    // pass 前记录 reshape 输出的 rawMagic, pass 后用于对比验证 reshape 输出成为复用节点
    int reshapeOutRawMagicBefore = reshapeOut->GetRawMagic();
    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // 两个assemble输出应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    // assemble输入也应统一到同一 rawMagic (说明兄弟链路被遍历)
    EXPECT_EQ(out0->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(out0->GetRawMagic(), viewOut1->GetRawMagic());
    // reshape 输出应复用 out0 的 rawMagic, 成为复用节点
    EXPECT_EQ(reshapeOut->GetRawMagic(), out0->GetRawMagic());
    EXPECT_NE(reshapeOutRawMagicBefore, reshapeOut->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 新图表达: 两个assemble写入两个不同logical tensor(共享同一rawMagic), assemble输出后接index_outcast。
 * 验证backward处理index_outcast时, SyncSiblingAssembleOutput 能同步兄弟logicaltensor并继续遍历。
 *
 * Graph:
 *   incast -> view0 -> assemble0 -> out0 (rawMagic R) -- (index 2 of index_outcast)
 *                                                            \
 *   inIdx0, inIdx1 -----------------------------------------> index_outcast -> idxOut (outcast0)
 *   incast -> view1 -> assemble1 -> out1 (rawMagic R) -> outcast1
 *   out0 和 out1 共享同一 rawMagic, 但为不同 logical tensor
 *
 * 当 backward 从 idxOut 处理 index_outcast 时, out0 (input idx 2) 被更新,
 * 需同步 out1 (兄弟), 使 out1 的 producer (assemble1) 也被 backward 处理。
 */
TEST_F(ReplaceTensorTest, TestSyncSiblingAssembleOutputIndexOutcast)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestSyncSiblingIdxOutcast",
                                                      "TestSyncSiblingIdxOutcast", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};

    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> idxOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset1, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape,
                                                           CreateTestConstIntVector(shape));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape,
                                                           CreateTestConstIntVector(shape));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    // index_outcast 需要3个输入: index0, index1, data(out0)
    auto inIdx0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_INT32, shape, CreateTestConstIntVector(shape));
    inIdx0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto inIdx1 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_INT32, shape, CreateTestConstIntVector(shape));
    inIdx1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto idxOut = npu::tile_fwk::IRBuilder().CreateTensorVar(idxOutRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    idxOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut0}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut1}, {out1});
    // index_outcast: {inIdx0, inIdx1, out0} -> idxOut, inplace pair = {2, 0}
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_INDEX_OUTCAST, {inIdx0, inIdx1, out0}, {idxOut});

    viewOp0.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    viewOp1.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset1));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(idxOut);
    currFunctionPtr->outCasts_.push_back(out1);

    // pass 前记录 idxOut 的 rawMagic, pass 后用于对比验证 idxOut 未成为复用节点 (index_outcast 非inplace)
    int idxOutRawMagicBefore = idxOut->GetRawMagic();
    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // 两个assemble输出应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    // assemble输入也应统一到同一 rawMagic (说明兄弟链路被遍历)
    EXPECT_EQ(out0->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(out0->GetRawMagic(), viewOut1->GetRawMagic());
    // idxOut 不应复用 out0 的 rawMagic (index_outcast 非inplace, 与reshape不同)
    EXPECT_NE(idxOut->GetRawMagic(), out0->GetRawMagic());
    EXPECT_EQ(idxOutRawMagicBefore, idxOut->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 新图表达: 两个assemble写入两个不同logical tensor(共享同一rawMagic), assemble输出后接view。
 * 验证backward处理view时, SyncSiblingAssembleOutput 能同步兄弟logicaltensor并继续遍历。
 *
 * Graph:
 *   incast -> view0 -> assemble0 -> out0 (rawMagic R) -> view2 -> viewOut2 (outcast0)
 *          -> view1 -> assemble1 -> out1 (rawMagic R) -> outcast1
 *   out0 和 out1 共享同一 rawMagic, 但为不同 logical tensor
 */
TEST_F(ReplaceTensorTest, TestSyncSiblingAssembleOutputView)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestSyncSiblingView",
                                                      "TestSyncSiblingView", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};

    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> viewRawTensor2 = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor1, offset1, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape,
                                                           CreateTestConstIntVector(shape));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape,
                                                           CreateTestConstIntVector(shape));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut2 = npu::tile_fwk::IRBuilder().CreateTensorVar(viewRawTensor2, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut2->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut0}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut1}, {out1});
    auto& viewOp2 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {out0}, {viewOut2});

    viewOp0.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    viewOp1.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset1));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1));
    viewOp2.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(viewOut2);
    currFunctionPtr->outCasts_.push_back(out1);

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // 两个assemble输出应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    // assemble输入也应统一到同一 rawMagic
    EXPECT_EQ(out0->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(out0->GetRawMagic(), viewOut1->GetRawMagic());
    // view输出也应与输入统一
    EXPECT_EQ(out0->GetRawMagic(), viewOut2->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 新图表达: 两个assemble写入共享rawMagic的不同logical tensor, base为outcast(out1)而非incast。
 * 验证base入队后SyncSiblingAssembleOutput同步兄弟(out0), 使out0的consumer(reshape)也被遍历。
 *
 * Graph (CopyIn打断inplace链, 使incast不在group中, base为outcast):
 *   incast -> CopyIn -> copyOut0 -> view0 -> assemble0 -> out0 (rawMagic R) -> reshape -> reshapeOut -> copyOut ->
 * outcast0
 *         -> CopyIn -> copyOut1 -> view1 -> assemble1 -> out1 (rawMagic R, outcast1)
 *   out0 和 out1 共享同一 rawMagic
 */
TEST_F(ReplaceTensorTest, TestSyncSiblingBaseIsOutcast)
{
    auto currFunctionPtr = std::make_shared<Function>(Program::GetInstance(), "TestSyncSiblingBaseOutcast",
                                                      "TestSyncSiblingBaseOutcast", nullptr);
    EXPECT_TRUE(currFunctionPtr != nullptr);

    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> shape1 = {kNumSixteen, kNumFour};
    std::vector<int64_t> offset0 = {kNumZero, kNumZero};
    std::vector<int64_t> offset1 = {kNumZero, kNumFour};

    std::shared_ptr<RawTensor> inRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> copyRawTensor0 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> copyRawTensor1 = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> sharedOutRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    std::shared_ptr<RawTensor> reshapeRawTensor = std::make_shared<RawTensor>(DT_FP32, shape);

    auto incast = npu::tile_fwk::IRBuilder().CreateTensorVar(inRawTensor, offset0, shape,
                                                             CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto copyOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(copyRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    copyOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto copyOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(copyRawTensor1, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    copyOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut0 = npu::tile_fwk::IRBuilder().CreateTensorVar(copyRawTensor0, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto viewOut1 = npu::tile_fwk::IRBuilder().CreateTensorVar(copyRawTensor1, offset0, shape,
                                                               CreateTestConstIntVector(shape));
    viewOut1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out0 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset0, shape,
                                                           CreateTestConstIntVector(shape));
    out0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto out1 = npu::tile_fwk::IRBuilder().CreateTensorVar(sharedOutRawTensor, offset1, shape,
                                                           CreateTestConstIntVector(shape));
    out1->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto reshapeOut = npu::tile_fwk::IRBuilder().CreateTensorVar(reshapeRawTensor, offset0, shape1,
                                                                 CreateTestConstIntVector(shape1));
    reshapeOut->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto outcast0 = npu::tile_fwk::IRBuilder().CreateTensorVar(DT_FP32, shape1, CreateTestConstIntVector(shape1));
    outcast0->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);

    // CopyIn 打断 inplace 链: incast 不在 group 中, base 将是 outcast
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copyOut0});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_IN, {incast}, {copyOut1});
    auto& viewOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {copyOut0}, {viewOut0});
    auto& viewOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_VIEW, {copyOut1}, {viewOut1});
    auto& assOp0 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut0}, {out0});
    auto& assOp1 = PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_ASSEMBLE, {viewOut1}, {out1});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_RESHAPE, {out0}, {reshapeOut});
    PassOperationUtils::AddOperation(*currFunctionPtr, Opcode::OP_COPY_OUT, {reshapeOut}, {outcast0});

    viewOp0.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    viewOp1.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset0));
    assOp0.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset0));
    assOp1.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset1));

    currFunctionPtr->inCasts_.push_back(incast);
    currFunctionPtr->outCasts_.push_back(outcast0);
    currFunctionPtr->outCasts_.push_back(out1);

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*currFunctionPtr), SUCCESS);

    // 两个assemble输出应统一到同一 rawMagic (base=out1同步了兄弟out0)
    EXPECT_EQ(out0->GetRawMagic(), out1->GetRawMagic());
    // assemble输入也应统一到同一 rawMagic (说明兄弟链路被遍历)
    EXPECT_EQ(out0->GetRawMagic(), viewOut0->GetRawMagic());
    EXPECT_EQ(out0->GetRawMagic(), viewOut1->GetRawMagic());
    EXPECT_EQ(pass.PostCheck(*currFunctionPtr), SUCCESS);
}

/*
 * 用例1:
 *   incast1 -> copyin1 -> reshape1 -> assemble1 -> reshape2 -> exp1 -> copyout1 -> outcast1
 *   incast2 -> copyin2 -> view -> assemble2 -> exp3 -> copyout2 -> outcast2
 *
 * assemble1 和 assemble2 的输出共享同一个 RawTensor。
 * Before: reshape2 --produce T0--> assemble2
 * After:  exp1 --produce T1--> assemble2
 */
TEST_F(ReplaceTensorTest, TestTokenProducerMove)
{
    auto graph = BuildTokenRawReuseGraph("TokenProducerMove", true, false);
    ASSERT_NE(graph.reshape2, nullptr);
    ASSERT_NE(graph.exp1, nullptr);
    ASSERT_NE(graph.assemble1, nullptr);
    ASSERT_NE(graph.assemble2, nullptr);

    IRBuilder builder;
    auto originalToken = builder.CreateTokenVar(ir::Span::Unknown());
    graph.reshape2->result_token_ = {originalToken};
    graph.assemble2->tokens_.push_back(originalToken);
    graph.function->GetVarDependency().AddProducer(originalToken, ToStmt(*graph.reshape2));
    graph.function->GetVarDependency().AddConsumer(originalToken, ToStmt(*graph.assemble2));

    ReplaceTensor pass;
    pass.RunOnFunction(*graph.function);
    EXPECT_EQ(graph.assemble1->GetOutputOperand(0)->GetRawTensor(),
              graph.assemble2->GetOutputOperand(0)->GetRawTensor());

    ASSERT_FALSE(graph.exp1->result_token_.empty());
    EXPECT_NE(graph.exp1->result_token_.front(), originalToken);
    EXPECT_EQ(graph.assemble2->tokens_.size(), 0);
    EXPECT_EQ(graph.copyInOp2->tokens_.size(), 1);
    EXPECT_EQ(graph.assemble2->tokens_.front(), graph.exp1->result_token_.front());
    EXPECT_TRUE(graph.reshape2->result_token_.empty());
    EXPECT_FALSE(graph.function->GetVarDependency().HasDependency(originalToken));
    CheckTokenDependencies(*graph.function);
}

/*
 * 用例2:
 *   incast1 -> copyin1 -> reshape1 -> assemble1 -> exp1 -> copyout1 -> outcast1
 *   incast2 -> copyin2 -> exp2 -> view -> assemble2 -> exp3 -> copyout2 -> outcast2
 *
 * assemble1 和 assemble2 的输出共享同一个 RawTensor。
 * Before: exp1 --produce T--> assemble2
 * After:  exp1 --produce T--> exp2
 */
TEST_F(ReplaceTensorTest, TestTokenConsumerMove)
{
    auto graph = BuildTokenRawReuseGraph("TokenConsumerMove", false, true);
    ASSERT_NE(graph.exp1, nullptr);
    ASSERT_NE(graph.exp2, nullptr);
    ASSERT_NE(graph.assemble1, nullptr);
    ASSERT_NE(graph.assemble2, nullptr);

    IRBuilder builder;
    auto token = builder.CreateTokenVar(ir::Span::Unknown());
    graph.exp1->result_token_ = {token};
    graph.assemble2->tokens_.push_back(token);
    graph.function->GetVarDependency().AddProducer(token, ToStmt(*graph.exp1));
    graph.function->GetVarDependency().AddConsumer(token, ToStmt(*graph.assemble2));

    EXPECT_EQ(graph.assemble1->GetOutputOperand(0)->GetRawTensor(),
              graph.assemble2->GetOutputOperand(0)->GetRawTensor());

    ReplaceTensor pass;
    pass.RunOnFunction(*graph.function);
    EXPECT_EQ(graph.assemble1->GetOutputOperand(0)->GetRawTensor(),
              graph.assemble2->GetOutputOperand(0)->GetRawTensor());

    EXPECT_EQ(graph.exp1->result_token_.front(), token);
    EXPECT_TRUE(graph.assemble2->tokens_.empty());
    ASSERT_EQ(graph.exp2->tokens_.size(), 1);
    EXPECT_EQ(graph.exp2->tokens_.front(), token);
    EXPECT_TRUE(graph.function->GetVarDependency().HasProducer(token, ToStmt(*graph.exp1)));
    EXPECT_TRUE(graph.function->GetVarDependency().HasConsumer(token, ToStmt(*graph.exp2)));
    EXPECT_FALSE(graph.function->GetVarDependency().HasConsumer(token, ToStmt(*graph.assemble2)));
    CheckTokenDependencies(*graph.function);
}

/*
 * 用例3:
 *   incast1 -> copyin1 -> reshape1 -> assemble1 -> reshape2 -> exp1 -> copyout1 -> outcast1
 *   incast2 -> copyin2 -> exp2 -> view -> assemble2 -> exp3 -> copyout2 -> outcast2
 *
 * assemble1 和 assemble2 的输出共享同一个 RawTensor。
 * Before: reshape2 --produce T0--> assemble2
 * After:  exp1 --produce T1--> exp2
 */
TEST_F(ReplaceTensorTest, TestTokenProducerAndConsumerMove)
{
    auto graph = BuildTokenRawReuseGraph("TokenProducerAndConsumerMove", true, true);
    ASSERT_NE(graph.reshape2, nullptr);
    ASSERT_NE(graph.exp1, nullptr);
    ASSERT_NE(graph.exp2, nullptr);
    ASSERT_NE(graph.assemble1, nullptr);
    ASSERT_NE(graph.assemble2, nullptr);

    IRBuilder builder;
    auto originalToken = builder.CreateTokenVar(ir::Span::Unknown());
    graph.reshape2->result_token_ = {originalToken};
    graph.assemble2->tokens_.push_back(originalToken);
    graph.function->GetVarDependency().AddProducer(originalToken, ToStmt(*graph.reshape2));
    graph.function->GetVarDependency().AddConsumer(originalToken, ToStmt(*graph.assemble2));

    ReplaceTensor pass;
    pass.RunOnFunction(*graph.function);
    EXPECT_EQ(graph.assemble1->GetOutputOperand(0)->GetRawTensor(),
              graph.assemble2->GetOutputOperand(0)->GetRawTensor());

    ASSERT_FALSE(graph.exp1->result_token_.empty());
    EXPECT_NE(graph.exp1->result_token_.front(), originalToken);
    EXPECT_EQ(graph.exp2->tokens_.size(), 1);
    EXPECT_EQ(graph.exp2->tokens_.front(), graph.exp1->result_token_.front());
    EXPECT_TRUE(graph.reshape2->result_token_.empty());
    EXPECT_TRUE(graph.assemble2->tokens_.empty());
    EXPECT_TRUE(graph.function->GetVarDependency().HasProducer(graph.exp1->result_token_.front(), ToStmt(*graph.exp1)));
    EXPECT_TRUE(graph.function->GetVarDependency().HasConsumer(graph.exp1->result_token_.front(), ToStmt(*graph.exp2)));
    EXPECT_FALSE(graph.function->GetVarDependency().HasDependency(originalToken));
    CheckTokenDependencies(*graph.function);
}

TEST_F(ReplaceTensorTest, ForwardAssembleReachesSiblingPartialWriter)
{
    Function function(Program::GetInstance(), "SiblingPartialWriter", "SiblingPartialWriter", nullptr);
    IRBuilder builder;
    const Shape shape = {kNumEight, kNumEight};
    const Offset zero = {kNumZero, kNumZero};
    const Offset writeOffset = {kNumTwo, kNumZero};
    auto makeTensor = [&](const Shape& tileShape, MemoryType memory = MEM_UB, std::shared_ptr<RawTensor> raw = {}) {
        auto tensor = builder.CreateTensorVar(raw ? raw : builder.CreateRawTensor(DT_FP32, tileShape), zero, tileShape,
                                              CreateTestConstIntVector(tileShape));
        tensor->SetMemoryTypeBoth(memory, true);
        return tensor;
    };

    auto input = makeTensor(shape, MEM_DEVICE_DDR);
    function.inCasts_ = {input};
    auto& copy = PassOperationUtils::AddOperation(function, Opcode::OP_COPY_IN, {input}, {makeTensor(shape)});
    const auto dims = OpImmediate::Specified(shape);
    copy.SetOpAttribute(std::make_shared<CopyOpAttribute>(OpImmediate::Specified(zero), MEM_UB, dims, dims));
    auto original = makeTensor(shape);
    PassOperationUtils::AddOperation(function, Opcode::OP_ASSEMBLE, copy.GetOOperands(), {original})
        .SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, zero));
    auto& view = PassOperationUtils::AddOperation(function, Opcode::OP_VIEW, {original}, {makeTensor(shape)});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(zero));
    auto& priorRead = PassOperationUtils::AddOperation(function, Opcode::OP_EXP, view.GetOOperands(),
                                                       {makeTensor(shape)});
    // The partial ASSEMBLE writes a separate logical tensor on the original storage.
    auto patch = makeTensor({kNumFour, kNumEight});
    auto& writer = PassOperationUtils::AddOperation(function, Opcode::OP_VEC_DUP, {}, {patch});
    auto updated = makeTensor(shape, MEM_UB, original->GetRawTensor());
    auto& assemble = PassOperationUtils::AddOperation(function, Opcode::OP_ASSEMBLE, {patch}, {updated});
    assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, writeOffset));
    auto& laterRead = PassOperationUtils::AddOperation(function, Opcode::OP_EXP, {updated}, {makeTensor(shape)});

    auto token = builder.CreateTokenVar(ir::Span::Unknown());
    view.result_token_ = {token};
    assemble.tokens_ = {token};
    auto& dependency = function.GetVarDependency();
    dependency.AddProducer(token, ToStmt(view));
    dependency.AddConsumer(token, ToStmt(assemble));

    ASSERT_EQ(ReplaceTensor().RunOnFunction(function), SUCCESS);
    EXPECT_EQ(patch->GetRawTensor(), priorRead.GetInputOperand(0)->GetRawTensor());
    EXPECT_EQ(patch->GetRawTensor(), laterRead.GetInputOperand(0)->GetRawTensor());
    EXPECT_EQ(patch->GetOffset(), writeOffset);
    EXPECT_EQ(writer.ProducerOpsByToken(), (std::unordered_set<Operation*>{&priorRead}));
    EXPECT_FALSE(dependency.HasDependency(token));
    EXPECT_NO_THROW(function.GetSortedOperations());
    CheckTokenDependencies(function);
}

TEST_F(ReplaceTensorTest, ForwardAssembleDoesNotRevisitSameRawWriter)
{
    Function function(Program::GetInstance(), "SameRawWriter", "SameRawWriter", nullptr);
    IRBuilder builder;
    const Shape shape = {kNumEight, kNumEight};
    const Shape patchShape = {kNumFour, kNumEight};
    const Offset zero = {kNumZero, kNumZero};
    const Offset writeOffset = {kNumTwo, kNumZero};
    auto makeTensor = [&](const Shape& tileShape, const std::shared_ptr<RawTensor>& raw) {
        auto tensor = builder.CreateTensorVar(raw, zero, tileShape, CreateTestConstIntVector(tileShape));
        tensor->SetMemoryTypeBoth(MEM_UB, true);
        return tensor;
    };

    // The larger raw starts traversal before either shared-raw ASSEMBLE output is visited.
    auto initial = makeTensor(shape, builder.CreateRawTensor(DT_FP32, Shape{kNumEight * kNumTwo, kNumEight}));
    auto sharedRaw = builder.CreateRawTensor(DT_FP32, shape);
    auto original = makeTensor(shape, sharedRaw);
    auto patch = makeTensor(patchShape, sharedRaw);
    auto updated = makeTensor(shape, sharedRaw);
    builder.CreateTensorOpStmt(function, Opcode::OP_VEC_DUP, {}, {initial});
    builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {initial}, {original})
        .SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, zero));
    builder.CreateTensorOpStmt(function, Opcode::OP_VEC_DUP, {}, {patch});
    builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {patch}, {updated})
        .SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, writeOffset));

    ASSERT_EQ(ReplaceTensor().RunOnFunction(function), SUCCESS);
    EXPECT_EQ(patch->GetRawTensor(), updated->GetRawTensor());
    EXPECT_EQ(patch->GetOffset(), writeOffset);
}

TEST_F(ReplaceTensorTest, MovesSharedAssembleTokenToActualWrites)
{
    Function function(Program::GetInstance(), "SharedAssembleWriteToken", "SharedAssembleWriteToken", nullptr);
    const std::vector<int64_t> tileShape = {4, 8};
    const std::vector<int64_t> outputShape = {8, 8};
    const Offset firstOffset = {0, 0};
    const Offset secondOffset = {2, 0};
    IRBuilder builder;
    auto output = builder.CreateTensorVar(DT_FP32, outputShape, CreateTestConstIntVector(outputShape));
    output->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    function.outCasts_ = {output};

    auto addWrite = [&](const Offset& offset) -> Operation& {
        auto input = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
        input->SetMemoryTypeBoth(MEM_UB, true);
        function.inCasts_.push_back(input);
        auto destination = builder.CreateTensorVar(output->GetRawTensor(), offset, tileShape,
                                                   CreateTestConstIntVector(tileShape));
        destination->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return builder.CreateTensorOpStmt(function, Opcode::OP_COPY_OUT, {input}, {destination});
    };
    auto& firstWrite = addWrite(firstOffset);
    auto& secondWrite = addWrite(secondOffset);
    auto& firstAssemble = builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {firstWrite.GetOutputOperand(0)},
                                                     {output});
    firstAssemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, firstOffset));
    auto& secondAssemble = builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {secondWrite.GetOutputOperand(0)},
                                                      {output});
    secondAssemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, secondOffset));
    const auto token = builder.CreateTokenVar(ir::Span::Unknown());
    firstAssemble.result_token_.push_back(token);
    secondAssemble.tokens_.push_back(token);
    auto& dependency = function.GetVarDependency();
    dependency.AddProducer(token, ToStmt(firstAssemble));
    dependency.AddConsumer(token, ToStmt(secondAssemble));

    ReplaceTensor pass;
    pass.RebuildTokenProducer(function);
    pass.RebuildTokenConsumer(function);

    EXPECT_TRUE(firstAssemble.result_token_.empty());
    EXPECT_TRUE(secondAssemble.tokens_.empty());
    ASSERT_EQ(firstWrite.result_token_.size(), 1U);
    ASSERT_EQ(secondWrite.tokens_.size(), 1U);
    EXPECT_EQ(firstWrite.result_token_.front(), token);
    EXPECT_EQ(secondWrite.tokens_.front(), token);
    EXPECT_TRUE(dependency.HasProducer(token, ToStmt(firstWrite)));
    EXPECT_TRUE(dependency.HasConsumer(token, ToStmt(secondWrite)));
    EXPECT_FALSE(dependency.HasProducer(token, ToStmt(firstAssemble)));
    EXPECT_FALSE(dependency.HasConsumer(token, ToStmt(secondAssemble)));
    CheckTokenDependencies(function);
}

ReplaceTensorTest::SharedAssembleWriteGraph ReplaceTensorTest::BuildSharedAssembleWriteGraph(
    Function& function, IRBuilder& builder, SharedAssembleTokenRejection rejection)
{
    const Shape tileShape = {kNumFour, kNumEight};
    const Shape outputShape = {kNumEight, kNumEight};
    const Offset firstOffset = {kNumZero, kNumZero};
    const Offset secondOffset = {kNumTwo, kNumZero};
    auto firstOutput = builder.CreateTensorVar(DT_FP32, outputShape, CreateTestConstIntVector(outputShape));
    firstOutput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto secondOutput = firstOutput;
    if (rejection == SharedAssembleTokenRejection::DifferentOutputs) {
        secondOutput = builder.CreateTensorVar(firstOutput->GetRawTensor(), firstOffset, outputShape,
                                               CreateTestConstIntVector(outputShape));
        secondOutput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    }

    auto makeTile = [&](const Offset& offset) {
        auto tile = builder.CreateTensorVar(firstOutput->GetRawTensor(), offset, tileShape,
                                            CreateTestConstIntVector(tileShape));
        tile->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tile;
    };
    auto addWrite = [&](const LogicalTensorPtr& tile) -> Operation& {
        auto input = builder.CreateTensorVar(DT_FP32, tileShape, CreateTestConstIntVector(tileShape));
        input->SetMemoryTypeBoth(MEM_UB, true);
        return builder.CreateTensorOpStmt(function, Opcode::OP_COPY_OUT, {input}, {tile});
    };
    auto firstTile = makeTile(firstOffset);
    auto secondTile = makeTile(secondOffset);
    auto& firstWrite = addWrite(firstTile);
    auto& secondWrite = addWrite(secondTile);
    if (rejection == SharedAssembleTokenRejection::MultipleWrites) {
        addWrite(firstTile);
    }
    auto& firstAssemble = builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {firstTile}, {firstOutput});
    firstAssemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, firstOffset));
    auto& secondAssemble = builder.CreateTensorOpStmt(function, Opcode::OP_ASSEMBLE, {secondTile}, {secondOutput});
    secondAssemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, secondOffset));
    return {firstWrite, secondWrite, firstAssemble, secondAssemble};
}

void ReplaceTensorTest::CheckSharedAssembleWriteTokenRejected(SharedAssembleTokenRejection rejection)
{
    Function function(Program::GetInstance(), "RejectSharedAssembleToken", "RejectSharedAssembleToken", nullptr);
    IRBuilder builder;
    auto [firstWrite, secondWrite, firstAssemble, secondAssemble] = BuildSharedAssembleWriteGraph(function, builder,
                                                                                                  rejection);
    ASSERT_EQ(firstAssemble.GetOutputOperand(0) != secondAssemble.GetOutputOperand(0),
              rejection == SharedAssembleTokenRejection::DifferentOutputs);

    auto& dependency = function.GetVarDependency();
    auto addToken = [&](Operation& producer, Operation& consumer) {
        const auto token = builder.CreateTokenVar(ir::Span::Unknown());
        producer.result_token_.push_back(token);
        consumer.tokens_.push_back(token);
        dependency.AddProducer(token, ToStmt(producer));
        dependency.AddConsumer(token, ToStmt(consumer));
        return token;
    };
    const auto token = addToken(firstAssemble, secondAssemble);
    if (rejection == SharedAssembleTokenRejection::ReverseDependency) {
        addToken(secondWrite, firstWrite);
    }
    const auto originalDependencies = dependency.GetAllDependencies();

    EXPECT_FALSE(ReplaceTensor::MoveSharedAssembleWriteToken(firstAssemble, secondAssemble, token, function));

    EXPECT_EQ(firstAssemble.result_token_, (std::vector<ir::VarPtr>{token}));
    EXPECT_EQ(secondAssemble.tokens_, (std::vector<ir::VarPtr>{token}));
    EXPECT_EQ(dependency.Size(), originalDependencies.size());
    for (const auto& [originalToken, entry] : originalDependencies) {
        EXPECT_EQ(dependency.GetProducers(originalToken), entry.producers);
        EXPECT_EQ(dependency.GetConsumers(originalToken), entry.consumers);
    }
    CheckTokenDependencies(function);
    EXPECT_TRUE(function.LoopCheck().empty());
}

TEST_F(ReplaceTensorTest, RejectsSharedAssembleTokenWithDifferentOutputs)
{
    CheckSharedAssembleWriteTokenRejected(SharedAssembleTokenRejection::DifferentOutputs);
}

TEST_F(ReplaceTensorTest, RejectsSharedAssembleTokenWithMultipleWrites)
{
    CheckSharedAssembleWriteTokenRejected(SharedAssembleTokenRejection::MultipleWrites);
}

TEST_F(ReplaceTensorTest, RejectsSharedAssembleTokenWhenWriteDependencyWouldCycle)
{
    CheckSharedAssembleWriteTokenRejected(SharedAssembleTokenRejection::ReverseDependency);
}

TEST_F(ReplaceTensorTest, DoesNotMoveTokenProducerToItsConsumers)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "TokenConsumerBoundary", "TokenConsumerBoundary",
                                               nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto sharedRaw = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        auto tensor = IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };

    auto incast = makeTensor(sharedRaw);
    function->inCasts_.push_back(incast);
    auto viewOut1 = makeTensor(sharedRaw);
    auto viewOut2 = makeTensor(sharedRaw);
    auto& view1 = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {incast}, {viewOut1});
    auto& view2 = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {incast}, {viewOut2});
    auto& consumer1 = PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {viewOut1},
                                                       {makeTensor(std::make_shared<RawTensor>(DT_FP32, shape))});
    auto& consumer2 = PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {viewOut2},
                                                       {makeTensor(std::make_shared<RawTensor>(DT_FP32, shape))});

    IRBuilder builder;
    auto token1 = builder.CreateTokenVar(ir::Span::Unknown());
    auto token2 = builder.CreateTokenVar(ir::Span::Unknown());
    view1.result_token_ = {token1};
    view2.result_token_ = {token2};
    consumer1.tokens_ = {token1, token2};
    consumer2.tokens_ = {token1, token2};
    auto& dependency = function->GetVarDependency();
    dependency.AddProducer(token1, ToStmt(view1));
    dependency.AddProducer(token2, ToStmt(view2));
    dependency.AddConsumer(token1, ToStmt(consumer1));
    dependency.AddConsumer(token1, ToStmt(consumer2));
    dependency.AddConsumer(token2, ToStmt(consumer1));
    dependency.AddConsumer(token2, ToStmt(consumer2));

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*function), SUCCESS);
    EXPECT_TRUE(view1.result_token_.empty());
    EXPECT_TRUE(view2.result_token_.empty());
    EXPECT_TRUE(consumer1.tokens_.empty());
    EXPECT_TRUE(consumer2.tokens_.empty());
    EXPECT_FALSE(dependency.HasDependency(token1));
    EXPECT_FALSE(dependency.HasDependency(token2));
    CheckTokenDependencies(*function);
}

TEST_F(ReplaceTensorTest, DoesNotMoveTokenProducerPastItsConsumer)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "TokenConsumerBeforeBoundary",
                                               "TokenConsumerBeforeBoundary", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto sharedRaw = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        auto tensor = IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };

    auto incast = makeTensor(sharedRaw);
    function->inCasts_.push_back(incast);
    auto firstViewOutput = makeTensor(sharedRaw);
    auto secondViewOutput = makeTensor(sharedRaw);
    auto boundaryOutput = makeTensor(std::make_shared<RawTensor>(DT_FP32, shape));
    auto& tokenProducer = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {incast}, {firstViewOutput});
    auto& tokenConsumer = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {firstViewOutput},
                                                           {secondViewOutput});
    auto& boundary = PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {secondViewOutput}, {boundaryOutput});

    IRBuilder builder;
    auto token = builder.CreateTokenVar(ir::Span::Unknown());
    tokenProducer.result_token_ = {token};
    tokenConsumer.tokens_ = {token};
    auto& dependency = function->GetVarDependency();
    dependency.AddProducer(token, ToStmt(tokenProducer));
    dependency.AddConsumer(token, ToStmt(tokenConsumer));

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*function), SUCCESS);

    EXPECT_TRUE(tokenProducer.result_token_.empty());
    EXPECT_TRUE(tokenConsumer.tokens_.empty());
    EXPECT_TRUE(boundary.result_token_.empty());
    EXPECT_FALSE(dependency.HasDependency(token));
    EXPECT_NO_THROW(function->GetSortedOperations());
    CheckTokenDependencies(*function);
}

TEST_F(ReplaceTensorTest, DoesNotMoveTokenConsumerToProducerAncestor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "TokenConsumerProducerAncestor",
                                               "TokenConsumerProducerAncestor", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto sharedRaw = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeTensor = [&](const std::shared_ptr<RawTensor>& raw) {
        auto tensor = IRBuilder().CreateTensorVar(raw, offset, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };

    auto incast = makeTensor(std::make_shared<RawTensor>(DT_FP32, shape));
    function->inCasts_.push_back(incast);
    auto base = makeTensor(sharedRaw);
    auto& copyInOp = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {incast}, {base});

    auto reshape1Out = makeTensor(sharedRaw);
    PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {base}, {reshape1Out});
    auto viewOut = makeTensor(sharedRaw);
    auto& view = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {reshape1Out}, {viewOut});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset));
    auto& exp = PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {viewOut},
                                                 {makeTensor(std::make_shared<RawTensor>(DT_FP32, shape))});

    auto reshape2Out = makeTensor(sharedRaw);
    auto& tokenConsumer = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {base}, {reshape2Out});

    IRBuilder builder;
    auto token = builder.CreateTokenVar(ir::Span::Unknown());
    exp.result_token_ = {token};
    tokenConsumer.tokens_.push_back(token);
    auto& dependency = function->GetVarDependency();
    dependency.AddProducer(token, ToStmt(exp));
    dependency.AddConsumer(token, ToStmt(tokenConsumer));

    ReplaceTensor pass;
    EXPECT_EQ(pass.RunOnFunction(*function), SUCCESS);

    ASSERT_EQ(tokenConsumer.tokens_.size(), 1);
    EXPECT_EQ(tokenConsumer.tokens_.front(), token);
    EXPECT_TRUE(copyInOp.tokens_.empty());
    EXPECT_TRUE(dependency.HasProducer(token, ToStmt(exp)));
    EXPECT_TRUE(dependency.HasConsumer(token, ToStmt(tokenConsumer)));
    EXPECT_FALSE(dependency.HasConsumer(token, ToStmt(copyInOp)));
    EXPECT_TRUE(function->LoopCheck().empty());
    CheckTokenDependencies(*function);
}

TEST_F(ReplaceTensorTest, TestOversizedSharedDdrAssembleInputSkipsCopyInOut)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "OversizedSharedDdrInput",
                                               "OversizedSharedDdrInput", nullptr);
    std::vector<int64_t> shape = {128, 2048};
    std::vector<int64_t> offset = {0, 0};
    auto makeDdrTensor = [&shape]() {
        auto tensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };

    auto input = makeDdrTensor();
    auto sharedInput = makeDdrTensor();
    auto assembleOutput = makeDdrTensor();
    auto otherOutput = makeDdrTensor();
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {input}, {sharedInput});
    auto& assemble = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {sharedInput}, {assembleOutput});
    assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset));
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {sharedInput}, {otherOutput});

    ReplaceTensor pass;
    EXPECT_EQ(pass.InsertNeedCopy(*function), SUCCESS);
    auto operations = function->Operations();
    EXPECT_EQ(operations.size(), 3u);
    EXPECT_EQ(assemble.GetIOperands().front(), sharedInput);
    for (const auto& op : operations) {
        EXPECT_NE(op.GetOpcode(), Opcode::OP_COPY_IN);
        EXPECT_NE(op.GetOpcode(), Opcode::OP_COPY_OUT);
    }
}

/*
 * connectedIncast -> COPY_IN(offset=0,0) -> ASSEMBLE(offset=0,0) -> output1 [outcast, rawmagic R]
 *                \-> COPY_IN(offset=8,0) -> ASSEMBLE(offset=0,0) -> output2 [outcast, rawmagic R]
 * unconnectedIncast [incast, no op connection] shares rawmagic R.
 * output1 -> MULS -> COPY_OUT(offset=0,0) --+
 * output2 -> MULS -> COPY_OUT(offset=8,0) --+-> outcast
 * The first ASSEMBLE produces a token consumed by the second ASSEMBLE.
 */
inline void ConstructUnconnectedIncastGraph(std::shared_ptr<Function>& function)
{
    Shape tileShape = {kNumEight, 32}, inputShape = {kNumSixteen, 32};
    std::vector<Offset> tileOffsets = {{kNumZero, kNumZero}, {kNumEight, kNumZero}};
    auto makeTensor = [](const Shape& shape, MemoryType memoryType, std::shared_ptr<RawTensor> raw = nullptr) {
        if (raw == nullptr) {
            raw = std::make_shared<RawTensor>(DT_FP32, shape);
        }
        auto tensor = IRBuilder().CreateTensorVar(raw, Offset(shape.size(), kNumZero), shape,
                                                  CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(memoryType, true);
        return tensor;
    };
    auto connectedIncast = makeTensor(inputShape, MEM_DEVICE_DDR);
    auto sharedRaw = std::make_shared<RawTensor>(DT_FP32, tileShape);
    auto unconnectedIncast = makeTensor(tileShape, MEM_DEVICE_DDR, sharedRaw);
    auto copyInShape = OpImmediate::Specified(tileShape);
    LogicalTensors assembleOutputs;
    std::vector<Operation*> assembleOps;
    for (size_t i = 0; i < tileOffsets.size(); ++i) {
        auto input = makeTensor(tileShape, MEM_UB);
        auto output = makeTensor(tileShape, MEM_UB, sharedRaw);
        auto& copyIn = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {connectedIncast}, {input});
        copyIn.SetOpAttribute(std::make_shared<CopyOpAttribute>(OpImmediate::Specified(tileOffsets[i]), MEM_UB,
                                                                copyInShape, copyInShape));
        auto& assemble = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {input}, {output});
        assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, Offset(tileShape.size(), kNumZero)));
        assembleOutputs.push_back(output);
        assembleOps.push_back(&assemble);
    }
    auto outcast = makeTensor(inputShape, MEM_DEVICE_DDR);
    function->inCasts_ = {connectedIncast, unconnectedIncast};
    function->outCasts_ = {assembleOutputs[0], outcast, assembleOutputs[1]};
    auto copyOutShape = OpImmediate::Specified(tileShape);
    auto copyOutRawShape = OpImmediate::Specified(inputShape);
    for (size_t i = 0; i < tileOffsets.size(); ++i) {
        auto output = makeTensor(tileShape, MEM_UB);
        auto& muls = PassOperationUtils::AddOperation(*function, Opcode::OP_MULS, {assembleOutputs[i]}, {output});
        muls.SetAttribute(OpAttributeKey::scalar, Element(DT_FP32, 5.0f));
        auto& copyOut = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {output}, {outcast});
        copyOut.SetOpAttribute(std::make_shared<CopyOpAttribute>(MEM_UB, OpImmediate::Specified(tileOffsets[i]),
                                                                 copyOutShape, copyOutRawShape));
    }
    auto token = IRBuilder().CreateTokenVar(ir::Span::Unknown());
    assembleOps[0]->result_token_ = {token};
    assembleOps[1]->tokens_ = {token};
    function->GetVarDependency().AddProducer(token, ToStmt(*assembleOps[0]));
    function->GetVarDependency().AddConsumer(token, ToStmt(*assembleOps[1]));
}

TEST_F(ReplaceTensorTest, CheckUnconnectedIncast)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "IncastSibling", "IncastSibling", nullptr);
    ConstructUnconnectedIncastGraph(function);
    auto sharedRaw = function->inCasts_[1]->GetRawTensor();
    auto unconnectedIncast = function->inCasts_[1];
    std::vector<Operation*> assembleOps;
    for (auto& op : function->Operations()) {
        if (op.GetOpcode() == Opcode::OP_ASSEMBLE) {
            assembleOps.push_back(&op);
        }
    }
    ASSERT_EQ(assembleOps.size(), 2U);
    ASSERT_NE(assembleOps[0], nullptr);
    ASSERT_NE(assembleOps[1], nullptr);
    auto token = assembleOps[0]->result_token_.front();
    auto firstMulsConsumers = assembleOps[0]->GetOutputOperand(0)->GetConsumers();
    ASSERT_FALSE(firstMulsConsumers.empty());
    auto* firstMuls = *firstMulsConsumers.begin();
    ASSERT_NE(firstMuls, nullptr);
    auto secondCopyInProducers = assembleOps[1]->GetInputOperand(0)->GetProducers();
    ASSERT_FALSE(secondCopyInProducers.empty());
    auto* secondCopyIn = *secondCopyInProducers.begin();
    ASSERT_NE(secondCopyIn, nullptr);
    ASSERT_EQ(firstMuls->GetOpcode(), Opcode::OP_MULS);
    ASSERT_EQ(secondCopyIn->GetOpcode(), Opcode::OP_COPY_IN);
    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*function), SUCCESS);
    for (auto* assemble : assembleOps) {
        EXPECT_EQ(assemble->GetOutputOperand(0)->GetRawMagic(), sharedRaw->rawmagic);
    }
    EXPECT_EQ(unconnectedIncast->GetRawMagic(), sharedRaw->rawmagic);
    ASSERT_EQ(firstMuls->result_token_.size(), 1U);
    ASSERT_EQ(secondCopyIn->tokens_.size(), 1U);
    EXPECT_NE(firstMuls->result_token_.front(), token);
    EXPECT_EQ(secondCopyIn->tokens_.front(), firstMuls->result_token_.front());
    EXPECT_FALSE(function->GetVarDependency().HasDependency(token));
    CheckTokenDependencies(*function);
}

/*
 * 看护功能: Reshape 输入前的 inplace producer 输入 rawshape 更大时，RunOnFunction 在 Reshape 前插入拷贝。
 * 计算图结构: incast(DDR64) -> CopyIn(DDR64->UB64) -> Exp(UB64) -> View(UB64->UB32) -> Reshape(UB32->UB32)
 *              -> Exp(UB32) -> CopyOut(UB32->DDR32) -> outcast(DDR32)
 * 预期结构: View(UB64->UB32) -> CopyOut(UB32->DDR32) -> CopyIn(DDR32->UB32) -> Reshape(UB32->UB32)
 */
TEST_F(ReplaceTensorTest, RunOnFunctionInsertsCopyBeforeReshapeForLargerInplaceProducer)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "ForwardReshapeCopy", "ForwardReshapeCopy",
                                               nullptr);
    auto makeTensor = [](const Shape& shape, MemoryType memoryType) {
        auto tensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(memoryType, true);
        return tensor;
    };
    Shape sourceShape = {kNumEight, kNumEight};
    Shape viewShape = {kNumFour, kNumEight};
    Shape reshapeShape = {kNumTwo, kNumSixteen};
    Offset offset = {kNumFour, 0};
    auto source = makeTensor(sourceShape, MEM_DEVICE_DDR);
    auto copyInOutput = makeTensor(sourceShape, MEM_UB);
    auto expBeforeViewOutput = makeTensor(sourceShape, MEM_UB);
    auto viewOutput = makeTensor(viewShape, MEM_UB);
    auto reshapeOutput = makeTensor(reshapeShape, MEM_UB);
    auto expOutput = makeTensor(reshapeShape, MEM_UB);
    auto finalOutput = makeTensor(reshapeShape, MEM_DEVICE_DDR);
    function->inCasts_.push_back(source);
    function->outCasts_.push_back(finalOutput);
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {source}, {copyInOutput});
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {copyInOutput}, {expBeforeViewOutput});
    auto& view = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {expBeforeViewOutput}, {viewOutput});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(offset));
    auto& reshape = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {viewOutput}, {reshapeOutput});
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {reshapeOutput}, {expOutput});
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {expOutput}, {finalOutput});

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*function), SUCCESS);
    auto reshapeInputProducers = reshape.GetIOperands()[0]->GetProducers();
    ASSERT_EQ(reshapeInputProducers.size(), 1u);
    auto* copyIn = *reshapeInputProducers.begin();
    EXPECT_EQ(copyIn->GetOpcode(), Opcode::OP_COPY_IN);
    auto copyOutProducers = copyIn->GetIOperands()[0]->GetProducers();
    ASSERT_EQ(copyOutProducers.size(), 1u);
    auto* copyOut = *copyOutProducers.begin();
    EXPECT_EQ(copyOut->GetOpcode(), Opcode::OP_COPY_OUT);
    EXPECT_EQ(copyOut->GetOOperands()[0]->GetMemoryTypeOriginal(), MEM_DEVICE_DDR);
    EXPECT_EQ(copyIn->GetOOperands()[0]->GetMemoryTypeOriginal(), MEM_UB);
}

/*
 * 看护功能: FindNeedToCopyAssemble 选中的操作经 RunOnFunction 在 ASSEMBLE 输入前插入拷贝。
 * 计算图结构: incast(DDR16) -> CopyIn(DDR16->UB16) -> Exp(UB16) -> Reshape(UB16->UB16)
 *              -> Assemble(UB16->UB16) -> Exp(UB16) -> CopyOut(UB16->DDR16) -> outcast(DDR16)
 * 预期结构: Reshape(UB16->UB16) -> CopyOut(UB16->DDR16) -> CopyIn(DDR16->UB16)
 *            -> Assemble(UB16->UB16)
 */
TEST_F(ReplaceTensorTest, RunOnFunctionInsertsCopyBeforeAssemble)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "AssembleForwardCopy", "AssembleForwardCopy",
                                               nullptr);
    auto makeTensor = [](const Shape& shape, MemoryType memoryType) {
        auto tensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(memoryType, true);
        return tensor;
    };
    Shape shape = {kNumTwo, kNumEight};
    Offset offset(shape.size(), 0);
    auto input = makeTensor(shape, MEM_DEVICE_DDR);
    auto inputUb = makeTensor(shape, MEM_UB);
    auto expOutput = makeTensor(shape, MEM_UB);
    auto reshapeOutput = makeTensor(shape, MEM_UB);
    auto assembleOutput = makeTensor(shape, MEM_UB);
    auto finalUb = makeTensor(shape, MEM_UB);
    auto finalOutput = makeTensor(shape, MEM_DEVICE_DDR);
    function->inCasts_.push_back(input);
    function->outCasts_.push_back(finalOutput);
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {input}, {inputUb});
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {inputUb}, {expOutput});
    PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {expOutput}, {reshapeOutput});
    auto& assemble = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {reshapeOutput},
                                                      {assembleOutput});
    assemble.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_UB, offset));
    PassOperationUtils::AddOperation(*function, Opcode::OP_EXP, {assembleOutput}, {finalUb});
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {finalUb}, {finalOutput});

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*function), SUCCESS);
    auto assembleInputProducers = assemble.GetIOperands()[0]->GetProducers();
    ASSERT_EQ(assembleInputProducers.size(), 1u);
    auto* copyIn = *assembleInputProducers.begin();
    EXPECT_EQ(copyIn->GetOpcode(), Opcode::OP_COPY_IN);
    auto copyOutProducers = copyIn->GetIOperands()[0]->GetProducers();
    ASSERT_EQ(copyOutProducers.size(), 1u);
    auto* copyOut = *copyOutProducers.begin();
    EXPECT_EQ(copyOut->GetOpcode(), Opcode::OP_COPY_OUT);
    EXPECT_EQ(copyOut->GetOOperands()[0]->GetMemoryTypeOriginal(), MEM_DEVICE_DDR);
    EXPECT_EQ(copyIn->GetOOperands()[0]->GetMemoryTypeOriginal(), MEM_UB);
}

/*
 * 看护功能: DDR Reshape 输入来自更大且 offset 非零的 View，前向拷贝超出 UB 容量时返回 FAILED。
 * 计算图结构: incast(DDR[256,2048], rawshape=524288) -> View(offset=[128,0], DDR[128,2048])
 *              -> Reshape(DDR[256,1024], rawshape=262144) -> outcast
 * 预期结构: 超 UB 检查失败，不新增 CopyIn + CopyOut。
 */
TEST_F(ReplaceTensorTest, RunOnFunctionFailsForOversizedDdrReshape)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "OversizedDdrReshape", "OversizedDdrReshape",
                                               nullptr);
    auto makeDdrTensor = [](const Shape& shape) {
        auto tensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
        tensor->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
        return tensor;
    };
    Shape inputShape = {256, 2048};
    Shape viewShape = {128, 2048};
    Shape reshapeShape = {256, 1024};
    Offset viewOffset = {128, 0};
    auto input = makeDdrTensor(inputShape);
    auto viewOutput = makeDdrTensor(viewShape);
    auto reshapeOutput = makeDdrTensor(reshapeShape);
    function->inCasts_.push_back(input);
    function->outCasts_.push_back(reshapeOutput);
    auto& view = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {input}, {viewOutput});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(viewOffset));
    auto& reshape = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {viewOutput}, {reshapeOutput});

    EXPECT_EQ(viewOutput->GetRawTensor()->GetRawShapeSize(), 262144);
    EXPECT_EQ(reshapeOutput->GetRawTensor()->GetRawShapeSize(), 262144);
    EXPECT_GT(input->GetDataSize(), viewOutput->GetDataSize());
    const auto operationCount = function->Operations().size();
    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(*function), FAILED);
    EXPECT_EQ(function->Operations().size(), operationCount);
    EXPECT_EQ(view.GetIOperands()[0], input);
    EXPECT_EQ(view.GetOOperands()[0], viewOutput);
    EXPECT_EQ(reshape.GetIOperands()[0], viewOutput);
    EXPECT_EQ(reshape.GetOOperands()[0], reshapeOutput);
    for (const auto& op : function->Operations()) {
        EXPECT_NE(op.GetOpcode(), Opcode::OP_COPY_IN);
        EXPECT_NE(op.GetOpcode(), Opcode::OP_COPY_OUT);
    }
}

// UnionFind::Find 查询未注册张量时返回自身，不得解引用尾后迭代器（issue #3943）
TEST_F(ReplaceTensorTest, UnionFindFindUnregisteredTensorReturnsSelf)
{
    std::unordered_map<LogicalTensorPtr, int> emptyIndex;
    UnionFind uf(emptyIndex);

    std::vector<int64_t> shape{kNumEight, kNumEight};
    std::vector<int64_t> offset{kNumZero, kNumZero};
    auto rawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    auto unregistered = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape,
                                                                   CreateTestConstIntVector(shape));

    // 未注册的非空张量自成独立集合，以自身为代表元素
    EXPECT_EQ(uf.Find(unregistered), unregistered);
    // 空张量维持原有约定返回空
    EXPECT_EQ(uf.Find(nullptr), nullptr);
    // 无任何注册节点时分组为空
    EXPECT_TRUE(uf.GetGroups().empty());
}

// Unite 传入未注册张量时按独立集合补注册并正常归并，不得抛出 std::out_of_range
TEST_F(ReplaceTensorTest, UnionFindUniteUnregisteredTensorRegistersAsSingleton)
{
    std::unordered_map<LogicalTensorPtr, int> emptyIndex;
    UnionFind uf(emptyIndex);

    std::vector<int64_t> shape{kNumEight, kNumEight};
    std::vector<int64_t> offset{kNumZero, kNumZero};
    auto rawTensor = std::make_shared<RawTensor>(DT_FP32, shape);
    auto first = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape, CreateTestConstIntVector(shape));
    auto second = npu::tile_fwk::IRBuilder().CreateTensorVar(rawTensor, offset, shape, CreateTestConstIntVector(shape));

    uf.Unite(first, second);

    // 未注册张量被补注册并归并为一组，Find 同根且不抛非约定异常
    EXPECT_EQ(uf.Find(first), uf.Find(second));
    auto groups = uf.GetGroups();
    ASSERT_EQ(groups.size(), 1);
    ASSERT_EQ(groups[0].size(), 2);
}

TEST_F(ReplaceTensorTest, ProcessForwardConsumerDispatchesViewTypeAndCopyOut)
{
    const std::vector<int64_t> shape = {kNumEight, kNumEight};
    Function viewTypeFunction(Program::GetInstance(), "ForwardConsumerViewTypeCopyOut",
                              "ForwardConsumerViewTypeCopyOut", nullptr);
    auto makeTensor = [&]() { return IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape)); };
    auto viewTypeInput = makeTensor();
    auto viewTypeOutput = makeTensor();
    auto forwardedOutput = makeTensor();
    auto viewTypeOutcast = makeTensor();
    PassOperationUtils::AddOperation(viewTypeFunction, Opcode::OP_VIEW_TYPE, {viewTypeInput}, {viewTypeOutput});
    auto& viewTypeCopyOut = PassOperationUtils::AddOperation(viewTypeFunction, Opcode::OP_COPY_OUT, {viewTypeOutput},
                                                             {forwardedOutput});
    viewTypeCopyOut.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    PassOperationUtils::AddOperation(viewTypeFunction, Opcode::OP_COPY_OUT, {forwardedOutput}, {viewTypeOutcast});
    viewTypeFunction.inCasts_.push_back(viewTypeInput);
    viewTypeFunction.outCasts_.push_back(viewTypeOutcast);

    ReplaceTensor viewTypePass;
    ASSERT_EQ(viewTypePass.RunOnFunction(viewTypeFunction), SUCCESS);
    EXPECT_EQ(viewTypeOutput->tensor->actualRawmagic, viewTypeInput->GetRawMagic());
    EXPECT_EQ(forwardedOutput->GetRawTensor(), viewTypeOutput->GetRawTensor());
    EXPECT_EQ(forwardedOutput->GetOffset(), viewTypeOutput->GetOffset());
}

TEST_F(ReplaceTensorTest, ProcessForwardConsumerDispatchesIndexPut)
{
    const std::vector<int64_t> shape = {kNumEight, kNumEight};
    Function indexPutFunction(Program::GetInstance(), "ForwardConsumerIndexPut", "ForwardConsumerIndexPut", nullptr);
    auto makeTensor = [&]() { return IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape)); };
    auto indexInput = makeTensor();
    auto indexValues = makeTensor();
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, shape, CreateTestConstIntVector(shape));
    auto indexOutput = makeTensor();
    auto indexOutcast = makeTensor();
    auto& indexPut = PassOperationUtils::AddOperation(indexPutFunction, Opcode::OP_INDEX_PUT,
                                                      {indexInput, indexValues, indices}, {indexOutput});
    indexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    PassOperationUtils::AddOperation(indexPutFunction, Opcode::OP_COPY_OUT, {indexOutput}, {indexOutcast});
    indexPutFunction.inCasts_.push_back(indexInput);
    indexPutFunction.outCasts_.push_back(indexOutcast);

    ReplaceTensor indexPutPass;
    ASSERT_EQ(indexPutPass.RunOnFunction(indexPutFunction), SUCCESS);
    EXPECT_EQ(indexOutput->GetRawTensor(), indexInput->GetRawTensor());
}

TEST_F(ReplaceTensorTest, RefactorReplaceViewReconnectsInplaceConsumer)
{
    Function function(Program::GetInstance(), "RefactorReplaceViewReconnectsInplaceConsumer",
                      "RefactorReplaceViewReconnectsInplaceConsumer", nullptr);
    const std::vector<int64_t> shape = {kNumFour, kNumFour};
    const auto raw = std::make_shared<RawTensor>(DT_FP32, shape);
    auto makeSharedTensor = [&]() {
        return IRBuilder().CreateTensorVar(raw, Offset{kNumZero, kNumZero}, shape, CreateTestConstIntVector(shape));
    };
    auto root = makeSharedTensor();
    auto firstOutput = makeSharedTensor();
    auto viewOutput = makeSharedTensor();
    auto indexOutput = makeSharedTensor();
    auto outcast = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto values = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, shape, CreateTestConstIntVector(shape));
    auto& firstIndexPut = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_PUT, {root, values, indices},
                                                           {firstOutput});
    firstIndexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    auto& view = PassOperationUtils::AddOperation(function, Opcode::OP_VIEW, {firstOutput}, {viewOutput});
    view.SetOpAttribute(std::make_shared<ViewOpAttribute>(Offset{kNumZero, kNumZero}, MEM_DEVICE_DDR));
    auto& nextIndexPut = PassOperationUtils::AddOperation(function, Opcode::OP_INDEX_PUT, {viewOutput, values, indices},
                                                          {indexOutput});
    nextIndexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    PassOperationUtils::AddOperation(function, Opcode::OP_COPY_OUT, {indexOutput}, {outcast});
    function.inCasts_.push_back(root);
    function.outCasts_.push_back(outcast);

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(function), SUCCESS);
    EXPECT_EQ(view.GetInputOperand(0), root);
    const auto inplaceOperand = nextIndexPut.GetInputOperand(nextIndexPut.GetIntAttribute(OpAttributeKey::inplaceIdx));
    ASSERT_NE(inplaceOperand, viewOutput);
    bool isNopOutput = false;
    for (const auto& op : function.Operations()) {
        if (op.GetOpcode() == Opcode::OP_NOP && !op.GetOOperands().empty() &&
            op.GetOOperands().front() == inplaceOperand) {
            isNopOutput = true;
            break;
        }
    }
    EXPECT_TRUE(isNopOutput);
}

TEST_F(ReplaceTensorTest, MatchInplaceProducerSourceThroughRunOnFunction)
{
    Function function(Program::GetInstance(), "MatchInplaceProducerSourceThroughRunOnFunction",
                      "MatchInplaceProducerSourceThroughRunOnFunction", nullptr);
    const std::vector<int64_t> shape = {kNumFour, kNumFour};
    auto incast = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto values = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, shape, CreateTestConstIntVector(shape));
    auto scatterOutput = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto assembleOutput = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    incast->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    values->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    scatterOutput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    assembleOutput->SetMemoryTypeBoth(MEM_DEVICE_DDR, true);
    auto& scatter = PassOperationUtils::AddOperation(function, Opcode::OP_SCATTER_INPLACE, {incast, values, indices},
                                                     {scatterOutput});
    scatter.SetAttribute(OpAttributeKey::inplaceIdx, 0);
    auto& assemble = PassOperationUtils::AddOperation(function, Opcode::OP_ASSEMBLE, {scatterOutput}, {assembleOutput});
    const int assembleMagic = assemble.GetOpMagic();
    assemble.SetOpAttribute(
        std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, std::vector<int64_t>{kNumZero, kNumZero}));
    function.inCasts_.push_back(incast);
    function.outCasts_.push_back(assembleOutput);
    function.SetSameMemId(incast, assembleOutput);

    ReplaceTensor pass;
    ASSERT_EQ(pass.RunOnFunction(function), SUCCESS);
    EXPECT_EQ(pass.PostCheck(function), SUCCESS);
    bool assemblePreserved = false;
    size_t copyOpCount = 0;
    for (const auto& op : function.Operations()) {
        assemblePreserved = assemblePreserved ||
                            (op.GetOpMagic() == assembleMagic && op.GetOpcode() == Opcode::OP_ASSEMBLE);
        if (op.GetOpcode() == Opcode::OP_COPY_IN || op.GetOpcode() == Opcode::OP_COPY_OUT) {
            ++copyOpCount;
        }
    }
    EXPECT_TRUE(assemblePreserved);
    EXPECT_EQ(copyOpCount, 0);
    EXPECT_EQ(assembleOutput->GetRawTensor(), scatterOutput->GetRawTensor());
}

TEST_F(ReplaceTensorTest, RunOnFunctionCoversReplaceTensorCheckerSuccessPath)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "CheckerSuccessPath", "CheckerSuccessPath",
                                               nullptr);
    /*
     * 计算图:
     * input(incast) -> COPY_IN -> reshapeInput -> RESHAPE -> reshapeOutput -> COPY_OUT -> output(outcast)
     */
    const Shape inputShape = {kNumEight, kNumEight};
    const Shape reshapeShape = {kNumOne, kNumEight, kNumEight};
    const Offset inputOffset = {kNumZero, kNumZero};
    const Offset reshapeOffset = {kNumZero, kNumZero, kNumZero};
    auto input = IRBuilder().CreateTensorVar(DT_FP32, inputShape, CreateTestConstIntVector(inputShape));
    auto reshapeInputRaw = std::make_shared<RawTensor>(DT_FP32, inputShape);
    auto reshapeOutputRaw = std::make_shared<RawTensor>(DT_FP32, reshapeShape);
    auto reshapeInput = IRBuilder().CreateTensorVar(reshapeInputRaw, inputOffset, inputShape,
                                                    CreateTestConstIntVector(inputShape));
    auto reshapeOutput = IRBuilder().CreateTensorVar(reshapeOutputRaw, reshapeOffset, reshapeShape,
                                                     CreateTestConstIntVector(reshapeShape));
    auto output = IRBuilder().CreateTensorVar(DT_FP32, reshapeShape, CreateTestConstIntVector(reshapeShape));

    auto& copyIn = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {input}, {reshapeInput});
    auto& reshape = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {reshapeInput}, {reshapeOutput});
    auto& copyOut = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {reshapeOutput}, {output});
    copyIn.UpdateSubgraphID(0);
    reshape.UpdateSubgraphID(0);
    copyOut.UpdateSubgraphID(0);
    function->inCasts_.push_back(input);
    function->outCasts_.push_back(output);

    ReplaceTensor pass;
    ASSERT_EQ(pass.PreCheck(*function), SUCCESS);
    ASSERT_EQ(pass.RunOnFunction(*function), SUCCESS);
    ASSERT_EQ(pass.PostCheck(*function), SUCCESS);
    EXPECT_EQ(reshapeInput->GetRawMagic(), reshapeOutput->GetRawMagic());
    EXPECT_EQ(reshapeOutput->GetShape(), reshapeShape);
}

// 同组两个inCast张量的symbol/memoryId/actualRawmagic互不相同时, FindBaseTensor判定base冲突,
// 报ERROR并返回FAILED(覆盖replace_tensor.cpp "baseTensor %d and curTensor %d have a conflict."日志分支)
TEST_F(ReplaceTensorTest, FindBaseTensorConflictBetweenInCastTensors)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "BaseTensorConflict", "BaseTensorConflict",
                                               nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto rawA = std::make_shared<RawTensor>(DT_FP32, shape);
    auto rawB = std::make_shared<RawTensor>(DT_FP32, shape);
    rawA->SetSymbol("incast_a");
    rawB->SetSymbol("incast_b");
    rawA->memoryId = 1;
    rawB->memoryId = 2;
    rawA->actualRawmagic = 101;
    rawB->actualRawmagic = 102;
    auto tensorA = IRBuilder().CreateTensorVar(rawA, offset, shape, CreateTestConstIntVector(shape));
    auto tensorB = IRBuilder().CreateTensorVar(rawB, offset, shape, CreateTestConstIntVector(shape));
    function->inCasts_ = {tensorA, tensorB};

    ReplaceTensor pass;
    auto tensorToOrderIndex = pass.BuildTensorOrderIndexMap(*function);
    LogicalTensors group = {tensorA, tensorB};
    LogicalTensorPtr baseTensor = nullptr;
    EXPECT_EQ(pass.FindBaseTensor(*function, tensorToOrderIndex, group, baseTensor), FAILED);
    EXPECT_EQ(baseTensor, tensorA);
}

// ForwardAssemble传入的rootTensor与assemble输入不一致时报ERROR并返回FAILED
// (覆盖replace_tensor.cpp "OP_ASSEMBLE %d rootTensor %d is not same as assembleIn %d."日志分支)
TEST_F(ReplaceTensorTest, ForwardAssembleRejectsMismatchedRootTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "AssembleRootMismatch", "AssembleRootMismatch",
                                               nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> offset = {kNumZero, kNumZero};
    auto assembleIn = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto assembleOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto otherRoot = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& assembleOp = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {assembleIn}, {assembleOut});
    assembleOp.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MEM_DEVICE_DDR, offset));

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = otherRoot;
    EXPECT_EQ(pass.ForwardAssemble(&assembleOp, rootTensor, *function), FAILED);
}

// ForwardCopyOut的输入不是当前rootTensor时打INFO日志并跳过替换, 返回SUCCESS
TEST_F(ReplaceTensorTest, ForwardCopyOutSkipsMismatchedRootTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "CopyOutRootMismatch", "CopyOutRootMismatch",
                                               nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    auto copyOutIn = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto copyOutOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto otherRoot = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& copyOutOp = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_OUT, {copyOutIn}, {copyOutOut});
    copyOutOp.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = otherRoot;
    EXPECT_EQ(pass.ForwardCopyOut(&copyOutOp, rootTensor, *function), SUCCESS);
    EXPECT_TRUE(pass.processedOp.empty());
}

// ForwardInputIdx的inplace输入不是当前rootTensor时打INFO日志并跳过替换, 返回SUCCESS
TEST_F(ReplaceTensorTest, ForwardInputIdxSkipsMismatchedRootTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "InputIdxRootMismatch", "InputIdxRootMismatch",
                                               nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> indexShape = {kNumEight};
    auto rootLike = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto values = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto indexPutOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto otherRoot = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& indexPut = PassOperationUtils::AddOperation(*function, Opcode::OP_INDEX_PUT, {rootLike, values, indices},
                                                      {indexPutOut});
    indexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = otherRoot;
    EXPECT_EQ(pass.ForwardInputIdx(&indexPut, rootTensor, *function), SUCCESS);
    EXPECT_TRUE(pass.processedOp.empty());
}

// BackwardInplaceOp的输出不是当前rootTensor时打INFO日志并跳过反向替换, 返回SUCCESS
// (覆盖replace_tensor.cpp "OP %s[%d] tensorOut %d is not same as rootTensor %d, tensorIn: %d."日志分支)
TEST_F(ReplaceTensorTest, BackwardInplaceOpSkipsMismatchedRootTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "BackInplaceRootMismatch",
                                               "BackInplaceRootMismatch", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    auto mulAccIn0 = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto mulAccIn1 = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto mulAccPartial = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto mulAccOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto otherRoot = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& mulAccOp = PassOperationUtils::AddOperation(*function, Opcode::OP_A_MULACC_B,
                                                      {mulAccIn0, mulAccIn1, mulAccPartial}, {mulAccOut});

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = otherRoot;
    EXPECT_EQ(pass.BackwardInplaceOp(&mulAccOp, rootTensor, *function), SUCCESS);
    EXPECT_TRUE(pass.processedOp.empty());
}

// BackwardInputIdx的输出不是当前rootTensor时打INFO日志并跳过反向替换, 返回SUCCESS
// (覆盖replace_tensor.cpp "op %s[%d] tensorOut %d is not same as rootTensor %d, tensorIn: %d."日志分支)
TEST_F(ReplaceTensorTest, BackwardInputIdxSkipsMismatchedRootTensor)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "BackInputIdxRootMismatch",
                                               "BackInputIdxRootMismatch", nullptr);
    std::vector<int64_t> shape = {kNumEight, kNumEight};
    std::vector<int64_t> indexShape = {kNumEight};
    auto rootLike = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto values = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto indices = IRBuilder().CreateTensorVar(DT_INT32, indexShape, CreateTestConstIntVector(indexShape));
    auto indexPutOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto otherRoot = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& indexPut = PassOperationUtils::AddOperation(*function, Opcode::OP_INDEX_PUT, {rootLike, values, indices},
                                                      {indexPutOut});
    indexPut.SetAttribute(OpAttributeKey::inplaceIdx, 0);

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = otherRoot;
    EXPECT_EQ(pass.BackwardInputIdx(&indexPut, rootTensor, *function), SUCCESS);
    EXPECT_TRUE(pass.processedOp.empty());
}

// ViewType窄化(大dtype->小dtype)时末位offset不能被ratio整除, AdjustOffsetAndRawShape报ERROR并返回FAILED
// (覆盖replace_tensor.cpp "ViewType Offset is not Even"日志分支)
TEST_F(ReplaceTensorTest, AdjustOffsetAndRawShapeRejectsUnevenViewTypeOffset)
{
    std::vector<int64_t> shape = {kNumFour, kNumEight};
    std::vector<int64_t> unevenOffset = {kNumZero, kNumOne};
    auto fromRaw = std::make_shared<RawTensor>(DT_INT8, shape);
    auto fromView = IRBuilder().CreateTensorVar(fromRaw, unevenOffset, shape, CreateTestConstIntVector(shape));
    auto toView = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));

    ReplaceTensor pass;
    EXPECT_EQ(pass.AdjustOffsetAndRawShape(fromView, toView), FAILED);
}

// 覆盖 ReplaceTensorChecker::DoPreCheck 的输入输出内存类型不一致日志分支

TEST_F(ReplaceTensorTest, CheckerPreCheckReportsUnmatchedMemoryType)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "CheckerMemTypeMismatch",
                                               "CheckerMemTypeMismatch", nullptr);
    const Shape shape = {kNumEight, kNumEight};
    auto input = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto output = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    input->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    output->SetMemoryTypeOriginal(MemoryType::MEM_DEVICE_DDR, true);
    auto& reshape = PassOperationUtils::AddOperation(*function, Opcode::OP_RESHAPE, {input}, {output});
    reshape.UpdateSubgraphID(0);
    function->inCasts_.push_back(input);
    function->outCasts_.push_back(output);

    std::unordered_set<int> forwardOps;
    std::unordered_set<int> backwardOps;
    ReplaceTensorChecker checker(forwardOps, backwardOps);
    EXPECT_EQ(checker.DoPreCheck(*function), FAILED);
}

// 覆盖 ReplaceTensorChecker::DoPostCheck 的 InplaceCheck 失败日志分支
TEST_F(ReplaceTensorTest, CheckerPostCheckReportsInplaceCheckFailure)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "CheckerInplaceFail", "CheckerInplaceFail",
                                               nullptr);
    const Shape shape = {kNumEight, kNumEight};
    auto input1 = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto input2 = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto output = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    // VIEW 期望单输入单输出, 这里给两个输入触发 InplaceCheck 失败
    auto& view = PassOperationUtils::AddOperation(*function, Opcode::OP_VIEW, {input1, input2}, {output});
    view.UpdateSubgraphID(0);
    function->inCasts_.push_back(input1);
    function->outCasts_.push_back(output);

    std::unordered_set<int> forwardOps;
    std::unordered_set<int> backwardOps;
    ReplaceTensorChecker checker(forwardOps, backwardOps);
    EXPECT_EQ(checker.DoPostCheck(*function), FAILED);
}

// 覆盖 InsertCopyDDRToUBAndUBToDDR 的 padded tensor size 超出 UB 阈值日志分支(带 bytes 单位)
TEST_F(ReplaceTensorTest, InsertCopyDDRToUBReportsOverSizeInBytes)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "UbOversize", "UbOversize", nullptr);
    const Shape tinyShape = {8, 8};
    auto inTensor = IRBuilder().CreateTensorVar(DT_FP32, tinyShape, CreateTestConstIntVector(tinyShape));
    auto outTensor = IRBuilder().CreateTensorVar(DT_FP32, tinyShape, CreateTestConstIntVector(tinyShape));
    auto& op = PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {inTensor}, {outTensor});
    // 小 tensor + 极小 UB 阈值, 触发 padded size 超限分支
    const Shape smallShape = {16, 16};
    auto smallTensor = IRBuilder().CreateTensorVar(DT_FP32, smallShape, CreateTestConstIntVector(smallShape));
    smallTensor->SetMemoryTypeOriginal(MemoryType::MEM_DEVICE_DDR, true);

    ReplaceTensor pass;
    pass.ubSizeThreshold_ = 1; // 1 字节阈值, 任何 tensor 均超限
    ErrorManager::Instance().OutputErrorMessage(true);
    EXPECT_EQ(pass.InsertCopyDDRToUBAndUBToDDR(*function, &op, smallTensor, nullptr), FAILED);
    std::string errMsg;
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("exceeds the UB size"), std::string::npos);
    EXPECT_NE(errMsg.find("bytes"), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(true);
}

// 覆盖 ForwardInputIdx 的 copyIn 属性更新失败日志分支
TEST_F(ReplaceTensorTest, ForwardInputIdxReportsCopyInAttrFailure)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "FwdCopyInNoAttr", "FwdCopyInNoAttr", nullptr);
    const Shape shape = {kNumEight, kNumEight};
    auto inTensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto outTensor = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto consumerOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& op = PassOperationUtils::AddOperation(*function, Opcode::OP_ADDS, {inTensor}, {outTensor});
    op.SetAttribute(OpAttributeKey::inplaceIdx, static_cast<int64_t>(0));
    // outTensor 的 consumer 为无属性的 COPY_IN, 触发 UpdateCopyInAttr 失败
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {outTensor}, {consumerOut});

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = inTensor;
    ErrorManager::Instance().OutputErrorMessage(true);
    EXPECT_EQ(pass.ForwardInputIdx(&op, rootTensor, *function), FAILED);
    std::string errMsg;
    // 逐条弹出校验: 先是 UpdateCopyInAttr 的内部错误, 后是 ForwardInputIdx 分支的汇总日志
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("CopyInOp["), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(false);
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("attr failed in ForwardInputIdx branch."), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(true);
}

// 覆盖 BackwardAssemble 的 copyIn 属性更新失败日志分支
TEST_F(ReplaceTensorTest, BackwardAssembleReportsCopyInAttrFailure)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "BwdCopyInNoAttr", "BwdCopyInNoAttr", nullptr);
    const Shape shape = {kNumEight, kNumEight};
    auto producerOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto assembleIn = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto assembleOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto copyInOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto& producer = PassOperationUtils::AddOperation(*function, Opcode::OP_SQRT, {producerOut}, {assembleIn});
    (void)producer;
    auto& assembleOp = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {assembleIn}, {assembleOut});
    assembleOp.SetOpAttribute(std::make_shared<AssembleOpAttribute>(MemoryType::MEM_UB, Offset{kNumZero, kNumZero}));
    // assembleIn 的另一个 consumer 为无属性的 COPY_IN, 触发 UpdateCopyInAttr 失败
    PassOperationUtils::AddOperation(*function, Opcode::OP_COPY_IN, {assembleIn}, {copyInOut});

    ReplaceTensor pass;
    LogicalTensorPtr rootTensor = assembleOut;
    ErrorManager::Instance().OutputErrorMessage(true);
    EXPECT_EQ(pass.BackwardAssemble(&assembleOp, rootTensor), FAILED);
    std::string errMsg;
    // 逐条弹出校验: 先是 UpdateCopyInAttr 的内部错误, 后是 BackwardAssemble 分支的汇总日志
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("CopyInOp["), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(false);
    EXPECT_TRUE(ErrorManager::Instance().GetFirstErrorMessage(errMsg));
    EXPECT_NE(errMsg.find("attr failed in BackwardAssemble branch."), std::string::npos);
    ErrorManager::Instance().OutputErrorMessage(true);
}

// 覆盖 ReplaceTensorHub::ProcessAssemble 的精确 HUB-ASSEMBLE-OUTCAST 链 INFO 日志分支
TEST_F(ReplaceTensorTest, HubProcessAssembleLogsExactChain)
{
    auto function = std::make_shared<Function>(Program::GetInstance(), "HubExactChain", "HubExactChain", nullptr);
    const Shape shape = {kNumEight, kNumEight};
    auto hubIn = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto hubOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto assembleOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    hubIn->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    hubOut->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    assembleOut->SetMemoryTypeOriginal(MemoryType::MEM_UB, true);
    auto& hubOp = PassOperationUtils::AddOperation(*function, Opcode::OP_SQRT, {hubIn}, {hubOut});
    (void)hubOp;
    auto& assembleOp = PassOperationUtils::AddOperation(*function, Opcode::OP_ASSEMBLE, {hubOut}, {assembleOut});
    (void)assembleOp;
    function->outCasts_.push_back(assembleOut);

    // 覆盖 "[Replace tensor hub] Found exact HUB-ASSEMBLE-OUTCAST chain" INFO 日志分支
    ReplaceTensorHub hub;
    hub.ProcessAssemble(*function, hubOp, assembleOp, hubIn, hubOut);
}

} // namespace tile_fwk
} // namespace npu
