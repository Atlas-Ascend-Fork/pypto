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
 * \file test_execute_calc.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <limits>
#include <filesystem>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "interface/interpreter/raw_tensor_data.h"
#include "interface/tensor/float.h"
#include "interface/interpreter/function.h"
#include "interface/interpreter/op_interpreter.h"
#include "interface/inner/tilefwk.h"
#include "interface/operation/operation_impl.h"

namespace npu::tile_fwk {
class CalcCommonTest : public testing::Test {
public:
    static void TearDownTestCase() {}

    static void SetUpTestCase() {}

    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
    }

    void TearDown() override {}
};

TEST_F(CalcCommonTest, ExecuteOpAMulBWith5DMxScaleAndBias)
{
    const std::vector<int64_t> matrixAShape = {2, 1, 2, 64};
    const std::vector<int64_t> matrixBShape = {1, 3, 64, 2};
    const std::vector<int64_t> scaleAShape = {2, 1, 1, 2, 2};
    const std::vector<int64_t> scaleBShape = {1, 3, 2, 1, 2};
    const std::vector<int64_t> biasShape = {1, 2};
    const std::vector<int64_t> outputShape = {2, 3, 2, 2};

    auto func = std::make_shared<Function>(Program::GetInstance(), "TestAMulBWith5DMxScale", "TestAMulBWith5DMxScale",
                                           nullptr);
    auto matrixA = std::make_shared<LogicalTensor>(*func, DT_FP32, matrixAShape);
    auto matrixB = std::make_shared<LogicalTensor>(*func, DT_FP32, matrixBShape);
    auto scaleA = std::make_shared<LogicalTensor>(*func, DT_FP8E8M0, scaleAShape);
    auto scaleB = std::make_shared<LogicalTensor>(*func, DT_FP8E8M0, scaleBShape);
    auto bias = std::make_shared<LogicalTensor>(*func, DT_FP32, biasShape);
    auto output = std::make_shared<LogicalTensor>(*func, DT_FP32, outputShape);
    auto& matmulOp = func->AddOperation(Opcode::OP_A_MUL_B, {matrixA, matrixB, scaleA, scaleB, bias}, {output});
    // 手工建图需跟随解释器契约: bias 角色以显式属性为准(正式建图路径 SetTensorGraphAttr 无条件设置)
    matmulOp.SetAttribute(Matrix::A_MUL_B_BIAS_ATTR, true);
    matmulOp.SetAttribute(Matrix::A_MUL_B_SCALE_A_COPY_IN_MODE, static_cast<int64_t>(Matrix::CopyInMode::DN2NZ));
    matmulOp.SetAttribute(Matrix::A_MUL_B_SCALE_B_COPY_IN_MODE, static_cast<int64_t>(Matrix::CopyInMode::DN2NZ));
    matmulOp.GetTileShapeForSetting().GetCubeTile().k = {0, 0, 0};

    Tensor matrixATensor(DT_FP32, matrixAShape);
    Tensor matrixBTensor(DT_FP32, matrixBShape);
    Tensor scaleATensor(DT_FP8E8M0, scaleAShape);
    Tensor scaleBTensor(DT_FP8E8M0, scaleBShape);
    Tensor biasTensor(DT_FP32, biasShape);
    Tensor outputTensor(DT_FP32, outputShape);
    auto matrixAData = RawTensorData::CreateConstantTensor(matrixATensor, 1.0f);
    auto matrixBData = RawTensorData::CreateConstantTensor(matrixBTensor, 1.0f);
    auto scaleAData = RawTensorData::CreateTensor<uint8_t>(scaleATensor,
                                                           {0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80});
    auto scaleBData = RawTensorData::CreateTensor<uint8_t>(
        scaleBTensor, {0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x81, 0x81, 0x81, 0x81});
    auto biasData = RawTensorData::CreateConstantTensor(biasTensor, 5.0f);
    auto outputData = RawTensorData::CreateConstantTensor(outputTensor, 0.0f);

    std::vector<LogicalTensorDataPtr> inputViews = {
        std::make_shared<LogicalTensorData>(matrixAData), std::make_shared<LogicalTensorData>(matrixBData),
        std::make_shared<LogicalTensorData>(scaleAData), std::make_shared<LogicalTensorData>(scaleBData),
        std::make_shared<LogicalTensorData>(biasData)};
    auto outputView = std::make_shared<LogicalTensorData>(outputData);
    std::vector<LogicalTensorDataPtr> outputViews = {outputView};
    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    ExecuteOperationContext ctx = {&frame, &opInter, &matmulOp, &inputViews, nullptr, &outputViews};

    opInter.ExecuteOperation(&ctx);

    const std::vector<float> batchGolden = {69.0f, 133.0f, 261.0f, 133.0f, 261.0f, 517.0f};
    for (size_t batch = 0; batch < batchGolden.size(); ++batch) {
        for (size_t index = 0; index < 4; ++index) {
            EXPECT_FLOAT_EQ(outputView->Get<float>(batch * 4 + index), batchGolden[batch]);
        }
    }
}

// 测试带有脏数据的Reshape操作
TEST_F(CalcCommonTest, UnalignedReshape)
{
    // 创建 Function 和 Operation,构造一个虚拟的ExecuteOperationContext
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestUnalignedReshape", "TestUnalignedReshape",
                                           nullptr);
    std::vector<int64_t> inputShape = {2, 2};
    std::vector<int64_t> outputShape = {3, 3};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inputShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outputShape);
    auto& reshapeOp = func->AddOperation(Opcode::OP_RESHAPE, {inputTensor}, {outputTensor});
    Tensor inputTensorData(DT_FP32, outputShape);
    auto inputData = RawTensorData::CreateConstantTensor(inputTensorData, 1.0f);
    auto inputDataView = std::make_shared<LogicalTensorData>(inputData, inputShape, std::vector<int64_t>{0, 0});
    Tensor outputTensorData(DT_FP32, outputShape);
    auto outputData = RawTensorData::CreateConstantTensor(outputTensorData, 1.0f);
    auto outputDataView = std::make_shared<LogicalTensorData>(outputData);
    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputDataView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputDataView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &reshapeOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    ASSERT_GT(outputDataView->GetSize(), inputDataView->GetSize())
        << "Output size should be greater than input size to trigger the new branch";
    opInter.ExecuteOperation(&ctx);
}

// 测试 Reshape 中当输出 raw 大于输入 raw 时触发 padding 分支。
// 构造 4 -> 2x2 的图，运行时数据布局为：
// - 输入：RawTensorData shape {2}；LogicalTensorData shape {4}、validShape {2}（GetSize() 按 shape 为 4）
// - 输出：RawTensorData 2x2；LogicalTensorData shape 2x2、validShape 2x1（GetSize() 按 shape 为 4）
// ExecuteOpReshape 内对输入/输出先做 View(validShape)，本例实际执行 [2] -> [2,1] 的 calc::Reshape。
TEST_F(CalcCommonTest, UnalignedReshapeTriggerPaddingBranch)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestUnalignedReshapeTriggerPadding",
                                           "TestUnalignedReshapeTriggerPadding", nullptr);

    std::vector<int64_t> inputShape = {4};
    std::vector<int64_t> outputShape = {2, 2};
    std::vector<int64_t> inputRawShape = {2};
    std::vector<int64_t> outputRawShape = {2, 2};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inputShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outputShape);
    auto& reshapeOp = func->AddOperation(Opcode::OP_RESHAPE, {inputTensor}, {outputTensor});

    Tensor inputTensorData(DT_FP32, inputRawShape);
    std::vector<float> inputVals = {1.0f, 2.0f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto inputDataView = std::make_shared<LogicalTensorData>(inputData, inputShape, std::vector<int64_t>{2},
                                                             std::vector<int64_t>{0});

    Tensor outputTensorData(DT_FP32, outputRawShape);
    auto outputData = RawTensorData::CreateConstantTensor(outputTensorData, 0.0f);
    std::vector<int64_t> outputValidShape = {2, 1};
    auto outputDataView = std::make_shared<LogicalTensorData>(outputData, outputShape, outputValidShape,
                                                              std::vector<int64_t>{0, 0});

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputDataView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputDataView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &reshapeOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    ASSERT_EQ(inputDataView->GetSize(), outputDataView->GetSize())
        << "LogicalTensorData::GetSize() follows shape; input/output both 4 while raw sizes differ";
    ASSERT_GT(outputData->GetSize(), inputData->GetSize())
        << "Output raw tensor size should be greater than input raw tensor size to trigger padding branch";

    opInter.ExecuteOperation(&ctx);

    // valid 区域对应 2x2 raw 中第 0 列：(0,0)、(1,0) -> 线性下标 0、2
    ASSERT_FLOAT_EQ(outputDataView->Get<float>(0), 1.0f);
    ASSERT_FLOAT_EQ(outputDataView->Get<float>(2), 2.0f);
}

// 测试 ExecuteOpAssemble，验证 toOffset 生效且仅覆盖目标子区域
TEST_F(CalcCommonTest, ExecuteOpAssembleWithOffsetBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestAssembleWithOffset", "TestAssembleWithOffset",
                                           nullptr);

    std::vector<int64_t> inShape = {2, 2};
    std::vector<int64_t> outShape = {3, 4};
    std::vector<int64_t> toOffset = {1, 1};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);
    auto& assembleOp = func->AddOperation(Opcode::OP_ASSEMBLE, {inputTensor}, {outputTensor});
    assembleOp.SetAssembleOpAttribute(toOffset);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &assembleOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望输出 3x4（行优先）：
    // [0, 0, 0, 0]
    // [0, 1, 2, 0]
    // [0, 3, 4, 0]
    std::vector<float> expected = {0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 0.f, 0.f, 3.f, 4.f, 0.f};
    ASSERT_EQ(outputView->GetSize(), static_cast<int64_t>(expected.size()));
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(outputView->Get<float>(i), expected[i]);
    }
}

// 测试 OP_VEC_DUP 在 scalar 为极大 double 时对 FP32 类型输出进行 32 位饱和截断
TEST_F(CalcCommonTest, VecDupClampFp32FromLargeDouble)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestVecDupClampFp32", "TestVecDupClampFp32",
                                           nullptr);

    std::vector<int64_t> outputShape = {2, 2};
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outputShape);
    auto& vecDupOp = func->AddOperation(Opcode::OP_VEC_DUP, {}, {outputTensor});
    double largeNegDouble = -std::numeric_limits<double>::max();
    Element scalar(DT_FP32, largeNegDouble);
    vecDupOp.SetAttribute(OpAttributeKey::scalar, scalar);
    Tensor outputTensorData(DT_FP32, outputShape);
    auto outputData = RawTensorData::CreateConstantTensor(outputTensorData, 0.0f);
    auto outputDataView = std::make_shared<LogicalTensorData>(outputData);
    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList;
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputDataView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &vecDupOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望所有输出元素都被截断为 -FLT_MAX，而不是 -inf
    float expected = -std::numeric_limits<float>::max();
    for (int i = 0; i < outputDataView->GetSize(); ++i) {
        float value = outputDataView->Get<float>(i);
        ASSERT_FLOAT_EQ(value, expected);
    }
}

// 测试 ExecuteOpGatherInL1 中 blocksize 与输入参数、索引和页表的组合是否正确传递到 calc::GatherInL1
TEST_F(CalcCommonTest, ExecuteOpGatherInL1Basic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestGatherInL1", "TestGatherInL1", nullptr);

    // params 和 output 为 2 维 tensor，index 和 pageTable 为 1 维 tensor
    std::vector<int64_t> paramsShape = {4, 1};
    std::vector<int64_t> indicesShape = {4, 1};
    std::vector<int64_t> pageTableShape = {2, 1};

    auto paramsTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, paramsShape);
    auto indicesTensor = std::make_shared<LogicalTensor>(*func, DT_INT64, indicesShape);
    auto pageTableTensor = std::make_shared<LogicalTensor>(*func, DT_INT64, pageTableShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, paramsShape);

    auto& gatherOp = func->AddOperation(Opcode::OP_GATHER_IN_L1, {paramsTensor, indicesTensor, pageTableTensor},
                                        {outputTensor});

    int64_t blockSize = 2;
    gatherOp.SetAttribute("op_attr_blocksize", blockSize);

    // 构造输入数据:
    // params: [10, 20, 30, 40]
    // indices: [0, 1, 2, 3]
    // pageTable: [1, 0]
    // GatherInL1 的邏輯會將輸出變換為 [30, 40, 10, 20]
    Tensor paramsTensorData(DT_FP32, paramsShape);
    Tensor indicesTensorData(DT_INT64, indicesShape);
    Tensor pageTableTensorData(DT_INT64, pageTableShape);
    Tensor outputTensorData(DT_FP32, paramsShape);

    std::vector<float> paramsVals = {10.f, 20.f, 30.f, 40.f};
    std::vector<int64_t> indicesVals = {0, 1, 2, 3};
    std::vector<int64_t> pageTableVals = {1, 0};

    auto paramsData = RawTensorData::CreateTensor<float>(paramsTensorData, paramsVals);
    auto indicesData = RawTensorData::CreateTensor<int64_t>(indicesTensorData, indicesVals);
    auto pageTableData = RawTensorData::CreateTensor<int64_t>(pageTableTensorData, pageTableVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto paramsView = std::make_shared<LogicalTensorData>(paramsData);
    auto indicesView = std::make_shared<LogicalTensorData>(indicesData);
    auto pageTableView = std::make_shared<LogicalTensorData>(pageTableData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {paramsView, indicesView, pageTableView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &gatherOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    std::vector<float> expected = {30.f, 40.f, 10.f, 20.f};
    ASSERT_EQ(outputView->GetSize(), static_cast<int>(expected.size()));
    for (int i = 0; i < outputView->GetSize(); ++i) {
        float value = outputView->Get<float>(i);
        ASSERT_FLOAT_EQ(value, expected[i]);
    }
}

// 测试 ExecutePrint 在 csv 文件无法创建时走 DUMP_OPEN_FILE_FAILED 分支
TEST_F(CalcCommonTest, ExecutePrintCsvOpenFailed)
{
    const std::string outputRoot = "/tmp/pypto_ut_print_csv_open_failed";
    setenv("TILE_FWK_OUTPUT_DIR", outputRoot.c_str(), 1);
    config::Reset();

    auto func = std::make_shared<Function>(Program::GetInstance(), "TestPrintCsvOpenFailed", "TestPrintCsvOpenFailed",
                                           nullptr);
    std::vector<int64_t> shape = {2, 2};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto& printOp = func->AddOperation(Opcode::OP_PRINT, {inputTensor}, {});
    printOp.SetAttribute(OP_ATTR_PREFIX + "cond", SymbolicScalar(1));
    printOp.SetAttribute(OP_ATTR_PREFIX + "fname", std::string("ut_print_csv_open_failed"));

    Tensor inputTensorData(DT_FP32, shape);
    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto inputView = std::make_shared<LogicalTensorData>(inputData);

    auto tensorDir = config::LogTopFolder() + "/tensor";
    std::filesystem::remove_all(tensorDir);
    ASSERT_FALSE(std::filesystem::exists(tensorDir));

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList;
    ExecuteOperationContext ctx = {
        &frame, &opInter, &printOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);
}

// 测试 ExecuteOpUnary 以 OP_EXP 为例，验证一元运算路径正确调用 calc::Exp
TEST_F(CalcCommonTest, ExecuteOpUnaryExpBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestUnaryExp", "TestUnaryExp", nullptr);

    std::vector<int64_t> shape = {4};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    auto& unaryOp = func->AddOperation(Opcode::OP_EXP, {inputTensor}, {outputTensor});

    Tensor inputTensorData(DT_FP32, shape);
    Tensor outputTensorData(DT_FP32, shape);

    std::vector<float> inputVals = {0.f, 1.f, -1.f, 2.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &unaryOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int>(inputVals.size()));
    for (int i = 0; i < outputView->GetSize(); ++i) {
        float value = outputView->Get<float>(i);
        float expected = std::exp(inputVals[i]);
        ASSERT_FLOAT_EQ(value, expected);
    }
}

// 测试 ExecuteOpPad，验证 scalar 属性作为填充值生效
TEST_F(CalcCommonTest, ExecuteOpPadBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestPad", "TestPad", nullptr);

    // 使用 2 维输入/输出：输入 {2, 2}，输出 {3, 4}，仅支持右侧和底部填充
    std::vector<int64_t> inShape = {2, 2};
    std::vector<int64_t> outShape = {3, 4};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);

    auto& padOp = func->AddOperation(Opcode::OP_PAD, {inputTensor}, {outputTensor});

    // 设置 scalar 属性为 2.0f，期望被用作填充值
    Element scalar(DT_FP32, 2.0f);
    padOp.SetAttribute(OpAttributeKey::scalar, scalar);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    // 按行优先顺序存储 2x2 矩阵：
    // [1, 2]
    // [3, 4]
    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &padOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 输出为 3x4：
    // [1, 2, 2, 2]
    // [3, 4, 2, 2]
    // [2, 2, 2, 2]
    ASSERT_EQ(outputView->GetSize(), 12);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 1.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 2.f);

    EXPECT_FLOAT_EQ(outputView->Get<float>(4), 3.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(5), 4.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(6), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(7), 2.f);

    EXPECT_FLOAT_EQ(outputView->Get<float>(8), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(9), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(10), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(11), 2.f);
}

// 测试 ExecuteOpOneHot，验证 numClasses 属性和 one_hot 结果
TEST_F(CalcCommonTest, ExecuteOpOneHotBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestOneHot", "TestOneHot", nullptr);

    // 输入 shape 为 {3}，输出 shape 为 {3, 4}，numClasses = 4
    std::vector<int64_t> inShape = {3};
    std::vector<int64_t> outShape = {3, 4};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, outShape);

    auto& oneHotOp = func->AddOperation(Opcode::OP_ONEHOT, {inputTensor}, {outputTensor});

    int numClasses = 4;
    oneHotOp.SetAttribute(OP_ATTR_PREFIX + "numClasses", numClasses);

    Tensor inputTensorData(DT_INT32, inShape);
    Tensor outputTensorData(DT_INT32, outShape);

    // indices: [0, 1, 3]
    std::vector<int32_t> inputVals = {0, 1, 3};
    auto inputData = RawTensorData::CreateTensor<int32_t>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<int32_t>(outputTensorData, 0);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &oneHotOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望输出为 3x4：
    // [1, 0, 0, 0]
    // [0, 1, 0, 0]
    // [0, 0, 0, 1]
    ASSERT_EQ(outputView->GetSize(), 12);
    EXPECT_EQ(outputView->Get<int32_t>(0), 1);
    EXPECT_EQ(outputView->Get<int32_t>(1), 0);
    EXPECT_EQ(outputView->Get<int32_t>(2), 0);
    EXPECT_EQ(outputView->Get<int32_t>(3), 0);

    EXPECT_EQ(outputView->Get<int32_t>(4), 0);
    EXPECT_EQ(outputView->Get<int32_t>(5), 1);
    EXPECT_EQ(outputView->Get<int32_t>(6), 0);
    EXPECT_EQ(outputView->Get<int32_t>(7), 0);

    EXPECT_EQ(outputView->Get<int32_t>(8), 0);
    EXPECT_EQ(outputView->Get<int32_t>(9), 0);
    EXPECT_EQ(outputView->Get<int32_t>(10), 0);
    EXPECT_EQ(outputView->Get<int32_t>(11), 1);
}

// 测试 ExecuteOpTransposeMoveOut，在无 CopyOpAttribute 时走默认转置分支
TEST_F(CalcCommonTest, ExecuteOpTransposeMoveOutBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestTransposeMoveOut", "TestTransposeMoveOut",
                                           nullptr);

    // 输入 2x3，输出 3x2，转置轴为 (0, 1)
    std::vector<int64_t> inShape = {2, 3};
    std::vector<int64_t> outShape = {3, 2};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);

    auto& transposeOp = func->AddOperation(Opcode::OP_TRANSPOSE_MOVEOUT, {inputTensor}, {outputTensor});

    // 设置转置轴属性
    std::vector<int64_t> axes = {0, 1};
    transposeOp.SetAttribute(OP_ATTR_PREFIX + "shape", axes);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    // 2x3 矩阵：
    // [1, 2, 3]
    // [4, 5, 6]
    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &transposeOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望输出为 3x2：
    // [1, 4]
    // [2, 5]
    // [3, 6]
    ASSERT_EQ(outputView->GetSize(), 6);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 1.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 4.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 5.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(4), 3.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(5), 6.f);
}

// 测试 ExecuteOpTranspose，验证通过 OP_TRANSPOSE_VNCHWCONV 的转置行为
TEST_F(CalcCommonTest, ExecuteOpTransposeBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestTranspose", "TestTranspose", nullptr);

    // 输入 2x3，输出 3x2，转置轴为 (0, 1)
    std::vector<int64_t> inShape = {2, 3};
    std::vector<int64_t> outShape = {3, 2};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);

    auto& transposeOp = func->AddOperation(Opcode::OP_TRANSPOSE_VNCHWCONV, {inputTensor}, {outputTensor});

    // 设置转置轴属性
    std::vector<int64_t> axes = {0, 1};
    transposeOp.SetAttribute(OP_ATTR_PREFIX + "shape", axes);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    // 2x3 矩阵：
    // [1, 2, 3]
    // [4, 5, 6]
    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &transposeOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望输出为 3x2：
    // [1, 4]
    // [2, 5]
    // [3, 6]
    ASSERT_EQ(outputView->GetSize(), 6);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 1.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 4.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 2.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 5.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(4), 3.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(5), 6.f);
}

// 测试 ExecuteOpLogicalNot，验证布尔取反
TEST_F(CalcCommonTest, ExecuteOpLogicalNotBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestLogicalNot", "TestLogicalNot", nullptr);

    std::vector<int64_t> shape = {4};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_BOOL, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_BOOL, shape);

    auto& logicalNotOp = func->AddOperation(Opcode::OP_LOGICALNOT, {inputTensor}, {outputTensor});

    Tensor inputTensorData(DT_BOOL, shape);
    Tensor outputTensorData(DT_BOOL, shape);

    // 输入: [true, false, true, false]
    std::vector<uint8_t> inputVals = {1, 0, 1, 0};
    auto inputData = RawTensorData::CreateTensor<uint8_t>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<uint8_t>(outputTensorData, 0);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &logicalNotOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), 4);
    EXPECT_EQ(outputView->Get<bool>(0), false);
    EXPECT_EQ(outputView->Get<bool>(1), true);
    EXPECT_EQ(outputView->Get<bool>(2), false);
    EXPECT_EQ(outputView->Get<bool>(3), true);
}

// 测试 ExecuteOpLogicalAnd，验证布尔与
TEST_F(CalcCommonTest, ExecuteOpLogicalAndBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestLogicalAnd", "TestLogicalAnd", nullptr);

    std::vector<int64_t> shape = {4};
    auto lhsTensor = std::make_shared<LogicalTensor>(*func, DT_BOOL, shape);
    auto rhsTensor = std::make_shared<LogicalTensor>(*func, DT_BOOL, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_BOOL, shape);

    auto& logicalAndOp = func->AddOperation(Opcode::OP_LOGICALAND, {lhsTensor, rhsTensor}, {outputTensor});

    Tensor lhsTensorData(DT_BOOL, shape);
    Tensor rhsTensorData(DT_BOOL, shape);
    Tensor outputTensorData(DT_BOOL, shape);

    // lhs: [true, true, false, false]
    // rhs: [true, false, true, false]
    std::vector<uint8_t> lhsVals = {1, 1, 0, 0};
    std::vector<uint8_t> rhsVals = {1, 0, 1, 0};
    auto lhsData = RawTensorData::CreateTensor<uint8_t>(lhsTensorData, lhsVals);
    auto rhsData = RawTensorData::CreateTensor<uint8_t>(rhsTensorData, rhsVals);
    auto outputData = RawTensorData::CreateConstantTensor<uint8_t>(outputTensorData, 0);

    auto lhsView = std::make_shared<LogicalTensorData>(lhsData);
    auto rhsView = std::make_shared<LogicalTensorData>(rhsData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {lhsView, rhsView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &logicalAndOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望: [true && true, true && false, false && true, false && false]
    // 即 [true, false, false, false]
    ASSERT_EQ(outputView->GetSize(), 4);
    EXPECT_EQ(outputView->Get<bool>(0), true);
    EXPECT_EQ(outputView->Get<bool>(1), false);
    EXPECT_EQ(outputView->Get<bool>(2), false);
    EXPECT_EQ(outputView->Get<bool>(3), false);
}

// 测试 ExecuteOpBinary 中 lhs 的 producer 为 OP_BRCB 时触发 BRCB 分支
TEST_F(CalcCommonTest, ExecuteOpBinaryWithLhsFromBrcb)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestBinaryWithLhsFromBrcb",
                                           "TestBinaryWithLhsFromBrcb", nullptr);

    std::vector<int64_t> shape = {4, 1};
    auto brcbInputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto lhsTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto rhsTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    // 给 lhsTensor 挂上 OP_BRCB producer，用于触发 ExecuteOpBinary 中的 BRCB 检测分支
    func->AddOperation(Opcode::OP_BRCB, {brcbInputTensor}, {lhsTensor});
    auto& addOp = func->AddOperation(Opcode::OP_ADD, {lhsTensor, rhsTensor}, {outputTensor});

    Tensor lhsTensorData(DT_FP32, shape);
    Tensor rhsTensorData(DT_FP32, shape);
    Tensor outputTensorData(DT_FP32, shape);

    std::vector<float> lhsVals = {1.f, 2.f, 3.f, 4.f};
    std::vector<float> rhsVals = {10.f, 20.f, 30.f, 40.f};
    auto lhsData = RawTensorData::CreateTensor<float>(lhsTensorData, lhsVals);
    auto rhsData = RawTensorData::CreateTensor<float>(rhsTensorData, rhsVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto lhsView = std::make_shared<LogicalTensorData>(lhsData);
    auto rhsView = std::make_shared<LogicalTensorData>(rhsData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {lhsView, rhsView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &addOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), 4);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 11.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 22.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 33.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 44.f);
}

// 测试 ExecuteOpBinary 中 3D BRCB 输入：物理 shape 尾轴为 block pad，需 view 成尾轴=1 再广播
TEST_F(CalcCommonTest, ExecuteOpBinaryWithRhsFromBrcb3D)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestBinaryWithRhsFromBrcb3D",
                                           "TestBinaryWithRhsFromBrcb3D", nullptr);

    // BRCB FP32 pad: last dim 8 (=32/sizeof(float)); logical broadcast dim is 1
    std::vector<int64_t> lhsShape = {1, 4, 128};
    std::vector<int64_t> brcbShape = {1, 4, 8};
    std::vector<int64_t> brcbSrcShape = {1, 4, 1};

    auto brcbInputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, brcbSrcShape);
    auto rhsTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, brcbShape);
    auto lhsTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, lhsShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, lhsShape);

    func->AddOperation(Opcode::OP_BRCB, {brcbInputTensor}, {rhsTensor});
    auto& mulOp = func->AddOperation(Opcode::OP_MUL, {lhsTensor, rhsTensor}, {outputTensor});

    Tensor lhsTensorData(DT_FP32, lhsShape);
    Tensor rhsTensorData(DT_FP32, brcbShape);
    Tensor outputTensorData(DT_FP32, lhsShape);

    std::vector<float> lhsVals(1 * 4 * 128, 2.f);
    // BRCB layout: each of 4 rows has value in first element of padded last dim
    std::vector<float> rhsVals(1 * 4 * 8, 0.f);
    rhsVals[0] = 3.f;
    rhsVals[8] = 4.f;
    rhsVals[16] = 5.f;
    rhsVals[24] = 6.f;

    auto lhsData = RawTensorData::CreateTensor<float>(lhsTensorData, lhsVals);
    auto rhsData = RawTensorData::CreateTensor<float>(rhsTensorData, rhsVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto lhsView = std::make_shared<LogicalTensorData>(lhsData);
    auto rhsView = std::make_shared<LogicalTensorData>(rhsData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {lhsView, rhsView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &mulOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), 1 * 4 * 128);
    // row0: 2*3, row1: 2*4, row2: 2*5, row3: 2*6
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 6.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(127), 6.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(128), 8.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(256), 10.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(384), 12.f);
}

// 测试 FloorDiv
TEST_F(CalcCommonTest, ExecuteOpBinaryFloorDivWithTmpOutput)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestFloorDivBinary", "TestFloorDivBinary", nullptr);

    std::vector<int64_t> shape = {2, 32};
    std::vector<int64_t> tmpShape = {64};
    std::vector<int32_t> lhsValues(shape[0] * shape[1]);
    std::vector<int32_t> rhsValues(shape[0] * shape[1]);
    std::vector<int32_t> expectedValues(shape[0] * shape[1]);
    const std::vector<int32_t> lhsPattern = {5, -5, 7, -7};
    const std::vector<int32_t> rhsPattern = {2, 2, -3, -3};
    const std::vector<int32_t> expectedPattern = {2, -3, -3, 2};
    for (size_t i = 0; i < lhsValues.size(); i++) {
        lhsValues[i] = lhsPattern[i % lhsPattern.size()];
        rhsValues[i] = rhsPattern[i % rhsPattern.size()];
        expectedValues[i] = expectedPattern[i % expectedPattern.size()];
    }
    auto lhsTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto rhsTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto tmpTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, tmpShape);
    auto& floorDivOp = func->AddOperation(Opcode::OP_FLOORDIV, {lhsTensor, rhsTensor}, {outputTensor, tmpTensor});

    Tensor lhsTensorData(DT_INT32, shape);
    Tensor rhsTensorData(DT_INT32, shape);
    Tensor outputTensorData(DT_INT32, shape);
    Tensor tmpTensorData(DT_INT32, tmpShape);

    auto lhsData = RawTensorData::CreateTensor<int32_t>(lhsTensorData, lhsValues);
    auto rhsData = RawTensorData::CreateTensor<int32_t>(rhsTensorData, rhsValues);
    auto outputData = RawTensorData::CreateConstantTensor<int32_t>(outputTensorData, 0);
    auto tmpData = RawTensorData::CreateConstantTensor<int32_t>(tmpTensorData, 0);

    auto lhsView = std::make_shared<LogicalTensorData>(lhsData);
    auto rhsView = std::make_shared<LogicalTensorData>(rhsData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);
    auto tmpView = std::make_shared<LogicalTensorData>(tmpData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {lhsView, rhsView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView, tmpView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &floorDivOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int64_t>(expectedValues.size()));
    for (size_t i = 0; i < expectedValues.size(); i++) {
        EXPECT_EQ(outputView->Get<int32_t>(i), expectedValues[i]);
    }
}

// 测试 FloorDivS
TEST_F(CalcCommonTest, ExecuteOpBinaryScalarFloorDivWithTmpOutput)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestFloorDivScalar", "TestFloorDivScalar", nullptr);

    std::vector<int64_t> shape = {2, 32};
    std::vector<int64_t> tmpShape = {64};
    std::vector<int32_t> inputValues(shape[0] * shape[1]);
    std::vector<int32_t> expectedValues(shape[0] * shape[1]);
    const std::vector<int32_t> inputPattern = {5, -5, 7, -7};
    const std::vector<int32_t> expectedPattern = {2, -3, 3, -4};
    for (size_t i = 0; i < inputValues.size(); i++) {
        inputValues[i] = inputPattern[i % inputPattern.size()];
        expectedValues[i] = expectedPattern[i % expectedPattern.size()];
    }
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto tmpTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, tmpShape);
    auto& floorDivOp = func->AddOperation(Opcode::OP_FLOORDIVS, {inputTensor}, {outputTensor, tmpTensor});
    floorDivOp.SetAttribute(OpAttributeKey::scalar, Element(DT_INT32, 2));
    floorDivOp.SetAttribute(OP_ATTR_PREFIX + "reverseOperand", false);

    Tensor inputTensorData(DT_INT32, shape);
    Tensor outputTensorData(DT_INT32, shape);
    Tensor tmpTensorData(DT_INT32, tmpShape);

    auto inputData = RawTensorData::CreateTensor<int32_t>(inputTensorData, inputValues);
    auto outputData = RawTensorData::CreateConstantTensor<int32_t>(outputTensorData, 0);
    auto tmpData = RawTensorData::CreateConstantTensor<int32_t>(tmpTensorData, 0);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);
    auto tmpView = std::make_shared<LogicalTensorData>(tmpData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView, tmpView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &floorDivOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int64_t>(expectedValues.size()));
    for (size_t i = 0; i < expectedValues.size(); i++) {
        EXPECT_EQ(outputView->Get<int32_t>(i), expectedValues[i]);
    }
}

// 测试 DivMod，校验融合双输出（商 + 余数）与 floor 语义
TEST_F(CalcCommonTest, ExecuteOpDivModWithTmpOutput)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestDivMod", "TestDivMod", nullptr);

    std::vector<int64_t> shape = {2, 32};
    std::vector<int64_t> tmpShape = {64};
    std::vector<int32_t> lhsValues(shape[0] * shape[1]);
    std::vector<int32_t> rhsValues(shape[0] * shape[1]);
    std::vector<int32_t> expectedQuotient(shape[0] * shape[1]);
    std::vector<int32_t> expectedRemainder(shape[0] * shape[1]);
    const std::vector<int32_t> lhsPattern = {5, -5, 7, -7, 1, -1};
    const std::vector<int32_t> rhsPattern = {2, 2, -3, -3, -2, 3};
    const std::vector<int32_t> quotientPattern = {2, -3, -3, 2, -1, -1};
    const std::vector<int32_t> remainderPattern = {1, 1, -2, -1, -1, 2};
    for (size_t i = 0; i < lhsValues.size(); i++) {
        lhsValues[i] = lhsPattern[i % lhsPattern.size()];
        rhsValues[i] = rhsPattern[i % rhsPattern.size()];
        expectedQuotient[i] = quotientPattern[i % quotientPattern.size()];
        expectedRemainder[i] = remainderPattern[i % remainderPattern.size()];
    }
    auto lhsTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto rhsTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto quotientTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto remainderTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto tmpTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, tmpShape);
    auto& divModOp = func->AddOperation(Opcode::OP_DIVMOD, {lhsTensor, rhsTensor},
                                        {quotientTensor, remainderTensor, tmpTensor});

    Tensor lhsTensorData(DT_INT32, shape);
    Tensor rhsTensorData(DT_INT32, shape);
    Tensor quotientTensorData(DT_INT32, shape);
    Tensor remainderTensorData(DT_INT32, shape);
    Tensor tmpTensorData(DT_INT32, tmpShape);

    auto lhsData = RawTensorData::CreateTensor<int32_t>(lhsTensorData, lhsValues);
    auto rhsData = RawTensorData::CreateTensor<int32_t>(rhsTensorData, rhsValues);
    auto quotientData = RawTensorData::CreateConstantTensor<int32_t>(quotientTensorData, 0);
    auto remainderData = RawTensorData::CreateConstantTensor<int32_t>(remainderTensorData, 0);
    auto tmpData = RawTensorData::CreateConstantTensor<int32_t>(tmpTensorData, 0);

    auto lhsView = std::make_shared<LogicalTensorData>(lhsData);
    auto rhsView = std::make_shared<LogicalTensorData>(rhsData);
    auto quotientView = std::make_shared<LogicalTensorData>(quotientData);
    auto remainderView = std::make_shared<LogicalTensorData>(remainderData);
    auto tmpView = std::make_shared<LogicalTensorData>(tmpData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {lhsView, rhsView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {quotientView, remainderView, tmpView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &divModOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(quotientView->GetSize(), static_cast<int64_t>(expectedQuotient.size()));
    ASSERT_EQ(remainderView->GetSize(), static_cast<int64_t>(expectedRemainder.size()));
    for (size_t i = 0; i < expectedQuotient.size(); i++) {
        EXPECT_EQ(quotientView->Get<int32_t>(i), expectedQuotient[i]);
        EXPECT_EQ(remainderView->Get<int32_t>(i), expectedRemainder[i]);
    }
}

// 测试 ExecuteOpMoveUbToUb，校验解释器通过 calc::Copy 完成同 shape/同 dtype 的 UB 间搬运
TEST_F(CalcCommonTest, ExecuteOpMoveUbToUbBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestMoveUbToUb", "TestMoveUbToUb", nullptr);

    std::vector<int64_t> shape = {2, 32};
    std::vector<int32_t> srcValues(shape[0] * shape[1]);
    for (size_t i = 0; i < srcValues.size(); i++) {
        srcValues[i] = static_cast<int32_t>(i + 1);
    }
    auto srcTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto outTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, shape);
    auto& moveOp = func->AddOperation(Opcode::OP_MOVE_UB_TO_UB, {srcTensor}, {outTensor});

    Tensor srcTensorData(DT_INT32, shape);
    Tensor outTensorData(DT_INT32, shape);
    auto srcData = RawTensorData::CreateTensor<int32_t>(srcTensorData, srcValues);
    auto outData = RawTensorData::CreateConstantTensor<int32_t>(outTensorData, 0);
    auto srcView = std::make_shared<LogicalTensorData>(srcData);
    auto outView = std::make_shared<LogicalTensorData>(outData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {srcView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &moveOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outView->GetSize(), static_cast<int64_t>(srcValues.size()));
    for (size_t i = 0; i < srcValues.size(); i++) {
        EXPECT_EQ(outView->Get<int32_t>(i), srcValues[i]);
    }
}

// 测试 ExecuteOpLog1p，验证 calc::Log1p 行为
TEST_F(CalcCommonTest, ExecuteOpLog1pBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestLog1p", "TestLog1p", nullptr);

    std::vector<int64_t> shape = {4};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    auto& log1pOp = func->AddOperation(Opcode::OP_LOG1P, {inputTensor}, {outputTensor});

    Tensor inputTensorData(DT_FP32, shape);
    Tensor outputTensorData(DT_FP32, shape);

    std::vector<float> inputVals = {0.f, 1.f, 2.f, -0.5f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &log1pOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int>(inputVals.size()));
    for (int i = 0; i < outputView->GetSize(); ++i) {
        float value = outputView->Get<float>(i);
        float expected = std::log1pf(inputVals[i]);
        ASSERT_FLOAT_EQ(value, expected);
    }
}

// 测试 ExecuteOpCumSum，验证按指定 axis 进行前缀和
TEST_F(CalcCommonTest, ExecuteOpCumSumBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestCumSum", "TestCumSum", nullptr);

    std::vector<int64_t> shape = {2, 3};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    auto& cumsumOp = func->AddOperation(Opcode::OP_CUM_SUM, {inputTensor}, {outputTensor});
    int axis = 1;
    cumsumOp.SetAttribute(OP_ATTR_PREFIX + "axis", axis);

    Tensor inputTensorData(DT_FP32, shape);
    Tensor outputTensorData(DT_FP32, shape);

    // 2x3:
    // [1, 2, 3]
    // [4, 5, 6]
    std::vector<float> inputVals = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &cumsumOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望沿 axis=1 逐行做前缀和：
    // [1, 3, 6]
    // [4, 9, 15]
    ASSERT_EQ(outputView->GetSize(), 6);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 1.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 3.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 6.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 4.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(4), 9.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(5), 15.f);
}

// 测试 ExecuteOpIndexPut，验证简单 index_put 行为（不累加）
TEST_F(CalcCommonTest, ExecuteOpIndexPutBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestIndexPut", "TestIndexPut", nullptr);

    // self: 1x4，values: 1 元素，indices: 2 个一维索引：行索引 {0}，列索引 {1}
    std::vector<int64_t> selfShape = {1, 4};
    std::vector<int64_t> valuesShape = {1};
    std::vector<int64_t> indexShape = {1};

    auto selfTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, selfShape);
    auto valuesTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, valuesShape);
    auto rowIndexTensor = std::make_shared<LogicalTensor>(*func, DT_INT64, indexShape);
    auto colIndexTensor = std::make_shared<LogicalTensor>(*func, DT_INT64, indexShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, selfShape);

    // 传入两个 index tensor，对应 2 个维度
    auto& indexPutOp = func->AddOperation(Opcode::OP_INDEX_PUT,
                                          {selfTensor, valuesTensor, rowIndexTensor, colIndexTensor}, {outputTensor});
    indexPutOp.SetAttribute(OpAttributeKey::accumulate, false);

    Tensor selfDataTensor(DT_FP32, selfShape);
    Tensor valuesDataTensor(DT_FP32, valuesShape);
    Tensor rowIndexDataTensor(DT_INT64, indexShape);
    Tensor colIndexDataTensor(DT_INT64, indexShape);
    Tensor outputDataTensor(DT_FP32, selfShape);

    // self: [1, 2, 3, 4], values: [10], indices: [1] -> 位置 1 被赋值为 10
    std::vector<float> selfVals = {1.f, 2.f, 3.f, 4.f};
    std::vector<float> valuesVals = {10.f};
    // 行索引 0，列索引 1
    std::vector<int64_t> rowIndexVals = {0};
    std::vector<int64_t> colIndexVals = {1};

    auto selfData = RawTensorData::CreateTensor<float>(selfDataTensor, selfVals);
    auto valuesData = RawTensorData::CreateTensor<float>(valuesDataTensor, valuesVals);
    auto rowIndexData = RawTensorData::CreateTensor<int64_t>(rowIndexDataTensor, rowIndexVals);
    auto colIndexData = RawTensorData::CreateTensor<int64_t>(colIndexDataTensor, colIndexVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputDataTensor, 0.f);

    auto selfView = std::make_shared<LogicalTensorData>(selfData);
    auto valuesView = std::make_shared<LogicalTensorData>(valuesData);
    auto rowIndexView = std::make_shared<LogicalTensorData>(rowIndexData);
    auto colIndexView = std::make_shared<LogicalTensorData>(colIndexData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {selfView, valuesView, rowIndexView, colIndexView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &indexPutOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望: [1, 10, 3, 4]
    ASSERT_EQ(outputView->GetSize(), 4);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 1.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 10.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(2), 3.f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(3), 4.f);
}

// 测试 ExecuteOpTopkExtract，验证从打包的 [value, index, ...] 中提取 top-k 值
TEST_F(CalcCommonTest, ExecuteOpTopkExtractValueBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestTopkExtractValue", "TestTopkExtractValue",
                                           nullptr);

    // 输入 shape: {1, 6}，数据按 [v0, i0, v1, i1, v2, i2] 打包
    std::vector<int64_t> inShape = {1, 6};
    std::vector<int64_t> outShape = {1, 2}; // k = 2

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);

    auto& topkOp = func->AddOperation(Opcode::OP_TOPK_EXTRACT, {inputTensor}, {outputTensor});
    int k = 2;
    int isIndex = 0; // 提取 value
    topkOp.SetAttribute(OP_ATTR_PREFIX + "k", k);
    topkOp.SetAttribute(OP_ATTR_PREFIX + "is_index", isIndex);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    // v: [0.5, 1.5, 2.5], i: [1, 3, 5] -> TopkExtract 按顺序提取前 k 对的 value，这里应为 [0.5, 1.5]
    std::vector<float> packedVals = {0.5f, 1.f, 1.5f, 3.f, 2.5f, 5.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, packedVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &topkOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), 2);
    EXPECT_FLOAT_EQ(outputView->Get<float>(0), 0.5f);
    EXPECT_FLOAT_EQ(outputView->Get<float>(1), 1.5f);
}

// 测试 ExecuteOpTopkExtract，提取 indices
TEST_F(CalcCommonTest, ExecuteOpTopkExtractIndexBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestTopkExtractIndex", "TestTopkExtractIndex",
                                           nullptr);

    std::vector<int64_t> inShape = {1, 6};
    std::vector<int64_t> outShape = {1, 2}; // k = 2

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_INT32, outShape);

    auto& topkOp = func->AddOperation(Opcode::OP_TOPK_EXTRACT, {inputTensor}, {outputTensor});
    int k = 2;
    int isIndex = 1; // 提取 index
    topkOp.SetAttribute(OP_ATTR_PREFIX + "k", k);
    topkOp.SetAttribute(OP_ATTR_PREFIX + "is_index", isIndex);

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_INT32, outShape);

    // 同样的 packed 数据
    std::vector<float> packedVals = {0.5f, 1.f, 1.5f, 3.f, 2.5f, 5.f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, packedVals);
    auto outputData = RawTensorData::CreateConstantTensor<int32_t>(outputTensorData, 0);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &topkOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), 2);
    EXPECT_EQ(outputView->Get<int32_t>(0), 1);
    // TopkExtract 按 [v0, i0, v1, i1, ...] 顺序，从前 k 对中提取索引，这里应为 [i0, i1] = [1, 3]
    EXPECT_EQ(outputView->Get<int32_t>(1), 3);
}

TEST_F(CalcCommonTest, ArgReductionPropagatesNanThroughTileMerge)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "ArgNan", "ArgNan", nullptr);
    const Shape inputShape{2, 4};
    const Shape resultShape{2, 1};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto makeView = [](auto data) { return std::make_shared<LogicalTensorData>(data); };
    auto lhs = makeView(
        RawTensorData::CreateTensor<float>(Tensor(DT_FP32, inputShape), {1.f, nan, 4.f, 3.f, -0.f, 0.f, -1.f, -2.f}));
    auto rhs = makeView(
        RawTensorData::CreateTensor<float>(Tensor(DT_FP32, inputShape), {nan, 8.f, 3.f, 4.f, 0.f, -0.f, -1.f, -2.f}));
    auto value = Tensor(DT_FP32, resultShape);
    auto index = Tensor(DT_INT32, resultShape);
    auto lhsValue = makeView(RawTensorData::CreateConstantTensor<float>(value, 0.f));
    auto rhsValue = makeView(RawTensorData::CreateConstantTensor<float>(value, 0.f));
    auto outValue = makeView(RawTensorData::CreateConstantTensor<float>(value, 0.f));
    auto lhsIndex = makeView(RawTensorData::CreateConstantTensor<int32_t>(index, -1));
    auto rhsIndex = makeView(RawTensorData::CreateConstantTensor<int32_t>(index, -1));
    auto outIndex = makeView(RawTensorData::CreateConstantTensor<int32_t>(index, -1));
    auto scratch = Tensor(DT_UINT8, {1, 32});
    auto scratchView = makeView(RawTensorData::CreateConstantTensor<uint8_t>(scratch, 0));

    auto inout = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inout, 0);
    OperationInterpreter interpreter;
    auto execute = [&](Operation& op, std::vector<LogicalTensorDataPtr> inputs,
                       std::vector<LogicalTensorDataPtr> outputs) {
        ExecuteOperationContext ctx{&frame, &interpreter, &op, &inputs, nullptr, &outputs};
        interpreter.ExecuteOperation(&ctx);
    };
    auto input = Tensor(DT_FP32, inputShape);
    auto& single = func->AddOperation(Opcode::OP_ROWARGMAX_SINGLE, {input.GetStorage()}, {index.GetStorage()});
    single.SetAttribute(OP_ATTR_PREFIX + "AXIS", int64_t{1});
    for (const bool propagate : {false, true}) {
        single.SetAttribute(OP_ATTR_PREFIX + "propagate_nan", propagate);
        execute(single, {lhs}, {outIndex});
        EXPECT_EQ(outIndex->Get<int32_t>(0), propagate ? 1 : 2);
        EXPECT_EQ(outIndex->Get<int32_t>(1), propagate ? 1 : 0);
    }

    auto& leaf = func->AddOperation(Opcode::OP_ROWARGMAXWITHVALUE_SINGLE, {input.GetStorage()},
                                    {value.GetStorage(), index.GetStorage(), scratch.GetStorage()});
    leaf.SetAttribute(OP_ATTR_PREFIX + "AXIS", int64_t{1});
    leaf.SetAttribute(OP_ATTR_PREFIX + "nan_tile", true);
    leaf.SetAttribute(OP_ATTR_PREFIX + "propagate_nan", true);
    leaf.SetAttribute(OP_ATTR_PREFIX + "prefer_signed_zero", true);
    leaf.SetAttribute(OP_ATTR_PREFIX + "nan_index_offset", int64_t{0});
    execute(leaf, {lhs}, {lhsValue, lhsIndex, scratchView});
    leaf.SetAttribute(OP_ATTR_PREFIX + "nan_index_offset", int64_t{4});
    execute(leaf, {rhs}, {rhsValue, rhsIndex, scratchView});
    EXPECT_EQ(rhsIndex->Get<int32_t>(0), 4);
    EXPECT_EQ(rhsIndex->Get<int32_t>(1), 4);

    auto& merge = func->AddOperation(Opcode::OP_PAIRARGMAX,
                                     {value.GetStorage(), index.GetStorage(), value.GetStorage(), index.GetStorage()},
                                     {value.GetStorage(), index.GetStorage(), scratch.GetStorage()});
    merge.SetAttribute(OP_ATTR_PREFIX + "nan_tile", true);
    merge.SetAttribute(OP_ATTR_PREFIX + "propagate_nan", true);
    merge.SetAttribute(OP_ATTR_PREFIX + "prefer_signed_zero", true);
    merge.SetAttribute(OP_ATTR_PREFIX + "nan_finalize", true);
    execute(merge, {lhsValue, lhsIndex, rhsValue, rhsIndex}, {outValue, outIndex, scratchView});
    EXPECT_EQ(outIndex->Get<int32_t>(0), 1);
    EXPECT_EQ(outIndex->Get<int32_t>(1), 1);
}

// 测试 ExecuteOpReduceAcc，验证多输入累加
TEST_F(CalcCommonTest, ExecuteOpReduceAccBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestReduceAcc", "TestReduceAcc", nullptr);

    std::vector<int64_t> shape = {3};
    auto t0 = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto t1 = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto t2 = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    auto& reduceAccOp = func->AddOperation(Opcode::OP_REDUCE_ACC, {t0, t1, t2}, {outputTensor});

    Tensor data0(DT_FP32, shape);
    Tensor data1(DT_FP32, shape);
    Tensor data2(DT_FP32, shape);
    Tensor outData(DT_FP32, shape);

    std::vector<float> v0 = {1.f, 2.f, 3.f};
    std::vector<float> v1 = {4.f, 5.f, 6.f};
    std::vector<float> v2 = {7.f, 8.f, 9.f};

    auto d0 = RawTensorData::CreateTensor<float>(data0, v0);
    auto d1 = RawTensorData::CreateTensor<float>(data1, v1);
    auto d2 = RawTensorData::CreateTensor<float>(data2, v2);
    auto dout = RawTensorData::CreateConstantTensor<float>(outData, 0.f);

    auto v0View = std::make_shared<LogicalTensorData>(d0);
    auto v1View = std::make_shared<LogicalTensorData>(d1);
    auto v2View = std::make_shared<LogicalTensorData>(d2);
    auto outView = std::make_shared<LogicalTensorData>(dout);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {v0View, v1View, v2View};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &reduceAccOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    // 期望逐元素相加: [1+4+7, 2+5+8, 3+6+9] = [12, 15, 18]
    ASSERT_EQ(outView->GetSize(), 3);
    EXPECT_FLOAT_EQ(outView->Get<float>(0), 12.f);
    EXPECT_FLOAT_EQ(outView->Get<float>(1), 15.f);
    EXPECT_FLOAT_EQ(outView->Get<float>(2), 18.f);
}

// 测试 ExecuteOpPermute，验证 OP_PERMUTE 读取 perm 属性后调用 calc::Permute
TEST_F(CalcCommonTest, ExecuteOpPermute3D)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestPermute3D", "TestPermute3D", nullptr);

    std::vector<int64_t> inShape = {2, 3, 4};
    std::vector<int64_t> outShape = {3, 2, 4};

    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outShape);

    auto& permuteOp = func->AddOperation(Opcode::OP_PERMUTE, {inputTensor}, {outputTensor});
    permuteOp.SetAttribute(OpAttributeKey::perm, std::vector<int>{1, 0, 2});

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, outShape);

    std::vector<float> inputVals(inShape[0] * inShape[1] * inShape[2]);
    for (size_t i = 0; i < inputVals.size(); ++i) {
        inputVals[i] = static_cast<float>(i + 1);
    }
    std::vector<float> expectedVals(outShape[0] * outShape[1] * outShape[2], 0.f);
    int64_t d0 = inShape[0];
    int64_t d1 = inShape[1];
    int64_t d2 = inShape[2];
    for (int64_t i = 0; i < d0; ++i) {
        for (int64_t j = 0; j < d1; ++j) {
            for (int64_t k = 0; k < d2; ++k) {
                int64_t srcIdx = (i * d1 + j) * d2 + k;
                int64_t dstIdx = (j * d0 + i) * d2 + k;
                expectedVals[dstIdx] = inputVals[srcIdx];
            }
        }
    }

    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &permuteOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int>(expectedVals.size()));
    for (size_t i = 0; i < expectedVals.size(); ++i) {
        EXPECT_FLOAT_EQ(outputView->Get<float>(i), expectedVals[i]);
    }
}

TEST_F(CalcCommonTest, ExecuteOpErfcBasic)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestErfc", "TestErfc", nullptr);

    std::vector<int64_t> shape = {4};
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, shape);

    auto& erfcOp = func->AddOperation(Opcode::OP_ERFC, {inputTensor}, {outputTensor});

    Tensor inputTensorData(DT_FP32, shape);
    Tensor outputTensorData(DT_FP32, shape);

    std::vector<float> inputVals = {1.0f, 2.0f, 0.0f, -1.0f};
    auto inputData = RawTensorData::CreateTensor<float>(inputTensorData, inputVals);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.0f);

    auto inputView = std::make_shared<LogicalTensorData>(inputData);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    OperationInterpreter opInter;

    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};

    ExecuteOperationContext ctx = {
        &frame, &opInter, &erfcOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};

    opInter.ExecuteOperation(&ctx);

    ASSERT_EQ(outputView->GetSize(), static_cast<int>(inputVals.size()));
    for (int i = 0; i < outputView->GetSize(); ++i) {
        float value = outputView->Get<float>(i);
        float expected = std::erfc(inputVals[i]);
        ASSERT_FLOAT_EQ(value, expected);
    }
}

namespace {
void RunExecuteOpView(const std::vector<int64_t>& inShape, const std::vector<int64_t>& inValidShape,
                      const std::vector<int64_t>& toDynValidShape, VerifyType verifyType = VerifyType::TENSOR_GRAPH,
                      bool shareRawData = false)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestViewValidShape", "TestViewValidShape", nullptr);
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, inShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, toDynValidShape);
    auto& viewOp = func->AddOperation(Opcode::OP_VIEW, {inputTensor}, {outputTensor});
    auto fromOffset = std::vector<int64_t>(inShape.size(), 0);
    viewOp.SetOpAttribute(std::make_shared<ViewOpAttribute>(fromOffset, SymbolicScalar::FromConcrete(fromOffset),
                                                            SymbolicScalar::FromConcrete(toDynValidShape)));

    Tensor inputTensorData(DT_FP32, inShape);
    Tensor outputTensorData(DT_FP32, toDynValidShape);
    auto inputData = RawTensorData::CreateConstantTensor<float>(inputTensorData, 1.0f);
    auto outputData = shareRawData ? inputData : RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.0f);
    auto inputView = std::make_shared<LogicalTensorData>(inputData, inShape, inValidShape, fromOffset);
    auto outputView = std::make_shared<LogicalTensorData>(outputData);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    frame.verifyType = verifyType;
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &viewOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);
}
} // namespace

TEST_F(CalcCommonTest, ExecuteOpViewToDynValidShapeExceedsInputValidShape)
{
    try {
        RunExecuteOpView({4, 8}, {2, 8}, {4, 8});
        FAIL() << "Expected view with toDynValidShape larger than input validShape to throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("View is illegal"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("toDynValidShape"), std::string::npos) << e.what();
    }
}

TEST_F(CalcCommonTest, ExecuteOpViewToDynValidShapeNotExceedInputValidShape)
{
    EXPECT_NO_THROW(RunExecuteOpView({4, 8}, {4, 8}, {2, 8}));
}

TEST_F(CalcCommonTest, ExecuteOpViewSkipToDynValidShapeCheckOnPassVerify)
{
    EXPECT_NO_THROW(RunExecuteOpView({4, 8}, {2, 8}, {4, 8}, VerifyType::PASS, true));
}

namespace {
std::shared_ptr<RawTensorData> RunExecuteOpViewType(
    const std::vector<int64_t>& inRawShape, const std::vector<int64_t>& inViewShape,
    const std::vector<int64_t>& inValidShape, const std::vector<int64_t>& inOffset,
    const std::vector<int64_t>& outRawShape, const std::vector<int64_t>& outViewShape,
    const std::vector<int64_t>& outValidShape, const std::vector<int64_t>& outOffset)
{
    auto func = std::make_shared<Function>(Program::GetInstance(), "TestViewType", "TestViewType", nullptr);
    auto inputTensor = std::make_shared<LogicalTensor>(*func, DT_INT8, inRawShape);
    auto outputTensor = std::make_shared<LogicalTensor>(*func, DT_FP32, outRawShape);
    auto& viewTypeOp = func->AddOperation(Opcode::OP_VIEW_TYPE, {inputTensor}, {outputTensor});

    // 输入按位置填入可区分的非零字节，保证错位/欠拷贝可被检出
    int64_t inTotal = 1;
    for (auto dim : inRawShape) {
        inTotal *= dim;
    }
    std::vector<uint8_t> inBytes;
    inBytes.reserve(inTotal);
    for (int64_t i = 0; i < inTotal; i++) {
        inBytes.push_back(static_cast<uint8_t>((i % 0xFB) + 1));
    }
    Tensor inputTensorData(DT_INT8, inRawShape);
    auto inputData = RawTensorData::CreateTensor<uint8_t>(inputTensorData, inBytes);
    Tensor outputTensorData(DT_FP32, outRawShape);
    auto outputData = RawTensorData::CreateConstantTensor<float>(outputTensorData, 0.0f);
    auto inputView = std::make_shared<LogicalTensorData>(inputData, inViewShape, inValidShape, inOffset);
    auto outputView = std::make_shared<LogicalTensorData>(outputData, outViewShape, outValidShape, outOffset);

    auto inoutDataPair = std::make_shared<FunctionIODataPair>();
    FunctionFrame frame(func.get(), nullptr, nullptr, inoutDataPair, 0);
    frame.verifyType = VerifyType::TENSOR_GRAPH;
    OperationInterpreter opInter;
    std::vector<LogicalTensorDataPtr> ioperandDataViewList = {inputView};
    std::vector<LogicalTensorDataPtr> ooperandInplaceDataViewList = {outputView};
    ExecuteOperationContext ctx = {
        &frame, &opInter, &viewTypeOp, &ioperandDataViewList, nullptr, &ooperandInplaceDataViewList};
    opInter.ExecuteOperation(&ctx);
    return outputData;
}

void ExpectViewTypeValidBytes(const std::shared_ptr<RawTensorData>& outputData, const std::vector<int64_t>& rowOffsets)
{
    const uint8_t* outBytes = outputData->data();
    for (size_t idx = 0; idx < rowOffsets.size(); idx++) {
        for (int64_t c = 0; c < 16; c++) {
            int64_t byte = rowOffsets[idx] + c;
            EXPECT_EQ(outBytes[byte], static_cast<uint8_t>((byte % 0xFB) + 1)) << "row " << idx << " col " << c;
        }
    }
}
} // namespace

// valid 列宽(16B)小于 raw 行距(32B)时 valid 区在内存中不连续，整块平坦拷贝会欠拷贝尾部行
TEST_F(CalcCommonTest, ExecuteOpViewTypeStridedValidRegionCopiesAllRows)
{
    constexpr int64_t rows = 8;
    auto outputData = RunExecuteOpViewType({rows, 32}, {rows, 32}, {rows, 16}, {0, 0}, {rows, 8}, {rows, 8}, {rows, 4},
                                           {0, 0});
    std::vector<int64_t> rowOffsets;
    for (int64_t r = 0; r < rows; r++) {
        rowOffsets.push_back(r * 32);
    }
    ExpectViewTypeValidBytes(outputData, rowOffsets);
}

// valid 区各尾维占满整行时保持原有整块平坦拷贝路径
TEST_F(CalcCommonTest, ExecuteOpViewTypeContiguousValidRegionKeepsFlatCopy)
{
    constexpr int64_t rows = 8;
    auto outputData = RunExecuteOpViewType({rows, 32}, {rows, 32}, {rows, 32}, {0, 0}, {rows, 8}, {rows, 8}, {rows, 8},
                                           {0, 0});
    const uint8_t* outBytes = outputData->data();
    for (int64_t i = 0; i < rows * 32; i++) {
        EXPECT_EQ(outBytes[i], static_cast<uint8_t>((i % 0xFB) + 1));
    }
}

// 平铺分块场景输入输出视图带非零偏移（outputOffset[last] = inputOffset[last] * 字节比）
TEST_F(CalcCommonTest, ExecuteOpViewTypeStridedValidRegionWithOffset)
{
    constexpr int64_t rows = 8;
    constexpr int64_t tileRows = 6;
    auto outputData = RunExecuteOpViewType({rows, 32}, {tileRows, 16}, {tileRows, 16}, {1, 8}, {rows, 8}, {tileRows, 4},
                                           {tileRows, 4}, {1, 2});
    std::vector<int64_t> rowOffsets;
    for (int64_t r = 0; r < tileRows; r++) {
        rowOffsets.push_back((1 + r) * 32 + 8);
    }
    ExpectViewTypeValidBytes(outputData, rowOffsets);
}

// 两侧 valid 字节数不一致时守恒校验须显式失败（防 copy_ 广播兼容时静默写错）
TEST_F(CalcCommonTest, ExecuteOpViewTypeBytesMismatchThrows)
{
    try {
        RunExecuteOpViewType({8, 32}, {8, 32}, {8, 16}, {0, 0}, {8, 8}, {8, 8}, {8, 3},
                             {0, 0}); // 输入 valid 128B，输出 valid 96B
        FAIL() << "Expected view type with mismatched valid bytes to throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("VIEWTYPE_BYTES_MISMATCH"), std::string::npos) << e.what();
    }
}
} // namespace npu::tile_fwk
