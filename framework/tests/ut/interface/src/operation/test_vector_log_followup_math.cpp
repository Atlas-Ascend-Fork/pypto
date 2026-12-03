/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <exception>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tilefwk/tilefwk.h"
#include "tilefwk/platform.h"
#include "interface/inner/tilefwk.h"
#include "interface/function/function.h"
#include "interface/operation/operation.h"
#include "interface/program/tilefwk_program.h"

using namespace npu::tile_fwk;

namespace npu::tile_fwk {
void CheckBinOpOperandsValid(const LogicalTensorPtr&, const LogicalTensorPtr&);
int BrcAxisBinaryOp(LogicalTensorPtr, LogicalTensorPtr, int64_t);
void PermuteOperationOperandCheck(const std::vector<LogicalTensorPtr>&, const std::vector<LogicalTensorPtr>&);
LogicalTensorPtr TensorPadOperation(Function&, const Tensor&, const std::vector<int64_t>&, const std::string&,
                                    const Element&);
LogicalTensorPtr TensorFillPadOperation(Function&, const Tensor&, const std::string&, const Element&);
void TiledReduceSingle(Function&, const TileShape&, const std::string&, const LogicalTensorPtr&,
                       const LogicalTensorPtr&, int);
} // namespace npu::tile_fwk

namespace {
class VectorLogFollowupMathTest : public testing::Test {
protected:
    void SetUp() override
    {
        originalArch_ = Platform::Instance().GetSoc().GetNPUArch();
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_TENSOR_GRAPH);
        Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_2201);
    }

    void TearDown() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        Platform::Instance().GetSoc().SetNPUArch(originalArch_);
    }

    template <typename Action>
    void ExpectDiagnostic(Action action, std::initializer_list<std::string> fragments)
    {
        try {
            action();
            FAIL() << "Expected a vector parameter diagnostic";
        } catch (const std::exception& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("CHECK FAILED:"), std::string::npos) << message;
            for (const auto& fragment : fragments) {
                EXPECT_NE(message.find(fragment), std::string::npos) << message;
            }
        }
    }

    LogicalTensorPtr MakeTensor(Function& function, const Shape& shape)
    {
        return std::make_shared<LogicalTensor>(function, DT_FP32, shape);
    }

private:
    NPUArch originalArch_ = NPUArch::DAV_UNKNOWN;
};

TEST_F(VectorLogFollowupMathTest, BinaryReportsIncompatibleAxisSizes)
{
    Function function(Program::GetInstance(), "BinaryShapeDiagnostic", "BinaryShapeDiagnostic", nullptr);
    auto left = MakeTensor(function, {2, 3});
    auto right = MakeTensor(function, {2, 4});
    ExpectDiagnostic([&] { CheckBinOpOperandsValid(left, right); },
                     {"not broadcastable at axis 1", "left size 3, right size 4", "sizes must match or one must be 1"});
}

TEST_F(VectorLogFollowupMathTest, BinaryReportsBothInputRanks)
{
    Function function(Program::GetInstance(), "BinaryRankDiagnostic", "BinaryRankDiagnostic", nullptr);
    auto left = MakeTensor(function, {2, 3});
    auto right = MakeTensor(function, {3});
    ExpectDiagnostic([&] { (void)BrcAxisBinaryOp(left, right, -1); },
                     {"Binary broadcast input ranks must match, left rank: 2, right rank: 1"});
}

TEST_F(VectorLogFollowupMathTest, BinaryBroadcastReportsOutOfRangeAxis)
{
    Function function(Program::GetInstance(), "BinaryAxisDiagnostic", "BinaryAxisDiagnostic", nullptr);
    auto left = MakeTensor(function, {2, 3});
    auto right = MakeTensor(function, {1, 3});
    for (int axis : {-3, 2}) {
        ExpectDiagnostic([&] { (void)BrcAxisBinaryOp(left, right, axis); },
                         {"Binary broadcast axis must be in [-2, 2), but got " + std::to_string(axis)});
    }
}

TEST_F(VectorLogFollowupMathTest, DivModReportsArchForInt64Operands)
{
    Tensor dividend(DT_INT64, {8});
    Tensor divisor(DT_INT64, {8});
    FUNCTION("DivModInt64OnA2", {dividend, divisor})
    {
        ExpectDiagnostic([&] { (void)DivMod(dividend, divisor); },
                         {"DivMod only supports DT_INT64 on A5 (DAV_3510), but got DAV_2201"});
    }
}

TEST_F(VectorLogFollowupMathTest, AxpyReportsReversedMixedDtypes)
{
    Tensor dst(DT_FP16, {8});
    Tensor src(DT_FP32, {8});
    FUNCTION("AxpyReversedMixedDtypes", {dst, src})
    {
        ExpectDiagnostic([&] { (void)Axpy(dst, src, 1.0F); },
                         {"requires an FP32 destination and an FP16 source", "dst(y)=DT_FP16, src(x)=DT_FP32"});
    }
}

TEST_F(VectorLogFollowupMathTest, UnPackReportsMisalignedByteCount)
{
    Tensor input(DT_UINT8, {7});
    FUNCTION("UnPackMisalignedByteCount", {input})
    {
        ExpectDiagnostic([&] { (void)UnPack(input, DT_INT32); },
                         {"Cannot unpack tile to INT32: total bytes 7 must be divisible by 4 bytes"});
    }
}

TEST_F(VectorLogFollowupMathTest, ClipReportsMinDtype)
{
    Function function(Program::GetInstance(), "ClipMinDiagnostic", "ClipMinDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {8}));
    ExpectDiagnostic([&] { (void)Clip(input, Element(DT_INT32, 0), Element()); },
                     {std::string("Clip min dtype ") + DataType2String(DT_INT32),
                      std::string("must match input dtype ") + DataType2String(DT_FP32)});
}

TEST_F(VectorLogFollowupMathTest, ClipReportsMaxDtype)
{
    Function function(Program::GetInstance(), "ClipMaxDiagnostic", "ClipMaxDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {8}));
    ExpectDiagnostic([&] { (void)Clip(input, Element(), Element(DT_INT32, 1)); },
                     {std::string("Clip max dtype ") + DataType2String(DT_INT32),
                      std::string("must match input dtype ") + DataType2String(DT_FP32)});
}

TEST_F(VectorLogFollowupMathTest, LogReportsInvalidBaseAndSupportedBases)
{
    Function function(Program::GetInstance(), "LogBaseDiagnostic", "LogBaseDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {8}));
    ExpectDiagnostic([&] { (void)Log(input, static_cast<LogBaseType>(99)); },
                     {"Log base 99 is invalid", "expected LOG_E, LOG_2 or LOG_10"});
}

TEST_F(VectorLogFollowupMathTest, PadReportsAllPaddingValues)
{
    Function function(Program::GetInstance(), "PadValueDiagnostic", "PadValueDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {4, 8}));
    const std::vector<std::vector<int64_t>> paddings = {{-1, 2, 3, 4}, {1, -2, 3, 4}, {1, 2, -3, 4}, {1, 2, 3, -4}};
    for (const auto& padding : paddings) {
        ExpectDiagnostic([&] { (void)TensorPadOperation(function, input, padding, "constant", Element(DT_FP32, 0.0)); },
                         {"padding values must be non-negative", "left: " + std::to_string(padding[0]),
                          "right: " + std::to_string(padding[1]), "top: " + std::to_string(padding[2]),
                          "bottom: " + std::to_string(padding[3])});
    }
}

TEST_F(VectorLogFollowupMathTest, FillPadReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "FillPadRankDiagnostic", "FillPadRankDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {2, 4, 8}));
    ExpectDiagnostic([&] { (void)TensorFillPadOperation(function, input, "constant", Element(DT_FP32, 0.0)); },
                     {"FillPad: only 1D or 2D input is supported, but got rank: 3"});
}

TEST_F(VectorLogFollowupMathTest, PermuteReportsInputOperandCount)
{
    ExpectDiagnostic([&] { PermuteOperationOperandCheck({}, {}); },
                     {"Permute input operand count should be 1, but got 0"});
}

TEST_F(VectorLogFollowupMathTest, PermuteReportsOutputOperandCount)
{
    Function function(Program::GetInstance(), "PermuteCountDiagnostic", "PermuteCountDiagnostic", nullptr);
    auto input = MakeTensor(function, {4, 8});
    ExpectDiagnostic([&] { PermuteOperationOperandCheck({input}, {input, input}); },
                     {"Permute output operand count should be 1, but got 2"});
}

TEST_F(VectorLogFollowupMathTest, TiledReductionReportsTileShapeAndInputRank)
{
    Function function(Program::GetInstance(), "TiledReduceDiagnostic", "TiledReduceDiagnostic", nullptr);
    auto input = MakeTensor(function, {4, 8});
    auto output = MakeTensor(function, {4, 1});
    TileShape tileShape;
    tileShape.SetVecTile(8);
    ExpectDiagnostic([&] { TiledReduceSingle(function, tileShape, "SUM", input, output, 1); },
                     {"TiledReduceSingle: Reduce requires a positive vector tile size for each input axis",
                      "tile shape: [8], input rank: 2"});
}

TEST_F(VectorLogFollowupMathTest, ReductionAxisReportsTileShapeAndInputRank)
{
    Function function(Program::GetInstance(), "ReduceAxisDiagnostic", "ReduceAxisDiagnostic", nullptr);
    Tensor input(MakeTensor(function, {4, 8}));
    TileShape::Current().SetVecTile(8);
    ExpectDiagnostic([&] { (void)Sum(input, 1, true); },
                     {"Reduction axis validation: Reduce requires a positive vector tile size for each input axis",
                      "tile shape: [8], input rank: 2"});
}
} // namespace
