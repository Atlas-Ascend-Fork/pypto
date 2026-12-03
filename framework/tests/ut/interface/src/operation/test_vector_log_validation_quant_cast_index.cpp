/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "vector_log_validation_common.h"

using namespace npu::tile_fwk;

TEST_F(VectorLogValidationTest, CastTilingReportsOutputCountAndOffsetRank)
{
    Tensor input(DT_FP32, {2, 8});
    FUNCTION("CastTilingOutputAndOffset", {input})
    {
        (void)Cast(input, DT_FP16);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& operation = function.Operations(false).back();
        ASSERT_EQ(operation.GetOpcode(), Opcode::OP_CAST);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), operation.GetIOperands(), {}, operation);
            },
            {"The output operand size should be 1, but got 0"});
        const auto offset = input.GetStorage()->offset;
        input.GetStorage()->offset.resize(1);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), operation.GetIOperands(),
                                    operation.GetOOperands(), operation);
            },
            {"Cast tiling shape size and offset size should be equal", "shape size: 2, offset size: 1"});
        input.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, IndexPutReportsMismatchedIndicesDimension)
{
    Tensor self(DT_FP32, {4, 8});
    Tensor values(DT_FP32, {2});
    Tensor first(DT_INT32, {2});
    Tensor second(DT_INT32, {3});
    FUNCTION("IndexPutIndicesDimension", {self, values, first, second})
    {
        ExpectDiagnostic([&] { IndexPut_(self, {first, second}, values, false); },
                         {"IndexPut indices[1] first dimension must equal 2, current first dimension: 3"});
    }
}

TEST_F(VectorLogValidationTest, IndexPutReportsShapeCombinationValues)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor values(DT_FP32, {2, 8});
    Tensor index(DT_INT32, {2});
    FUNCTION("IndexPutShapeCombinationValues", {self, values, index})
    {
        ExpectDiagnostic([&] { IndexPut_(self, {index, index}, values, false); },
                         {"dimSelf + 1 != indicesSize + dimValues", "dimSelf: 2, indicesSize: 2, dimValues: 2"});
    }
}

TEST_F(VectorLogValidationTest, IndexPutReportsTrailingDimensionAxesAndValues)
{
    Tensor self(DT_FP32, {2, 8, 16});
    Tensor values(DT_FP32, {3, 15});
    Tensor index(DT_INT32, {3});
    FUNCTION("IndexPutTrailingDimensionValues", {self, values, index})
    {
        ExpectDiagnostic([&] { IndexPut_(self, {index, index}, values, false); },
                         {"IndexPut trailing dimension mismatch at axis -1: values.shape[1]=15, self.shape[2]=16"});
    }
}

TEST_F(VectorLogValidationTest, MoveUbToUbReportsOperandCounts)
{
    Tensor input(DT_FP32, {2, 64});
    Tensor output(DT_FP32, {2, 64});
    FUNCTION("MoveUbToUbOperandCounts", {input}, {output})
    {
        TileShape::Current().SetVecTile(2, 64);
        MoveUbToUb(input, output);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& operation = function.Operations(false).back();
        ASSERT_EQ(operation.GetOpcode(), Opcode::OP_MOVE_UB_TO_UB);
        TileShape tile;
        tile.SetVecTile(2, 64);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), {}, operation.GetOOperands(), operation);
            },
            {"MoveUbToUb expects 1 input tensor, current count: 0"});
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), operation.GetIOperands(), {}, operation);
            },
            {"MoveUbToUb expects 1 output tensor, current count: 0"});
    }
}

TEST_F(VectorLogValidationTest, QuantHiF4ReportsTileLastDimension)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 64});
    FUNCTION("QuantHiF4TileLastDimension", {input})
    {
        for (const auto lastDimension : {0, 63}) {
            TileShape::Current().SetVecTile(2, lastDimension);
            ExpectDiagnostic([&] { (void)QuantHiF4(input); },
                             {"QuantHiF4 tile shape last dimension must be a positive multiple of 64",
                              "current last dimension: " + std::to_string(lastDimension)});
        }
    }
}

TEST_F(VectorLogValidationTest, QuantHiF4ReportsBothDataTypes)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor wrongInput(DT_FP16, {2, 64});
    Tensor validInput(DT_BF16, {2, 64});
    FUNCTION("QuantHiF4DataTypes", {wrongInput, validInput})
    {
        ExpectDiagnostic([&] { (void)QuantHiF4(wrongInput); },
                         {"QuantHiF4 requires BF16 input and HF4 output", "current input dtype: DT_FP16",
                          "current quant dtype: DT_HF4"});
        ExpectDiagnostic([&] { (void)QuantHiF4(validInput, DT_FP8E4M3); },
                         {"QuantHiF4 requires BF16 input and HF4 output", "current input dtype: DT_BF16",
                          "current quant dtype: DT_FP8E4M3"});
    }
}

TEST_F(VectorLogValidationTest, QuantHiF4ReportsInputFormat)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {1, 1, 1, 1, 16}, "input", TileOpFormat::TILEOP_NC1HWC0);
    FUNCTION("QuantHiF4InputFormat", {input})
    {
        ExpectDiagnostic([&] { (void)QuantHiF4(input); },
                         {"QuantHiF4 requires ND input, current format: TILEOP_NC1HWC0"});
    }
}

TEST_F(VectorLogValidationTest, QuantHiF4ReportsViewLastDimension)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 63});
    FUNCTION("QuantHiF4ViewLastDimension", {input})
    {
        ExpectDiagnostic(
            [&] { (void)QuantHiF4(input); },
            {"QuantHiF4 requires a positive 64-aligned ViewShape last dimension", "current last dimension: 63"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXReportsFp4InputType)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {2, 64});
    FUNCTION("QuantMXFp4InputType", {input})
    {
        ExpectDiagnostic(
            [&] { (void)QuantMX(input, DT_FP4_E2M1); },
            {"QuantMX DT_FP4_E2M1 output only supports DT_FP16 and DT_BF16 input", "current input dtype: DT_FP32"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXReportsUnsupportedInputBeforeFp8Combination)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_INT32, {2, 64});
    FUNCTION("QuantMXUnsupportedInputType", {input})
    {
        // The public entry checks this same allowed input set before the FP8 combination guard.
        ExpectDiagnostic(
            [&] { (void)QuantMX(input, DT_FP8E4M3); },
            {"QuantMX currently only supports DT_FP16, DT_BF16, and DT_FP32 input", "current input dtype: DT_INT32"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXReportsRoundingMode)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP16, {2, 128});
    FUNCTION("QuantMXRoundingMode", {input})
    {
        ExpectDiagnostic(
            [&] { (void)QuantMX(input, DT_FP8E4M3, static_cast<DequantScaleRoundingMode>(2)); },
            {"QuantMX currently only supports ROUND_DOWN (OCP) and ROUND_UP (NV) modes", "current mode: 2"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXReportsInputFormat)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP16, {1, 1, 1, 1, 16}, "input", TileOpFormat::TILEOP_NC1HWC0);
    FUNCTION("QuantMXInputFormat", {input})
    {
        ExpectDiagnostic([&] { (void)QuantMX(input); },
                         {"QuantMX only supports TILEOP_ND input, current format: TILEOP_NC1HWC0"});
    }
}
