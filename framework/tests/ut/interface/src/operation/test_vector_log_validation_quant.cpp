/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "vector_log_validation_common.h"

using namespace npu::tile_fwk;

TEST_F(VectorLogValidationTest, QuantHiF4NormalizedAxis)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 64}, "input");
    FUNCTION("QuantHiF4NormalizedAxis", {input})
    {
        ExpectDiagnostic([&] { (void)QuantHiF4(input, DT_HF4, 0, -2); },
                         {"QuantHiF4 supports the last axis", "current axis: 0", "expected: 1"});
    }
}

TEST_F(VectorLogValidationTest, QuantHiF4ScaleAlgorithm)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 64}, "input");
    FUNCTION("QuantHiF4ScaleAlgorithm", {input})
    {
        ExpectDiagnostic([&] { (void)QuantHiF4(input, DT_HF4, 2, -1); },
                         {"QuantHiF4 scaleAlg must be 0 or 1", "current scaleAlg: 2"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXNonpositiveTileDimension)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {2, 64}, "input");
    FUNCTION("QuantMXNonpositiveTileDimension", {input})
    {
        TileShape::Current().SetVecTile(2, 0);
        ExpectDiagnostic([&] { (void)QuantMX(input); },
                         {"QuantMX tile shape last dim must be positive", "current dim: 0"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXTilingInputCount)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {2, 64}, "input");
    FUNCTION("QuantMXTilingInputCount", {input})
    {
        (void)QuantMX(input);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANT_MX);
        TileShape tile;
        tile.SetVecTile(2, 64);
        // The registered tiler validates operand counts before accessing either operand vector.
        ExpectDiagnostic([&] { ExpandOperationInto(function, tile, root.GetOpcode(), {}, root.GetOOperands(), root); },
                         {"QuantMX expects 1 input tensor, current count: 0"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXTilingOutputCount)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {2, 64}, "input");
    FUNCTION("QuantMXTilingOutputCount", {input})
    {
        (void)QuantMX(input);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANT_MX);
        TileShape tile;
        tile.SetVecTile(2, 64);
        ExpectDiagnostic([&] { ExpandOperationInto(function, tile, root.GetOpcode(), root.GetIOperands(), {}, root); },
                         {"QuantMX expects 4 output tensors, current count: 0"});
    }
}

TEST_F(VectorLogValidationTest, QuantSymmetricSourceOffsetRank)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("QuantSymmetricSourceOffsetRank", {input, scale})
    {
        (void)Quantize(input, scale, DT_INT8, -1, Tensor());
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANTIZE_SYM);
        const auto offset = input.GetStorage()->offset;
        input.GetStorage()->offset.resize(1);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, root.GetOpcode(), root.GetIOperands(), root.GetOOperands(), root);
            },
            {"Source shape size and offset size should be equal", "shape size: 2", "offset size: 1"});
        input.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, QuantSymmetricDestinationOffsetRank)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("QuantSymmetricDestinationOffsetRank", {input, scale})
    {
        auto output = Quantize(input, scale, DT_INT8, -1, Tensor());
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANTIZE_SYM);
        const auto offset = output.GetStorage()->offset;
        output.GetStorage()->offset.resize(1);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, root.GetOpcode(), root.GetIOperands(), root.GetOOperands(), root);
            },
            {"Destination shape size and offset size should be equal", "shape size: 2", "offset size: 1"});
        output.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, QuantAsymmetricSourceOffsetRank)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    Tensor zeroPoints(DT_FP32, {2, 1}, "zero_points");
    FUNCTION("QuantAsymmetricSourceOffsetRank", {input, scale, zeroPoints})
    {
        (void)Quantize(input, scale, DT_UINT8, -1, zeroPoints);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANTIZE_ASYM);
        const auto offset = input.GetStorage()->offset;
        input.GetStorage()->offset.resize(1);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, root.GetOpcode(), root.GetIOperands(), root.GetOOperands(), root);
            },
            {"Source shape size and offset size should be equal", "shape size: 2", "offset size: 1"});
        input.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, QuantAsymmetricDestinationOffsetRank)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    Tensor zeroPoints(DT_FP32, {2, 1}, "zero_points");
    FUNCTION("QuantAsymmetricDestinationOffsetRank", {input, scale, zeroPoints})
    {
        auto output = Quantize(input, scale, DT_UINT8, -1, zeroPoints);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& root = function.Operations(false).back();
        ASSERT_EQ(root.GetOpcode(), Opcode::OP_QUANTIZE_ASYM);
        const auto offset = output.GetStorage()->offset;
        output.GetStorage()->offset.resize(1);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, root.GetOpcode(), root.GetIOperands(), root.GetOOperands(), root);
            },
            {"Destination shape size and offset size should be equal", "shape size: 2", "offset size: 1"});
        output.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, QuantSymmetricOutputType)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("QuantSymmetricOutputType", {input, scale})
    {
        ExpectDiagnostic([&] { (void)Quantize(input, scale, DT_UINT8, -1, Tensor()); },
                         {"Symmetric quantization output type should be INT8", "current type: DT_UINT8"});
    }
}

TEST_F(VectorLogValidationTest, QuantAsymmetricOutputType)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    Tensor zeroPoints(DT_FP32, {2, 1}, "zero_points");
    FUNCTION("QuantAsymmetricOutputType", {input, scale, zeroPoints})
    {
        ExpectDiagnostic([&] { (void)Quantize(input, scale, DT_INT8, -1, zeroPoints); },
                         {"Asymmetric quantization output type should be UINT8", "current type: DT_INT8"});
    }
}

TEST_F(VectorLogValidationTest, QuantZeroPointsShape)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    Tensor zeroPoints(DT_FP32, {2, 2}, "zero_points");
    FUNCTION("QuantZeroPointsShape", {input, scale, zeroPoints})
    {
        ExpectDiagnostic(
            [&] { (void)Quantize(input, scale, DT_UINT8, -1, zeroPoints); },
            {"zero_points shape should be the same as scale", "zero_points shape: [2, 2]", "scale shape: [2, 1]"});
    }
}

TEST_F(VectorLogValidationTest, QuantInputRank)
{
    Tensor input(DT_FP32, {1, 1, 1, 1, 2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("QuantInputRank", {input, scale})
    {
        ExpectDiagnostic([&] { (void)Quantize(input, scale, DT_INT8, -1, Tensor()); },
                         {"The shape.size() only supports 1~5, current rank: 6"});
    }
}

TEST_F(VectorLogValidationTest, QuantUnsupportedInputType)
{
    Tensor input(DT_FP16, {2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("QuantUnsupportedInputType", {input, scale})
    {
        ExpectDiagnostic([&] { (void)Quantize(input, scale, DT_INT8, -1, Tensor()); },
                         {"The input datatype is not supported", "current type: DT_FP16", "supported types: [FP32]"});
    }
}

TEST_F(VectorLogValidationTest, QuantNormalizedAxis)
{
    Tensor input(DT_FP32, {2, 4, 8}, "input");
    Tensor scale(DT_FP32, {2, 4, 1}, "scale");
    FUNCTION("QuantNormalizedAxis", {input, scale})
    {
        ExpectDiagnostic(
            [&] { (void)Quantize(input, scale, DT_INT8, 0, Tensor()); },
            {"Only axis=-1 (per-row) and axis=-2 (per-column) are supported", "current normalized axis: -3"});
    }
}

TEST_F(VectorLogValidationTest, QuantMXNormalizedAxisRange)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_BF16, {2, 64}, "input");
    FUNCTION("QuantMXNormalizedAxisRange", {input})
    {
        ExpectDiagnostic([&] { (void)QuantMX(input, DT_FP8E4M3, DequantScaleRoundingMode::ROUND_DOWN, -3); },
                         {"QuantMX normalized axis is out of range", "Current axis: -1", "expected range: [0, 2)"});
    }
}

TEST_F(VectorLogValidationTest, PadReportsPaddingCount)
{
    Tensor input(DT_FP32, {4, 8}, "input");
    FUNCTION("PadReportsPaddingCount", {input})
    {
        ExpectDiagnostic([&] { (void)Pad(input, {0, 1}, "constant", Element(DT_FP32, 0.0f)); },
                         {"Pad: only the last 2 axes support padding", "expected 4 padding values, current count: 2"});
    }
}
