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
#include "interface/operation/operation_impl.h"
#include "interface/program/tilefwk_program.h"

using namespace npu::tile_fwk;

namespace npu::tile_fwk {
LogicalTensorPtr transDataPadNC1HWC0(Function&, const LogicalTensorPtr&, int64_t);
LogicalTensorPtr transDataPadNDC1HWC0(Function&, const LogicalTensorPtr&, int64_t);
LogicalTensorPtr transDataPadFractalZLegacy(Function&, const LogicalTensorPtr&, int64_t);
LogicalTensorPtr transDataPadFractalZ3DLegacy(Function&, const LogicalTensorPtr&, int64_t);
LogicalTensorPtr transDataPadFractalZ(Function&, const LogicalTensorPtr&, std::vector<SymbolicScalar>&, int64_t);
LogicalTensorPtr transDataPadFractalZ3D(Function&, const LogicalTensorPtr&, std::vector<SymbolicScalar>&, int64_t);
LogicalTensorPtr TransDataNCHW2NC1HWC0(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataNCHW2Fractal_ZLegacy(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataNCHW2Fractal_Z(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataNCDHW2NDC1HWC0(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataFRACTAL_Z_3DLegacy(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataFRACTAL_Z_3D(Function&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataNDC1HWC02NCDHW(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataNC1HWC02NCHW(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataFractalZ2NCHW(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
LogicalTensorPtr TransDataFractalZ3D2NCDHW(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
void TransDataTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&, const Operation&);
} // namespace npu::tile_fwk

namespace {
LogicalTensorPtr MakeFollowupTensor(Function& function, const Shape& shape)
{
    return std::make_shared<LogicalTensor>(function, DT_FP16, shape, SymbolicScalar::FromConcrete(shape));
}
} // namespace

// Independent of the earlier vector-log test fixture, so this file can be backported on its own.
class VectorLogFollowupQuantTest : public testing::Test {
protected:
    void SetUp() override
    {
        originalArch_ = Platform::Instance().GetSoc().GetNPUArch();
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_TENSOR_GRAPH);
        Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_2201);
        TileShape::Current().Reset();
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

private:
    NPUArch originalArch_ = NPUArch::DAV_UNKNOWN;
};

TEST_F(VectorLogFollowupQuantTest, HiF4ReportsTileAndInputRanks)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 64}, "input");
    FUNCTION("HiF4TileRankFollowup", {input})
    {
        TileShape::Current().SetVecTile(64);
        ExpectDiagnostic([&] { (void)QuantHiF4(input); },
                         {"QuantHiF4 tile shape rank must match input rank", "tile rank: 1, input rank: 2"});
    }
}

TEST_F(VectorLogFollowupQuantTest, HiF4ReportsInputAndOutputCounts)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {2, 64}, "input");
    FUNCTION("HiF4OperandCountsFollowup", {input})
    {
        (void)QuantHiF4(input);
        auto& function = *Program::GetInstance().GetCurrentFunction();
        auto& operation = function.Operations(false).back();
        ASSERT_EQ(operation.GetOpcode(), Opcode::OP_QUANT_HIF4);
        TileShape tile;
        tile.SetVecTile(2, 64);
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), {}, operation.GetOOperands(), operation);
            },
            {"QuantHiF4 expects one input and three outputs", "current inputs: 0, current outputs: 3"});
        ExpectDiagnostic(
            [&] {
                ExpandOperationInto(function, tile, operation.GetOpcode(), operation.GetIOperands(), {}, operation);
            },
            {"QuantHiF4 expects one input and three outputs", "current inputs: 1, current outputs: 0"});
    }
}

TEST_F(VectorLogFollowupQuantTest, HiF4ReportsUnsupportedInputRank)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_9201);
    Tensor input(DT_BF16, {1, 1, 1, 1, 64}, "input");
    FUNCTION("HiF4InputRankFollowup", {input})
    {
        ExpectDiagnostic([&] { (void)QuantHiF4(input); }, {"QuantHiF4 supports 1D to 4D input, current rank: 5"});
    }
}

TEST_F(VectorLogFollowupQuantTest, MXReportsUnsupportedInputRank)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {1, 1, 1, 1, 64}, "input");
    FUNCTION("MXInputRankFollowup", {input})
    {
        ExpectDiagnostic([&] { (void)QuantMX(input); }, {"QuantMX only supports 1D to 4D input, current rank: 5"});
    }
}

TEST_F(VectorLogFollowupQuantTest, MXReportsTileRankBeforePerformanceRankGuard)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {2, 64}, "input");
    FUNCTION("MXTileRankFollowup", {input})
    {
        TileShape::Current().SetVecTile(64);
        for (bool performanceMode : {false, true}) {
            SCOPED_TRACE(performanceMode);
            ExpectDiagnostic(
                [&] { (void)QuantMX(input, DT_FP8E4M3, DequantScaleRoundingMode::ROUND_DOWN, -1, performanceMode); },
                {"QuantMX tile shape rank must match input rank", "tile rank: 1, input rank: 2"});
        }
    }
}

TEST_F(VectorLogFollowupQuantTest, MXReportsBothNonpositiveDnTileDimensions)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor input(DT_FP32, {64, 64}, "input");
    FUNCTION("MXDnTileDimensionsFollowup", {input})
    {
        TileShape::Current().SetVecTile(0, 64);
        ExpectDiagnostic([&] { (void)QuantMX(input, DT_FP8E4M3, DequantScaleRoundingMode::ROUND_DOWN, -2, false); },
                         {"QuantMX axis=-2 tile shape second-last dim must be positive, current dim: 0"});
        TileShape::Current().SetVecTile(64, 0);
        ExpectDiagnostic([&] { (void)QuantMX(input, DT_FP8E4M3, DequantScaleRoundingMode::ROUND_DOWN, -2, false); },
                         {"QuantMX axis=-2 tile shape last dim must be positive, current dim: 0"});
    }
}

TEST_F(VectorLogFollowupQuantTest, TransDataPaddingReportsC0)
{
    Function function(Program::GetInstance(), "TransDataPaddingFollowup", "TransDataPaddingFollowup", nullptr);
    auto input4D = MakeFollowupTensor(function, {16, 16, 1, 1});
    auto input5D = MakeFollowupTensor(function, {16, 16, 1, 1, 1});
    auto merged = MakeFollowupTensor(function, {16, 16});
    // Merged-layout helpers read D/H/W before checking C0; keep those dimensions valid and nonzero.
    std::vector<SymbolicScalar> tileParams(15, SymbolicScalar(1));
    for (int64_t c0 : {0, -2}) {
        const std::string value = "C0 must be positive, current C0: " + std::to_string(c0);
        ExpectDiagnostic([&] { (void)transDataPadNC1HWC0(function, input4D, c0); }, {value});
        ExpectDiagnostic([&] { (void)transDataPadNDC1HWC0(function, input5D, c0); }, {value});
        ExpectDiagnostic([&] { (void)transDataPadFractalZLegacy(function, input4D, c0); }, {value});
        ExpectDiagnostic([&] { (void)transDataPadFractalZ3DLegacy(function, input5D, c0); }, {value});
        ExpectDiagnostic([&] { (void)transDataPadFractalZ(function, merged, tileParams, c0); }, {value});
        ExpectDiagnostic([&] { (void)transDataPadFractalZ3D(function, merged, tileParams, c0); }, {value});
    }
}

TEST_F(VectorLogFollowupQuantTest, TransDataForwardReportsGroup)
{
    using Convert = LogicalTensorPtr (*)(Function&, const LogicalTensorPtr&, int);
    struct Conversion {
        const char* name;
        Convert convert;
        Shape shape;
    };
    const Conversion conversions[] = {
        {"TransDataNCHW2NC1HWC0", TransDataNCHW2NC1HWC0, {16, 16, 1, 1}},
        {"TransDataNCHW2Fractal_ZLegacy", TransDataNCHW2Fractal_ZLegacy, {16, 16, 1, 1}},
        {"TransDataNCHW2Fractal_Z", TransDataNCHW2Fractal_Z, {16, 16, 1, 1}},
        {"TransDataNCDHW2NDC1HWC0", TransDataNCDHW2NDC1HWC0, {16, 16, 1, 1, 1}},
        {"TransDataFRACTAL_Z_3DLegacy", TransDataFRACTAL_Z_3DLegacy, {16, 16, 1, 1, 1}},
        {"TransDataFRACTAL_Z_3D", TransDataFRACTAL_Z_3D, {16, 16, 1, 1, 1}},
    };
    for (const auto& conversion : conversions) {
        SCOPED_TRACE(conversion.name);
        Function function(Program::GetInstance(), "TransDataGroupFollowup", "TransDataGroupFollowup", nullptr);
        auto input = MakeFollowupTensor(function, conversion.shape);
        for (int group : {0, -2}) {
            ExpectDiagnostic([&] { (void)conversion.convert(function, input, group); },
                             {"group must be positive, current group: " + std::to_string(group)});
        }
    }
}

TEST_F(VectorLogFollowupQuantTest, TransDataReverseReportsGroup)
{
    using Convert = LogicalTensorPtr (*)(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
    struct Conversion {
        const char* name;
        Convert convert;
        Shape inputShape;
        Shape outputShape;
    };
    const Conversion conversions[] = {
        {"TransDataNDC1HWC02NCDHW", TransDataNDC1HWC02NCDHW, {1, 1, 1, 1, 1, 16}, {1, 16, 1, 1, 1}},
        {"TransDataNC1HWC02NCHW", TransDataNC1HWC02NCHW, {1, 1, 1, 1, 16}, {1, 16, 1, 1}},
        {"TransDataFractalZ2NCHW", TransDataFractalZ2NCHW, {1, 1, 16, 16}, {16, 16, 1, 1}},
        {"TransDataFractalZ3D2NCDHW", TransDataFractalZ3D2NCDHW, {1, 1, 16, 16}, {16, 16, 1, 1, 1}},
    };
    for (const auto& conversion : conversions) {
        SCOPED_TRACE(conversion.name);
        Function function(Program::GetInstance(), "TransDataReverseGroup", "TransDataReverseGroup", nullptr);
        auto input = MakeFollowupTensor(function, conversion.inputShape);
        auto output = MakeFollowupTensor(function, conversion.outputShape);
        for (int group : {0, -2}) {
            ExpectDiagnostic([&] { (void)conversion.convert(function, input, output, group); },
                             {"group must be positive, current group: " + std::to_string(group)});
        }
    }
}

TEST_F(VectorLogFollowupQuantTest, TransDataForwardReportsChannelTileAndAlignment)
{
    using Convert = LogicalTensorPtr (*)(Function&, const LogicalTensorPtr&, int);
    struct Conversion {
        const char* name;
        Convert convert;
        Shape shape;
        Shape tile;
    };
    const Conversion conversions[] = {
        {"TransDataNCHW2NC1HWC0", TransDataNCHW2NC1HWC0, {16, 16, 1, 1}, {16, 15, 1, 1}},
        {"TransDataNCDHW2NDC1HWC0", TransDataNCDHW2NDC1HWC0, {1, 16, 1, 1, 1}, {1, 15, 1, 1, 1}},
        {"TransDataNCHW2Fractal_Z", TransDataNCHW2Fractal_Z, {16, 16, 1, 1}, {16, 15, 1, 1}},
        {"TransDataFRACTAL_Z_3D", TransDataFRACTAL_Z_3D, {16, 16, 1, 1, 1}, {16, 15, 1, 1, 1}},
    };
    for (const auto& conversion : conversions) {
        SCOPED_TRACE(conversion.name);
        Function function(Program::GetInstance(), "TransDataChannelTile", "TransDataChannelTile", nullptr);
        auto input = MakeFollowupTensor(function, conversion.shape);
        TileShape::Current().SetVecTile(conversion.tile);
        ExpectDiagnostic([&] { (void)conversion.convert(function, input, 1); },
                         {"tile C must be a multiple of C0=16, current tile C: 15"});
    }
}

TEST_F(VectorLogFollowupQuantTest, TransDataLegacyReportsBatchTileAndAlignment)
{
    Function function(Program::GetInstance(), "TransDataLegacyBatchTile", "TransDataLegacyBatchTile", nullptr);
    auto input4D = MakeFollowupTensor(function, {16, 16, 1, 1});
    TileShape::Current().SetVecTile(15, 16, 1, 1);
    ExpectDiagnostic([&] { (void)TransDataNCHW2Fractal_ZLegacy(function, input4D, 1); },
                     {"tile N must be a multiple of N0=16, current tile N: 15"});
    auto input5D = MakeFollowupTensor(function, {16, 16, 1, 1, 1});
    TileShape::Current().SetVecTile(15, 16, 1, 1, 1);
    ExpectDiagnostic([&] { (void)TransDataFRACTAL_Z_3DLegacy(function, input5D, 1); },
                     {"tile N must be a multiple of N0=16, current tile N: 15"});
}

TEST_F(VectorLogFollowupQuantTest, TransDataLegacy3DReportsChannelTile)
{
    Function function(Program::GetInstance(), "TransDataLegacyChannelTile", "TransDataLegacyChannelTile", nullptr);
    auto input = MakeFollowupTensor(function, {16, 16, 1, 1, 1});
    TileShape::Current().SetVecTile(16, 15, 1, 1, 1);
    ExpectDiagnostic([&] { (void)TransDataFRACTAL_Z_3DLegacy(function, input, 1); },
                     {"tile C must equal C0=16, current tile C: 15"});
}

TEST_F(VectorLogFollowupQuantTest, TransDataReverseReportsChannelBlockTiles)
{
    Function function(Program::GetInstance(), "TransDataReverseChannelTile", "TransDataReverseChannelTile", nullptr);
    auto input6D = MakeFollowupTensor(function, {1, 1, 1, 1, 1, 16});
    auto output5D = MakeFollowupTensor(function, {1, 16, 1, 1, 1});
    TileShape::Current().SetVecTile(1, 1, 1, 1, 1, 15);
    ExpectDiagnostic([&] { (void)TransDataNDC1HWC02NCDHW(function, input6D, output5D, 1); },
                     {"tile c0 must equal C0=16, current tile c0: 15"});
    auto input5D = MakeFollowupTensor(function, {1, 1, 1, 1, 16});
    auto output4D = MakeFollowupTensor(function, {1, 16, 1, 1});
    TileShape::Current().SetVecTile(1, 1, 1, 1, 15);
    ExpectDiagnostic([&] { (void)TransDataNC1HWC02NCHW(function, input5D, output4D, 1); },
                     {"tile c0 must equal C0=16, current tile c0: 15"});
    auto fractalInput = MakeFollowupTensor(function, {1, 1, 16, 16});
    auto fractalOutput4D = MakeFollowupTensor(function, {16, 16, 1, 1});
    auto fractalOutput5D = MakeFollowupTensor(function, {16, 16, 1, 1, 1});
    TileShape::Current().SetVecTile(1, 1, 16, 15);
    ExpectDiagnostic([&] { (void)TransDataFractalZ2NCHW(function, fractalInput, fractalOutput4D, 1); },
                     {"tile c0 must equal C0=16, current tile c0: 15"});
    ExpectDiagnostic([&] { (void)TransDataFractalZ3D2NCDHW(function, fractalInput, fractalOutput5D, 1); },
                     {"tile c0 must equal C0=16, current tile c0: 15"});
}

TEST_F(VectorLogFollowupQuantTest, TransDataReverseReportsBatchBlockTiles)
{
    Function function(Program::GetInstance(), "TransDataReverseBatchTile", "TransDataReverseBatchTile", nullptr);
    auto input = MakeFollowupTensor(function, {1, 1, 16, 16});
    auto output = MakeFollowupTensor(function, {16, 16, 1, 1, 1});
    TileShape::Current().SetVecTile(1, 1, 15, 16);
    ExpectDiagnostic([&] { (void)TransDataFractalZ3D2NCDHW(function, input, output, 1); },
                     {"tile n0 must equal N0=16, current tile n0: 15"});
    auto output4D = MakeFollowupTensor(function, {16, 16, 1, 1});
    ExpectDiagnostic([&] { (void)TransDataFractalZ2NCHW(function, input, output4D, 1); },
                     {"tile n0 must equal N0=16, current tile n0: 15"});
}

TEST_F(VectorLogFollowupQuantTest, TransDataTilingReportsBothNzDimensions)
{
    for (bool is3D : {false, true}) {
        SCOPED_TRACE(is3D);
        for (const Shape& shape : {Shape{1, 1, 8, 16}, Shape{1, 1, 16, 7}}) {
            Function function(Program::GetInstance(), "TransDataNzDimensions", "TransDataNzDimensions", nullptr);
            auto input = MakeFollowupTensor(function, shape);
            auto output = MakeFollowupTensor(function, is3D ? Shape{16, 16, 1, 1, 1} : Shape{16, 16, 1, 1});
            auto& operation = function.AddOperation(is3D ? Opcode::OP_FractalZ3D2NCDHW : Opcode::OP_FractalZ2NCHW,
                                                    {input}, {output});
            operation.SetAttribute(OpAttributeKey::transDataOffset, std::vector<SymbolicScalar>(15, SymbolicScalar(0)));
            operation.SetAttribute(OP_ATTR_PREFIX + "group", 1);
            TileShape tile;
            tile.SetVecTile(shape);
            ExpectDiagnostic([&] { TransDataTileFunc(function, tile, {input}, {output}, operation); },
                             {"NZ input dimensions 2 and 3 must equal N0=16 and C0=16",
                              "actual: " + std::to_string(shape[2]) + " and " + std::to_string(shape[3])});
        }
    }
}
