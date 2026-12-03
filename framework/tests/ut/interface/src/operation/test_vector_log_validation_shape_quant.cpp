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

// The invalid enum reaches a throwing CHECK that is not annotated noreturn.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#include "interface/operation/vector/tensor_transformation.h"
namespace npu::tile_fwk {
template Opcode GetCastOpName<static_cast<CastOpType>(99)>();
}
#pragma GCC diagnostic pop

namespace npu::tile_fwk {
void ValidatePermutation(const std::vector<int>& perm, int shapeSize);
void TiledExpand(Function& function, const TileShape& tileShape, const LogicalTensorPtr& operand,
                 const LogicalTensorPtr& result, const std::vector<SymbolicScalar>& validShape);
LogicalTensorPtr TensorTransData(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, TileOpFormat, int);
void TransDataTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&, const Operation&);
} // namespace npu::tile_fwk

using namespace npu::tile_fwk;

TEST_F(VectorLogValidationTest, ShapeConcatNonAxisDimension)
{
    Tensor first(DT_FP32, {2, 8}, "first");
    Tensor second(DT_FP32, {3, 4}, "second");
    FUNCTION("ShapeConcatNonAxisDimension", {first, second})
    {
        ExpectDiagnostic([&] { (void)Cat({first, second}, 0); },
                         {"except at axis 0", "dimension 1", "expected 8, but got 4"});
    }
}

TEST_F(VectorLogValidationTest, ShapeDequantizeInputRank)
{
    Tensor input(DT_INT8, {1, 1, 1, 1, 2, 8}, "input");
    Tensor scale(DT_FP32, {2, 1}, "scale");
    FUNCTION("ShapeDequantizeInputRank", {input, scale})
    {
        ExpectDiagnostic([&] { (void)Dequantize(input, scale, DT_FP32, -1, Tensor()); },
                         {"The shape.size() only supports 1~5, but got 6"});
    }
}

TEST_F(VectorLogValidationTest, ShapeExpandGraphType)
{
    Tensor input(DT_FP32, {1, 8}, "input");
    Tensor output(DT_FP32, {2, 8}, "output");
    FUNCTION("ShapeExpandGraphType", {input}, {output})
    {
        auto& function = *Program::GetInstance().GetCurrentFunction();
        const auto graphType = function.GetGraphType();
        function.SetGraphType(GraphType::TENSOR_GRAPH);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic([&] { npu::tile_fwk::Expand(function, tile, input.GetStorage(), {}, output.GetStorage()); },
                         {"graph type must be TILE_GRAPH, but got TENSOR_GRAPH"});
        function.SetGraphType(graphType);
    }
}

TEST_F(VectorLogValidationTest, ShapeExpandValidShapeGraphType)
{
    Tensor input(DT_FP32, {1, 8}, "input");
    Tensor output(DT_FP32, {2, 8}, "output");
    FUNCTION("ShapeExpandValidShapeGraphType", {input}, {output})
    {
        auto& function = *Program::GetInstance().GetCurrentFunction();
        const auto graphType = function.GetGraphType();
        function.SetGraphType(GraphType::TENSOR_GRAPH);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic(
            [&] { ExpandWithResultValidShape(function, tile, input.GetStorage(), output.GetStorage(), {2, 8}); },
            {"graph type must be TILE_GRAPH, but got TENSOR_GRAPH"});
        function.SetGraphType(graphType);
    }
}

TEST_F(VectorLogValidationTest, ShapeExpandTilingGraphType)
{
    Tensor input(DT_FP32, {1, 8}, "input");
    Tensor output(DT_FP32, {2, 8}, "output");
    FUNCTION("ShapeExpandTilingGraphType", {input}, {output})
    {
        auto& function = *Program::GetInstance().GetCurrentFunction();
        const auto graphType = function.GetGraphType();
        function.SetGraphType(GraphType::TENSOR_GRAPH);
        TileShape tile;
        tile.SetVecTile(2, 8);
        ExpectDiagnostic([&] { TiledExpand(function, tile, input.GetStorage(), output.GetStorage(), {2, 8}); },
                         {"graph type must be TILE_GRAPH, but got TENSOR_GRAPH"});
        function.SetGraphType(graphType);
    }
}

TEST_F(VectorLogValidationTest, ShapeExpandOutputRank)
{
    Tensor input(DT_FP32, {1, 8}, "input");
    FUNCTION("ShapeExpandOutputRank", {input})
    {
        ExpectDiagnostic([&] { (void)npu::tile_fwk::Expand(input, {2, 2, 8}); },
                         {"The shape size of self and dst should be equal", "self size: 2", "dst size: 3"});
    }
}

TEST_F(VectorLogValidationTest, ShapePermuteInputRank)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    FUNCTION("ShapePermuteInputRank", {input})
    {
        ExpectDiagnostic([&] { (void)Permute(input, {0}); }, {"Permute input validation", "Expected: 2, Got: 1"});
    }
}

TEST_F(VectorLogValidationTest, ShapePermuteNormalizedRank)
{
    // The entry point rejects this rank first, so invoke the shared validator directly.
    ExpectDiagnostic([] { ValidatePermutation({0}, 2); },
                     {"Permute normalized permutation validation", "Expected: 2, Got: 1"});
}

TEST_F(VectorLogValidationTest, RangeIntegerZeroStep)
{
    FUNCTION("RangeIntegerZeroStep")
    {
        ExpectDiagnostic([] { (void)Range(Element(DT_INT32, 0), Element(DT_INT32, 4), Element(DT_INT32, 0)); },
                         {"Range integer stepValue must not be 0, but got 0"});
    }
}

TEST_F(VectorLogValidationTest, RangeFloatingNearZeroStep)
{
    FUNCTION("RangeFloatingNearZeroStep")
    {
        ExpectDiagnostic([] { (void)Range(Element(DT_FP32, 0.0), Element(DT_FP32, 1.0), Element(DT_FP32, 5e-13)); },
                         {"Range floating-point abs(stepValue) must exceed 1E-12", "stepValue: 5E-13"});
    }
}

TEST_F(VectorLogValidationTest, RangeInt64UnsupportedArchitecture)
{
    FUNCTION("RangeInt64UnsupportedArchitecture")
    {
        ExpectDiagnostic(
            [] { (void)Range(Element(DT_INT64, 0), Element(DT_INT64, int64_t{2147483648}), Element(DT_INT64, 1)); },
            {"DT_INT64 is only supported on DAV_3510 and DAV_9201", "current architecture: DAV_2201"});
    }
}

TEST_F(VectorLogValidationTest, ShapeUnknownCastOperationType)
{
    ExpectDiagnostic([] { (void)GetCastOpName<static_cast<CastOpType>(99)>(); }, {"Unknown cast op type: 99"});
}

TEST_F(VectorLogValidationTest, ShapeTransposeFirstNormalizedAxis)
{
    Tensor input(DT_FP32, {2, 32}, "input");
    FUNCTION("ShapeTransposeFirstNormalizedAxis", {input})
    {
        ExpectDiagnostic([&] { (void)Transpose(input, {-3, 1}); },
                         {"Transpose normalized perm[0]=-1", "expected range [0, 2)"});
    }
}

TEST_F(VectorLogValidationTest, ShapeTransposeSecondNormalizedAxis)
{
    Tensor input(DT_FP32, {2, 32}, "input");
    FUNCTION("ShapeTransposeSecondNormalizedAxis", {input})
    {
        ExpectDiagnostic([&] { (void)Transpose(input, {0, 2}); },
                         {"Transpose normalized perm[1]=2", "expected range [0, 2)"});
    }
}

TEST_F(VectorLogValidationTest, UniformUnsupportedRounds)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    FUNCTION("UniformUnsupportedRounds")
    {
        ExpectDiagnostic(
            [] {
                (void)Uniform(Element(DT_UINT64, 1), SymbolicScalar(0), Element(DT_UINT64, 0), {16},
                              Element(DT_UINT16, 8), DT_FP32);
            },
            {"Uniform: rounds must be 7 or 10, but got 8"});
    }
}

TEST_F(VectorLogValidationTest, ShapeWhereTensorTensorOffsetRank)
{
    Tensor condition(DT_BOOL, {2, 8}, "condition");
    Tensor input(DT_FP32, {2, 8}, "input");
    Tensor other(DT_FP32, {2, 8}, "other");
    FUNCTION("ShapeWhereTensorTensorOffsetRank", {condition, input, other})
    {
        const auto offset = input.GetStorage()->offset;
        input.GetStorage()->offset.resize(1);
        ExpectDiagnostic([&] { (void)Where(condition, input, other); },
                         {"Where tensor/tensor input shape rank 2 must equal offset rank 1"});
        input.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, ShapeWhereTensorScalarOffsetRank)
{
    Tensor condition(DT_BOOL, {2, 8}, "condition");
    Tensor input(DT_FP32, {2, 8}, "input");
    FUNCTION("ShapeWhereTensorScalarOffsetRank", {condition, input})
    {
        const auto offset = input.GetStorage()->offset;
        input.GetStorage()->offset.resize(1);
        ExpectDiagnostic([&] { (void)Where(condition, input, Element(DT_FP32, 0.0f)); },
                         {"Where tensor/scalar input shape rank 2 must equal offset rank 1"});
        input.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, WherePackedMaskReportsElementCount)
{
    Tensor condition(DT_UINT8, {2, 1}, "condition");
    Tensor input(DT_FP32, {2, 4}, "input");
    Tensor other(DT_FP32, {2, 8}, "other");
    FUNCTION("WherePackedMaskReportsElementCount", {condition, input, other})
    {
        ExpectDiagnostic([&] { (void)Where(condition, input, other); },
                         {"input last dimension must be 1 or a multiple of 8 elements", "but got 4"});
    }
}

TEST_F(VectorLogValidationTest, TransDataReportsUnsupportedTargetFormat)
{
    Tensor input(DT_FP16, {1, 2, 4, 8}, "input");
    FUNCTION("TransDataReportsUnsupportedTargetFormat", {input})
    {
        ExpectDiagnostic([&] { (void)TransData(input, TileOpFormat::TILEOP_NZ, {1, 2, 4, 8}, {}); },
                         {"TransData target format must be", "but got TILEOP_NZ"});
    }
}

TEST_F(VectorLogValidationTest, TransDataGraphReportsUnsupportedTargetFormat)
{
    Function function(Program::GetInstance(), "TransDataGraphFormatDiagnostic", "TransDataGraphFormatDiagnostic",
                      nullptr);
    auto input = std::make_shared<LogicalTensor>(function, DT_FP16, Shape{1, 2, 4, 8});
    auto output = std::make_shared<LogicalTensor>(function, DT_FP16, Shape{1, 2, 4, 8});
    // The public entry point rejects NZ first; exercise the graph constructor's defensive check directly.
    ExpectDiagnostic([&] { (void)TensorTransData(function, input, output, TileOpFormat::TILEOP_NZ, 1); },
                     {"TransData graph construction supports ND, NC1HWC0, FRACTAL_Z, NDC1HWC0 or FRACTAL_Z_3D",
                      "but got format TILEOP_NZ (1)"});
}

TEST_F(VectorLogValidationTest, TransDataTilingReportsUnsupportedOpcode)
{
    Function function(Program::GetInstance(), "TransDataTilingOpcodeDiagnostic", "TransDataTilingOpcodeDiagnostic",
                      nullptr);
    auto input = std::make_shared<LogicalTensor>(function, DT_FP16, Shape{2, 8});
    auto output = std::make_shared<LogicalTensor>(function, DT_FP16, Shape{2, 8});
    auto& operation = function.AddOperation(Opcode::OP_ADD, {input, input}, {output});
    operation.SetAttribute(OpAttributeKey::transDataOffset, std::vector<SymbolicScalar>{});
    operation.SetAttribute(OP_ATTR_PREFIX + "group", 1);
    ExpectDiagnostic(
        [&] { TransDataTileFunc(function, TileShape(), {input, input}, {output}, operation); },
        {"TransData tiling has no handler for opcode ADD (", std::to_string(static_cast<int>(Opcode::OP_ADD)) + ")"});
}
