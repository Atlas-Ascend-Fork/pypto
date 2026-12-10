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
#include "interface/operation/vector/binary.h"
#include "interface/operation/vector/unary.h"
namespace npu::tile_fwk {
template Opcode GetUnaryOpNameCode<static_cast<UnaryOpType>(99)>();
template Opcode GetBinaryOpNameCode<static_cast<BinaryOpType>(99), true, false>();
template Opcode GetBinaryOpNameCode<static_cast<BinaryOpType>(99), false, true>();
template Opcode GetBinaryOpNameCode<static_cast<BinaryOpType>(99), false, false>();
} // namespace npu::tile_fwk
#pragma GCC diagnostic pop

using namespace npu::tile_fwk;

namespace npu::tile_fwk {
void CheckOperandsValid(const LogicalTensorPtr&, const LogicalTensorPtr&);
void CastOperationTileFunc(Function&, const TileShape&, const std::vector<LogicalTensorPtr>&,
                           const std::vector<LogicalTensorPtr>&, const Operation&);
LogicalTensorPtr TensorCompareOperation(Function&, const Tensor&, const Tensor&, OpType, OutType);
LogicalTensorPtr TensorCompareOperationScalar(Function&, const Tensor&, const Element&, OpType, OutType);
void CumSumOperationTileFunc(Function&, const TileShape&, const std::vector<LogicalTensorPtr>&,
                             const std::vector<LogicalTensorPtr>&, const Operation&);
void TiledExp2(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledExpm1(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledLog1pOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledPReLUOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&,
                         const LogicalTensorPtr&);
void PReLUOperationOperandCheck(const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledReduceSingle(Function&, const TileShape&, const std::string&, const LogicalTensorPtr&,
                       const LogicalTensorPtr&, int);
void TensorReduceSingle(Function&, const std::string&, const Tensor&, Tensor&, int, bool);
void TiledReduceExpand(Function&, const TileShape&, const std::string&, const LogicalTensorPtr&,
                       const LogicalTensorPtr&);
void TensorReduceExpand(Function&, const std::string&, const Tensor&, const Tensor&);
void TiledReduceExpandNew(Function&, const TileShape&, const std::string&, const LogicalTensorPtr&,
                          const LogicalTensorPtr&);
void TiledRound(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&, const int&);
void TiledTanhOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledSignOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
void TiledSignbitOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&);
Tensor RealRange(Element&, Element&, Element&);
} // namespace npu::tile_fwk

namespace {
LogicalTensorPtr MakeMathTensor(Function& function, const Shape& shape, DataType dtype = DT_FP32)
{
    return std::make_shared<LogicalTensor>(function, dtype, shape);
}
} // namespace

TEST_F(VectorLogValidationTest, CastReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "CastOffsetDiagnostic", "CastOffsetDiagnostic", nullptr);
    auto storage = MakeMathTensor(function, {4, 8});
    storage->offset = {0};
    Tensor input(storage);
    ExpectDiagnostic([&] { (void)Cast(input, DT_FP16); },
                     {"The shape size of self and offset should be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, CastFp4ReportsTileAndInputRanks)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Function function(Program::GetInstance(), "CastTileRankDiagnostic", "CastTileRankDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}, DT_BF16));
    TileShape::Current().SetVecTile(8);
    ExpectDiagnostic([&] { (void)Cast(input, DT_FP4_E2M1); },
                     {"CAST tile shape rank must equal input tensor rank", "tile rank: 1, input rank: 2"});
}

TEST_F(VectorLogValidationTest, CastReportsInputOperandCount)
{
    Function function(Program::GetInstance(), "CastOperandDiagnostic", "CastOperandDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {8}, DT_FP16);
    auto& operation = function.AddOperation(Opcode::OP_CAST, {input}, {output});
    ExpectDiagnostic([&] { CastOperationTileFunc(function, TileShape(), {}, {output}, operation); },
                     {"The input operand size should be 1, but got 0"});
}

TEST_F(VectorLogValidationTest, CompareTensorBitModeReportsLastDimension)
{
    Function function(Program::GetInstance(), "CompareTensorDiagnostic", "CompareTensorDiagnostic", nullptr);
    Tensor lhs(MakeMathTensor(function, {4, 7}));
    Tensor rhs(MakeMathTensor(function, {4, 7}));
    ExpectDiagnostic([&] { (void)TensorCompareOperation(function, lhs, rhs, OpType::EQ, OutType::BIT); },
                     {"Tensor comparison: Last dimension must be divisible by 8 in BIT mode, but got 7"});
}

TEST_F(VectorLogValidationTest, CompareScalarBitModeReportsLastDimension)
{
    Function function(Program::GetInstance(), "CompareScalarDiagnostic", "CompareScalarDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 9}));
    ExpectDiagnostic(
        [&] { (void)TensorCompareOperationScalar(function, input, Element(DT_FP32, 0.0f), OpType::EQ, OutType::BIT); },
        {"Scalar comparison: Last dimension must be divisible by 8 in BIT mode, but got 9"});
}

TEST_F(VectorLogValidationTest, CumulativeReportsOutOfRangeAxis)
{
    Tensor input(DT_FP32, {2, 8}, "input");
    FUNCTION("CumulativeInvalidAxis", {input})
    {
        ExpectDiagnostic([&] { (void)CumSum(input, -3); },
                         {"Axis -3 normalizes to -1 for input rank 2", "expected normalized axis in [0, 2)"});
        ExpectDiagnostic([&] { (void)CumProd(input, 2); },
                         {"Axis 2 normalizes to 2 for input rank 2", "expected normalized axis in [0, 2)"});
    }
}

TEST_F(VectorLogValidationTest, MathCumulativeTilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "CumulativeRankDiagnostic", "CumulativeRankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {1, 1, 1, 1, 8});
    auto output = MakeMathTensor(function, {1, 1, 1, 1, 8});
    auto& operation = function.AddOperation(Opcode::OP_CUM_SUM, {input}, {output});
    operation.SetAttribute(OP_ATTR_PREFIX + "axis", 0);
    operation.SetAttribute(OP_ATTR_PREFIX + "flag", true);
    ExpectDiagnostic([&] { CumSumOperationTileFunc(function, TileShape(), {input}, {output}, operation); },
                     {"CumSum/CumProd tiling supports rank 1-4, but got 5"});
}

TEST_F(VectorLogValidationTest, MathExp2TilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "Exp2RankDiagnostic", "Exp2RankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {1, 1, 1, 1, 8});
    auto output = MakeMathTensor(function, {1, 1, 1, 1, 8});
    TileShape tile;
    tile.GetVecTile().tile = {1, 1, 1, 1, 8};
    ExpectDiagnostic([&] { TiledExp2(function, tile, input, output); },
                     {"Length of tile shape only supports 1~4, but got 5"});
}

TEST_F(VectorLogValidationTest, MathExp2ReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "Exp2OffsetDiagnostic", "Exp2OffsetDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 8});
    input->offset = {0};
    ExpectDiagnostic([&] { TiledExp2(function, TileShape(), input, output); },
                     {"The shape size of operand and offset must be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, MathExpm1TilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "Expm1RankDiagnostic", "Expm1RankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {1, 1, 1, 1, 8});
    auto output = MakeMathTensor(function, {1, 1, 1, 1, 8});
    TileShape tile;
    tile.GetVecTile().tile = {1, 1, 1, 1, 8};
    ExpectDiagnostic([&] { TiledExpm1(function, tile, input, output); },
                     {"Length of tile shape only supports 1~4, but got 5"});
}

TEST_F(VectorLogValidationTest, MathExpm1ReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "Expm1OffsetDiagnostic", "Expm1OffsetDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 8});
    input->offset = {0};
    ExpectDiagnostic([&] { TiledExpm1(function, TileShape(), input, output); },
                     {"The shape size of operand and offset must be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, MathLog1pReportsUnsupportedTileRank)
{
    Function function(Program::GetInstance(), "Log1pRankDiagnostic", "Log1pRankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {8});
    TileShape tile;
    tile.GetVecTile().tile = {8, 1, 1, 1, 1};
    ExpectDiagnostic([&] { TiledLog1pOperation(function, tile, input, output); },
                     {"Length of tile shape only supports 1~4, current length: 5"});
}

TEST_F(VectorLogValidationTest, MathPreluReportsInputShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "PreluInputDiagnostic", "PreluInputDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto weight = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {4, 8});
    input->offset = {0};
    ExpectDiagnostic([&] { TiledPReLUOperation(function, TileShape(), input, weight, output); },
                     {"The shape size of input and offset must be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, MathPreluReportsWeightShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "PreluWeightDiagnostic", "PreluWeightDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto weight = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {4, 8});
    weight->offset.clear();
    ExpectDiagnostic([&] { TiledPReLUOperation(function, TileShape(), input, weight, output); },
                     {"The shape size of weight and offset must be equal", "shape size: 1, offset size: 0"});
}

TEST_F(VectorLogValidationTest, MathPreluReportsWeightAndChannelSizes)
{
    Function function(Program::GetInstance(), "PreluChannelDiagnostic", "PreluChannelDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto weight = MakeMathTensor(function, {3});
    ExpectDiagnostic([&] { PReLUOperationOperandCheck(input, weight); },
                     {"The weight size should be equal to the input's second dimension",
                      "weight size: 3, input second dimension: 8"});
}

TEST_F(VectorLogValidationTest, ReduceSingleTilingReportsUnsupportedOperation)
{
    Function function(Program::GetInstance(), "ReduceSingleOpDiagnostic", "ReduceSingleOpDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 1});
    ExpectDiagnostic([&] { TiledReduceSingle(function, TileShape(), "MEAN", input, output, 1); },
                     {"TiledReduceSingle: unsupported reduction op: MEAN"});
}

TEST_F(VectorLogValidationTest, ReduceSingleTilingReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "ReduceSingleOffsetDiagnostic", "ReduceSingleOffsetDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 1});
    input->offset = {0};
    ExpectDiagnostic([&] { TiledReduceSingle(function, TileShape(), "SUM", input, output, 1); },
                     {"The shape size of operand and offset should be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, ReduceSingleTensorReportsUnsupportedOperation)
{
    Function function(Program::GetInstance(), "TensorReduceOpDiagnostic", "TensorReduceOpDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    Tensor output(MakeMathTensor(function, {4, 1}));
    ExpectDiagnostic([&] { TensorReduceSingle(function, "MEAN", input, output, 1, true); },
                     {"TensorReduceSingle: unsupported reduction op: MEAN"});
}

TEST_F(VectorLogValidationTest, ReduceSingleTensorReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "TensorReduceOffsetDiagnostic", "TensorReduceOffsetDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    Tensor output(MakeMathTensor(function, {4, 1}));
    input.GetStorage()->offset = {0};
    ExpectDiagnostic([&] { TensorReduceSingle(function, "SUM", input, output, 1, true); },
                     {"The shape size of operand and offset should be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, ReduceVarReportsDimensionCountAndInputRank)
{
    Function function(Program::GetInstance(), "VarDimCountDiagnostic", "VarDimCountDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    ExpectDiagnostic([&] { (void)Var(input, {0, 1, 2}, 0.0f, true); },
                     {"The dim.size() must not exceed the input rank", "dim.size(): 3, input rank: 2"});
}

TEST_F(VectorLogValidationTest, ReduceVarReportsInvalidShapeDimension)
{
    Function function(Program::GetInstance(), "VarShapeDiagnostic", "VarShapeDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    // The parameter check rejects this metadata before allocating or indexing tensor data.
    input.GetStorage()->shape[0] = -2;
    ExpectDiagnostic([&] { (void)Var(input, {1}, 0.0f, true); },
                     {"The input shape dimension must be > 0, shape[0]: -2"});
    input.GetStorage()->shape[0] = 4;
}

TEST_F(VectorLogValidationTest, ReduceVarReportsAxisAndLegalRange)
{
    Function function(Program::GetInstance(), "VarAxisDiagnostic", "VarAxisDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    ExpectDiagnostic([&] { (void)Var(input, {2}, 0.0f, true); },
                     {"The value in dim is out of range", "dim[0]: 2, expected range: [-2, 1]"});
}

TEST_F(VectorLogValidationTest, ReduceVarRejectsBlockedTileShape)
{
    Function function(Program::GetInstance(), "VarTileDiagnostic", "VarTileDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {8, 2, 1, 16}));
    TileShape::Current().SetVecTile(8, 2, 1, 16);
    ExpectDiagnostic(
        [&] { (void)Var(input, {1}, 0.0f, true); },
        {"Var: the tile shape [8, 2, 1, 16] is temporarily not supported", "known limitation of the bisheng compiler"});
    TileShape::Current().Reset();
}

TEST_F(VectorLogValidationTest, ReduceExpandTilingReportsUnsupportedOperation)
{
    Function function(Program::GetInstance(), "ReduceExpandOpDiagnostic", "ReduceExpandOpDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 8});
    ExpectDiagnostic([&] { TiledReduceExpand(function, TileShape(), "MIN", input, output); },
                     {"TiledReduceExpand: unsupported reduction op: MIN"});
}

TEST_F(VectorLogValidationTest, ReduceExpandTilingReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "ReduceExpandOffsetDiagnostic", "ReduceExpandOffsetDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 8});
    input->offset = {0};
    ExpectDiagnostic([&] { TiledReduceExpand(function, TileShape(), "SUM", input, output); },
                     {"The shape size of operand and offset should be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, ReduceExpandTilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "ReduceExpandRankDiagnostic", "ReduceExpandRankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {8});
    ExpectDiagnostic([&] { TiledReduceExpand(function, TileShape(), "SUM", input, output); },
                     {"TiledReduceExpand: Unsupported operand rank: 1, expected: 2"});
}

TEST_F(VectorLogValidationTest, ReduceExpandTensorReportsUnsupportedOperation)
{
    Function function(Program::GetInstance(), "TensorExpandOpDiagnostic", "TensorExpandOpDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    Tensor output(MakeMathTensor(function, {4, 8}));
    ExpectDiagnostic([&] { TensorReduceExpand(function, "MIN", input, output); },
                     {"TensorReduceExpand: unsupported reduction op: MIN"});
}

TEST_F(VectorLogValidationTest, ReduceExpandTensorReportsShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "TensorExpandOffsetDiagnostic", "TensorExpandOffsetDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}));
    Tensor output(MakeMathTensor(function, {4, 8}));
    input.GetStorage()->offset = {0};
    ExpectDiagnostic([&] { TensorReduceExpand(function, "SUM", input, output); },
                     {"The shape size of operand and offset must be equal", "shape size: 2, offset size: 1"});
}

TEST_F(VectorLogValidationTest, ReduceExpandNewTilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "ExpandNewRankDiagnostic", "ExpandNewRankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    auto output = MakeMathTensor(function, {8});
    ExpectDiagnostic([&] { TiledReduceExpandNew(function, TileShape(), "SUM", input, output); },
                     {"TiledReduceExpandNew: Unsupported operand rank: 1, expected: 2"});
}

TEST_F(VectorLogValidationTest, MathTanReportsActualAndSupportedDtypes)
{
    Function function(Program::GetInstance(), "TanDtypeDiagnostic", "TanDtypeDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {8}, DT_INT32));
    ExpectDiagnostic([&] { (void)Tan(input); },
                     {"Tan datatype DT_INT32 is not supported", "expected DT_FP32, DT_FP16 or DT_BF16"});
}

TEST_F(VectorLogValidationTest, MathUnaryNameReportsUnknownOperation)
{
    ExpectDiagnostic([] { (void)GetUnaryOpName<static_cast<UnaryOpType>(99)>(); },
                     {"Unary name resolution: unknown op type 99"});
}

TEST_F(VectorLogValidationTest, MathUnaryOpcodeReportsUnknownOperation)
{
    ExpectDiagnostic([] { (void)GetUnaryOpNameCode<static_cast<UnaryOpType>(99)>(); },
                     {"Unary opcode resolution: unknown op type 99"});
}

TEST_F(VectorLogValidationTest, MathRoundTilingReportsUnsupportedRank)
{
    Function function(Program::GetInstance(), "RoundRankDiagnostic", "RoundRankDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {1, 1, 1, 1, 8});
    auto output = MakeMathTensor(function, {1, 1, 1, 1, 8});
    TileShape tile;
    tile.GetVecTile().tile = {1, 1, 1, 1, 8};
    ExpectDiagnostic([&] { TiledRound(function, tile, input, output, 0); },
                     {"Length of tile shape only supports 1~4, but got 5"});
}

TEST_F(VectorLogValidationTest, MathBinaryLookupsReportUnknownOperation)
{
    ExpectDiagnostic([] { (void)GetBinaryOpName<static_cast<BinaryOpType>(99)>(); },
                     {"Binary operation name lookup does not support op type 99"});
    ExpectDiagnostic([] { (void)GetBinaryOpNameCode<static_cast<BinaryOpType>(99), true, false>(); },
                     {"Binary scalar opcode lookup does not support op type 99"});
    ExpectDiagnostic([] { (void)GetBinaryOpNameCode<static_cast<BinaryOpType>(99), false, true>(); },
                     {"Binary broadcast opcode lookup does not support op type 99"});
    ExpectDiagnostic([] { (void)GetBinaryOpNameCode<static_cast<BinaryOpType>(99), false, false>(); },
                     {"Binary tensor opcode lookup does not support op type 99"});
}

TEST_F(VectorLogValidationTest, MathBinaryReportsBothInputRanks)
{
    Function function(Program::GetInstance(), "BinaryRankDiagnostic", "BinaryRankDiagnostic", nullptr);
    auto lhs = MakeMathTensor(function, {4, 8});
    auto rhs = MakeMathTensor(function, {8});
    ExpectDiagnostic([&] { CheckOperandsValid(lhs, rhs); }, {"Binary input ranks must match, but got 2 and 1"});
}

TEST_F(VectorLogValidationTest, MathBinaryReportsOperandCounts)
{
    Function function(Program::GetInstance(), "BinaryOperandDiagnostic", "BinaryOperandDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    ExpectDiagnostic([&] { BinaryOperationOperandCheck({}, {input}); },
                     {"Binary input operand count must be 2, but got 0"});
    ExpectDiagnostic([&] { BinaryOperationOperandCheck({input, input}, {}); },
                     {"Binary output operand count must be 1, but got 0"});
}

TEST_F(VectorLogValidationTest, MathUnaryReportsOperandCounts)
{
    Function function(Program::GetInstance(), "UnaryCountDiagnostic", "UnaryCountDiagnostic", nullptr);
    auto input = MakeMathTensor(function, {8});
    ExpectDiagnostic([&] { UnaryOperationOperandCheck({}, {input}); },
                     {"Unary operation expects one input operand, but got 0"});
    ExpectDiagnostic([&] { UnaryOperationOperandCheck({input}, {}); },
                     {"Unary operation expects one output operand, but got 0"});
}

TEST_F(VectorLogValidationTest, MathTilersReportInputShapeAndOffsetRanks)
{
    Function function(Program::GetInstance(), "MathOffsetDiagnostics", "MathOffsetDiagnostics", nullptr);
    auto input = MakeMathTensor(function, {4, 8});
    auto output = MakeMathTensor(function, {4, 8});
    auto& operation = function.AddOperation(Opcode::OP_CUM_SUM, {input}, {output});
    operation.SetAttribute(OP_ATTR_PREFIX + "axis", 1);
    operation.SetAttribute(OP_ATTR_PREFIX + "flag", true);
    input->offset = {0};
    ExpectDiagnostic([&] { CumSumOperationTileFunc(function, TileShape(), {input}, {output}, operation); },
                     {"Cumulative input shape rank 2 must match offset rank 1"});
    ExpectDiagnostic([&] { TiledTanhOperation(function, TileShape(), input, output); },
                     {"Tanh input shape rank 2 must match offset rank 1"});
    ExpectDiagnostic([&] { TiledSignOperation(function, TileShape(), input, output); },
                     {"Sign input shape rank 2 must match offset rank 1"});
    ExpectDiagnostic([&] { TiledSignbitOperation(function, TileShape(), input, output); },
                     {"Signbit input shape rank 2 must match offset rank 1"});
}

TEST_F(VectorLogValidationTest, MathRangeReportsNonPositiveResultSize)
{
    FUNCTION("MathRangeNonPositiveResultSize")
    {
        ExpectDiagnostic(
            [] { (void)Range(Element(DT_INT32, 4), Element(DT_INT32, 4), Element(DT_INT32, 1)); },
            {"Range result size must be positive, but got 0", "The step must advance from start toward end"});
        ExpectDiagnostic(
            [] { (void)Range(Element(DT_INT32, 4), Element(DT_INT32, 0), Element(DT_INT32, 1)); },
            {"Range result size must be positive, but got -4", "The step must advance from start toward end"});
    }
}

TEST_F(VectorLogValidationTest, MathPowReportsInputAndNonIntegerScalarDtypes)
{
    Function function(Program::GetInstance(), "PowScalarDtypeDiagnostic", "PowScalarDtypeDiagnostic", nullptr);
    Tensor input(MakeMathTensor(function, {4, 8}, DT_INT16));
    ExpectDiagnostic([&] { (void)Pow(input, Element(DT_FP32, 0.5f), PrecisionType::INTRINSIC); },
                     {"Pow with input dtype DT_INT16 requires an integer scalar, but got DT_FP32"});
}

TEST_F(VectorLogValidationTest, MathRangeReportsUnsupportedParameterDtypes)
{
    const std::string supportedTypes = "supported types: DT_FP32, DT_FP16, DT_BF16, DT_INT64, DT_INT32, DT_INT16";
    FUNCTION("MathRangeUnsupportedParameterDtypes")
    {
        ExpectDiagnostic([] { (void)Range(Element(DT_INT8, 0), Element(DT_INT32, 4), Element(DT_INT32, 1)); },
                         {"Unsupported Start DataType DT_INT8", supportedTypes});
        ExpectDiagnostic([] { (void)Range(Element(DT_INT32, 0), Element(DT_INT8, 4), Element(DT_INT32, 1)); },
                         {"Unsupported End DataType DT_INT8", supportedTypes});
        ExpectDiagnostic([] { (void)Range(Element(DT_INT32, 0), Element(DT_INT32, 4), Element(DT_INT8, 1)); },
                         {"Unsupported Step DataType DT_INT8", supportedTypes});
    }
}

TEST_F(VectorLogValidationTest, MathRangeReportsUnsupportedComputeDtype)
{
    FUNCTION("MathRangeUnsupportedComputeDtype")
    {
        // Range promotes INT16 to INT32; call the compute entry point to exercise its own validation.
        Element start(DT_INT16, 0);
        Element end(DT_INT16, 4);
        Element step(DT_INT16, 1);
        ExpectDiagnostic([&] { (void)RealRange(start, end, step); },
                         {"Unsupported DataType DT_INT16", "supported compute types: DT_INT32, DT_INT64, DT_FP32"});
    }
}
