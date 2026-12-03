/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <vector>
#include "vector_log_validation_common.h"
#include "interface/operation/vector/gather_mask_common.h"

using namespace npu::tile_fwk;

namespace npu::tile_fwk {
// Existing implementation entry points permit checking malformed IR before unsafe shape indexing.
void CheckIndexAddParamsInvalid(const Tensor&, const Tensor&, const Tensor&, int, const Element&, const Opcode&);
void IndexAddUBOperationTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&,
                                 const Operation&);
void IndexAddOperationTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&,
                               const Operation&);
void TiledIndexPut(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&, const LogicalTensors&,
                   const LogicalTensorPtr&, bool);
void TiledGatherOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&, int,
                          const LogicalTensorPtr&);
void TiledGatherElementOperation(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&, int,
                                 const LogicalTensorPtr&);
LogicalTensorPtr TensorGatherOperation(Function&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
int64_t UpdateGatherMaskShape(std::vector<int64_t>&, const VecTile&, GatherMaskPattern);
void GatherMaskBuildInOperationTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&,
                                        const Operation&);
void ScatterElementSOperationTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&,
                                      const Operation&);
void ScatterOperationTileFunc(Function&, const TileShape&, const LogicalTensors&, const LogicalTensors&,
                              const Operation&);
void TiledScatterUpdateFor2Dims(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&,
                                const LogicalTensorPtr&, const LogicalTensorPtr&, int, std::string, int);
void TiledScatterUpdateFor4Dims(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&,
                                const LogicalTensorPtr&, const LogicalTensorPtr&, int, std::string, int);
void TiledScatterUpdate(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&,
                        const LogicalTensorPtr&, const LogicalTensorPtr&, int, std::string, int);
bool checkIsExceedUB(const std::vector<int64_t>&, const std::vector<int64_t>&, int, int);
void TiledTopK(Function&, const TileShape&, const LogicalTensorPtr, const LogicalTensorPtr, const LogicalTensorPtr, int,
               int, int, TopKAlgo);
} // namespace npu::tile_fwk

namespace {
LogicalTensorPtr MakeLogOperand(Function& function, DataType dtype, const std::vector<int64_t>& shape)
{
    return std::make_shared<LogicalTensor>(function, dtype, shape);
}

TileShape LogTile(const std::vector<int64_t>& dimensions)
{
    TileShape tile;
    tile.SetVecTile(dimensions);
    return tile;
}
} // namespace

TEST_F(VectorLogValidationTest, IndexAddTilingReportsOperandShapeAndOffsetCounts)
{
    for (bool ub : {false, true}) {
        for (size_t operand = 0; operand < 3; ++operand) {
            SCOPED_TRACE("ub=" + std::to_string(ub) + ", operand=" + std::to_string(operand));
            Function function(Program::GetInstance(), "IndexAddInvalidOffset", "IndexAddInvalidOffset", nullptr);
            LogicalTensors inputs{MakeLogOperand(function, DT_FP32, {2, 8}), MakeLogOperand(function, DT_FP32, {2, 8}),
                                  MakeLogOperand(function, DT_INT32, {2})};
            LogicalTensors outputs{MakeLogOperand(function, DT_FP32, {2, 8})};
            inputs[operand]->offset.pop_back();
            auto& op = function.AddOperation(ub ? Opcode::OP_INDEX_ADD_UB : Opcode::OP_INDEX_ADD, inputs, outputs);
            op.SetAttribute(OP_ATTR_PREFIX + "axis", 0);
            op.SetAttribute(OpAttributeKey::scalar, Element(DT_FP32, 1.0));
            const std::string names[] = {"selfinput", "srcInput", "indicesInput"};
            const std::string stage = ub ? (operand == 0 ? "" : "IndexAddUB tiling: ") : "IndexAdd tiling: ";
            const std::string sizes = operand == 2 ? "shape size: 1, offset size: 0" : "shape size: 2, offset size: 1";
            ExpectDiagnostic(
                [&] {
                    if (ub) {
                        IndexAddUBOperationTileFunc(function, LogTile({2, 8}), inputs, outputs, op);
                    } else {
                        IndexAddOperationTileFunc(function, LogTile({2, 8}), inputs, outputs, op);
                    }
                },
                {stage + "The size of indexaddPara " + names[operand], sizes});
        }
    }
}

TEST_F(VectorLogValidationTest, IndexAddReportsAxisAndMismatchedDimensions)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor src(DT_FP32, {2, 8});
    Tensor indices(DT_INT32, {2});
    const Element alpha(DT_FP32, 1.0);
    ExpectDiagnostic([&] { CheckIndexAddParamsInvalid(self, src, indices, 2, alpha, Opcode::OP_INDEX_ADD); },
                     {"axis must be in [-2, 2), but got 2"});
    Tensor axisMismatch(DT_FP32, {3, 8});
    ExpectDiagnostic([&] { CheckIndexAddParamsInvalid(self, axisMismatch, indices, 0, alpha, Opcode::OP_INDEX_ADD); },
                     {"src shape[axis] and indices[0] must be equal, axis: 0, src shape[axis]: 3, indices[0]: 2"});
    Tensor otherMismatch(DT_FP32, {2, 9});
    ExpectDiagnostic([&] { CheckIndexAddParamsInvalid(self, otherMismatch, indices, 0, alpha, Opcode::OP_INDEX_ADD); },
                     {"src shape and self shape should be equal at dimension 1, src: 9, self: 8"});
}

TEST_F(VectorLogValidationTest, IndexAddAlphaReportsExactBoundsForEverySupportedType)
{
    struct AlphaCase {
        DataType dtype;
        double alpha;
        const char* range;
        const char* actual;
    };
    const AlphaCase cases[] = {
        {DT_INT8, 128.0, "[-128, 127]", "128"},
        {DT_INT16, -32769.0, "[-32768, 32767]", "-32769"},
        {DT_INT32, 2147483648.0, "[-2147483648, 2147483647]", "2147483648"},
        {DT_FP16, 65505.0, "[-65504, 65504]", "65505"},
        {DT_BF16, std::numeric_limits<double>::infinity(), "[-3.4028234663852886E+38, 3.4028234663852886E+38]", "INF"},
        {DT_FP32, std::numeric_limits<double>::quiet_NaN(), "[-3.4028234663852886E+38, 3.4028234663852886E+38]", "NAN"},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(DataType2String(test.dtype));
        Tensor self(test.dtype, {2, 8});
        Tensor src(test.dtype, {2, 8});
        Tensor indices(DT_INT32, {2});
        ExpectDiagnostic(
            [&] {
                CheckIndexAddParamsInvalid(self, src, indices, 0, Element(DT_DOUBLE, test.alpha), Opcode::OP_INDEX_ADD);
            },
            {std::string("alpha must be finite and in ") + test.range,
             std::string("for type ") + DataType2String(test.dtype) + ", but got " + test.actual});
    }
}

TEST_F(VectorLogValidationTest, IndexPutReportsOperandShapeAndOffsetCounts)
{
    for (size_t operand = 0; operand < 3; ++operand) {
        SCOPED_TRACE(operand);
        Function function(Program::GetInstance(), "IndexPutInvalidOffset", "IndexPutInvalidOffset", nullptr);
        auto self = MakeLogOperand(function, DT_FP32, {2, 8});
        auto values = MakeLogOperand(function, DT_FP32, {2, 8});
        auto index = MakeLogOperand(function, DT_INT32, {2});
        auto result = MakeLogOperand(function, DT_FP32, {2, 8});
        const LogicalTensors operands{self, values, index};
        operands[operand]->offset.pop_back();
        const std::string names[] = {"self", "values", "indices[0]"};
        ExpectDiagnostic([&] { TiledIndexPut(function, LogTile({2, 8}), self, values, {index}, result, false); },
                         {"IndexPut: " + names[operand] + " shape size and offset size should be equal",
                          operand == 2 ? "shape size: 1, offset size: 0" : "shape size: 2, offset size: 1"});
    }
}

TEST_F(VectorLogValidationTest, IndexPutReportsIndicesCountAndUnsupportedShapeCombination)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor values(DT_FP32, {2, 8});
    Tensor index(DT_INT32, {2});
    FUNCTION("IndexPutInvalidInputs", {self, values, index})
    {
        ExpectDiagnostic([&] { IndexPut_(self, {}, values, false); },
                         {"indicesSize is out of range [1, 4], current indicesSize: 0"});
        ExpectDiagnostic([&] { IndexPut_(self, {index, index, index, index, index}, values, false); },
                         {"indicesSize is out of range [1, 4], current indicesSize: 5"});
        ExpectDiagnostic([&] { IndexPut_(self, {index, index}, values, false); },
                         {"Unsupported input shape combination: dimSelf + 1 != indicesSize + dimValues"});
    }
}

TEST_F(VectorLogValidationTest, GatherInferenceGuardsMalformedInputOffsetsBeforeTiling)
{
    // The later tiling guards repeat these predicates, so a failure must stop during shape inference.
    for (size_t operand = 0; operand < 2; ++operand) {
        Function function(Program::GetInstance(), "GatherInvalidInputOffset", "GatherInvalidInputOffset", nullptr);
        auto params = MakeLogOperand(function, DT_FP32, {2, 8});
        auto indices = MakeLogOperand(function, DT_INT32, {2});
        auto result = MakeLogOperand(function, DT_FP32, {2, 8});
        (operand == 0 ? params : indices)->offset.pop_back();
        ExpectDiagnostic(
            [&] { TiledGatherOperation(function, LogTile({2, 8}), params, indices, 0, result); },
            {operand == 0 ? "Gather result shape inference: The size of params shape and offset should be equal" :
                            "Gather result shape inference: The size of indices shape and offset should be equal",
             operand == 0 ? "shape size: 2, offset size: 1" : "shape size: 1, offset size: 0"});
    }
}

TEST_F(VectorLogValidationTest, GatherReportsResultRankOffsetAndRankLimits)
{
    Function function(Program::GetInstance(), "GatherInvalidResult", "GatherInvalidResult", nullptr);
    auto params = MakeLogOperand(function, DT_FP32, {2, 8});
    auto indices = MakeLogOperand(function, DT_INT32, {2});
    auto result = MakeLogOperand(function, DT_FP32, {2});
    ExpectDiagnostic([&] { TiledGatherOperation(function, LogTile({2, 8}), params, indices, 0, result); },
                     {"result shape and expectedShape should be equal, result size: 1, expected size: 2"});
    result = MakeLogOperand(function, DT_FP32, {2, 8});
    result->offset.pop_back();
    ExpectDiagnostic([&] { TiledGatherOperation(function, LogTile({2, 8}), params, indices, 0, result); },
                     {"result shape and offset should be equal, shape size: 2, offset size: 1"});
    params = MakeLogOperand(function, DT_FP32, {2, 2, 2, 2, 2});
    indices = MakeLogOperand(function, DT_INT32, {2, 2});
    result = MakeLogOperand(function, DT_FP32, {2, 2, 2, 2, 2, 2});
    ExpectDiagnostic([&] { TiledGatherOperation(function, LogTile({2, 2, 2, 2, 2, 2}), params, indices, 0, result); },
                     {"Gather result rank must be at most 5, but got 6"});
    params = MakeLogOperand(function, DT_FP32, {8});
    indices = MakeLogOperand(function, DT_INT32, {2, 2, 2});
    result = MakeLogOperand(function, DT_FP32, {2, 2, 2});
    ExpectDiagnostic([&] { TiledGatherOperation(function, LogTile({2, 2, 2}), params, indices, 0, result); },
                     {"Gather indices rank must be at most 2, but got 3"});
}

TEST_F(VectorLogValidationTest, GatherReportsNormalizedNegativeAxisBeforeShapeIndexing)
{
    // The tiler's own axis guard follows erase(begin + axis); do not reach it with an invalid iterator.
    Function function(Program::GetInstance(), "GatherInvalidAxis", "GatherInvalidAxis", nullptr);
    auto params = MakeLogOperand(function, DT_FP32, {2, 8});
    auto indices = MakeLogOperand(function, DT_INT32, {2});
    params->UpdateDynValidShape({2, 8});
    ExpectDiagnostic([&] { (void)TensorGatherOperation(function, params, indices, -3); },
                     {"The normalized axis must be in [0, 2), but got -1"});
}

TEST_F(VectorLogValidationTest, GatherElementsReportsEveryOperandOffsetCount)
{
    for (size_t operand = 0; operand < 3; ++operand) {
        SCOPED_TRACE(operand);
        Function function(Program::GetInstance(), "GatherElementsInvalidOffset", "GatherElementsInvalidOffset",
                          nullptr);
        auto params = MakeLogOperand(function, DT_FP32, {2, 8});
        auto indices = MakeLogOperand(function, DT_INT32, {2, 8});
        auto result = MakeLogOperand(function, DT_FP32, {2, 8});
        const LogicalTensors operands{result, params, indices};
        operands[operand]->offset.pop_back();
        const std::string objects[] = {"GatherElements tiling: The size of result",
                                       "GatherElements tiling: The size of params", "The size of indices"};
        ExpectDiagnostic([&] { TiledGatherElementOperation(function, LogTile({2, 8}), params, indices, 0, result); },
                         {objects[operand] + " shape and offset should be equal, shape size: 2, offset size: 1"});
    }
}

TEST_F(VectorLogValidationTest, GatherElementsReportsNonAxisDimensionValues)
{
    Tensor params(DT_FP32, {2, 8});
    Tensor indices(DT_INT32, {3, 8});
    FUNCTION("GatherElementsInvalidShape", {params, indices})
    {
        ExpectDiagnostic([&] { (void)GatherElements(params, indices, 1); },
                         {"indices shape must not exceed the params shape at dimension 0, indices: 3, params: 2"});
    }
}

TEST_F(VectorLogValidationTest, GatherMaskReportsShapeTileAndPatternValues)
{
    for (uint8_t pattern : {1, 3}) {
        const int64_t divisor = pattern == 1 ? 2 : 4;
        std::vector<int64_t> shape{2, 7};
        ExpectDiagnostic(
            [&] { UpdateGatherMaskShape(shape, VecTile{{2, 8}}, static_cast<GatherMaskPattern>(pattern)); },
            {"input shape must be divisible by " + std::to_string(divisor) + ", but got 7",
             "patternMode: " + std::to_string(pattern)});
        shape = {2, 8};
        ExpectDiagnostic(
            [&] { UpdateGatherMaskShape(shape, VecTile{{2, 7}}, static_cast<GatherMaskPattern>(pattern)); },
            {"tileshape must be divisible by " + std::to_string(divisor) + ", but got 7",
             "patternMode: " + std::to_string(pattern)});
    }
    std::vector<int64_t> shape{2, 8};
    ExpectDiagnostic([&] { UpdateGatherMaskShape(shape, VecTile{{2, 8}}, static_cast<GatherMaskPattern>(8)); },
                     {"patternMode must be in [1, 7], but got 8"});
}

TEST_F(VectorLogValidationTest, GatherMaskReportsOriginalShapeAtTiling)
{
    Function function(Program::GetInstance(), "GatherMaskSplitView", "GatherMaskSplitView", nullptr);
    auto input = MakeLogOperand(function, DT_FP32, {2, 8});
    auto output = MakeLogOperand(function, DT_FP32, {2, 4});
    input->SetAttr("ORIGINAL_SHAPE", std::vector<int64_t>{2, 16});
    auto& op = function.AddOperation(Opcode::OP_GATHER_MASK_BUILDIN, {input}, {output});
    op.SetAttribute(OP_ATTR_PREFIX + "patternMode", 1);
    ExpectDiagnostic(
        [&] { GatherMaskBuildInOperationTileFunc(function, LogTile({2, 8}), {input}, {output}, op); },
        {"GatherMask tiling: ORIGINAL_SHAPE requires", "self.shape last axis: 16, viewshape last axis: 8"});
}

TEST_F(VectorLogValidationTest, ScatterReportsSourceAndSelfDimensionBounds)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor indices(DT_INT32, {3, 8});
    Tensor source(DT_FP32, {3, 8});
    Tensor smallSource(DT_FP32, {2, 8});
    FUNCTION("ScatterInvalidShapes", {self, indices, source, smallSource})
    {
        ExpectDiagnostic([&] { (void)Scatter(self, indices, Element(DT_FP32, 1.0), 1); },
                         {"Indices dimension 3 at axis 0 must be less than or equal to self dimension 2"});
        ExpectDiagnostic([&] { (void)Scatter(self, indices, smallSource, 1); },
                         {"Indices dimension 3 at axis 0 must be less than or equal to src dimension 2"});
        ExpectDiagnostic([&] { (void)Scatter(self, indices, source, 1); },
                         {"Indices dimension 3 at axis 0 must be less than or equal to self dimension 2"});
    }
}

TEST_F(VectorLogValidationTest, ScatterTilingReportsDestinationAndIndicesTileBounds)
{
    for (bool scalar : {false, true}) {
        for (bool indexLimit : {false, true}) {
            SCOPED_TRACE("scalar=" + std::to_string(scalar) + ", indexLimit=" + std::to_string(indexLimit));
            Function function(Program::GetInstance(), "ScatterInvalidTile", "ScatterInvalidTile", nullptr);
            auto self = MakeLogOperand(function, DT_FP32, {2, indexLimit ? 4 : 8});
            auto indices = MakeLogOperand(function, DT_INT32, {2, 8});
            auto source = MakeLogOperand(function, DT_FP32, {2, 8});
            auto result = MakeLogOperand(function, DT_FP32, self->shape);
            LogicalTensors inputs{self, indices};
            if (!scalar) {
                inputs.push_back(source);
            }
            auto& op = function.AddOperation(scalar ? Opcode::OP_SCATTER_ELEMENT : Opcode::OP_SCATTER, inputs,
                                             {result});
            op.SetAttribute(OP_ATTR_PREFIX + "axis", 1);
            op.SetAttribute(OP_ATTR_PREFIX + "scatter_mode", static_cast<int>(ScatterMode::NONE));
            op.SetAttribute(OpAttributeKey::scalar, Element(DT_FP32, 1.0));
            ExpectDiagnostic(
                [&] {
                    if (scalar) {
                        ScatterElementSOperationTileFunc(function, LogTile({2, 4}), inputs, {result}, op);
                    } else {
                        ScatterOperationTileFunc(function, LogTile({2, 4}), inputs, {result}, op);
                    }
                },
                {std::string(scalar ? "Scatter scalar tiling: " : "Scatter tensor tiling: ") +
                 "Tile size 4 along axis 1 must be greater than or equal to " +
                 std::string(indexLimit ? "indices" : "destination") + " dimension 8"});
        }
    }
}

TEST_F(VectorLogValidationTest, ScatterTilingReportsEveryOperandOffsetCount)
{
    for (bool scalar : {false, true}) {
        for (size_t operand = 0; operand < (scalar ? 3U : 4U); ++operand) {
            SCOPED_TRACE("scalar=" + std::to_string(scalar) + ", operand=" + std::to_string(operand));
            Function function(Program::GetInstance(), "ScatterInvalidOffset", "ScatterInvalidOffset", nullptr);
            auto self = MakeLogOperand(function, DT_FP32, {2, 8});
            auto indices = MakeLogOperand(function, DT_INT32, {2, 8});
            auto source = MakeLogOperand(function, DT_FP32, {2, 8});
            auto result = MakeLogOperand(function, DT_FP32, {2, 8});
            LogicalTensors inputs{self, indices};
            LogicalTensors checkedOperands{scalar ? self : source, indices, result};
            if (!scalar) {
                inputs.push_back(source);
                checkedOperands.push_back(self);
            }
            auto& op = function.AddOperation(scalar ? Opcode::OP_SCATTER_ELEMENT : Opcode::OP_SCATTER, inputs,
                                             {result});
            op.SetAttribute(OP_ATTR_PREFIX + "axis", 1);
            op.SetAttribute(OP_ATTR_PREFIX + "scatter_mode", static_cast<int>(ScatterMode::NONE));
            op.SetAttribute(OpAttributeKey::scalar, Element(DT_FP32, 1.0));
            checkedOperands[operand]->offset.pop_back();
            const std::string names[] = {"srcInput", "idxInput", "dst", "selfInput"};
            const std::string message = scalar ? "Scatter scalar tiling: The size of " + names[operand] +
                                                     " shape and offset should be equal" :
                                                 "Scatter tensor tiling: The shape size of " + names[operand] +
                                                     " and offset should be equal";
            ExpectDiagnostic(
                [&] {
                    if (scalar) {
                        ScatterElementSOperationTileFunc(function, LogTile({2, 8}), inputs, {result}, op);
                    } else {
                        ScatterOperationTileFunc(function, LogTile({2, 8}), inputs, {result}, op);
                    }
                },
                {message, "shape size: 2, offset size: 1"});
        }
    }
}

TEST_F(VectorLogValidationTest, ScatterReportsScalarAndSelfDtypes)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor indices(DT_INT32, {2, 8});
    FUNCTION("ScatterInvalidScalarDtype", {self, indices})
    {
        ExpectDiagnostic([&] { (void)Scatter(self, indices, Element(DT_INT32, 1), 1); },
                         {"Scatter scalar dtype must match self dtype, scalar dtype: DT_INT32, self dtype: DT_FP32"});
    }
}

TEST_F(VectorLogValidationTest, ScatterDynamicTilingReportsOperandMemoryType)
{
    for (bool scalar : {false, true}) {
        SCOPED_TRACE(scalar);
        Function function(Program::GetInstance(), "ScatterInvalidMemory", "ScatterInvalidMemory", nullptr);
        auto self = MakeLogOperand(function, DT_FP32, {2, 8});
        auto indices = MakeLogOperand(function, DT_INT32, {2, 8});
        auto source = MakeLogOperand(function, DT_FP32, {2, 8});
        auto result = MakeLogOperand(function, DT_FP32, {2, 8});
        self->SetMemoryTypeOriginal(MemoryType::MEM_UB);
        LogicalTensors inputs{self, indices};
        if (!scalar) {
            inputs.push_back(source);
        }
        auto& op = function.AddOperation(scalar ? Opcode::OP_SCATTER_ELEMENT_INPLACE : Opcode::OP_SCATTER_INPLACE,
                                         inputs, {result});
        // Corrupt existing IR after construction to exercise the tiler's own memory check.
        self->shape[0] = -1;
        result->shape[0] = -1;
        op.SetAttribute(OP_ATTR_PREFIX + "axis", 0);
        op.SetAttribute(OP_ATTR_PREFIX + "scatter_mode", static_cast<int>(ScatterMode::NONE));
        op.SetAttribute(OpAttributeKey::scalar, Element(DT_FP32, 1.0));
        ExpectDiagnostic(
            [&] {
                if (scalar) {
                    ScatterElementSOperationTileFunc(function, LogTile({2, 8}), inputs, {result}, op);
                } else {
                    ScatterOperationTileFunc(function, LogTile({2, 8}), inputs, {result}, op);
                }
            },
            {scalar ? "Dynamic scalar Scatter tiling: srcInput requires GM storage, got MEM_UB" :
                      "Dynamic tensor Scatter tiling: selfInput requires GM storage, got MEM_UB"});
    }
}

TEST_F(VectorLogValidationTest, ScatterDynamicScalarInputReportsMemoryType)
{
    Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510);
    Tensor self(DT_FP32, {-1, 8});
    Tensor indices(DT_INT32, {2, 8});
    FUNCTION("ScatterDynamicInputMemory", {self, indices})
    {
        self.GetStorage()->SetMemoryTypeOriginal(MemoryType::MEM_UB);
        ExpectDiagnostic([&] { Scatter_(self, indices, Element(DT_FP32, 1.0), 0); },
                         {"Dynamic scalar Scatter input validation: self requires GM storage, got MEM_UB"});
    }
}

TEST_F(VectorLogValidationTest, ScatterUpdateTilingReportsSourceRank)
{
    Function function(Program::GetInstance(), "ScatterUpdateInvalidRank", "ScatterUpdateInvalidRank", nullptr);
    auto src = MakeLogOperand(function, DT_FP32, {2, 3, 4});
    auto index = MakeLogOperand(function, DT_INT32, {2, 2});
    auto dst = MakeLogOperand(function, DT_FP32, {2, 3, 4});
    auto result = MakeLogOperand(function, DT_FP32, {2, 3, 4});
    ExpectDiagnostic(
        [&] { TiledScatterUpdate(function, LogTile({2, 3, 4}), result, src, index, dst, 0, "PA_BSND", 1); },
        {"ScatterUpdate PA_BSND tiling: src rank must be 2 or 4, got 3"});
}

TEST_F(VectorLogValidationTest, ScatterUpdateTilingReportsEveryOperandOffsetCount)
{
    for (size_t operand = 0; operand < 3; ++operand) {
        SCOPED_TRACE(operand);
        Function function(Program::GetInstance(), "ScatterUpdateInvalidOffset", "ScatterUpdateInvalidOffset", nullptr);
        auto src = MakeLogOperand(function, DT_FP32, {4, 16});
        auto index = MakeLogOperand(function, DT_INT32, {2, 2});
        auto dst = MakeLogOperand(function, DT_FP32, {4, 16});
        auto result = MakeLogOperand(function, DT_FP32, {4, 16});
        const LogicalTensors checkedOperands{result, src, index};
        checkedOperands[operand]->offset.pop_back();
        const std::string names[] = {"result", "src", "index"};
        ExpectDiagnostic([&] { TiledScatterUpdate(function, LogTile({4, 16}), result, src, index, dst, 0, "", 1); },
                         {"ScatterUpdate tiling: The shape size of " + names[operand] + " and offset should be equal",
                          "shape size: 2, offset size: 1"});
    }
}

TEST_F(VectorLogValidationTest, ScatterUpdateReportsInvalidInputShape)
{
    Tensor src(DT_FP32, {2, 3, 4});
    Tensor dst(DT_FP32, {2, 3, 4});
    Tensor index(DT_INT32, {2, 2});
    FUNCTION("ScatterUpdateInvalidInputShape", {src, dst, index})
    {
        ExpectDiagnostic([&] { (void)ScatterUpdate(dst, index, src, 0, "", 1); },
                         {"ScatterUpdate input must have 2 or 4 dimensions with non-zero sizes, got shape: [2, 3, 4]"});
    }
}

TEST_F(VectorLogValidationTest, ScatterUpdateReportsIndexShape)
{
    Tensor src(DT_FP32, {4, 16});
    Tensor dst(DT_FP32, {4, 16});
    Tensor index(DT_INT32, {2, 3, 4});
    FUNCTION("ScatterUpdateInvalidIndexShape", {src, dst, index})
    {
        ExpectDiagnostic([&] { (void)ScatterUpdate(dst, index, src, 0, "", 1); },
                         {"ScatterUpdate index must have 2 dimensions with non-zero sizes, got shape: [2, 3, 4]"});
    }
}

TEST_F(VectorLogValidationTest, ScatterUpdateReportsZeroIndexAndTwoDimensionalTiles)
{
    Function function(Program::GetInstance(), "ScatterUpdateInvalid2D", "ScatterUpdateInvalid2D", nullptr);
    auto src = MakeLogOperand(function, DT_FP32, {8, 16});
    auto dst = MakeLogOperand(function, DT_FP32, {8, 16});
    auto result = MakeLogOperand(function, DT_FP32, {8, 16});
    auto index = MakeLogOperand(function, DT_INT32, {2, 4});
    index->shape[1] = 0;
    ExpectDiagnostic([&] { TiledScatterUpdateFor2Dims(function, LogTile({4, 16}), result, src, index, dst, 0, "", 1); },
                     {"ScatterUpdate 2D index dimension 1 (s) must not be zero, got 0"});
    index->shape[1] = 4;
    ExpectDiagnostic([&] { TiledScatterUpdateFor2Dims(function, LogTile({0, 16}), result, src, index, dst, 0, "", 1); },
                     {"ScatterUpdate 2D tileBS must not be zero, got 0"});
    ExpectDiagnostic([&] { TiledScatterUpdateFor2Dims(function, LogTile({4, 0}), result, src, index, dst, 0, "", 1); },
                     {"ScatterUpdate 2D tileD must not be zero, got 0"});
    for (int64_t tileBS : {3, 6}) {
        ExpectDiagnostic(
            [&] { TiledScatterUpdateFor2Dims(function, LogTile({tileBS, 16}), result, src, index, dst, 0, "", 1); },
            {"Tile shape (" + std::to_string(tileBS) + ", 16) is invalid for index dimension s=4",
             "tileBS must divide s when tileBS <= s, or be a multiple of s when tileBS > s"});
    }
}

TEST_F(VectorLogValidationTest, ScatterUpdateReportsEachZeroFourDimensionalTile)
{
    Function function(Program::GetInstance(), "ScatterUpdateInvalid4D", "ScatterUpdateInvalid4D", nullptr);
    auto src = MakeLogOperand(function, DT_FP32, {2, 4, 8, 16});
    auto dst = MakeLogOperand(function, DT_FP32, {2, 4, 8, 16});
    auto result = MakeLogOperand(function, DT_FP32, {2, 4, 8, 16});
    auto index = MakeLogOperand(function, DT_INT32, {2, 4});
    const std::string names[] = {"tileB", "tileS", "tileN", "tileD"};
    for (size_t axis = 0; axis < 4; ++axis) {
        std::vector<int64_t> tiles{2, 4, 8, 16};
        tiles[axis] = 0;
        ExpectDiagnostic(
            [&] { TiledScatterUpdateFor4Dims(function, LogTile(tiles), result, src, index, dst, 0, "", 1); },
            {"ScatterUpdate 4D " + names[axis] + " must not be zero, got 0"});
    }
}

TEST_F(VectorLogValidationTest, SortReportsNonPositiveTileAndBlockSizes)
{
    ExpectDiagnostic([&] { (void)checkIsExceedUB({2, 0}, {2, 64}, 1, 32); },
                     {"Sort tile size along axis 1 must be greater than 0, got 0"});
    ExpectDiagnostic([&] { (void)checkIsExceedUB({2, 64}, {2, 64}, 1, 0); },
                     {"Sort blockSize must be greater than 0, got 0"});
}

TEST_F(VectorLogValidationTest, SortReportsNormalizedAxisAlignmentAndTileCount)
{
    Tensor input(DT_FP32, {2, 64});
    Tensor rank4(DT_FP32, {2, 2, 2, 64});
    Tensor large(DT_FP32, {8192});
    FUNCTION("SortInvalidArguments", {input, rank4, large})
    {
        ExpectDiagnostic([&] { (void)ArgSort(input, -3); },
                         {"Invalid normalized axis value: -1. Expected range: [0,1]"});
        ExpectDiagnostic([&] { (void)ArgSort(rank4, 0); }, {"Sort does not support the 0th axis of 4D input."});
        TileShape::Current().SetVecTile(2, 33);
        ExpectDiagnostic([&] { (void)ArgSort(input, 1); },
                         {"tile shape along axis 1 must be a multiple of 32. Got 33."});
        TileShape::Current().SetVecTile(32);
        ExpectDiagnostic(
            [&] { (void)ArgSort(large, 0); },
            {"For large shapes in GM, the number of tiles on the sort axis must be less than 128, got 256"});
    }
}

TEST_F(VectorLogValidationTest, SortReportsInvalidInputRank)
{
    Tensor input(DT_FP32, {2, 2, 2, 2, 32});
    FUNCTION("SortInvalidRank", {input})
    {
        ExpectDiagnostic([&] { (void)ArgSort(input); },
                         {"dims of tensor is out of range [1, 4]", "actual dims: 5 for op: SORT"});
    }
}

TEST_F(VectorLogValidationTest, TopKReportsLastAxisAndTileBounds)
{
    Tensor input(DT_FP32, {2, 64});
    FUNCTION("TopKInvalidAxis", {input})
    {
        ExpectDiagnostic([&] { (void)TopK(input, 8, 0); }, {"TopK only supports the last axis (1 or -1), but got 0"});
    }
    Function function(Program::GetInstance(), "TopKInvalidTile", "TopKInvalidTile", nullptr);
    auto operand = MakeLogOperand(function, DT_FP32, {2, 64});
    auto values = MakeLogOperand(function, DT_FP32, {2, 40});
    auto indices = MakeLogOperand(function, DT_INT32, {2, 40});
    ExpectDiagnostic(
        [&] { TiledTopK(function, LogTile({2, 32}), operand, values, indices, 1, 40, 1, TopKAlgo::MERGE_SORT); },
        {"The k (40) should be less than or equal to tile size 32 along axis 1"});
    ExpectDiagnostic(
        [&] { TiledTopK(function, LogTile({2, 32}), operand, values, indices, 1, 40, 1, TopKAlgo::RADIX_SELECT); },
        {"The tile_shape[-1] should be greater than or equal to input.shape[-1].",
         "tile_shape[-1] = 32, input.shape[-1] = 64"});
}

TEST_F(VectorLogValidationTest, ScatterReportsReduceModeValueAndInclusiveLimit)
{
    Tensor self(DT_FP32, {2, 8});
    Tensor indices(DT_INT32, {2, 8});
    Tensor source(DT_FP32, {2, 8});
    const auto unsupportedMode = static_cast<ScatterMode>(static_cast<int>(ScatterMode::UNKNOWN) + 1);
    FUNCTION("ScatterInvalidReduceMode", {self, indices, source})
    {
        ExpectDiagnostic([&] { (void)Scatter(self, indices, Element(DT_FP32, 1.0), 1, unsupportedMode); },
                         {"Scatter scalar reduce mode must not exceed UNKNOWN (3), got 4"});
        ExpectDiagnostic([&] { (void)Scatter(self, indices, source, 1, unsupportedMode); },
                         {"Scatter tensor reduce mode must not exceed UNKNOWN (3), got 4"});
    }
}

TEST_F(VectorLogValidationTest, TransposeReportsPermutationAndMetadataRanks)
{
    // Nondegenerate dimensions avoid an early reshape return before the rank checks.
    Tensor input(DT_FP32, {4, 8});
    FUNCTION("TransposeInvalidParameterRanks", {input})
    {
        ExpectDiagnostic([&] { (void)Transpose(input, {0}); }, {"Transpose perm size must be 2, got 1"});
        TileShape::Current().SetVecTile(4);
        ExpectDiagnostic([&] { (void)Transpose(input, {0, 1}); }, {"Transpose tile rank 1 must match input rank 2"});
        TileShape::Current().SetVecTile(4, 8);
        const auto validShape = input.GetStorage()->GetDynValidShape();
        input.GetStorage()->UpdateDynValidShape({SymbolicScalar(4)});
        ExpectDiagnostic([&] { (void)Transpose(input, {0, 1}); },
                         {"Transpose valid-shape rank 1 must match input rank 2"});
        input.GetStorage()->UpdateDynValidShape(validShape);
    }
}
