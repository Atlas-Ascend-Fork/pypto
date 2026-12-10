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
 * \file reduction.cpp
 * \brief
 */

#include <algorithm>
#include <set>
#include "../unary.h"
#include "interface/configs/config_manager.h"
#include "interface/utils/operator_tracer.h"
#include "passes/pass_utils/pass_utils.h"
#include "tilefwk/error_code.h"
#include "tilefwk/platform.h"
#include "tilefwk/tilefwk_op.h"
#include "../tensor_transformation.h"

namespace npu::tile_fwk {

enum class ReduceType {
    NORMAL,
    EXPAND,
    SINGLE,
};

// Evolving state of the hierarchical pair-wise reduce: power-of-two layout plus the tail (remainder) region
struct PairReduceState {
    int64_t width = 0; // power-of-two aligned reduce width
    int padSize = 0;   // padding introduced by the vecTile alignment
    int remainder = 0; // tail length beyond the power-of-two width
    std::vector<int64_t> remainderShape;
    std::vector<int64_t> remainderOffset;
};

// Align the reduce axis length to a power-of-two width and locate the tail (remainder) region
static PairReduceState AlignPairReduceState(int axis, const std::vector<int64_t>& shape, int64_t vecTileAxis)
{
    const int64_t width = (shape[axis] + vecTileAxis - 1) / vecTileAxis * vecTileAxis; // 向上对齐
    int p2width = vecTileAxis;
    while (width >= p2width) {
        p2width = p2width << 1;
    }
    p2width = p2width >> 1;

    PairReduceState state;
    state.width = p2width;
    state.padSize = width - shape[axis];
    state.remainder = width - p2width;
    state.remainderShape = shape;
    state.remainderShape[axis] = state.remainder;
    state.remainderOffset.assign(shape.size(), 0);
    state.remainderOffset[axis] = p2width;
    return state;
}

// Strip the _COMBINE_AXIS suffix to get the base opcode name used by TILE_PAIR lowering
static std::string NormalizeReduceOpName(const std::string& op)
{
    auto opNew = op;
    if (opNew == "MAX_COMBINE_AXIS") {
        opNew = "MAX";
    }
    if (opNew == "SUM_COMBINE_AXIS") {
        opNew = "SUM";
    }
    return opNew;
}

static void AddPairReduceOperation(Function& function, const std::string& opNew, bool extrema,
                                   const LogicalTensorPtr& regA, const LogicalTensorPtr& regB,
                                   const LogicalTensorPtr& regResult)
{
    if (extrema) {
        AddNanSmallOperation(function, FindOpcode("TILE_PAIR" + opNew), {regA, regB}, {regResult});
    } else {
        function.AddOperation("TILE_PAIR" + opNew, {regA, regB}, {regResult});
    }
}

struct PairReduceTile {
    Shape lhsShape;
    Shape rhsShape;
    Offset& offset;
};

// Pair-wise reduce the lhs/rhs regions tile by tile and write the results into result
static void PairWiseReduceRegion(Function& function, const std::string& opNew, bool extrema, int axis,
                                 int64_t vecTileAxis, int64_t width, const LogicalTensorPtr& lhs,
                                 const LogicalTensorPtr& rhs, const LogicalTensorPtr& result, PairReduceTile& tile)
{
    for (int j = 0; j < width; j += vecTileAxis) {
        tile.lhsShape[axis] = vecTileAxis;
        tile.rhsShape[axis] = std::min(vecTileAxis, rhs->shape[axis] - j); // 带tail的部分
        tile.offset[axis] = j;

        auto regA = lhs->View(function, tile.lhsShape, tile.offset);
        auto regB = rhs->View(function, tile.rhsShape, tile.offset);
        auto regResult = result->View(function, tile.lhsShape, tile.offset);
        AddPairReduceOperation(function, opNew, extrema, regA, regB, regResult);
    }
}

// Hierarchically pair-wise reduce the reduce axis down to a single tile, folding the tail region in
static LogicalTensorPtr HierarchicalPairReduce(Function& function, const TileShape& tileShape, const std::string& opNew,
                                               bool extrema, ReduceType reduceType, const LogicalTensorPtr& in,
                                               const LogicalTensorPtr& result, int axis, Offset& regOffset)
{
    const auto& vecTile = tileShape.GetVecTile();
    std::vector<int64_t> tileAshape = in->shape;
    std::vector<int64_t> tileBshape = in->shape;
    std::vector<int64_t> tileAoffset(in->shape.size(), 0);
    std::vector<int64_t> tileBoffset(in->shape.size(), 0);
    PairReduceTile tile{in->shape, in->shape, regOffset};
    const auto layout = AlignPairReduceState(axis, in->shape, vecTile[axis]);
    std::vector<int64_t> remainderShape = layout.remainderShape;
    std::vector<int64_t> remainderOffset = layout.remainderOffset;

    auto source = in;
    int64_t width = layout.width;
    int remainder = layout.remainder;
    while (width >= NUM2 * vecTile[axis]) // hierarchically pair wise reduce to a single TILE_SHAPE1
    {
        width = width >> 1;

        tileAshape[axis] = width;
        tileBshape[axis] = std::min(width, source->shape[axis] - width); // 带tail的部分
        tileBoffset[axis] = width;

        auto tileA = source->View(function, tileAshape, tileAoffset);
        auto tileB = source->View(function, tileBshape, tileBoffset);

        auto resultA = std::make_shared<LogicalTensor>(
            function, in->Datatype(), reduceType == npu::tile_fwk::ReduceType::EXPAND ? result->shape : source->shape,
            reduceType == npu::tile_fwk::ReduceType::EXPAND ? result->GetDynValidShape() : source->GetDynValidShape());
        PairWiseReduceRegion(function, opNew, extrema, axis, vecTile[axis], width, tileA, tileB, resultA, tile);

        if (remainder < width) {
            source = resultA;
            continue;
        }

        if ((remainderShape[axis] + remainderOffset[axis] > in->shape[axis])) {
            remainderShape[axis] = remainderShape[axis] - layout.padSize;
        }

        auto tileRemainder = in->View(function, remainderShape, remainderOffset);
        auto resultAnext = std::make_shared<LogicalTensor>(function, in->Datatype(), resultA->shape,
                                                           resultA->GetDynValidShape());
        PairWiseReduceRegion(function, opNew, extrema, axis, vecTile[axis], width, resultA, tileRemainder, resultAnext,
                             tile);
        remainder -= width;
        remainderOffset[axis] += width;
        remainderShape[axis] -= width;

        source = resultAnext;
    }
    // Reuse the offset for the final tile view.
    regOffset[axis] = 0;
    return source;
}

static void LowerNormalReduce(Function& function, const std::string& op, const LogicalTensorPtr& result,
                              const LogicalTensorPtr& sourceReg, const std::vector<int64_t>& regShape,
                              const std::vector<int64_t>& regOffset)
{
    auto resultReg = result->View(function, regShape, regOffset);
    // now the max is in resultReg
    function.AddOperation("TILE_ROW" + op, {sourceReg}, {resultReg});
}

static void LowerExpandReduce(Function& function, const TileShape& tileShape, const std::string& op,
                              const LogicalTensorPtr& in, const LogicalTensorPtr& result, const LogicalTensorPtr& temp,
                              const LogicalTensorPtr& sourceReg, std::vector<int64_t>& regShape,
                              std::vector<int64_t>& regOffset)
{
    const auto& vecTile = tileShape.GetVecTile();
    auto resultReg = temp->View(function, regShape, regOffset);
    // now the max is in resultReg
    function.AddOperation("TILE_ROWEXP" + op, {sourceReg}, {resultReg});

    auto resultReg1 = temp->View(function, regShape, regOffset);

    for (int j = 0; j < result->shape[1]; j += vecTile[1]) // duplicate to fill result tensor
    {
        regShape[0] = in->shape[0];
        regShape[1] = vecTile[1];

        regOffset[0] = 0;
        regOffset[1] = j;

        resultReg = result->View(function, regShape, regOffset);
        function.AddOperation("TILE_REGISTER_COPY", {resultReg1}, {resultReg});
    }
}

// Adjust the scratch tensor shape for TILE_ROW{op}_SINGLE on the last axis
static std::vector<int64_t> AdjustLastAxisSingleTmpShape(const std::string& op, const LogicalTensorPtr& in,
                                                         const LogicalTensorPtr& sourceReg, int axis)
{
    std::vector<int64_t> tmpShape = {1, static_cast<int>(BLOCK_SIZE / BytesOf(in->Datatype()))};
    tmpShape[0] = sourceReg->shape[std::max(0, axis - 1)];
    if (op == "PROD") {
        tmpShape[0] = 1;
        tmpShape[1] = AlignUp((sourceReg->shape[axis] + NUM1) / NUM2, REPEAT_BYTE / BytesOf(in->Datatype()));
    } else if (static_cast<size_t>(sourceReg->shape[axis]) <= REPEAT_BYTE / BytesOf(in->Datatype())) {
        tmpShape[0] = 1;
    } else if (static_cast<size_t>(sourceReg->shape[axis]) <= NUM2 * REPEAT_BYTE / BytesOf(in->Datatype())) {
        tmpShape[1] = REPEAT_BYTE / BytesOf(in->Datatype());
    } else {
        tmpShape[1] = (((sourceReg->shape[axis] * BytesOf(in->Datatype())) / REPEAT_BYTE) / NUM2) * REPEAT_BYTE /
                      BytesOf(in->Datatype());
    }
    if (in->shape.size() == 1) {
        const int64_t singleDim = tmpShape[1];
        tmpShape.assign(1, singleDim);
    }
    return tmpShape;
}

static void LowerLastAxisSingleReduce(Function& function, const std::string& op, bool extrema,
                                      const LogicalTensorPtr& in, const LogicalTensorPtr& result,
                                      const LogicalTensorPtr& sourceReg, int axis)
{
    const auto tmpShape = AdjustLastAxisSingleTmpShape(op, in, sourceReg, axis);
    const auto name = "TILE_ROW" + op + "_SINGLE";
    // In NaN-ignore mode, AddNanReduceOperation allocates its own scratch to replace the native one.
    const bool ignoreNan = extrema && IgnoreNanForCurrentTileOp() && IsFloat(in->Datatype());
    LogicalTensors outputs{result};
    if (!ignoreNan) {
        auto tempTensor = std::make_shared<LogicalTensor>(function, in->Datatype(), tmpShape);
        tempTensor->dynValidShape_ = SymbolicScalar::FromConcrete(tmpShape);
        outputs.push_back(tempTensor);
    }
    auto& newOp = extrema ? AddNanReduceOperation(function, name, {sourceReg}, outputs, axis) :
                            function.AddOperation(name, {sourceReg}, outputs);
    newOp.SetAttribute(OP_ATTR_PREFIX + "AXIS", axis);
}

// Row-line lowering for SUM on a non-last axis
static void LowerSumLineReduce(Function& function, const std::string& op, const LogicalTensorPtr& in,
                               const LogicalTensorPtr& result, const LogicalTensorPtr& sourceReg, int axis)
{
    std::vector<int64_t> tmpShape = {1, static_cast<int>(BLOCK_SIZE / BytesOf(in->Datatype()))};
    tmpShape[0] = (sourceReg->shape[axis] + 1) / NUM2;
    tmpShape[1] = (sourceReg->shape[in->shape.size() - 1] + BLOCK_NUM - 1) / BLOCK_NUM * BLOCK_NUM;
    auto tempTensor = std::make_shared<LogicalTensor>(function, in->Datatype(), tmpShape);
    tempTensor->dynValidShape_ = SymbolicScalar::FromConcrete(tmpShape);
    auto& newOp = function.AddOperation("TILE_ROW" + op + "LINE", {sourceReg}, {result, tempTensor});
    newOp.SetAttribute(OP_ATTR_PREFIX + "AXIS", axis);
}

// Row-line lowering for non-SUM ops on a non-last axis
static void LowerLineReduce(Function& function, const std::string& op, bool extrema, const LogicalTensorPtr& result,
                            const LogicalTensorPtr& sourceReg, int axis)
{
    const auto name = "TILE_ROW" + op + "LINE";
    auto& newOp = extrema ? AddNanReduceOperation(function, name, {sourceReg}, {result}, axis) :
                            function.AddOperation(name, {sourceReg}, {result});
    newOp.SetAttribute(OP_ATTR_PREFIX + "AXIS", axis);
}

static void LowerSingleReduce(Function& function, const std::string& op, bool extrema, const LogicalTensorPtr& in,
                              const LogicalTensorPtr& result, const LogicalTensorPtr& sourceReg, int axis)
{
    const bool lastAxis = static_cast<size_t>(axis) == (in->shape.size() - 1);
    if (lastAxis) {
        LowerLastAxisSingleReduce(function, op, extrema, in, result, sourceReg, axis);
        return;
    }
    if (op == "SUM") {
        LowerSumLineReduce(function, op, in, result, sourceReg, axis);
    } else {
        LowerLineReduce(function, op, extrema, result, sourceReg, axis);
    }
}

void TileReduceNew(Function& function, const TileShape& tileShape, const std::string& op, ReduceType reduceType,
                   const LogicalTensorPtr& in, const LogicalTensorPtr& result, int axis = -1)
{
    axis = axis < 0 ? in->shape.size() + axis : axis;
    auto opNew = NormalizeReduceOpName(op);
    const bool extrema = op == "MAX" || op == "MIN";

    std::vector<int64_t> regShape = in->shape;
    Offset regOffset(regShape.size(), 0);
    auto source = HierarchicalPairReduce(function, tileShape, opNew, extrema, reduceType, in, result, axis, regOffset);

    // reduce to a single TILE_SHAPE1
    const auto& vecTile = tileShape.GetVecTile();
    regShape[axis] = std::min(in->shape[axis], vecTile[axis]);

    auto temp = std::make_shared<LogicalTensor>(
        function, in->Datatype(), reduceType == npu::tile_fwk::ReduceType::EXPAND ? result->shape : source->shape,
        reduceType == npu::tile_fwk::ReduceType::EXPAND ? result->GetDynValidShape() : source->GetDynValidShape());
    auto sourceReg = source->View(function, regShape, regOffset);
    switch (reduceType) {
        case npu::tile_fwk::ReduceType::NORMAL: {
            LowerNormalReduce(function, op, result, sourceReg, regShape, regOffset);
            break;
        }
        case npu::tile_fwk::ReduceType::EXPAND: {
            LowerExpandReduce(function, tileShape, op, in, result, temp, sourceReg, regShape, regOffset);
            break;
        }
        case npu::tile_fwk::ReduceType::SINGLE: {
            LowerSingleReduce(function, op, extrema, in, result, sourceReg, axis);
            break;
        }
        default:
            break;
    }
}

static void LowerWholeLastAxisArgReduce(Function& function, const std::string& op, const LogicalTensorPtr& in,
                                        const LogicalTensorPtr& result, int axis,
                                        const std::vector<SymbolicScalar>& validShape)
{
    const auto dtype = in->Datatype();
    const auto indexDtype = dtype == DT_FP32 ? DT_INT32 : DT_INT16;
    // Preserve the existing A5 whole-tile graph until its native NaN behavior is addressed.
    const bool preserveA5Graph = Platform::Instance().GetSoc().GetNPUArch() == NPUArch::DAV_3510;
    const bool directIndex = indexDtype == DT_INT32 && !preserveA5Graph;
    auto value = std::make_shared<LogicalTensor>(function, dtype, result->shape, validShape);
    auto index = directIndex ? result :
                               std::make_shared<LogicalTensor>(function, indexDtype, result->shape, validShape);
    const auto rank = in->shape.size();
    auto scratchShape = rank == 1 ? in->shape : Shape{in->shape[rank - 2], in->shape.back()};
    auto scratch = std::make_shared<LogicalTensor>(function, dtype, scratchShape, validShape);
    auto input = in->View(function, in->shape, Offset(rank, 0));
    auto& reduce = function.AddOperation(FindOpcode("TILE_ROW" + op + "WITHVALUE_SINGLE"), {input},
                                         {value, index, scratch});
    reduce.SetAttribute(OP_ATTR_PREFIX + "AXIS", axis);
    if (directIndex) {
        return;
    }

    if (preserveA5Graph) {
        auto copy = std::make_shared<LogicalTensor>(function, indexDtype, result->shape, validShape);
        auto& add = function.AddOperation(Opcode::OP_ADDS, {index}, {copy});
        add.SetAttribute(OpAttributeKey::scalar, Element(indexDtype, 0));
        add.SetAttribute(OP_ATTR_PREFIX + "reverseOperand", false);
        index = copy;
    }
    if (indexDtype == DT_INT16) {
        auto fp32Index = TensorCastOperation<CastOpType::CAST>(function, index, DT_FP32);
        auto& cast = function.AddOperation(Opcode::OP_CAST, {fp32Index}, {result});
        cast.SetAttribute(OP_ATTR_PREFIX + "mode", CastMode::CAST_NONE);
        cast.SetAttribute(OP_ATTR_PREFIX + "satmode", static_cast<int64_t>(SaturationMode::OFF));
    } else {
        auto& add = function.AddOperation(Opcode::OP_ADDS, {index}, {result});
        add.SetAttribute(OpAttributeKey::scalar, Element(indexDtype, 0));
        add.SetAttribute(OP_ATTR_PREFIX + "reverseOperand", false);
    }
}

static void MergeArgReduceTuples(Function& function, const std::string& op, DataType dtype,
                                 const LogicalTensors& valueList, const LogicalTensors& indexList, int currentSize,
                                 bool ignoreNan, bool preferSignedZero, const LogicalTensorPtr& result)
{
    std::vector<LogicalTensorPtr> workValueList = valueList;
    std::vector<LogicalTensorPtr> workIndexList = indexList;
    while (currentSize > 1) {
        int halfSize = (currentSize + 1) / NUM_VALUE_2;
        std::vector<LogicalTensorPtr> nextValueList;
        std::vector<LogicalTensorPtr> nextIndexList;
        for (int i = 0; i < currentSize; i += NUM_VALUE_2) {
            if ((currentSize - i) == 1) {
                nextValueList.push_back(workValueList[i]);
                nextIndexList.push_back(workIndexList[i]);
            } else {
                auto pairValue = std::make_shared<LogicalTensor>(function, dtype, workValueList[0]->shape,
                                                                 workValueList[0]->GetDynValidShape());
                auto pairIndex = std::make_shared<LogicalTensor>(function, DT_INT32, workIndexList[0]->shape,
                                                                 workIndexList[0]->GetDynValidShape());
                auto pairOpcode = op == "ARGMAX" ? Opcode::OP_PAIRARGMAX : Opcode::OP_PAIRARGMIN;
                AddNanSmallOperation(function, pairOpcode,
                                     {workValueList[i], workIndexList[i], workValueList[i + 1], workIndexList[i + 1]},
                                     {pairValue, pairIndex}, currentSize == NUM_VALUE_2, !ignoreNan, preferSignedZero);
                nextValueList.push_back(pairValue);
                nextIndexList.push_back(pairIndex);
            }
        }
        workValueList = std::move(nextValueList);
        workIndexList = std::move(nextIndexList);
        currentSize = halfSize;
    }
    function.AddOperation(Opcode::OP_REGISTER_COPY, {workIndexList[0]}, {result});
}

void TileArgReduce(Function& function, const TileShape& tileShape, const std::string& op, const LogicalTensorPtr& in,
                   const LogicalTensorPtr& result, int axis = -1)
{
    const auto& vecTile = tileShape.GetVecTile();
    const bool ignoreNan = IgnoreNanForCurrentTileOp();
    const auto axisTileNum = CeilDiv(in->shape[axis], vecTile[axis]);
    const bool lastAxis = static_cast<size_t>(axis) + 1 == in->shape.size();

    auto validShape = in->GetDynValidShape();
    if (!validShape.empty()) {
        validShape[axis] = SymbolicScalar(1);
    }
    if (!ignoreNan && lastAxis && axisTileNum == 1) {
        LowerWholeLastAxisArgReduce(function, op, in, result, axis, validShape);
        return;
    }

    const bool preferSignedZero = !ignoreNan && lastAxis;
    const auto dtype = in->Datatype() == DT_BF16 ? DT_FP32 : in->Datatype();
    auto tileSourceShape = in->shape;
    Offset tileSourceOffset(in->shape.size(), 0);
    std::vector<LogicalTensorPtr> valueList;
    std::vector<LogicalTensorPtr> indexList;
    for (int64_t i = 0; i < in->shape[axis]; i += vecTile[axis]) {
        tileSourceShape[axis] = std::min(vecTile[axis], in->shape[axis] - i);
        tileSourceOffset[axis] = i;
        auto input = in->View(function, tileSourceShape, tileSourceOffset);
        if (input->Datatype() != dtype) {
            input = TensorCastOperation<CastOpType::CAST>(function, input, dtype);
        }
        auto value = std::make_shared<LogicalTensor>(function, dtype, result->shape, validShape);
        auto index = std::make_shared<LogicalTensor>(function, DT_INT32, result->shape, validShape);
        auto& argReduceOp = AddNanReduceOperation(function,
                                                  "TILE_ROW" + op + (lastAxis ? "WITHVALUE_SINGLE" : "WITHVALUE_LINE"),
                                                  {input}, {value, index}, axis, !ignoreNan);
        argReduceOp.SetAttribute(OP_ATTR_PREFIX + "AXIS", axis);
        argReduceOp.SetAttribute(OP_ATTR_PREFIX + "nan_index_offset", i);
        argReduceOp.SetAttribute(OP_ATTR_PREFIX + "nan_finalize", axisTileNum == 1);
        if (preferSignedZero) {
            argReduceOp.SetAttribute(OP_ATTR_PREFIX + "prefer_signed_zero", true);
        }
        valueList.push_back(value);
        indexList.push_back(index);
    }

    MergeArgReduceTuples(function, op, dtype, valueList, indexList, axisTileNum, ignoreNan, preferSignedZero, result);
}

void ReduceSingle(size_t cur, const std::string& op, Input& input, const LogicalTensorPtr result,
                  TileInfo& resultTileInfo, int axis, Function& function, const TileShape& tileShape,
                  std::vector<int> order)
{
    if (order[cur] == axis && cur < order.size() - 1) {
        std::swap(order[cur], order[cur + 1]);
    }
    if (order[cur] == axis) {
        auto inputTile = input.tensor.GetStorage()->View(function, input.tileInfo.shape, input.tileInfo.offset);
        auto resultTile = result->View(function, resultTileInfo.shape, resultTileInfo.offset);
        if (op == "ARGMAX" || op == "ARGMIN") {
            TileArgReduce(function, tileShape, op, inputTile, resultTile, axis);
        } else {
            TileReduceNew(function, tileShape, op, npu::tile_fwk::ReduceType::SINGLE, inputTile, resultTile, axis);
        }
        return;
    }
    auto vecTile = tileShape.GetVecTile();
    for (int i = 0; i < result->shape[order[cur]]; i += vecTile[order[cur]]) {
        resultTileInfo.offset[order[cur]] = i;
        resultTileInfo.shape[order[cur]] = std::min(result->shape[order[cur]] - resultTileInfo.offset[order[cur]],
                                                    vecTile[order[cur]]);
        input.tileInfo.offset[order[cur]] = i % input.tensor.GetShape()[order[cur]];
        input.tileInfo.shape[order[cur]] = std::min(
            input.tensor.GetShape()[order[cur]] - input.tileInfo.offset[order[cur]], vecTile[order[cur]]);
        ReduceSingle(cur + 1, op, input, result, resultTileInfo, axis, function, tileShape, order);
    }
}

void TiledReduceSingle(Function& function, const TileShape& tileShape, const std::string& op,
                       const LogicalTensorPtr& operand, const LogicalTensorPtr& result, int axis)
{
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, op == "MAX" || op == "MIN" || op == "SUM" || op == "PROD" ||
                                                  op == "ARGMAX" || op == "ARGMIN" || op == "MAX_COMBINE_AXIS" ||
                                                  op == "SUM_COMBINE_AXIS")
        << "TiledReduceSingle: unsupported reduction op: " << op;
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, operand->shape.size() == operand->offset.size())
        << "The shape size of operand and offset should be equal, shape size: " << operand->shape.size()
        << ", offset size: " << operand->offset.size();

    if (axis < 0) {
        axis = operand->shape.size() + axis;
    }

    const auto& vecTile = tileShape.GetVecTile();
    CHECK(VectorErrorCode::ERR_CONFIG_TILE, vecTile.valid() && vecTile.size() >= operand->shape.size())
        << "TiledReduceSingle: Reduce requires a positive vector tile size for each input axis, tile shape: "
        << vecTile.tile << ", input rank: " << operand->shape.size();

    // for loops before reduce axis
    TileInfo tileInfo(operand->shape, operand->offset);
    TileInfo resultTileInfo(result->shape, result->offset);
    auto input = Input{operand, tileInfo};
    std::vector<int> defaultAxisOrder;
    for (size_t i = 0; i < operand->shape.size(); i++) {
        defaultAxisOrder.push_back(i);
    }
    ReduceSingle(0, op, input, result, resultTileInfo, axis, function, tileShape, defaultAxisOrder);
}

[[maybe_unused]] void TensorReduceSingle(Function& function, const std::string& op, const Tensor& operand,
                                         Tensor& result, int axis, bool propagateNan = true)
{
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, op == "MAX" || op == "MIN" || op == "SUM" || op == "PROD" ||
                                                  op == "ARGMAX" || op == "ARGMIN" || op == "MAX_COMBINE_AXIS" ||
                                                  op == "SUM_COMBINE_AXIS")
        << "TensorReduceSingle: unsupported reduction op: " << op;
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, operand.GetShape().size() == operand.GetStorage()->offset.size())
        << "The shape size of operand and offset should be equal, shape size: " << operand.GetShape().size()
        << ", offset size: " << operand.GetStorage()->offset.size();
    auto opCode = Opcode::OP_ROWMAX_SINGLE;
    if (op == "MAX") {
        opCode = Opcode::OP_ROWMAX_SINGLE;
    } else if (op == "MIN") {
        opCode = Opcode::OP_ROWMIN_SINGLE;
    } else if (op == "SUM") {
        opCode = Opcode::OP_ROWSUM_SINGLE;
    } else if (op == "PROD") {
        opCode = Opcode::OP_ROWPROD_SINGLE;
    } else if (op == "ARGMAX") {
        opCode = Opcode::OP_ROWARGMAX_SINGLE;
    } else if (op == "ARGMIN") {
        opCode = Opcode::OP_ROWARGMIN_SINGLE;
    }

    if (!operand.GetStorage()->GetDynValidShape().empty()) {
        std::vector<SymbolicScalar> outValidShape;
        for (auto shape : operand.GetStorage()->GetDynValidShape()) {
            outValidShape.push_back(shape);
        }
        outValidShape[axis] = SymbolicScalar(1);
        result.GetStorage()->UpdateDynValidShape(outValidShape);
    }

    auto& newOp = function.AddOperation(opCode, {operand.GetStorage()}, {result.GetStorage()});
    newOp.SetAttribute(OP_ATTR_PREFIX + "AXIS", static_cast<int>(axis));
    if (!propagateNan && IsFloat(operand.GetDataType())) {
        newOp.SetAttribute(OP_ATTR_PREFIX + "propagate_nan", false);
    }
    return;
}

[[maybe_unused]] Tensor ReduceSingle(const std::string& op, const Tensor& operand)
{
    Tensor result(operand.GetStorage()->tensor->datatype, {operand.GetShape()[0], 1});
    Program::GetInstance().AddOperation("REDUCE_" + op + "_SINGLE", {operand.GetStorage()}, {result.GetStorage()});
    return result;
}

static int NormalizeAndValidateReductionAxis(const Tensor& self, int axis)
{
    CheckAxisRange(self, axis);
    auto vecTile = TileShape::Current().GetVecTile();
    CHECK(VectorErrorCode::ERR_CONFIG_TILE, vecTile.valid() && vecTile.size() >= self.GetShape().size())
        << "Reduction axis validation: Reduce requires a positive vector tile size for each input axis, tile shape: "
        << vecTile.tile << ", input rank: " << self.GetShape().size();
    return axis;
}

static Tensor ProcessResultShape(const Tensor& result, const Tensor& self, int axis, bool keepDim)
{
    const int lastDim = self.GetShape().size() - 1;
    if (keepDim || lastDim == 0) {
        return result;
    } else {
        std::vector<SymbolicScalar> outValidShape;
        for (auto shape : self.GetStorage()->GetDynValidShape()) {
            outValidShape.push_back(shape);
        }

        auto outShape = result.GetShape();
        outShape.erase(outShape.begin() + axis);
        outValidShape.erase(outValidShape.begin() + axis);

        return Reshape(result, outShape, outValidShape);
    }
}

Tensor Amax(const Tensor& self, int axis, bool keepDim, bool propagateNan)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Amax");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_ROWMAX_SINGLE);
    CheckTensorDataTypeCombination({self.GetDataType()}, combinations, "AMAX");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "AMAX");
    axis = NormalizeAndValidateReductionAxis(self, axis);

    if (!propagateNan && self.GetDataType() == DT_BF16) {
        return Cast(Amax(Cast(self, DT_FP32), axis, keepDim, false), DT_BF16, CastMode::CAST_RINT);
    }

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(self.GetStorage()->Datatype(), resultShape);
    CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "MAX", self, result, axis, propagateNan);

    return ProcessResultShape(result, self, axis, keepDim);
}

Tensor ArgMax(const Tensor& self, int axis, bool keepDim, bool propagateNan)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "ArgMax");

    std::unordered_set<DataType> supportedTypes = {DT_FP16, DT_BF16, DT_FP32};
    CheckTensorDataType(self.GetStorage(), supportedTypes, "ARGMAX");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "ARGMAX");
    axis = NormalizeAndValidateReductionAxis(self, axis);

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(DataType::DT_INT32, resultShape);
    if (self.GetDataType() == DT_FP16 || (!propagateNan && self.GetDataType() == DT_BF16)) {
        auto castSelf = CALL(CastOperation<CastOpType::CAST>, *Program::GetInstance().GetCurrentFunction(),
                             self.GetStorage(), DataType::DT_FP32, CastMode::CAST_NONE);
        CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "ARGMAX", castSelf, result, axis,
             propagateNan);
    } else {
        CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "ARGMAX", self, result, axis, propagateNan);
    }

    return ProcessResultShape(result, self, axis, keepDim);
}

Tensor ArgMin(const Tensor& self, int axis, bool keepDim, bool propagateNan)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "ArgMin");

    std::unordered_set<DataType> supportedTypes = {DT_FP16, DT_BF16, DT_FP32};
    CheckTensorDataType(self.GetStorage(), supportedTypes, "ARGMIN");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "ARGMIN");
    axis = NormalizeAndValidateReductionAxis(self, axis);

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(DataType::DT_INT32, resultShape);
    if (self.GetDataType() == DT_FP16 || (!propagateNan && self.GetDataType() == DT_BF16)) {
        auto castSelf = CALL(CastOperation<CastOpType::CAST>, *Program::GetInstance().GetCurrentFunction(),
                             self.GetStorage(), DataType::DT_FP32, CastMode::CAST_NONE);
        CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "ARGMIN", castSelf, result, axis,
             propagateNan);
    } else {
        CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "ARGMIN", self, result, axis, propagateNan);
    }

    return ProcessResultShape(result, self, axis, keepDim);
}

Tensor Amin(const Tensor& self, int axis, bool keepDim, bool propagateNan)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Amin");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_ROWMIN_SINGLE);
    CheckTensorDataTypeCombination({self.GetDataType()}, combinations, "AMIN");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "AMIN");
    axis = NormalizeAndValidateReductionAxis(self, axis);

    if (!propagateNan && self.GetDataType() == DT_BF16) {
        return Cast(Amin(Cast(self, DT_FP32), axis, keepDim, false), DT_BF16, CastMode::CAST_RINT);
    }

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(self.GetStorage()->Datatype(), resultShape);
    CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "MIN", self, result, axis, propagateNan);

    return ProcessResultShape(result, self, axis, keepDim);
}

Tensor Sum(const Tensor& self, int axis, bool keepDim)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Sum");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_ROWSUM_SINGLE);
    CheckTensorDataTypeCombination({self.GetDataType()}, combinations, "SUM");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "SUM");
    axis = NormalizeAndValidateReductionAxis(self, axis);

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(self.GetStorage()->Datatype(), resultShape);
    CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "SUM", self, result, axis);

    return ProcessResultShape(result, self, axis, keepDim);
}

Tensor Prod(const Tensor& self, int axis, bool keepDim)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Prod");

    std::unordered_set<DataType> supportedTypes = {DT_FP32, DT_INT32, DT_INT16};
    CheckTensorDataType(self.GetStorage(), supportedTypes, "PROD");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "PROD");

    axis = NormalizeAndValidateReductionAxis(self, axis);

    auto resultShape = self.GetShape();
    resultShape[axis] = 1;

    Tensor result(self.GetStorage()->Datatype(), resultShape);
    CALL(ReduceSingle, *Program::GetInstance().GetCurrentFunction(), "PROD", self, result, axis);

    return ProcessResultShape(result, self, axis, keepDim);
}

static void VarParamVaildCheck(const Tensor& input, std::vector<int>& dim)
{
    std::unordered_set<DataType> supportedTypes = {DT_FP32, DT_FP16, DT_BF16};
    CheckTensorDataType(input.GetStorage(), supportedTypes, "VAR");
    CheckTensorDimRange(input.GetStorage(), 1, NUM_VALUE_4, "VAR");

    Shape shape = input.GetShape();
    uint64_t shapeSize = shape.size();

    CHECK(VectorErrorCode::ERR_PARAM_INVALID, dim.size() <= shapeSize)
        << "The dim.size() must not exceed the input rank, dim.size(): " << dim.size() << ", input rank: " << shapeSize;
    for (uint64_t i = 0; i < shapeSize; i++) {
        CHECK(VectorErrorCode::ERR_PARAM_INVALID, shape[i] > 0)
            << "The input shape dimension must be > 0, shape[" << i << "]: " << shape[i];
    }

    if (dim.empty()) {
        for (uint64_t i = 0; i < shapeSize; i++) {
            dim.push_back(static_cast<int>(i));
        }
    }
    std::set<int> dupDimSet(dim.begin(), dim.end());

    CHECK(VectorErrorCode::ERR_PARAM_INVALID, dupDimSet.size() == dim.size())
        << "There are duplicate elements in dim: " << dim << ", unique count: " << dupDimSet.size()
        << ", dim count: " << dim.size();
    for (size_t i = 0; i < dim.size(); i++) {
        CHECK(VectorErrorCode::ERR_PARAM_INVALID,
              dim[i] < static_cast<int>(shapeSize) && dim[i] >= -(static_cast<int>(shapeSize)))
            << "The value in dim is out of range, dim[" << i << "]: " << dim[i] << ", expected range: ["
            << -static_cast<int>(shapeSize) << ", " << static_cast<int>(shapeSize) - 1 << "]";
        if (dim[i] < 0) {
            dim[i] = dim[i] + static_cast<int>(shapeSize);
        }
    }
    std::sort(dim.begin(), dim.end());
}

static Tensor VarResSqueeze(const Tensor& res, const std::vector<int>& dim, const std::vector<int64_t>& oriVecTile,
                            DataType dtype)
{
    std::vector<int64_t> vecTile(oriVecTile.begin(), oriVecTile.end());
    for (auto it = dim.rbegin(); it != dim.rend(); ++it) {
        vecTile.erase(vecTile.begin() + *it);
    }
    int64_t algnedSize = BLOCK_SIZE / BytesOf(dtype);
    if (vecTile.empty()) {
        vecTile.push_back(algnedSize);
    }
    int64_t lastDimSize = vecTile.back();
    if (lastDimSize % algnedSize != 0) {
        vecTile.back() = CeilDiv(lastDimSize, algnedSize) * algnedSize;
    }
    TileShape::Current().SetVecTile(vecTile);
    return Squeeze(res, dim);
}

Tensor Var(const Tensor& input, const std::vector<int>& dim, float correction, bool keepDim)
{
    CheckVectorOperand(input.GetStorage(), "Var");

    auto vecTile = TileShape::Current().GetVecTile().tile;
    const std::vector<int64_t> blockedTile = {NUM_VALUE_8, NUM_VALUE_2, NUM1, NUM_VALUE_16};
    CHECK(VectorErrorCode::ERR_CONFIG_TILE, vecTile != blockedTile)
        << "Var: the tile shape [8, 2, 1, 16] is temporarily not supported due to a known limitation of the "
           "bisheng compiler.";

    std::vector<int> innerDim(dim.begin(), dim.end());
    VarParamVaildCheck(input, innerDim);

    DataType dtype = input.GetDataType();
    Shape shape = input.GetShape();
    auto castInput = Tensor(DT_FP32, shape);
    if (dtype == DT_FP16 || dtype == DT_BF16) {
        castInput = Cast(input, DT_FP32, CAST_NONE);
    } else {
        castInput = input;
    }

    int calcN = 1;
    auto res = castInput;
    for (size_t i = 0; i < innerDim.size(); i++) {
        calcN *= static_cast<int>(shape[innerDim[i]]);
    }
    res = Div(res, Element(DT_FP32, static_cast<float>(calcN)));
    for (size_t i = 0; i < innerDim.size(); i++) {
        res = Sum(res, innerDim[i], true);
    }

    Shape dstShape = res.GetShape();
    for (size_t i = 0; i < innerDim.size(); i++) {
        dstShape[innerDim[i]] = shape[innerDim[i]];
        res = Expand(res, dstShape);
    }

    res = Sub(castInput, res);
    res = Mul(res, res);
    float count = std::max(0.0f, static_cast<float>(calcN) - correction);
    res = Div(res, Element(DT_FP32, count));
    for (size_t i = 0; i < innerDim.size(); i++) {
        res = Sum(res, innerDim[i], true);
    }
    auto oriVecTile = TileShape::Current().GetVecTile();
    if (!keepDim) {
        res = VarResSqueeze(res, innerDim, oriVecTile.tile, dtype);
    }

    if (dtype == DT_FP16 || dtype == DT_BF16) {
        res = Cast(res, dtype, CAST_NONE);
    }
    if (!keepDim) {
        TileShape::Current().SetVecTile(oriVecTile.tile);
    }

    return res;
}

void TiledReduceExpand(Function& function, const TileShape& tileShape, const std::string& op,
                       const LogicalTensorPtr& operand, const LogicalTensorPtr& result)
{
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, op == "MAX" || op == "SUM")
        << "TiledReduceExpand: unsupported reduction op: " << op;
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, operand->shape.size() == operand->offset.size())
        << "The shape size of operand and offset should be equal, shape size: " << operand->shape.size()
        << ", offset size: " << operand->offset.size();

    // 目前只支持2维操作
    if (operand->shape.size() != NUM_VALUE_2) {
        CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
            << "TiledReduceExpand: Unsupported operand rank: " << operand->shape.size()
            << ", expected: " << NUM_VALUE_2;
    }

    auto& vecTile = tileShape.GetVecTile();
    TileInfo tileInfo({vecTile[0], operand->shape[1]}, std::vector<int64_t>(operand->offset.size()));

    for (int i = 0; i < operand->shape[0]; i += vecTile[0]) {
        tileInfo.offset[0] = i;
        auto inputTile = operand->View(function, tileInfo.shape, tileInfo.offset);
        auto resultTile = result->View(function, tileInfo.shape, tileInfo.offset);
        TileReduceNew(function, tileShape, op, npu::tile_fwk::ReduceType::EXPAND, inputTile, resultTile);
    }
}

[[maybe_unused]] void TensorReduceExpand(Function& function, const std::string& op, const LogicalTensorPtr& operand,
                                         const LogicalTensorPtr& result)
{
    function.AddOperation(op == "MAX" ? Opcode::OP_ROWEXPMAX : Opcode::OP_ROWEXPSUM, {operand}, {result});
}

void TensorReduceExpand(Function& function, const std::string& op, const Tensor& operand, const Tensor& result)
{
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, op == "MAX" || op == "SUM")
        << "TensorReduceExpand: unsupported reduction op: " << op;
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, operand.GetShape().size() == operand.GetStorage()->offset.size())
        << "The shape size of operand and offset must be equal, shape size: " << operand.GetShape().size()
        << ", offset size: " << operand.GetStorage()->offset.size();
    function.AddOperation(op == "MAX" ? Opcode::OP_ROWEXPMAX : Opcode::OP_ROWEXPSUM, {operand.GetStorage()},
                          {result.GetStorage()});
    return;
}

[[maybe_unused]] Tensor ReduceExpand(const std::string& op, const Tensor& operand)
{
    Tensor result(operand.GetStorage()->tensor->datatype, operand.GetShape());
    Program::GetInstance().AddOperation("ROW_" + op + "_EXPAND", {operand.GetStorage()}, {result.GetStorage()});
    return result;
}

void TiledReduceExpandNew(Function& function, const TileShape& tileShape, const std::string& op,
                          const LogicalTensorPtr& operand, const LogicalTensorPtr& result)
{
    // 目前只支持2维操作
    if (operand->shape.size() != NUM_VALUE_2) {
        CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
            << "TiledReduceExpandNew: Unsupported operand rank: " << operand->shape.size()
            << ", expected: " << NUM_VALUE_2;
    }
    auto& vecTile = tileShape.GetVecTile();
    TileInfo tileInfo({vecTile[0], operand->shape[1]}, std::vector<int64_t>(operand->offset.size()));

    for (int i = 0; i < operand->shape[0]; i += vecTile[0]) {
        tileInfo.offset[0] = i;
        auto inputTile = operand->View(function, tileInfo.shape, tileInfo.offset);
        auto resultTile = result->View(function, tileInfo.shape, tileInfo.offset);
        TileReduceNew(function, tileShape, op, npu::tile_fwk::ReduceType::EXPAND, inputTile, resultTile);
    }
}

Tensor RowSumExpand(const Tensor& operand)
{
    DECLARE_TRACER();
    CheckVectorOperand(operand.GetStorage(), "RowSumExpand");

    Tensor result(operand.GetStorage()->Datatype(), operand.GetShape());
    CALL(ReduceExpand, *Program::GetInstance().GetCurrentFunction(), "SUM", operand, result);
    return result;
}

Tensor RowMaxExpand(const Tensor& operand)
{
    DECLARE_TRACER();
    CheckVectorOperand(operand.GetStorage(), "RowMaxExpand");

    Tensor result(operand.GetStorage()->Datatype(), operand.GetShape());
    CALL(ReduceExpand, *Program::GetInstance().GetCurrentFunction(), "MAX", operand, result);
    return result;
}

void RowMaxSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                   const std::vector<LogicalTensorPtr>& iOperand,
                                   const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "MAX", iOperand[0], oOperand[0], axis);
}

void RowMinSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                   const std::vector<LogicalTensorPtr>& iOperand,
                                   const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "MIN", iOperand[0], oOperand[0], axis);
}

void RowSumSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                   const std::vector<LogicalTensorPtr>& iOperand,
                                   const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "SUM", iOperand[0], oOperand[0], axis);
}

void RowProdSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                    const std::vector<LogicalTensorPtr>& iOperand,
                                    const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "PROD", iOperand[0], oOperand[0], axis);
}

void RowExpMaxSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                      const std::vector<LogicalTensorPtr>& iOperand,
                                      const std::vector<LogicalTensorPtr>& oOperand,
                                      [[maybe_unused]] const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    TiledReduceExpand(function, tileShape, "MAX", iOperand[0], oOperand[0]);
}

void RowExpSumSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                      const std::vector<LogicalTensorPtr>& iOperand,
                                      const std::vector<LogicalTensorPtr>& oOperand,
                                      [[maybe_unused]] const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    TiledReduceExpand(function, tileShape, "SUM", iOperand[0], oOperand[0]);
}

void RowArgMaxSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                      const std::vector<LogicalTensorPtr>& iOperand,
                                      const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "ARGMAX", iOperand[0], oOperand[0], axis);
}

void RowArgMinSingleOperationTileFunc(Function& function, const TileShape& tileShape,
                                      const std::vector<LogicalTensorPtr>& iOperand,
                                      const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    UnaryOperationOperandCheck(iOperand, oOperand);
    auto axis = op.GetIntAttribute(OP_ATTR_PREFIX + "AXIS");
    TiledReduceSingle(function, tileShape, "ARGMIN", iOperand[0], oOperand[0], axis);
}

REGISTER_OPERATION_TILED_FUNC(OP_ROWMAX_SINGLE, Opcode::OP_ROWMAX_SINGLE, RowMaxSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWMIN_SINGLE, Opcode::OP_ROWMIN_SINGLE, RowMinSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWSUM_SINGLE, Opcode::OP_ROWSUM_SINGLE, RowSumSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWPROD_SINGLE, Opcode::OP_ROWPROD_SINGLE, RowProdSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWARGMAX_SINGLE, Opcode::OP_ROWARGMAX_SINGLE, RowArgMaxSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWARGMIN_SINGLE, Opcode::OP_ROWARGMIN_SINGLE, RowArgMinSingleOperationTileFunc);

REGISTER_OPERATION_TILED_FUNC(OP_ROWEXPMAX, Opcode::OP_ROWEXPMAX, RowExpMaxSingleOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_ROWEXPSUM, Opcode::OP_ROWEXPSUM, RowExpSumSingleOperationTileFunc);

} // namespace npu::tile_fwk
