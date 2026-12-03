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

namespace npu::tile_fwk {
LogicalTensorPtr TensorWhereOperation(Function&, const Tensor&, const Tensor&, const Tensor&);
LogicalTensorPtr TensorWhereOperation(Function&, const Tensor&, const Tensor&, const Element&);
LogicalTensorPtr TensorWhereOperation(Function&, const Tensor&, const Element&, const Tensor&);
LogicalTensorPtr TensorWhereOperation(Function&, const Tensor&, const Element&, const Element&);
} // namespace npu::tile_fwk

TEST_F(VectorLogValidationTest, WhereConditionOffsetRanksAcrossOverloads)
{
    Tensor condition(DT_BOOL, {2, 8});
    Tensor input(DT_FP32, {2, 8});
    Tensor other(DT_FP32, {2, 8});
    const Element scalar(DT_FP32, 0.5f);
    FUNCTION("WhereConditionOffsetRanks", {condition, input, other})
    {
        const auto offset = condition.GetStorage()->offset;
        condition.GetStorage()->offset.resize(1);
        ExpectDiagnostic([&] { (void)Where(condition, input, other); },
                         {"Where tensor/tensor condition shape rank 2 must equal offset rank 1"});
        ExpectDiagnostic([&] { (void)Where(condition, input, scalar); },
                         {"Where tensor/scalar condition shape rank 2 must equal offset rank 1"});
        ExpectDiagnostic([&] { (void)Where(condition, scalar, other); },
                         {"Where scalar/tensor condition shape rank 2 must equal offset rank 1"});
        ExpectDiagnostic([&] { (void)Where(condition, scalar, scalar); },
                         {"Where scalar/scalar condition shape rank 2 must equal offset rank 1"});
        condition.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, WhereOtherOffsetRanksAcrossOverloads)
{
    Tensor condition(DT_BOOL, {2, 8});
    Tensor input(DT_FP32, {2, 8});
    Tensor other(DT_FP32, {2, 8});
    FUNCTION("WhereOtherOffsetRanks", {condition, input, other})
    {
        const auto offset = other.GetStorage()->offset;
        other.GetStorage()->offset.resize(1);
        ExpectDiagnostic([&] { (void)Where(condition, input, other); },
                         {"Where tensor/tensor other shape rank 2 must equal offset rank 1"});
        ExpectDiagnostic([&] { (void)Where(condition, Element(DT_FP32, 0.5f), other); },
                         {"Where scalar/tensor other shape rank 2 must equal offset rank 1"});
        other.GetStorage()->offset = offset;
    }
}

TEST_F(VectorLogValidationTest, WherePackedMaskRejectsUnalignedValues)
{
    Tensor condition(DT_UINT8, {2, 1});
    Tensor aligned(DT_FP32, {2, 8});
    Tensor unaligned(DT_FP32, {2, 7});
    const Element scalar(DT_FP32, 0.5f);
    FUNCTION("WherePackedMaskUnalignedValues", {condition, aligned, unaligned})
    {
        ExpectDiagnostic([&] { (void)Where(condition, aligned, unaligned); },
                         {"Where tensor/tensor other last dimension must be 1 or a multiple of 8 elements",
                          "for a packed UINT8 condition, but got 7"});
        ExpectDiagnostic([&] { (void)Where(condition, unaligned, scalar); },
                         {"Where tensor/scalar input last dimension must be 1 or a multiple of 8 elements",
                          "for a packed UINT8 condition, but got 7"});
        ExpectDiagnostic([&] { (void)Where(condition, scalar, unaligned); },
                         {"Where scalar/tensor other last dimension must be 1 or a multiple of 8 elements",
                          "for a packed UINT8 condition, but got 7"});
    }
}

TEST_F(VectorLogValidationTest, WhereBuildersReportUnsupportedConditionDtype)
{
    Tensor condition(DT_INT32, {2, 8});
    Tensor input(DT_FP32, {2, 8});
    Tensor other(DT_FP32, {2, 8});
    const Element scalar(DT_FP32, 0.5f);
    FUNCTION("WhereBuildersUnsupportedConditionDtype", {condition, input, other})
    {
        // The public dtype guard runs first. Exercise the internal builders' defensive diagnostics separately.
        auto& function = *Program::GetInstance().GetCurrentFunction();
        ExpectDiagnostic([&] { (void)TensorWhereOperation(function, condition, input, other); },
                         {"Where tensor/tensor condition dtype must be DT_UINT8 or DT_BOOL, but got DT_INT32"});
        ExpectDiagnostic([&] { (void)TensorWhereOperation(function, condition, input, scalar); },
                         {"Where tensor/scalar condition dtype must be DT_UINT8 or DT_BOOL, but got DT_INT32"});
        ExpectDiagnostic([&] { (void)TensorWhereOperation(function, condition, scalar, other); },
                         {"Where scalar/tensor condition dtype must be DT_UINT8 or DT_BOOL, but got DT_INT32"});
        ExpectDiagnostic([&] { (void)TensorWhereOperation(function, condition, scalar, scalar); },
                         {"Where scalar/scalar condition dtype must be DT_UINT8 or DT_BOOL, but got DT_INT32"});
    }
}

TEST_F(VectorLogValidationTest, WherePackedMaskTilingReportsAlignmentAcrossOverloads)
{
    Tensor condition(DT_UINT8, {2, 1});
    Tensor input(DT_FP32, {2, 8});
    Tensor other(DT_FP32, {2, 8});
    const Element scalar(DT_FP32, 0.5f);
    FUNCTION("WherePackedMaskTileAlignment", {condition, input, other})
    {
        auto& function = *Program::GetInstance().GetCurrentFunction();
        TileShape tile;
        tile.SetVecTile(2, 7);
        const auto expectTileAlignment = [&](Opcode opcode) {
            auto& operation = function.Operations(false).back();
            ASSERT_EQ(operation.GetOpcode(), opcode);
            ExpectDiagnostic(
                [&] {
                    ExpandOperationInto(function, tile, opcode, operation.GetIOperands(), operation.GetOOperands(),
                                        operation);
                },
                {"Where with a packed UINT8 condition requires the last tile dimension to be a multiple of 8 elements",
                 "but got 7"});
        };
        (void)Where(condition, input, other);
        expectTileAlignment(Opcode::OP_WHERE_TT);
        (void)Where(condition, input, scalar);
        expectTileAlignment(Opcode::OP_WHERE_TS);
        (void)Where(condition, scalar, other);
        expectTileAlignment(Opcode::OP_WHERE_ST);
        (void)Where(condition, scalar, scalar);
        expectTileAlignment(Opcode::OP_WHERE_SS);
    }
}
