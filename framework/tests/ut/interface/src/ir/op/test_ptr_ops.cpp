/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_ptr_ops.cpp
 * \brief Coverage tests for ptr_ops.cpp type deduction (ptr.addptr, ptr.make_tensor)
 */

#include "gtest/gtest.h"

#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "core/ir_error.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "test_op_helpers.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace ir {

using namespace test_helpers;

class PtrOpsTest : public testing::Test {};

// ============================================================================
// tensor.data_ptr and ptr.make_ptr
// ============================================================================

TEST_F(PtrOpsTest, TensorDataPtrPreservesDtypeAndMemorySpace)
{
    auto& reg = OpRegistry::GetInstance();
    auto tensor = MakeTensorVar("tensor", {16}, DataType::FP32);
    auto ptr = reg.Create("tensor.data_ptr", {tensor}, Sp());
    auto type = As<PtrType>(ptr->GetType());
    ASSERT_NE(type, nullptr);
    EXPECT_EQ(ExtractPtrElemDataType(type), DataType::FP32);
    EXPECT_EQ(type->memorySpace_, MemorySpace::DDR);

    auto address = std::make_shared<ConstInt>(0, DataType::INT64, Sp());
    auto memref = std::make_shared<MemRef>(MemorySpace::Vec, address, 64);
    auto localType = std::make_shared<TensorType>(std::vector<int64_t>{16}, DataType::FP32, memref);
    auto local = std::make_shared<Var>("local", localType, Sp());
    auto localPtr = reg.Create("tensor.data_ptr", {local}, Sp());
    EXPECT_EQ(As<PtrType>(localPtr->GetType())->memorySpace_, MemorySpace::Vec);

    auto cast = reg.Create("ptr.make_ptr", {localPtr}, {{"dtype", DataType::FP16}}, Sp());
    auto castType = As<PtrType>(cast->GetType());
    ASSERT_NE(castType, nullptr);
    EXPECT_EQ(ExtractPtrElemDataType(castType), DataType::FP16);
    EXPECT_EQ(castType->memorySpace_, MemorySpace::Vec);
}

TEST_F(PtrOpsTest, TensorDataPtrAndMakePtrRequireTheirOwnOperandTypes)
{
    auto& reg = OpRegistry::GetInstance();
    auto tensor = MakeTensorVar("tensor", {16}, DataType::FP32);
    auto ptr = MakePtrVar("ptr", DataType::FP32);
    EXPECT_THROW((void)reg.Create("tensor.data_ptr", {ptr}, Sp()), npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("ptr.make_ptr", {tensor}, Sp()), npu::tile_fwk::Error);
    EXPECT_THROW((void)reg.Create("ptr.make_ptr", {MakeScalarVar("scalar", DataType::FP32)}, Sp()),
                 npu::tile_fwk::Error);
}

// ============================================================================
// ptr.addptr
// ============================================================================

TEST_F(PtrOpsTest, AddPtr_PtrAndOffset_ReturnsPtrType)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP16);
    auto offset = MakeScalarVar("off", DataType::INT64);
    auto call = reg.Create("ptr.addptr", {ptr, offset}, Sp());
    auto rt = As<PtrType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(ExtractPtrElemDataType(rt), DataType::FP16);
}

TEST_F(PtrOpsTest, AddPtr_ChainedAddPtr_ReturnsPtrType)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP32);
    auto off1 = std::make_shared<ConstInt>(int64_t(16), DataType::INT64, Sp());
    auto call1 = reg.Create("ptr.addptr", {ptr, off1}, Sp());

    // Chain: addptr on the result of addptr
    auto off2 = std::make_shared<ConstInt>(int64_t(32), DataType::INT64, Sp());
    auto call2 = reg.Create("ptr.addptr", {call1, off2}, Sp());
    auto rt = As<PtrType>(call2->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(ExtractPtrElemDataType(rt), DataType::FP32);
}

TEST_F(PtrOpsTest, AddPtr_WrongArgCount_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    EXPECT_THROW((void)reg.Create("ptr.addptr", {MakePtrVar("p", DataType::FP16)}, Sp()), npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, AddPtr_NonPtrFirst_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    EXPECT_THROW((void)reg.Create("ptr.addptr",
                                  {MakeScalarVar("s", DataType::FP32), MakeScalarVar("off", DataType::INT64)}, Sp()),
                 npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, AddPtr_NonIntegerOffset_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    EXPECT_THROW(
        (void)reg.Create("ptr.addptr", {MakePtrVar("p", DataType::FP16), MakeScalarVar("off", DataType::FP32)}, Sp()),
        npu::tile_fwk::Error);
}

// ============================================================================
// ptr.make_tensor
// ============================================================================

TEST_F(PtrOpsTest, MakeTensor_PtrShapeStride_ReturnsTensorType)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP16);
    auto shape = MakeIntTuple({16, 32});
    auto stride = MakeIntTuple({32, 1});
    auto call = reg.Create("ptr.make_tensor", {ptr, shape, stride}, Sp());
    auto rt = As<TensorType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(rt->dtype_, DataType::FP16);
    ASSERT_EQ(rt->shape_.size(), 2u);
    ASSERT_EQ(rt->tensor_view_.stride.size(), 2u);
    EXPECT_EQ(As<ConstInt>(rt->shape_[0])->value_, 16);
    EXPECT_EQ(As<ConstInt>(rt->shape_[1])->value_, 32);
    EXPECT_EQ(As<ConstInt>(rt->tensor_view_.stride[0])->value_, 32);
    EXPECT_EQ(As<ConstInt>(rt->tensor_view_.stride[1])->value_, 1);
    EXPECT_EQ(call->args_[1], shape);
    EXPECT_EQ(call->args_[2], stride);
}

TEST_F(PtrOpsTest, MakeTensor_OnlyRuntimeAxesAreDynamic)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP16);
    auto n = MakeScalarVar("n", DataType::INT64);
    auto step = MakeScalarVar("step", DataType::INT64);
    auto shape = std::make_shared<MakeTuple>(
        std::vector<ExprPtr>{std::make_shared<ConstInt>(8, DataType::INT64, Sp()), n}, Sp());
    auto stride = std::make_shared<MakeTuple>(
        std::vector<ExprPtr>{step, std::make_shared<ConstInt>(2, DataType::INT64, Sp())}, Sp());
    auto call = reg.Create("ptr.make_tensor", {ptr, shape, stride}, Sp());
    auto type = As<TensorType>(call->GetType());
    EXPECT_EQ(As<ConstInt>(type->shape_[0])->value_, 8);
    EXPECT_EQ(As<ConstInt>(type->shape_[1])->value_, -1);
    EXPECT_EQ(As<ConstInt>(type->tensor_view_.stride[0])->value_, -1);
    EXPECT_EQ(As<ConstInt>(type->tensor_view_.stride[1])->value_, 2);
    EXPECT_EQ(call->args_[1], shape);
    EXPECT_EQ(call->args_[2], stride);

    auto contiguous = reg.Create("ptr.make_tensor", {ptr, shape, MakeIntTuple({})}, Sp());
    const auto& view = As<TensorType>(contiguous->GetType())->tensor_view_;
    EXPECT_EQ(As<ConstInt>(view.stride[0])->value_, -1);
    EXPECT_EQ(As<ConstInt>(view.stride[1])->value_, 1);
}

TEST_F(PtrOpsTest, TensorMetadataRequiresAnInRangeAxis)
{
    auto& reg = OpRegistry::GetInstance();
    auto tensor = MakeTensorVar("tensor", {8, 16}, DataType::FP16);
    for (const auto* op : {"tensor.shape", "tensor.stride"}) {
        auto read = reg.Create(op, {tensor}, {{"axis", 1}}, Sp());
        EXPECT_EQ(As<ScalarType>(read->GetType())->dtype_, DataType::INT64);
        EXPECT_THROW((void)reg.Create(op, {tensor}, {{"axis", -1}}, Sp()), npu::tile_fwk::Error);
        EXPECT_THROW((void)reg.Create(op, {tensor}, {{"axis", 2}}, Sp()), npu::tile_fwk::Error);
    }
}

TEST_F(PtrOpsTest, MakeTensor_TensorSourceUsesSourceOrExplicitDtype)
{
    auto& reg = OpRegistry::GetInstance();
    auto tensor = MakeTensorVar("tensor", {16, 32}, DataType::FP32);
    auto shape = MakeIntTuple({8, 16});
    auto stride = MakeIntTuple({16, 1});

    auto default_call = reg.Create("ptr.make_tensor", {tensor, shape, stride}, Sp());
    auto default_type = As<TensorType>(default_call->GetType());
    ASSERT_NE(default_type, nullptr);
    EXPECT_EQ(default_type->dtype_, DataType::FP32);
    EXPECT_EQ(default_type->shape_.size(), 2u);

    std::vector<std::pair<std::string, std::any>> kwargs = {{"dtype", DataType::FP16}};
    auto cast_call = reg.Create("ptr.make_tensor", {tensor, shape, stride}, kwargs, Sp());
    auto cast_type = As<TensorType>(cast_call->GetType());
    ASSERT_NE(cast_type, nullptr);
    EXPECT_EQ(cast_type->dtype_, DataType::FP16);
    EXPECT_EQ(cast_type->shape_.size(), 2u);
}

TEST_F(PtrOpsTest, MakeTensor_WrongArgCount_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP16);
    auto shape = MakeIntTuple({16});
    EXPECT_THROW((void)reg.Create("ptr.make_tensor", {ptr, shape}, Sp()), npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, MakeTensor_NonPtrFirst_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    EXPECT_THROW((void)reg.Create("ptr.make_tensor",
                                  {MakeScalarVar("s", DataType::FP32), MakeIntTuple({16}), MakeIntTuple({1})}, Sp()),
                 npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, MakeTensor_ShapeStrideMismatch_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP32);
    auto shape = MakeIntTuple({16, 32});
    auto stride = MakeIntTuple({1}); // rank mismatch
    EXPECT_THROW((void)reg.Create("ptr.make_tensor", {ptr, shape, stride}, Sp()), npu::tile_fwk::Error);
}

// ----------------------------------------------------------------------------
// Sub-byte views: the axis two elements are packed along must be contiguous.
//
// A 4-bit element has no address of its own, so a stride other than 1 on the innermost axis
// cannot be turned into the element stride the GlobalTensor descriptor needs, nor added to a
// pointer whose element type is a packed pair. The view op rejects it while the span still
// points at the caller. Which dtype decides this is the *result* dtype, so an explicit dtype
// kwarg both imposes and lifts the rule.
// ----------------------------------------------------------------------------

TEST_F(PtrOpsTest, MakeTensor_SubByteContiguousInnermost_Ok)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP4E2M1);
    auto call = reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 64}), MakeIntTuple({64, 1})}, Sp());
    auto rt = As<TensorType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(rt->dtype_, DataType::FP4E2M1);
    EXPECT_EQ(rt->shape_.size(), 2u);
}

TEST_F(PtrOpsTest, MakeTensor_SubByteStridedInnermost_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP4E2M1);
    EXPECT_THROW((void)reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 32}), MakeIntTuple({64, 2})}, Sp()),
                 npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, MakeTensor_SubByteRuntimeInnermostStride_Throws)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP4E1M2);
    // Not a ConstInt at all: it cannot be proven contiguous, so it is refused too.
    std::vector<ExprPtr> elems = {std::make_shared<ConstInt>(64, DataType::INT64, Sp()),
                                  MakeScalarVar("runtime_stride", DataType::INT64)};
    auto stride = std::make_shared<MakeTuple>(elems, Sp());
    EXPECT_THROW((void)reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 32}), stride}, Sp()),
                 npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, MakeTensor_SubByteEmptyStride_Ok)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP4E2M1);
    // An empty stride tuple means "contiguous row-major", so there is nothing to reject.
    auto call = reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 64}), MakeIntTuple({})}, Sp());
    auto rt = As<TensorType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(rt->dtype_, DataType::FP4E2M1);
}

TEST_F(PtrOpsTest, MakeTensor_WholeByteStridedInnermost_Ok)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP16);
    // Whole-byte elements are individually addressable, so a strided innermost axis is fine.
    auto call = reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 32}), MakeIntTuple({64, 2})}, Sp());
    auto rt = As<TensorType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(rt->dtype_, DataType::FP16);
}

TEST_F(PtrOpsTest, MakeTensor_DtypeKwargImposesTheSubByteRule)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::UINT8); // whole-byte *source*
    std::vector<std::pair<std::string, std::any>> kwargs = {{"dtype", DataType::FP4E2M1}};
    // Reinterpreted as fp4, so the rule applies even though the source dtype would not trip it.
    EXPECT_THROW(
        (void)reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 32}), MakeIntTuple({64, 2})}, kwargs, Sp()),
        npu::tile_fwk::Error);
}

TEST_F(PtrOpsTest, MakeTensor_DtypeKwargLiftsTheSubByteRule)
{
    auto& reg = OpRegistry::GetInstance();
    auto ptr = MakePtrVar("p", DataType::FP4E2M1); // sub-byte *source*
    std::vector<std::pair<std::string, std::any>> kwargs = {{"dtype", DataType::UINT8}};
    // Reinterpreted as bytes, which are addressable, so the strided innermost axis is allowed.
    auto call = reg.Create("ptr.make_tensor", {ptr, MakeIntTuple({128, 32}), MakeIntTuple({64, 2})}, kwargs, Sp());
    auto rt = As<TensorType>(call->GetType());
    ASSERT_NE(rt, nullptr);
    EXPECT_EQ(rt->dtype_, DataType::UINT8);
}

} // namespace ir
} // namespace pypto
