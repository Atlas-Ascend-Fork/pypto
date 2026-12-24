/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file ptr_ops.cpp
 * \brief Pointer, tensor view, and dynamic-input descriptor operations.
 *
 * These ops emit PTO MLIR instructions (pto.addptr, pto.make_tensor_view)
 */

#include <any>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/dtype.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

TypePtr DeduceAddPtrType([[maybe_unused]] const std::vector<ExprPtr>& args,
                         [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    // ptr.addptr: Advance a pointer by an integer offset
    // Args: (ptr, offset)
    // Returns: same PtrType as input (pointer bumped but same element dtype)
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x2)
        << "ptr.addptr requires exactly 2 arguments (ptr, offset), but got " << args.size();

    // First argument must be PtrType
    auto ptrType = As<PtrType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptrType)
        << "ptr.addptr requires first argument to be a PtrType, but got " << args[0]->GetType()->TypeName()
        << ". Use pl.Ptr[dtype] to annotate pointer parameters.";

    // Second argument must be ScalarType with integer dtype
    auto offsetType = As<ScalarType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, offsetType)
        << "ptr.addptr requires second argument (offset) to be a ScalarType, but got "
        << args[1]->GetType()->TypeName();
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, offsetType->dtype_.IsInt())
        << "ptr.addptr offset must have an integer dtype, but got " << offsetType->dtype_.ToString();

    // Return the same PtrType (pointer is advanced but still points to same element type and space).
    return std::make_shared<PtrType>(ptrType->type_, ptrType->memorySpace_);
}

REGISTER_OP("ptr.addptr")
    .set_op_category("PtrOp")
    .set_description("Advance a pointer by an integer offset (emits pto.addptr)")
    .add_argument("ptr", "Input raw pointer (PtrType)")
    .add_argument("offset", "Integer byte offset (ScalarType with integer dtype)")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceAddPtrType(args, kwargs);
    });

TypePtr DeduceMakePtrType(const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1)
        << "ptr.make_ptr requires exactly 1 argument (ptr), but got " << args.size();
    auto ptr = As<PtrType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptr)
        << "ptr.make_ptr requires a PtrType, but got " << args[0]->GetType()->TypeName();
    const auto dtype = GetOpKwarg<DataType>(kwargs, "dtype", ExtractPtrElemDataType(ptr));
    return std::make_shared<PtrType>(dtype, ptr->memorySpace_);
}

REGISTER_OP("ptr.make_ptr")
    .set_op_category("PtrOp")
    .set_description("Reinterpret a pointer as a different element dtype (emits a pointer cast)")
    .add_argument("ptr", "Input raw pointer (PtrType)")
    .set_attr<DataType>("dtype")
    .f_deduce_type(DeduceMakePtrType);

static std::vector<ExprPtr> TensorTypeAxes(const std::vector<ExprPtr>& operands)
{
    std::vector<ExprPtr> axes;
    axes.reserve(operands.size());
    for (const auto& operand : operands) {
        auto value = GetConstantDimension(operand).value_or(-1);
        axes.push_back(std::make_shared<ConstInt>(value, DataType::INT64, operand->span_));
    }
    return axes;
}

TypePtr DeduceMakeTensorType([[maybe_unused]] const std::vector<ExprPtr>& args,
                             [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    // ptr.make_tensor: Create a tensor view from a pointer (or an existing tensor) with
    // shape and optional strides. An empty stride tuple means an implicit contiguous
    // row-major layout. Args: (ptr_or_tensor, shape_tuple, stride_tuple)
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << "ptr.make_tensor requires exactly 3 arguments (ptr, shape, stride), but got " << args.size();

    // Both a raw pointer and a tensor supply the underlying data address.
    DataType sourceDtype;
    if (auto ptrType = As<PtrType>(args[0]->GetType())) {
        sourceDtype = ExtractPtrElemDataType(ptrType);
    } else if (auto srcTensorType = As<TensorType>(args[0]->GetType())) {
        sourceDtype = srcTensorType->dtype_;
    } else {
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, false)
            << "ptr.make_tensor requires first argument to be a PtrType or TensorType, but got "
            << args[0]->GetType()->TypeName()
            << ". Use pl.Ptr[dtype] to annotate pointer parameters, or pass an existing pl.Tensor.";
    }

    // Second argument must be MakeTuple (shape)
    auto shapeTuple = As<MakeTuple>(args[1]);
    PRO_IR_CHECK(ExternalError::INVALID_SHAPE, shapeTuple) << "ptr.make_tensor requires shape to be a MakeTuple";

    // Third argument must be MakeTuple (stride); an empty tuple means implicit contiguous stride.
    auto strideTuple = As<MakeTuple>(args[2]);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, strideTuple) << "ptr.make_tensor requires stride to be a MakeTuple";

    const auto& stride = strideTuple->elements_;
    if (!stride.empty()) {
        PRO_IR_CHECK(ExternalError::INVALID_SHAPE, shapeTuple->elements_.size() == stride.size())
            << "ptr.make_tensor shape rank (" << shapeTuple->elements_.size() << ") must match stride rank ("
            << stride.size() << ")";
    }

    // Element dtype: use the explicit 'dtype' kwarg if provided, otherwise derive it from the
    // source pointer/tensor's element type. This lets callers reinterpret a raw byte pointer
    // (e.g. uint8) as a typed view (e.g. fp16) without baking the dtype into the pointer parameter.
    DataType resultDtype = GetOpKwarg<DataType>(kwargs, "dtype", std::optional<DataType>(sourceDtype));

    // A sub-byte element has no address of its own: two FP4 values share a byte, so the axis they
    // are packed along -- the innermost one -- has to be contiguous. Any other stride there cannot
    // be turned into the element stride the GlobalTensor descriptor needs, and the offset it feeds
    // is added to a pointer whose element type is a packed pair. Reject it here, while the op's
    // span still points at the user's make_tensor call.
    constexpr size_t kBitsPerByte = 8;
    if (!stride.empty() && resultDtype.GetBit() < kBitsPerByte) {
        auto innermost = As<ConstInt>(stride.back());
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, innermost != nullptr && innermost->value_ == 1)
            << "ptr.make_tensor: a " << resultDtype.ToString()
            << " view must be contiguous along its innermost axis (stride 1), because two elements "
            << "share a byte there and a half-byte cannot be addressed; got "
            << (innermost != nullptr ? std::to_string(innermost->value_) : std::string("a runtime stride"));
    }

    auto shape = TensorTypeAxes(shapeTuple->elements_);
    TensorView view(TensorTypeAxes(stride), Layout::ND);
    return std::make_shared<TensorType>(std::move(shape), resultDtype, std::nullopt, std::move(view));
}

REGISTER_OP("ptr.make_tensor")
    .set_op_category("PtrOp")
    .set_description("Create a tensor view from a pointer or an existing tensor with shape and optional strides"
                     " (an empty stride means contiguous row-major layout; emits pto.make_tensor_view)")
    .add_argument("ptr", "Input raw pointer (PtrType) or source tensor (TensorType)")
    .add_argument("shape", "New shape dimensions (MakeTuple of ConstInt)")
    .add_argument("stride", "Stride per dimension (MakeTuple of ConstInt or Var; empty means contiguous)")
    .set_attr<DataType>("dtype")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceMakeTensorType(args, kwargs);
    });

REGISTER_OP("tensor.data_ptr")
    .set_op_category("PtrOp")
    .set_description("Read the data pointer of a tensor")
    .add_argument("tensor", "Source tensor")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>&) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1) << "tensor.data_ptr requires one operand";
        auto tensor = As<TensorType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, tensor) << "tensor.data_ptr requires a Tensor";
        const auto memref = tensor->memref_.value_or(nullptr);
        return std::make_shared<PtrType>(tensor->dtype_, memref ? memref->GetMemorySpace() : MemorySpace::DDR);
    });

static TypePtr DeduceTensorAxisType(const std::vector<ExprPtr>& args,
                                    const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1) << "Tensor metadata requires one operand";
    auto tensor = As<TensorType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, tensor) << "Tensor metadata requires a Tensor";
    int axis = GetOpKwarg<int>(kwargs, "axis");
    PRO_IR_CHECK(ExternalError::INVALID_SHAPE, axis >= 0 && static_cast<size_t>(axis) < tensor->shape_.size())
        << "Tensor axis " << axis << " out of range for rank " << tensor->shape_.size();
    return std::make_shared<ScalarType>(DataType::INT64);
}

REGISTER_OP("tensor.shape")
    .set_op_category("PtrOp")
    .set_description("Read a logical tensor dimension")
    .add_argument("tensor", "Source tensor")
    .set_attr<int>("axis")
    .f_deduce_type(DeduceTensorAxisType);

REGISTER_OP("tensor.stride")
    .set_op_category("PtrOp")
    .set_description("Read a tensor element stride")
    .add_argument("tensor", "Source tensor")
    .set_attr<int>("axis")
    .f_deduce_type(DeduceTensorAxisType);

// Pointer to the i-th tensor inside a runtime-variadic (DYNAMIC) input descriptor. Returns a
// PtrType; build a typed view with pl.make_tensor(ptr, shape, stride, dtype=...).
TypePtr DeduceBlockDynamicInputPtrType(const std::vector<ExprPtr>& args, const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == NUM_VALUE_2)
        << "The operator " << opName << " requires 2 arguments (x, i), but got " << args.size();
    auto descType = As<PtrType>(args[0] ? args[0]->GetType() : nullptr);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, descType != nullptr)
        << "The operator " << opName << " requires a PtrType as its first argument, got "
        << (args[0] ? args[0]->GetType()->TypeName() : std::string("null"));
    return std::make_shared<PtrType>(descType->type_, descType->memorySpace_);
}

REGISTER_OP("dynamic_input_ptr")
    .set_op_category("LanguageOp")
    .set_description("Pointer to the i-th tensor in a runtime-variadic (DYNAMIC) input descriptor")
    .add_argument("x", "Descriptor pointer of the dynamic input (PtrType)")
    .add_argument("i", "Tensor index within the descriptor")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockDynamicInputPtrType(args, "dynamic_input_ptr");
    });

// Shape entry of the i-th tensor inside a runtime-variadic (DYNAMIC) input descriptor
// (dim != 0 form). Returns an INT64 scalar (the length of that axis).
TypePtr DeduceBlockDynamicInputDimType(const std::vector<ExprPtr>& args, const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == NUM_VALUE_3)
        << "The operator " << opName << " requires 3 arguments (x, i, axis), but got " << args.size();
    return std::make_shared<ScalarType>(DataType::INT64);
}

REGISTER_OP("dynamic_input_dim")
    .set_op_category("LanguageOp")
    .set_description("Shape(axis) of the i-th tensor in a runtime-variadic (DYNAMIC) input descriptor")
    .add_argument("x", "Descriptor pointer of the dynamic input (PtrType)")
    .add_argument("i", "Tensor index within the descriptor")
    .add_argument("axis", "Shape axis to read")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockDynamicInputDimType(args, "dynamic_input_dim");
    });

} // namespace ir
} // namespace pypto
