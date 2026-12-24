/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/bounds/view_over_source_check.h"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto::sanitizer::checks::view_over_source {

using ir::collectors::AppendPaddedDims;
using ir::collectors::Int64Const;
using ir::collectors::ShapeProduct;
using ir::collectors::TensorAxis;

namespace {

ir::ExprPtr FootprintBytes(const std::vector<ir::ExprPtr>& shape, const std::vector<ir::ExprPtr>& strides,
                           int64_t elemBytes, const ir::Span& span)
{
    ir::ExprPtr elements = Int64Const(1);
    for (size_t i = 0; i < shape.size(); ++i) {
        ir::ExprPtr stride;
        if (strides.empty()) {
            stride = Int64Const(1);
            for (size_t j = i + 1; j < shape.size(); ++j) {
                stride = MakeMul(stride, shape[j], span);
            }
        } else {
            stride = strides[i];
        }
        auto term = MakeMul(MakeSub(shape[i], Int64Const(1), span), stride, span);
        elements = MakeAdd(elements, term, span);
    }
    return MakeMul(elements, Int64Const(elemBytes), span);
}

} // namespace

ir::StmtPtr Detection::Collect(CollectorContext& ctx, const ir::CallPtr& call)
{
    // ptr.make_tensor: one ViewShape record with dims, byte footprint and source capacity (-1 when unknown)
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, call->args_.size() >= 3)
        << "sanitizer: ptr.make_tensor requires (ptr, shape, stride)";
    auto shapeTuple = ir::As<ir::MakeTuple>(call->args_[1]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, shapeTuple != nullptr)
        << "sanitizer: ptr.make_tensor shape must be a MakeTuple";
    auto strideTuple = ir::As<ir::MakeTuple>(call->args_[2]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, strideTuple != nullptr)
        << "sanitizer: ptr.make_tensor stride must be a MakeTuple";
    PRO_PASS_INTERNAL_CHECK(
        npu::tile_fwk::InternalError::PASS_INNER_ERROR,
        strideTuple->elements_.empty() || strideTuple->elements_.size() == shapeTuple->elements_.size())
        << "sanitizer: ptr.make_tensor stride rank (" << strideTuple->elements_.size() << ") must match shape rank ("
        << shapeTuple->elements_.size() << ")";

    // Byte footprint: (sum((dim-1)*stride) + 1) * elem_bytes; an omitted stride is the compact row-major product
    ir::DataType viewDtype;
    if (call->HasKwarg("dtype")) {
        viewDtype = call->GetKwarg<ir::DataType>("dtype");
    } else if (auto srcShaped = ir::As<ir::ShapedType>(call->args_[0]->GetType())) {
        viewDtype = srcShaped->dtype_;
    } else {
        auto srcPtr = ir::As<ir::PtrType>(call->args_[0]->GetType());
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, srcPtr != nullptr)
            << "sanitizer: ptr.make_tensor source must be a Ptr or Tensor";
        viewDtype = ExtractPtrElemDataType(srcPtr);
    }
    int64_t elemBytes = std::max<int64_t>(1, static_cast<int64_t>(viewDtype.GetBit()) / 8);
    auto fpBytes = FootprintBytes(shapeTuple->elements_, strideTuple->elements_, elemBytes, call->span_);

    // Source capacity: physical MemRef span, else a view stride, else the logical extent
    ir::ExprPtr srcBytes = Int64Const(-1);
    const auto& source = call->args_[0];
    auto srcTensor = ir::As<ir::TensorType>(source->GetType());
    std::vector<ir::ExprPtr> srcShape;
    if (srcTensor != nullptr) {
        for (size_t axis = 0; axis < srcTensor->shape_.size(); ++axis) {
            srcShape.push_back(TensorAxis(source, axis));
        }
        int64_t srcElem = std::max<int64_t>(1, static_cast<int64_t>(srcTensor->dtype_.GetBit()) / 8);
        if (srcTensor->memref_.has_value() && *srcTensor->memref_ != nullptr) {
            srcBytes = Int64Const(static_cast<int64_t>((*srcTensor->memref_)->size_));
        } else if (srcTensor->tensor_view_.stride.size() == srcShape.size()) {
            std::vector<ir::ExprPtr> srcStrides;
            for (size_t axis = 0; axis < srcShape.size(); ++axis) {
                srcStrides.push_back(TensorAxis(source, axis, true));
            }
            srcBytes = FootprintBytes(srcShape, srcStrides, srcElem, call->span_);
        } else {
            srcBytes = MakeMul(ShapeProduct(source, call->span_), Int64Const(srcElem), call->span_);
        }
    }

    std::vector<ir::ExprPtr> fields;
    AppendPaddedDims(fields, shapeTuple->elements_);
    AppendPaddedDims(fields, srcShape);
    fields.push_back(std::move(fpBytes));
    fields.push_back(std::move(srcBytes));
    return ctx.LogFields<ir::ViewShapeRecord>(call, std::move(fields));
}

namespace {

// Trailing pad zeros are not part of the shape a report names or keys
std::vector<int64_t> TrimTrailingZeros(std::initializer_list<int64_t> dims)
{
    std::vector<int64_t> trimmed(dims);
    while (!trimmed.empty() && trimmed.back() == 0) {
        trimmed.pop_back();
    }
    return trimmed;
}

} // namespace

// A view shares its source's storage: an oversized view reads/writes past it even for in-bounds accesses
std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& rec = stamped.record;
        // Negative bytes mean a pointer source or an unknown bound
        if (rec.src_bytes < 0 || rec.fp_bytes < 0) {
            continue;
        }
        if (rec.fp_bytes <= rec.src_bytes) {
            continue;
        }
        const std::vector<int64_t> dims = TrimTrailingZeros({rec.dim0, rec.dim1, rec.dim2, rec.dim3, rec.dim4});
        const std::vector<int64_t> src_dims = TrimTrailingZeros(
            {rec.src_dim0, rec.src_dim1, rec.src_dim2, rec.src_dim3, rec.src_dim4});
        const auto view_desc = dims.empty() ? "make_tensor view" : Format("make_tensor view {}", PyList(dims));
        const auto src_desc = src_dims.empty() ? "source tensor" : Format("source tensor {}", PyList(src_dims));
        // Under wide strides the shape looks innocent, so the covered bytes ride along in the key
        findings.push_back(ctx.MakeFinding(
            stamped.line, "GM_OUT_OF_BOUNDS",
            Format("{} covers {} bytes, {} holds {} bytes", view_desc, rec.fp_bytes, src_desc, rec.src_bytes),
            "A view shares its source's storage; keep its shape/stride size within the source",
            GroupKey({PyTuple(dims), Key(rec.fp_bytes), PyTuple(src_dims), Key(rec.src_bytes)})));
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::view_over_source
