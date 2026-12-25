/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/runtime/kernel_launch.h"

#include <algorithm>
#include <dlfcn.h>
#include <sstream>
#include <utility>

#include "ir/function.h"
#include "ir/kind_traits.h"
#include "ir/scalar_expr.h"
#include "pypto_pro/error.h"
#include "pypto_pro/runtime/torch_dlpack.h"

namespace pypto::runtime {
using ir::DataType;
using npu::tile_fwk::ExternalError;

KernelParamSpec KernelSignature::ExtractKernelParamSpec(const ir::Var& var)
{
    const auto& type = var.GetType();
    if (auto tensor = ir::As<ir::TensorType>(type)) {
        KernelParamSpec param{var.name_, KernelParamKind::TENSOR, tensor->dtype_};
        param.shape.reserve(tensor->shape_.size());
        for (const auto& dim : tensor->shape_) {
            const auto fixedDim = ir::As<ir::ConstInt>(dim);
            if (fixedDim && fixedDim->value_ != -1) {
                param.shape.push_back(fixedDim->value_);
                continue;
            }
            // Dynamic extents follow all explicit arguments in tensor and axis order.
            param.shape.push_back(-1 - static_cast<int64_t>(dynamicDimCount++));
        }
        return param;
    }
    if (auto ptr = ir::As<ir::PtrType>(type)) {
        if (auto element = ir::As<ir::ScalarType>(ptr->type_)) {
            return {var.name_, KernelParamKind::PTR, element->dtype_};
        }
        if (auto structure = ir::As<ir::StructType>(ptr->type_)) {
            if (structure->name_ == "Window") {
                return {var.name_, KernelParamKind::WINDOW, DataType::UINT8, {}, std::move(structure)};
            }
            return {var.name_, KernelParamKind::PTR, DataType::UINT8, {}, std::move(structure)};
        }
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << "Pointer parameter '" << var.name_ << "' must point at a scalar type or a struct";
    }
    if (ir::As<ir::TupleType>(type)) {
        return {var.name_, KernelParamKind::TILING, DataType::UINT8};
    }
    if (auto scalar = ir::As<ir::ScalarType>(type)) {
        return {var.name_, KernelParamKind::SCALAR, scalar->dtype_};
    }
    PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
        << "Unsupported kernel parameter '" << var.name_ << "'";
}

KernelSignature::KernelSignature(const ir::Function& function) : name(function.name_)
{
    const size_t paramCount = function.params_.size();
    params.reserve(paramCount);
    for (size_t i = 0; i < paramCount; ++i) {
        auto& param = params.emplace_back(ExtractKernelParamSpec(*function.params_[i]));
        const auto dtype = param.dtype;
        if (!dtype.GetBit() || dtype.ToCTypeString() == IR_KW_TYPE_UNKNOWN) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
                << "Unsupported CCE ABI dtype " << dtype.ToString() << " for parameter '" << param.name << "'";
        }

        if (param.kind == KernelParamKind::TENSOR) {
            param.pack = std::max<size_t>(8 / dtype.GetBit(), 1);
        } else if (param.structType && param.kind != KernelParamKind::WINDOW) {
            const auto layout = ir::GetTypeLayout(param.structType);
            param.structBytes = layout.size;
            param.alignment = layout.align;
        }
    }
}

LaunchArgBuffer::LaunchArgBuffer(const KernelSignature& signature, size_t count)
{
    if (count != signature.params.size()) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << "Expected " << signature.params.size() << " args, got " << count;
    }
    // PackLaunchArg writes the parameter words; the dynamic-dimension tail starts at zero.
    const auto words = count + signature.dynamicDimCount;
    args.assign(words, 0);
    packedArgs = words ? args.data() : nullptr;
}

KernelLaunchEntry BindKernelLaunchEntry(const std::string& libPath,
                                        const std::shared_ptr<const KernelSignature>& signature)
{
    // RTLD_NODELETE keeps the library mapped for the process lifetime, so its profiling callbacks stay registered.
    void* handle = dlopen(libPath.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!handle) {
        const char* error = dlerror();
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::RUNTIME_ERROR)
            << "Failed to load SIMD kernel library '" << libPath << "': " << (error ? error : "unknown loader error");
    }
    void* symbol = dlsym(handle, "call_kernel");
    if (!symbol) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::RUNTIME_ERROR)
            << "SIMD kernel library has no call_kernel entry; recompile the kernel: " << libPath;
    }
    KernelLaunchEntry entry;
    entry.signature = signature;
    entry.call = symbol;
    return entry;
}

void KernelSignature::ValidateScalar(const RuntimeArg& arg, size_t index) const
{
    const auto& param = params[index];
    const auto dtype = param.dtype;
    const char* reason;
    if (arg.kind == RuntimeArg::Float && dtype != DataType::FP32) {
        reason = "float value passed for non-float dtype";
    } else if (arg.kind == RuntimeArg::Integer && (dtype == DataType::BOOL || !dtype.IsInt())) {
        reason = "int value passed for non-integer dtype";
    } else if (arg.kind == RuntimeArg::Boolean && dtype != DataType::BOOL && !dtype.IsInt()) {
        reason = "bool value passed for non-boolean/non-integer dtype";
    } else {
        return;
    }
    PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
        << ArgLabel(param, index) << reason << " " << dtype.ToString();
}

static int64_t GetLogicalShapeValue(const RuntimeArg& arg, size_t axis, size_t pack)
{
    return arg.shape[axis] * static_cast<int64_t>(axis + 1 == arg.rank ? pack : 1);
}

static std::string FormatShape(const RuntimeArg& arg, size_t pack)
{
    std::stringstream shape;
    shape << '(';
    for (size_t axis = 0; axis < arg.rank; ++axis) {
        if (axis) {
            shape << ", ";
        }
        shape << GetLogicalShapeValue(arg, axis, pack);
    }
    shape << (arg.rank == 1 ? ",)" : ")");
    return shape.str();
}

void KernelSignature::ValidateShape(const RuntimeArg& arg, size_t index) const
{
    const auto& param = params[index];
    const auto& shape = param.shape;
    if (arg.rank != shape.size()) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << ArgLabel(param, index) << "rank mismatch — expected " << shape.size() << "D, got " << arg.rank << "D";
    }
    if (arg.rank && param.pack > 1) {
        const auto last = arg.shape[arg.rank - 1];
        const auto pack = static_cast<int64_t>(param.pack);
        if (last > INT64_MAX / pack || last < INT64_MIN / pack) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_SHAPE)
                << ArgLabel(param, index) << "packed dimension exceeds int64 range";
        }
    }
    for (size_t axis = 0; axis < arg.rank; ++axis) {
        if (arg.shape[axis] <= 0) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_SHAPE)
                << ArgLabel(param, index) << "runtime dimensions must be positive, got "
                << FormatShape(arg, param.pack);
        }
        const auto shapeRule = shape[axis];
        if (shapeRule >= 0 && GetLogicalShapeValue(arg, axis, param.pack) != shapeRule) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
                << ArgLabel(param, index) << "dim[" << axis << "] mismatch — expected " << shapeRule << ", got "
                << GetLogicalShapeValue(arg, axis, param.pack);
        }
    }
}

void KernelSignature::PackDynamicDims(const RuntimeArg& arg, size_t index, uint64_t* dynamicDimValues) const
{
    const auto& param = params[index];
    for (size_t axis = 0; axis < arg.rank; ++axis) {
        const auto shapeRule = param.shape[axis];
        if (shapeRule < 0) {
            dynamicDimValues[static_cast<size_t>(-1 - shapeRule)] = GetLogicalShapeValue(arg, axis, param.pack);
        }
    }
}

bool KernelSignature::ValidateLaunchArg(const RuntimeArg& arg, size_t index) const
{
    const auto& param = params[index];
    if (arg.kind != RuntimeArg::Tensor) {
        if (param.kind == KernelParamKind::SCALAR) {
            ValidateScalar(arg, index);
        }
        return true;
    }
    if (param.kind == KernelParamKind::TENSOR) {
        if (!IsTensorStorageTypeAllowed(param.dtype, arg.dlpackType, arg.torchDtype)) {
            return false;
        }
        ValidateShape(arg, index);
    }
    if (param.structBytes && arg.bytes < param.structBytes) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_ARGUMENT)
            << ArgLabel(param, index) << "expected a contiguous buffer of at least " << param.structBytes << " bytes";
    }
    return true;
}

void KernelSignature::PackLaunchArg(const RuntimeArg& arg, size_t index, uint64_t* args) const
{
    if (arg.kind == RuntimeArg::Tensor && params[index].kind == KernelParamKind::TENSOR) {
        PackDynamicDims(arg, index, args + params.size());
    }
    uint64_t value = arg.value;
    if (arg.kind == RuntimeArg::Float) {
        double number;
        std::memcpy(&number, &value, sizeof(number));
        const float fp32 = static_cast<float>(number);
        value = 0;
        std::memcpy(&value, &fp32, sizeof(fp32));
    } else if (arg.kind == RuntimeArg::Integer) {
        const auto dtype = params[index].dtype;
        const auto bits = dtype.GetBit();
        if (bits < 64) {
            const auto mask = (uint64_t{1} << bits) - 1;
            value &= mask;
            if (dtype.IsSignedInt() && (value & (uint64_t{1} << (bits - 1)))) {
                value |= ~mask;
            }
        }
    }
    args[index] = value;
}

int64_t KernelLaunchEntry::LaunchKernel(uint32_t blocks, void* stream, uint64_t* packedArgs) const
{
    using NoArgsEntry = int64_t (*)(uint32_t, void*);
    using PackedEntry = int64_t (*)(uint32_t, void*, uint64_t*);
    return packedArgs ? reinterpret_cast<PackedEntry>(call)(blocks, stream, packedArgs) :
                        reinterpret_cast<NoArgsEntry>(call)(blocks, stream);
}
} // namespace pypto::runtime
