/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bindings/torch_launch_adapter.h"
#include "pypto_pro/error.h"
#include "pypto_pro/runtime/torch_dlpack.h"
#include "machine/runtime/distributed/window_context.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/stl.h>

namespace pypto::runtime {
using npu::tile_fwk::ExternalError;
using npu::tile_fwk::Distributed::WindowContext;

TorchLaunchEntry BindTorchLaunchEntry(const std::string& libPath,
                                      const std::shared_ptr<const KernelSignature>& signature)
{
    TorchLaunchEntry entry;
    entry.kernel = BindKernelLaunchEntry(libPath, signature);
    entry.tensorClass = py::module_::import("torch").attr("Tensor");
    const auto capsule = py::getattr(entry.tensorClass, "__dlpack_c_exchange_api__", py::none());
    if (PyCapsule_IsValid(capsule.ptr(), "dlpack_exchange_api")) {
        const auto* addr = PyCapsule_GetPointer(capsule.ptr(), "dlpack_exchange_api");
        uint32_t major;
        std::memcpy(&major, addr, sizeof(major));
        if (major == 1) {
            DLPackExchangeApiPrefix api;
            std::memcpy(&api, addr, sizeof(api));
            entry.readTensorMetadata = api.readTensorMetadata;
        }
    }
    // A kernel with a Window parameter can only be used once pld.Window is registered.
    const auto& params = signature->params;
    const auto window = std::find_if(params.begin(), params.end(),
                                     [](const auto& param) { return param.kind == KernelParamKind::WINDOW; });
    if (window != params.end() && !py::detail::get_type_info(typeid(WindowContext))) {
        const auto i = static_cast<size_t>(window - params.begin());
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << ArgLabel(*window, i) << "pld.Window is unavailable";
    }
    return entry;
}

namespace {
std::pair<uint32_t, void*> ReadLaunchConfig(py::handle blockDim, py::object stream)
{
    if (!stream.is_none() && !PyLong_Check(stream.ptr())) {
        stream = py::getattr(stream, "value", py::none());
    }
    auto rawStream = stream.is_none() ? nullptr : reinterpret_cast<void*>(stream.cast<uintptr_t>());

    // A large positive Python integer must never wrap to the auto sentinel (0).
    int overflow = 0;
    const auto value = PyLong_AsLongLongAndOverflow(blockDim.ptr(), &overflow);
    if (PyErr_Occurred()) {
        throw py::error_already_set();
    }
    const uint32_t blocks = overflow || value > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(value);
    return {blocks, rawStream};
}

void ReadDLPackTensor(py::handle arg, size_t i, const TorchLaunchEntry& reader, RuntimeArg& view,
                      std::vector<int64_t>& shapeStorage)
{
    const auto& param = reader.kernel.signature->params[i];
    TensorView tensor{};
    if (reader.readTensorMetadata(arg.ptr(), &tensor) != 0) {
        throw py::error_already_set();
    }
    if (tensor.ndim < 0 || (tensor.ndim > 0 && !tensor.shape)) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_SHAPE)
            << ArgLabel(param, i) << "invalid DLPack tensor shape";
    }
    view.device = DeviceKey(tensor.deviceType, tensor.deviceIndex);
    const auto base = reinterpret_cast<uintptr_t>(tensor.data);
    if (tensor.byteOffset && (!base || tensor.byteOffset > UINTPTR_MAX - base)) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_ARGUMENT)
            << ArgLabel(param, i) << "invalid tensor address offset";
    }
    view.value = base + tensor.byteOffset;
    if (param.kind == KernelParamKind::TENSOR) {
        view.rank = static_cast<size_t>(tensor.ndim);
        view.shape = tensor.shape;
        view.dlpackType = EncodeDLPackDType(tensor.code, tensor.bits, tensor.lanes);
        // Torch exports int1..7 and uint1..7 with the same codes as int8 and uint8.
        if (view.dlpackType == EncodeDLPackDType(0, 8) || view.dlpackType == EncodeDLPackDType(1, 8)) {
            // A Python property may mutate the borrowed shape.
            if (view.rank) {
                shapeStorage.assign(view.shape, view.shape + view.rank);
                view.shape = shapeStorage.data();
            }
            view.torchDtype = py::str(arg.attr("dtype")).cast<std::string>();
        }
    }
}

uint64_t ReadDataPtr(py::handle arg)
{
    const auto address = arg.attr("data_ptr")();
    return address.is_none() ? 0 : address.cast<uint64_t>();
}

uint64_t TorchDeviceKey(py::handle device, int32_t id)
{
    const auto type = device.attr("type").cast<std::string>();
    if (type == "npu") {
        return DeviceKey(DLPACK_EXT_DEVICE, id);
    }
    if (type == "cpu") {
        return DeviceKey(DLPACK_CPU, 0);
    }
    // Other Torch backends do not necessarily have a DLPack device code.
    return DeviceKey(static_cast<int32_t>(std::hash<std::string>{}(type) | 0x80000000U), id);
}

bool IsWindowContext(py::handle arg)
{
    // Check the actual type, not a proxy's __class__, before trusting data_ptr().
    const auto* info = py::detail::get_type_info(typeid(WindowContext));
    return info && PyObject_TypeCheck(arg.ptr(), info->type);
}

std::string TypeName(py::handle arg) { return py::type::of(arg).attr("__name__").cast<std::string>(); }

void ReadScalarArg(py::handle arg, RuntimeArg& view, const KernelParamSpec& param, size_t i)
{
    if (PyBool_Check(arg.ptr())) {
        view.kind = RuntimeArg::Boolean;
        view.value = arg.ptr() == Py_True;
    } else if (PyLong_Check(arg.ptr())) {
        view.kind = RuntimeArg::Integer;
        view.value = PyLong_AsUnsignedLongLongMask(arg.ptr());
        if (PyErr_Occurred()) {
            throw py::error_already_set();
        }
    } else if (PyFloat_Check(arg.ptr())) {
        view.kind = RuntimeArg::Float;
        const double value = PyFloat_AS_DOUBLE(arg.ptr());
        std::memcpy(&view.value, &value, sizeof(value));
    } else {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << ArgLabel(param, i) << "expected Python scalar (int/float/bool), got " << TypeName(arg);
    }
}

void ReadTensorArg(py::handle arg, size_t i, const TorchLaunchEntry& reader, RuntimeArg& view,
                   std::vector<int64_t>& shapeStorage)
{
    const auto& param = reader.kernel.signature->params[i];
    if (arg.is_none() && !param.structBytes) {
        view.kind = RuntimeArg::None;
        view.value = 0;
        return;
    }
    if (!PyObject_TypeCheck(arg.ptr(), reinterpret_cast<PyTypeObject*>(reader.tensorClass.ptr()))) {
        PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
            << ArgLabel(param, i) << "expected torch.Tensor, got " << TypeName(arg);
    }
    view.kind = RuntimeArg::Tensor;
    if (reader.readTensorMetadata) {
        ReadDLPackTensor(arg, i, reader, view, shapeStorage);
    } else {
        const auto device = arg.attr("device");
        const auto index = py::getattr(device, "index", py::none());
        view.device = TorchDeviceKey(device, index.is_none() ? 0 : index.cast<int32_t>());
        if (param.kind == KernelParamKind::TENSOR) {
            shapeStorage = arg.attr("shape").cast<std::vector<int64_t>>();
            view.rank = shapeStorage.size();
            view.shape = shapeStorage.data();
            view.torchDtype = py::str(arg.attr("dtype")).cast<std::string>();
        }
    }
    if (param.structBytes) {
        view.bytes = arg.attr("is_contiguous")().cast<bool>() ? arg.attr("nbytes").cast<size_t>() : 0;
    }
}

void ReadLaunchArg(py::handle arg, size_t i, const TorchLaunchEntry& reader, RuntimeArg& view,
                   std::vector<int64_t>& shapeStorage)
{
    const auto& param = reader.kernel.signature->params[i];
    switch (param.kind) {
        case KernelParamKind::TENSOR:
        case KernelParamKind::PTR:
        case KernelParamKind::TILING:
            ReadTensorArg(arg, i, reader, view, shapeStorage);
            return;
        case KernelParamKind::SCALAR:
            ReadScalarArg(arg, view, param, i);
            return;
        case KernelParamKind::WINDOW:
            if (!IsWindowContext(arg)) {
                PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
                    << ArgLabel(param, i) << "expected a pld.Window, got " << TypeName(arg);
            }
            view.kind = RuntimeArg::Window;
            view.value = ReadDataPtr(arg);
            return;
        default:
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
                << ArgLabel(param, i) << "unsupported kernel parameter kind " << static_cast<int>(param.kind);
    }
}

void PrepareLaunchArgs(const py::tuple& args, const TorchLaunchEntry& reader, int deviceId, LaunchArgBuffer& argBuffer)
{
    const auto& signature = *reader.kernel.signature;
    const auto count = args.size();
    // The launch stream is always an NPU stream, so its device is identified by the index alone.
    const auto launchDeviceKey = DeviceKey(DLPACK_EXT_DEVICE, deviceId);
    std::vector<int64_t> shapeStorage;
    for (size_t i = 0; i < count; ++i) {
        const py::handle arg(PyTuple_GET_ITEM(args.ptr(), i));
        const auto& param = signature.params[i];
        RuntimeArg view;
        ReadLaunchArg(arg, i, reader, view, shapeStorage);
        if (view.kind == RuntimeArg::Tensor && view.device != launchDeviceKey) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_ARGUMENT)
                << ArgLabel(param, i) << "AICore launch requires tensors on stream device '"
                << FormatDeviceKey(launchDeviceKey) << "', got '" << FormatDeviceKey(view.device) << "'";
        }
        if (!signature.ValidateLaunchArg(view, i)) {
            const auto actual = !view.torchDtype.empty() ? view.torchDtype :
                                                           py::str(arg.attr("dtype")).cast<std::string>();
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_TYPE)
                << ArgLabel(param, i) << "dtype mismatch — expected " << FormatAllowedTorchDtypes(param.dtype)
                << ", got " << actual;
        }
        // Read the address only after the argument has been validated.
        if (!reader.readTensorMetadata && view.kind == RuntimeArg::Tensor) {
            view.value = ReadDataPtr(arg);
        }
        if (param.structBytes && (!view.value || view.value % param.alignment)) {
            PRO_RUNTIME_THROW(ir::RuntimeError, ExternalError::INVALID_ARGUMENT)
                << ArgLabel(param, i) << "expected a non-null address aligned to " << param.alignment << " bytes";
        }
        signature.PackLaunchArg(view, i, argBuffer.packedArgs);
    }
}

} // namespace

int64_t TorchLaunchEntry::operator()(const py::tuple& args, py::int_ blockDim, py::object stream, int deviceId) const
{
    const auto [blocks, rawStream] = ReadLaunchConfig(blockDim, std::move(stream));
    LaunchArgBuffer argBuffer(*kernel.signature, args.size());
    PrepareLaunchArgs(args, *this, deviceId, argBuffer);

    py::gil_scoped_release release;
    return kernel.LaunchKernel(blocks, rawStream, argBuffer.packedArgs);
}

} // namespace pypto::runtime
