/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <string>

#include <pybind11/pybind11.h>

#include "pypto_pro/runtime/kernel_launch.h"
#include "pypto_pro/runtime/torch_dlpack.h"

namespace pypto::runtime {
namespace py = pybind11;

struct TorchLaunchEntry {
    KernelLaunchEntry kernel;
    py::object tensorClass;
    TensorMetadataReader readTensorMetadata = nullptr;

    int64_t operator()(const py::tuple& args, py::int_ blockDim, py::object stream, int deviceId) const;
};

TorchLaunchEntry BindTorchLaunchEntry(const std::string& libPath,
                                      const std::shared_ptr<const KernelSignature>& signature);
} // namespace pypto::runtime
