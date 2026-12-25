/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bindings.h"
#include "ir/function.h"
#include "bindings/torch_launch_adapter.h"

#include <pybind11/stl.h>

void pypto::ir::BindKernelRuntime(py::module_& m)
{
    using runtime::KernelParamSpec;
    using runtime::KernelSignature;
    using runtime::TorchLaunchEntry;

    py::class_<KernelParamSpec>(m, "_KernelParamSpec")
        .def_readonly("name", &KernelParamSpec::name)
        .def_readonly("kind", &KernelParamSpec::kind)
        .def_readonly("dtype", &KernelParamSpec::dtype)
        .def_readonly("shape", &KernelParamSpec::shape)
        .def_readonly("struct_type", &KernelParamSpec::structType);
    py::class_<KernelSignature, std::shared_ptr<KernelSignature>>(m, "_KernelSignature")
        .def(py::init<const Function&>(), py::arg("function"))
        .def_readonly("params", &KernelSignature::params);
    py::class_<TorchLaunchEntry>(m, "_KernelLaunchEntry")
        .def("__call__", &TorchLaunchEntry::operator(), py::arg("args"), py::arg("blocks"), py::arg("stream"),
             py::arg("device_id"));
    m.def("_bind_kernel_launch", &runtime::BindTorchLaunchEntry, py::arg("lib_path"),
          py::arg("launch_param").none(false));
}
