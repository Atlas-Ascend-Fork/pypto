/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <optional>
#include <string>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "codegen/cce/cce_codegen.h"
#include "codegen/unified/unified_codegen.h"

namespace py = pybind11;

namespace pypto {
namespace ir {

using namespace pypto::codegen; // NOLINT(build/namespaces)
using namespace pypto::ir;      // NOLINT(build/namespaces)

void BindCodegen(py::module_& m)
{
    // Create a new 'codegen' submodule
    py::module_ codegenModule = m.def_submodule("codegen", "Code generation module for converting IR to pto-isa C++");

    codegenModule.def("device_tensor_access", &CCECodegen::AnalyzeDeviceTensorAccess, py::arg("function"),
                      "Conservative tensor access in function parameter order.");
    codegenModule.def(
        "ucg_program",
        [](const ProgramPtr& program) {
            std::string buffer;
            UnifiedCodeGenCpp(buffer, program);
            return buffer;
        },
        py::arg("program"), "Generate unified C++ code from a Program.");
    codegenModule.def(
        "ucg_function",
        [](const FunctionPtr& function) {
            std::string buffer;
            UnifiedCodeGenCpp(buffer, function);
            return buffer;
        },
        py::arg("function"), "Generate unified C++ code from a Function.");
    codegenModule.def(
        "ucg_stmt",
        [](const StmtPtr& stmt) {
            std::string buffer;
            UnifiedCodeGenCpp(buffer, stmt);
            return buffer;
        },
        py::arg("stmt"), "Generate unified C++ code from a Stmt.");
    codegenModule.def(
        "get_struct_cpp_type",
        [](const std::string& name) -> std::optional<std::string> {
            const auto* info = GetExternalStructInfo(name);
            return info == nullptr ? std::nullopt : std::optional<std::string>(info->cpp_type);
        },
        py::arg("name"), "C++ type name mapped to an external StructType, or None when unmapped.");

    // TypeConverter class for type conversions
    py::class_<TypeConverter>(codegenModule, "TypeConverter", "Utility for converting IR types to pto-isa C++ types")
        .def(py::init<>(), "Create a type converter")
        .def("ConvertPipeType", &TypeConverter::ConvertPipeType, py::arg("pipe"),
             "Convert PipeType to pto-isa pipe type string\n\n"
             "Args:\n"
             "    pipe: Pipeline type\n\n"
             "Returns:\n"
             "    C++ pipe type string with 'PIPE_' prefix (e.g., 'PIPE_MTE1', 'PIPE_V')")
        .def("ConvertEventId", &TypeConverter::ConvertEventId, py::arg("event_id"),
             "Convert event ID to pto-isa event ID string\n\n"
             "Args:\n"
             "    event_id: Event ID (must be in range [0, 7])\n\n"
             "Returns:\n"
             "    C++ event ID string with 'EVENT_ID' prefix (e.g., 'EVENT_ID0')")
        .def("GenerateShapeType", &TypeConverter::GenerateShapeType, py::arg("dims"),
             "Generate Shape type instantiation\n\n"
             "Args:\n"
             "    dims: Shape dimensions\n\n"
             "Returns:\n"
             "    Shape type string with 5D padding (e.g., 'Shape<1, 1, 1, 128, 64>')")
        .def("GenerateStrideType", &TypeConverter::GenerateStrideType, py::arg("shape"),
             "Generate Stride type instantiation for row-major layout\n\n"
             "Args:\n"
             "    shape: Shape dimensions\n\n"
             "Returns:\n"
             "    Stride type string with 5D padding");

    // CCECodegen - CCE/pto-isa C++ code generator (unified in codegen module)
    py::class_<CCECodegen>(codegenModule, "CCECodegen",
                           "CCE code generator for converting PyPTO IR to pto-isa C++ code")
        .def(py::init<SectionKind, bool, bool, bool>(), py::arg("target"), py::arg("debug_line_info") = false,
             py::arg("enable_debug_print") = true, py::arg("direct_tiling_read") = false,
             "Create a CCE code generator for one fixed Cube or Vector target. "
             "debug_line_info emits source comments using each IR node's source span. "
             "enable_debug_print controls printf and Tensor/Tile dump emission. "
             "direct_tiling_read accesses tiling fields through a read-only pointer.")
        .def(
            "generate_single",
            [](CCECodegen& self, const ProgramPtr& program, npu::tile_fwk::NPUArch arch) {
                return self.GenerateSingle(program, arch);
            },
            py::arg("program"), py::arg("arch"),
            "Generate a single C++ file from a target-specific PyPTO IR Program. "
            "Runs IR passes and generates an AICORE function with its target guard, "
            "constexpr scalars, and cross-core sync lowering. Returns C++ code as a single string.")
        .def(
            "get_tiling_headers", [](const CCECodegen& self) { return self.GetTilingHeaders(); },
            "Tiling struct headers from the last generate_single call, as a dict mapping "
            "header filename (e.g. 'OpTiling_tiling.h') to its content. The kernel.cpp "
            "includes these by name; write them next to kernel.cpp in the build dir.")
        .def_static("generate_tiling_header", &CCECodegen::GenerateTilingHeader, py::arg("type_name"),
                    py::arg("fields"), py::arg("types"), py::arg("requires_volatile") = false,
                    "Generate a standalone TilingData header without running full kernel codegen.");
}

} // namespace ir
} // namespace pypto
