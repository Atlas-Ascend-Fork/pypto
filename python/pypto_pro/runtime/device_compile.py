#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build a Pro device entry for the shared exported-custom-op compile callback."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile

from pypto.pypto_impl import ir

from .._errors import InvalidArgument, NotSupported
from .compile_config import KernelTarget, get_jit_compile_config
from .jit import (
    CodegenResult,
    ParamKind,
    _codegen,
    _get_kernel_ir_function,
    _make_global_entry,
    _parse_ir,
    _TileJitKernel,
    _uses_global_sync,
    get_current_arch,
)
from .platform import NpuArch, normalize_arch
from .shape_policy import BoundDimension


def _compile_device_object(cg: CodegenResult, target: KernelTarget, compile_timeout: int) -> Path:
    """Generate the device wrapper and compile the object that GE loads."""
    entry = _make_global_entry(cg.kernel_name, cg.entry_params, target=target)
    source = Path(cg.build_dir) / "device.cpp"
    source.write_text(cg.content + "\n" + entry)
    obj = source.with_suffix(".o")
    toolkit = Path(os.environ["ASCEND_HOME_PATH"])
    compiler = toolkit / "tools/bisheng_compiler/bin/bisheng"
    subprocess.run([
        str(compiler), "-xasc", f"--npu-arch={target.npu_arch}", "--aicore-only",
        "-std=c++17", "-O3", "-DREGISTER_BASE", "--cce-auto-sync=off",
        "-I", str(Path(__file__).resolve().parents[1] / "include"), "-I", str(toolkit / "include"),
        "-c", str(source), "-o", str(obj),
    ], check=True, timeout=compile_timeout)
    return obj


class DeviceKernel:
    """Factory result for ExportedCustomOp. GE owns the launch, so emit a device-only ELF."""

    def __init__(self, kernel, soc_version, num_inputs, *, block_dim=1):
        if not isinstance(kernel, _TileJitKernel):
            raise InvalidArgument("DeviceKernel expects a Pro @pl.jit kernel")
        if not isinstance(soc_version, str) or not soc_version.lower().startswith("ascend950"):
            raise NotSupported(f"Unsupported Pro device compilation target {soc_version!r}")
        self.arch = NpuArch.DAV_3510
        if kernel.arch is not None and normalize_arch(kernel.arch) != self.arch:
            raise InvalidArgument(f"Kernel architecture conflicts with {soc_version}")
        if get_current_arch() != self.arch:
            raise InvalidArgument(f"PYPTOPRO_JIT_ARCH conflicts with {soc_version}")
        if type(block_dim) is not int or not 1 <= block_dim <= 65535:
            raise InvalidArgument("block_dim must be an integer in [1, 65535]")
        if type(num_inputs) is not int or num_inputs < 1:
            raise InvalidArgument("num_inputs must be a positive integer")
        if kernel.tilingkey_schema or kernel.datatype_schema or kernel._sk_cap or kernel._schedmode:
            raise NotSupported("DeviceKernel expects a fixed specialization and ordinary launch arguments")
        self.kernel = kernel
        self.num_inputs = num_inputs
        self.block_dim = block_dim

    def build_kernel(self, *tensors):
        """Consume the inputs and inferred outputs supplied by Tensor's CompileEntry."""
        if not 0 < self.num_inputs < len(tensors):
            raise InvalidArgument("Expected at least one input and one output")
        signature = self.kernel._shape_signature_spec
        if len(signature.tensors) != len(tensors):
            raise InvalidArgument("The Pro signature and the exported tensor count differ")
        shapes = {param.parameter_name: tuple(tensor.shape) for param, tensor in zip(signature.tensors, tensors)}
        bound = self.kernel._bind_static_shapes(shapes)
        # Fold GE's concrete extents into DYNAMIC axes so the launch ABI contains only pointers.
        fixed = []
        for param in bound.tensors:
            dims = tuple(BoundDimension(i, value=n, is_static=True) for i, n in enumerate(shapes[param.parameter_name]))
            fixed.append(replace(param, dimensions=dims))
        bound = replace(bound, tensors=tuple(fixed))
        # ATC may compile different specializations of the same node concurrently.
        directory = Path(tempfile.mkdtemp(prefix="pypto-pro-kernel-", dir=Path.cwd()))
        prepared = _parse_ir(self.kernel, self.arch, bound_signature=bound, build_dir=str(directory))
        cg = _codegen(prepared)
        cross_core = cg.bisheng_cross_sync or _uses_global_sync(cg.content) or any(
            call in cg.content for call in ("wait_intra_block(", "ffts_cross_core_sync(", "wait_flag_dev(",
                                            "AscendC::WaitPreTaskEnd", "AscendC::SetNextTaskStart")
        )
        if (cg.has_cube == cg.has_vector or cross_core or cg.simt_kernel or cg.aicpu_kernel or cg.needs_print_debug
                or cg.sanitizer or cg.required_dynamic_ub_size):
            raise NotSupported("DeviceKernel requires a single Cube or Vector entry without auxiliary buffers")
        function = _get_kernel_ir_function(next(iter(prepared.programs.values())))
        if len(cg.entry_params) != len(tensors) or len(cg.param_specs) != len(tensors):
            raise NotSupported("DeviceKernel requires one GM pointer per tensor")
        for i, (spec, param, tensor) in enumerate(zip(cg.param_specs, function.params, tensors)):
            direction = "input" if i < self.num_inputs else "output"
            if (spec.kind != ParamKind.TENSOR or spec.direction.name.lower() != direction
                    or (param.type.tensor_view is not None and param.type.tensor_view.layout != ir.Layout.ND)):
                raise NotSupported("DeviceKernel requires ND input tensors followed by ND output tensors")
            dtype = str(spec.dtype)
            torch_dtype = {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}.get(dtype, dtype)
            if tuple(spec.shape) != tuple(tensor.shape) or str(tensor.dtype) != f"torch.{torch_dtype}":
                raise InvalidArgument(f"{spec.name} must match its static Pro shape and dtype")
        target = get_jit_compile_config().resolve_kernel_target(
            self.arch, has_cube=cg.has_cube, has_vector=cg.has_vector,
        )
        obj = _compile_device_object(cg, target, self.kernel._compile_timeout or 120)
        obj.with_suffix(".json").write_text(json.dumps({
            "kernelBin": obj.name, "kernelName": cg.kernel_name, "blockDim": self.block_dim,
        }))
        return str(obj)
