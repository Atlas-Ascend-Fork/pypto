# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Export a Pro kernel as a synchronous, single-block A5 device function."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

from pypto._build_online import BuildOnlinePyptoImplManager
from pypto.pypto_impl import codegen, ir

from ._errors import InvalidArgument, NotSupported
from .runtime.entry_params import collect_dyn_vars
from .runtime.jit import (
    _codegen,
    _entry_param_declarations,
    _get_kernel_ir_function,
    _parse_ir,
    _TileJitKernel,
    _uses_global_sync,
)
from .runtime.platform import normalize_arch


@dataclass(frozen=True)
class DeviceParameter:
    name: str
    dtype: str  # Native C++ element or scalar type.
    shape: tuple[int, ...] | None  # None denotes a by-value scalar.
    access: str  # read, write, read_write or scalar.


@dataclass(frozen=True)
class DeviceCallable:
    """Owned source and ABI. Tensor pointers address the first element of packed ND views."""

    source: str
    symbol: str
    parameters: tuple[DeviceParameter, ...]
    cores: tuple[str, ...]
    headers: tuple[tuple[str, bytes], ...]
    compiler_version: str
    abi_version: int = 1


def inspect_kernel(kernel: object) -> inspect.Signature | None:
    """Return the signature of an unconfigured Pro JIT kernel, without compiling it."""
    if isinstance(kernel, _TileJitKernel):
        return kernel._shape_signature_spec.python_signature
    return None


def _headers(source: str) -> tuple[tuple[str, bytes], ...]:
    """Own the transitive Pro headers; the caller provides the CANN/PTO toolchain."""
    available = {p.name: p for p in Path(__file__).with_name("include").glob("*.h")}
    contents = {}
    pending = [source]
    while pending:
        text = pending.pop()
        for name, path in available.items():
            if name not in contents and (f"<{name}>" in text or f'"{name}"' in text):
                contents[name] = path.read_bytes()
                pending.append(contents[name].decode())
    return tuple(sorted(contents.items()))


def export_device(kernel: object, *, shapes: Mapping[str, Sequence[int]], arch: str = "3510") -> DeviceCallable:
    """Export one logical block without launching a device, building a host launcher or retaining files.

    Specify concrete shapes for every tensor; runtime scalars retain their original ABI.
    The caller must drain device work and make tensor writes visible before publishing completion.
    """
    signature = inspect_kernel(kernel)
    if signature is None:
        raise InvalidArgument("export_device expects an unconfigured @pypto_pro.language.jit kernel")
    target = normalize_arch(arch)
    if target != normalize_arch("3510") or (kernel._arch is not None and normalize_arch(kernel._arch) != target):
        raise NotSupported("device export requires the 3510 target")
    if (
        kernel._func_type != ir.FunctionType.Opaque
        or kernel.tilingkey_schema
        or kernel.datatype_schema
        or kernel._sanitizer
        or kernel._sk_cap is not None
    ):
        raise NotSupported("device export requires an ordinary SIMD kernel without launch-time specialization")
    expected = {t.parameter_name for t in kernel._shape_signature_spec.tensors}
    if set(shapes) != expected:
        raise InvalidArgument(f"device export requires concrete shapes for {sorted(expected)}")
    bound = kernel._bind_static_shapes(shapes)
    with TemporaryDirectory(prefix="pypto-pro-export-") as directory:
        prepared = _parse_ir(kernel, target, bound_signature=bound, build_dir=directory)
        effects = []
        for program in prepared.programs.values():
            function = _get_kernel_ir_function(program)
            for parameter in function.params:
                typ = parameter.type
                if isinstance(typ, ir.TensorType) and typ.tensor_view is not None:
                    if typ.tensor_view.layout != ir.Layout.ND:
                        raise NotSupported("device export requires packed ND tensor parameters")
            effects.append(codegen.device_tensor_access(function))
        result = _codegen(prepared, debug_line_info=kernel._debug_line_info is True)
    if (
        result.tiling_headers
        or result.needs_print_debug
        or result.required_dynamic_ub_size
        or _uses_global_sync(result.content)
        or any(name in result.content for name in ("AscendC::WaitPreTaskEnd", "AscendC::SetNextTaskStart"))
    ):
        raise NotSupported("device export cannot supply tiling, diagnostics, dynamic UB or inter-task synchronization")

    names = tuple(signature.parameters)
    if len(names) != len(result.param_specs):
        raise NotSupported("specialized Pro entry has extra parameters")
    parameters = []
    dynamic: dict[str, int] = {}
    for i, (name, spec) in enumerate(zip(names, result.param_specs)):
        if spec.kind.name == "SCALAR":
            parameters.append(DeviceParameter(name, spec.dtype.to_c_type_string(), None, "scalar"))
            continue
        if spec.kind.name != "TENSOR" or spec.shape is None:
            raise NotSupported(f"device export requires a packed tensor or scalar for {name}")
        shape = tuple(shapes[name])
        if len(shape) != len(spec.shape):
            raise InvalidArgument(f"device export rank mismatch for {name}")
        for extent, expression in zip(shape, spec.shape):
            if isinstance(expression, str):
                if dynamic.setdefault(expression, extent) != extent:
                    raise InvalidArgument(f"inconsistent extents for {expression}")
            elif expression != extent:
                raise InvalidArgument(f"device export shape mismatch for {name}")
        access = {engine[i] for engine in effects} - {"none"}
        effect = access.pop() if len(access) == 1 else "read_write"
        parameters.append(DeviceParameter(name, spec.dtype.to_c_type_string(), shape, effect))

    # Expose exactly the user's arguments. Resolve additional dynamic dimension
    # slots from the concrete view contract, in the same order as the native JIT.
    formals = result.entry_params[:len(names)]
    arguments = [name for _, name, _ in formals] + [str(dynamic[d]) for d in collect_dyn_vars(result.param_specs)]
    symbol = result.kernel_name + "_device"
    cores = tuple(core for core, active in (("aic", result.has_cube), ("aiv", result.has_vector)) if active)
    lanes = 2 if len(cores) == 2 else int(result.has_vector)
    source = (
        f"#define PYPTO_DEVICE_CALLABLE_AIV_LANES {lanes}\n{result.content}\n"
        f"__aicore__ inline void {symbol}({_entry_param_declarations(formals)}) {{\n"
        f"    {result.kernel_name}_impl({', '.join(arguments)});\n}}\n"
        "#undef PYPTO_DEVICE_CALLABLE_AIV_LANES\n"
    )
    return DeviceCallable(
        source, symbol, tuple(parameters), cores, _headers(source), BuildOnlinePyptoImplManager().pypto_version
    )
