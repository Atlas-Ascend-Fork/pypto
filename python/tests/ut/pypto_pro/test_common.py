#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Helpers shared by the pypto_pro unit tests."""

import difflib
from importlib import import_module
import os
from pathlib import Path
import re
from typing import Any
from unittest.mock import DEFAULT, patch


def assert_ir_matches_dump(ir_node: Any, golden_path: Path) -> None:
    """Compare the printed IR of ``ir_node`` with the dump at ``golden_path``.

    Memref ids are numbered process-wide, so they are compared as ``memref_id=<id>``.
    With ``PYPTO_RENDER_IR`` set, the dump is rewritten from ``ir_node`` instead.
    """
    actual = re.sub(r"memref_id=\d+", "memref_id=<id>", str(ir_node))
    if os.environ.get("PYPTO_RENDER_IR"):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(actual.strip() + "\n", encoding="utf-8")
        print(f"Updated: {golden_path}")
        return

    golden = golden_path.read_text(encoding="utf-8")
    if golden.strip() != actual.strip():
        diff = "".join(
            difflib.unified_diff(
                golden.splitlines(keepends=True),
                actual.splitlines(keepends=True),
            )
        )
        raise AssertionError("IR dump mismatch in %s:\n%s" % (golden_path, diff))


def assert_ir_and_cce_match_dumps(programs, source: str, path: Path) -> None:
    """Check all target programs in assembly order and their complete CCE output."""
    ir_path = path.with_suffix("")
    ir_text = "\n".join(str(program).rstrip("\n") for program in programs)
    assert_ir_matches_dump(ir_text, ir_path)
    if os.environ.get("PYPTO_RENDER_IR"):
        path.write_text(source.rstrip("\n") + "\n", encoding="utf-8")
        return
    assert source.rstrip("\n") == path.read_text(encoding="utf-8").rstrip("\n")


def make_launch_param(specs=(), *, name="kernel"):
    """Build a minimal kernel IR and use the same parameter extraction as codegen."""
    jit = import_module("pypto_pro.runtime.jit")
    ir = jit.ir
    span = ir.Span.unknown()
    params = []
    output_indices = []
    for index, spec in enumerate(specs):
        if spec.kind == jit.ParamKind.TENSOR:
            # The parser marks every dynamic axis as -1; the launch entry assigns one ABI slot per axis.
            shape = [ir.ConstInt(-1 if isinstance(dim, str) else dim, jit.DataType.INT64, span) for dim in spec.shape]
            ty = ir.TensorType(shape, spec.dtype)
            if spec.direction is jit.TensorDirection.OUTPUT:
                output_indices.append(index)
        elif spec.kind == jit.ParamKind.PTR:
            ty = ir.PtrType(spec.dtype)
        elif spec.kind == jit.ParamKind.SCALAR:
            ty = ir.ScalarType(spec.dtype)
        elif spec.kind == jit.ParamKind.TILING:
            ty = ir.TupleType([])
        elif spec.kind == jit.ParamKind.WINDOW:
            ty = ir.PtrType(ir.StructType("Window", [], span, True))
        else:
            raise AssertionError(spec.kind)
        params.append(ir.Var(spec.name, ty, span))
    attrs = {"output": output_indices} if output_indices else {}
    func = ir.Function(name, params, [], ir.ReturnStmt([], span), span, ir.FunctionType.Opaque, True, attrs)
    return jit._KernelSignature(func)


def capture_codegen_targets(kernel, arch, build_dir, concrete_key=None, datatype_consts=None, source_info=None):
    _, targets = capture_codegen(kernel, arch, build_dir, concrete_key, datatype_consts, source_info)
    return targets


def capture_codegen(kernel, arch, build_dir, concrete_key=None, datatype_consts=None, source_info=None):
    """Capture Cube/Vector CCE before assembly, headers and artifact writes."""
    jit = import_module("pypto_pro.runtime.jit")
    if source_info is None:
        source_info = jit.extract_func_source_info(kernel._func)
    programs, declared_directions, required_dynamic_ub_size = jit._parse_target_programs(
        kernel, source_info, concrete_key, datatype_consts, arch=arch,
    )
    prepared = jit._PreparedTargetPrograms(
        programs=programs,
        build_dir=build_dir,
        declared_directions=declared_directions,
        required_dynamic_ub_size=required_dynamic_ub_size,
        arch=arch,
        source_file=source_info._source_file,
        sanitizer=False,
        enable_debug_print=kernel._enable_debug_print,
    )
    with patch.multiple(
        jit, _assemble_cv_source=DEFAULT, _add_kernel_header=DEFAULT, _write_codegen_artifacts=DEFAULT,
    ) as stages:
        jit._codegen(prepared)
    return programs, stages["_assemble_cv_source"].call_args.args


def assert_kernel_matches_dump(kernel, path: Path) -> str:
    """Check a 3510 kernel against an explicitly named pair of goldens."""
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    programs, targets = capture_codegen(kernel, NpuArch.DAV_3510, "")
    source = _assemble_cv_source(*targets).content
    assert_ir_and_cce_match_dumps(programs.values(), "\n".join(line.rstrip() for line in source.splitlines()), path)
    return source
