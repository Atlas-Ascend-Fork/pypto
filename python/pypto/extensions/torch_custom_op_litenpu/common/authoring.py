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
"""Shared custom-op authoring constants, validation and kernel-form helpers.

Dependency-free pieces the ``ExportedCustomOp`` authoring path needs: the default ONNX
custom-domain coordinates a pypto op exports under, the op_type identifier validation, and the
``kernel=`` form helpers (jit-kernel detection, factory-form validation, factory-signature
classification). Pure ``ast``/``inspect``/``textwrap`` logic; this module stays a leaf.
"""
import ast
import inspect
import re
import textwrap

# Default ONNX custom-domain coordinates for a pypto op's node (overridable per op at authoring time).
_DEFAULT_DOMAIN = "pypto"
_DEFAULT_DOMAIN_OPSET_VERSION = 1

_OP_TYPE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_op_type_identifier(op_type: str) -> None:
    """Ensure *op_type* is a safe program identifier (letters, digits, underscore; not digit-leading)."""
    if not op_type or not _OP_TYPE_ID_RE.match(op_type):
        raise ValueError(
            "op_type must be a non-empty identifier (letters, digits, underscore; "
            f"must not start with a digit), got {op_type!r}"
        )


def _is_jit_kernel(fn) -> bool:
    """True if *fn* is a ``@pypto.frontend.jit`` object (the bare-kernel form passed to ``kernel=``).

    A jit object is a ``JitCallableWrapper`` instance carrying the raw function as
    ``_original_func``; a factory is a plain function. Duck-typed to avoid a frontend import.
    """
    return (not inspect.isfunction(fn)) and hasattr(fn, "_original_func")


def _validate_direct_decorator_no_soc(jit_kernel) -> None:
    """Reject a JIT decorator that specifies soc_version in codegen_options.

    Compilation selects the target through global code-generation options.
    A directly supplied kernel's decorator options override those globals.
    Allowing another target here could compile the kernel for the wrong SoC.
    """
    codegen_options = getattr(jit_kernel, "_codegen_options", None)
    if codegen_options and "soc_version" in codegen_options:
        raise ValueError(
            "the DIRECT kernel= (@pypto.frontend.jit) decorator must not set soc_version in "
            "codegen_options; DIRECT mode sets it via the process-global at op-compile time. "
            "Use only runtime_options={'run_mode': ...}, or author a create_*_kernel factory "
            "(which binds soc_version as a closure param)."
        )


def _factory_source_nodes(factory):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(factory)))
    except (OSError, TypeError, SyntaxError):
        return []
    top = tree.body[0] if tree.body else None
    return list(ast.walk(top))[1:] if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) else []


def _first_inner_jit(nodes):
    for node in nodes:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            call = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(call, ast.Attribute) and call.attr == 'jit':
                return node
    return None


def _factory_inner_kernel_param_count(node):
    """Count tensor parameters in a parsed inner JIT function.

    Return None if no function is available or its signature uses *args or **kwargs.
    The caller skips its arity check when the count is unknown.
    """
    if node is None or node.args.vararg is not None or node.args.kwarg is not None:
        return None
    args = node.args
    return len(args.posonlyargs) + len(args.args) + len(args.kwonlyargs)


def _validate_factory_returns_jit_kernel(factory):
    """Check the factory's source and return its inner JIT function node.

    Require an inner function decorated with a .jit decorator.
    Require a return statement with a value somewhere in the factory.
    Reject source that cannot be read as a function.
    Reuse the returned AST node for the later parameter-count check.
    """
    nodes = _factory_source_nodes(factory)
    has_value_return = any(isinstance(node, ast.Return) and node.value is not None
                           for node in nodes)
    inner_kernel = _first_inner_jit(nodes)
    if inner_kernel is None or not has_value_return:
        raise ValueError(
            f"kernel= {getattr(factory, '__name__', '?')!r} is neither a @pypto.frontend.jit "
            "kernel nor a factory that defines and returns one; decorate the kernel itself with "
            "@pypto.frontend.jit, or return the inner jit kernel the factory defines."
        )

    return inner_kernel


def _direct_declared_annotations(kernel):
    """Extract author-pinned literal shapes/dtypes from a DIRECT jit kernel's annotations, or ``None``.

    Reads the cached tensor-defs (``kernel._cached_signature[0]``, the inputs-then-output param list in
    the order ``CompileEntry._check_declared_mismatches`` zips against) and returns one
    ``{"shape": [int]|None, "dtype": "DT_*"|None}`` per param: ``shape`` only when every dim is a
    concrete int, ``dtype`` only when one was pinned. ``None`` when no param pins anything.
    """
    if kernel is None:
        return None
    defs = kernel._cached_signature[0]
    annotations = []
    any_pinned = False
    for d in defs:
        raw_shape = getattr(d, "shape", None)
        if raw_shape is not None and all(isinstance(dim, int) for dim in raw_shape):
            shape = [int(dim) for dim in raw_shape]
        else:
            shape = None
        explicit_dtype = getattr(d, "explicit_dtype", None)
        dtype = explicit_dtype.name if explicit_dtype is not None else None
        if shape is not None or dtype is not None:
            any_pinned = True
        annotations.append({"shape": shape, "dtype": dtype})
    return annotations if any_pinned else None


def _detect_factory_signature(fn) -> str:
    """Classify a factory as ``"single"`` / ``"lists"`` / ``"full"`` from its parameter names.

    Detection is by name, so renaming a factory parameter changes its classification. The three
    forms are documented in ``CompileEntry``.
    """
    params = list(inspect.signature(fn).parameters)
    if "attrs" in params:
        return "full"
    if params and params[0] == "shapes":
        return "lists"
    if params and params[0] == "shape":
        return "single"
    raise ValueError(
        f"kernel= factory {getattr(fn, '__name__', '?')!r} has an unrecognized signature {params}; "
        "it must start with (shape, dtype, ...) [single], (shapes, dtypes, ...) [lists], or "
        "(shapes, dtypes, attrs, ...) [full]"
    )
