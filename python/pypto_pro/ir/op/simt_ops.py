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

"""IR builders and value-facing implementations for the PyPTO Pro SIMT frontend."""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from typing import Any

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import Call, DataType, Expr, Function, Span

from ..._errors import (
    CommonExternal,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
    PyptoProError,
    current_span,
    error_class_of_spec_message,
)
from .._limits import INT32_MAX
from .._utils import _get_span_or_capture, _to_make_tuple, require_const_int, require_scalar_with_dtype
from ._op_registry import op_impl

_DIM3_FIELDS = ("x", "y", "z")
_DIM3_CONTEXT_NAME = "dim3_context"


def _create_simt_call(op_name: str, *operands: Expr, span: Span | None) -> Call:
    """Create an IR call for a SIMT operation without attributes."""
    actual_span = _get_span_or_capture(span)
    return _ir_core.create_op_call(f"simt.{op_name}", list(operands), {}, actual_span)


def _make_dim3_components(op_name: str, span: Span, *operands: Expr) -> list[Call]:
    return [_ir_core.create_op_call(op_name, list(operands), {"axis": axis}, span) for axis in range(len(_DIM3_FIELDS))]


def _make_dim3_context(op_name: str, span: Span | None = None) -> Expr:
    """Build a three-component SIMT context tuple."""
    actual_span = _get_span_or_capture(span)
    return _ir_core.MakeTuple(_make_dim3_components(op_name, actual_span), actual_span)


def _simt_builder(builder, *args, span, **kwargs):
    try:
        return builder(*args, **kwargs, span=span)
    except PyptoProError:
        raise
    except (ValueError, RuntimeError) as error:
        message = str(error)
        if builder in (cast, bitcast):
            message = message.replace(f"simt.{builder.__name__}", f"pl.simt.{builder.__name__}()")
        raise (error_class_of_spec_message(message) or CommonExternal)(
            message, parser_retry=True,
        ) from error


def _is_numeric_constant(value: Expr) -> bool:
    return isinstance(value, (_ir_core.ConstInt, _ir_core.ConstFloat))


def _check_constant_operands(op: str, dtype: DataType, *operands: Expr) -> None:
    for value in operands:
        if _is_numeric_constant(value):
            with current_span(value.span):
                require_scalar_with_dtype(value, dtype, subject=f"pl.simt.{op} scalar operand")


def _check_constants_with_runtime_dtype(op: str, *operands: Expr) -> None:
    """Check constants against the first runtime dtype. IR checks runtime operand types."""
    runtime_type = next((value.type for value in operands if not _is_numeric_constant(value)), None)
    if isinstance(runtime_type, _ir_core.ScalarType):
        _check_constant_operands(op, runtime_type.dtype, *operands)


def _build_rint_round(builder: Callable[..., Call], value: Expr, dtype, span: Span) -> Expr:
    if isinstance(dtype, Expr) and isinstance(dtype.type, _ir_core.NoneType):
        dtype = None
    return _simt_builder(builder, value, dtype=dtype, span=span)


def _build_atomic_call(self, builder, target: Expr, offset: Expr, operands, span: Span) -> Expr:
    """Build an atomic call with a linear Ptr offset or shaped coordinates."""
    target_type = target.type
    if isinstance(target_type, _ir_core.PtrType):
        if not isinstance(target_type.type, _ir_core.ScalarType):
            raise InvalidType(f"simt.{builder.__name__} requires a pointer to a scalar element")
        self._validate_subscript_value(offset, "Pointer offset", 0)
        return _simt_builder(builder, target, offset, *operands, span=span)

    shape = target_type.shape
    indices = list(_to_make_tuple(offset, span).elements)
    if len(indices) != len(shape):
        raise InvalidShape(
            f"Subscript has {len(indices)} indices but container has rank {len(shape)}",
            hint=f"Use {len(shape)} indices to match the container shape",
            parser_retry=True,
        )
    for axis, index in enumerate(indices):
        self._validate_subscript_value(index, "Subscript index", axis, shape[axis])

    # Like getval/setval subscripts, keep axes for sanitizer checks and lower
    # coordinates only in the backend's GetScalarAccessOffset.
    coordinate_offset = _ir_core.MakeTuple(indices, span)

    return _simt_builder(builder, target, coordinate_offset, *operands, span=span)


def _parse_simt_launch(parser: Any, call: ast.Call, local_name: str, callee_template: Callable) -> Expr:
    """Parse ``simt_func[threads](args...)`` and lower it to ``simt.launch`` IR."""
    from pypto_pro.language.parser.decorator import get_simt_max_threads

    span = parser.span_tracker.get_span(call)
    if parser._current_func_type in (
        _ir_core.FunctionType.SimtVF,
        _ir_core.FunctionType.SimtCallee,
        _ir_core.FunctionType.SimtKernel,
    ):
        raise NotSupported("Nested SIMT vector-function invocation is not supported")
    if not parser.auto_cv and parser.target != _ir_core.SectionKind.Vector:
        raise InvalidOperation(
            "SIMT vector functions must be invoked inside 'with pl.section_vector():'",
            hint="SIMT vector functions execute on AIV and cannot be invoked from Cube or shared kernel code.",
        )

    if get_simt_max_threads(callee_template) is None:
        raise InvalidVal(
            f"'{local_name}' is not a launchable "
            '@pl.vector_function(mode="simt", max_threads=...)',
            parser_retry=True,
        )

    threads_node = call.func.slice
    if isinstance(threads_node, ast.Tuple):
        if not 1 <= len(threads_node.elts) <= 3:
            raise InvalidShape(
                "SIMT thread configuration must contain one to three dimensions",
                hint="Use simt_func[N](...), simt_func[x, y](...), or simt_func[x, y, z](...).",
            )
        thread_nodes = list(threads_node.elts)
    else:
        thread_nodes = [threads_node]
    thread_dims = [parser.parse_expression(dim) for dim in thread_nodes]

    callee, launch_args = parser._instantiate_vf_call(
        local_name, callee_template, call, _ir_core.FunctionType.SimtVF, span
    )
    parser._validate_vf_function_arguments(callee, launch_args, kind="SIMT function")
    result = _simt_builder(launch, callee, threads=tuple(thread_dims), args=launch_args, span=span)
    parser.requires_simt = True
    return result


# IR builders


def linear_thread_idx(span: Span | None = None) -> Call:
    """Return the x-major flattened thread index within the current block."""
    return _create_simt_call("linear_thread_idx", span=span)


def warp_size(span: Span | None = None) -> Call:
    """Return the target SIMT warp size."""
    return _create_simt_call("warp_size", span=span)


def syncthreads(span: Span | None = None) -> Call:
    """Build a block-wide SIMT thread barrier."""
    return _create_simt_call("syncthreads", span=span)


def threadfence_block(span: Span | None = None) -> Call:
    """Build a block-scoped SIMT memory fence."""
    return _create_simt_call("threadfence_block", span=span)


def threadfence(span: Span | None = None) -> Call:
    """Build a device-scoped SIMT memory fence."""
    return _create_simt_call("threadfence", span=span)


def nop(n: Expr, span: Span | None = None) -> Call:
    """Delay execution for approximately ``n`` cycles (``0 <= n <= INT32_MAX``)."""
    return _create_simt_call("nop", n, span=span)


def lane_id(span: Span | None = None) -> Call:
    """Return the current lane index in the warp."""
    return _create_simt_call("lane_id", span=span)


def lanemask_eq(span: Span | None = None) -> Call:
    """Return a mask containing only the current lane bit."""
    return _create_simt_call("lanemask_eq", span=span)


def lanemask_le(span: Span | None = None) -> Call:
    """Return a mask containing lanes up to and including the current lane."""
    return _create_simt_call("lanemask_le", span=span)


def lanemask_lt(span: Span | None = None) -> Call:
    """Return a mask containing lanes below the current lane."""
    return _create_simt_call("lanemask_lt", span=span)


def lanemask_ge(span: Span | None = None) -> Call:
    """Return a mask containing lanes at or above the current lane."""
    return _create_simt_call("lanemask_ge", span=span)


def lanemask_gt(span: Span | None = None) -> Call:
    """Return a mask containing lanes above the current lane."""
    return _create_simt_call("lanemask_gt", span=span)


def warp_all(predicate: Expr, span: Span | None = None) -> Call:
    """Return whether every active lane satisfies predicate."""
    _check_constant_operands("warp_all", DataType.INT32, predicate)
    return _create_simt_call("warp_all", predicate, span=span)


def warp_any(predicate: Expr, span: Span | None = None) -> Call:
    """Return whether any active lane satisfies predicate."""
    _check_constant_operands("warp_any", DataType.INT32, predicate)
    return _create_simt_call("warp_any", predicate, span=span)


def warp_ballot(predicate: Expr, span: Span | None = None) -> Call:
    """Return the active-lane predicate bit mask."""
    _check_constant_operands("warp_ballot", DataType.INT32, predicate)
    return _create_simt_call("warp_ballot", predicate, span=span)


def warp_active_mask(span: Span | None = None) -> Call:
    """Return the currently active lane mask."""
    return _create_simt_call("warp_active_mask", span=span)


def warp_shfl(value: Expr, src_lane: Expr, width: Expr, span: Span | None = None) -> Call:
    """Read a scalar from one source lane in the logical subgroup."""
    _check_constant_operands("warp_shfl", DataType.INT32, src_lane, width)
    return _create_simt_call("warp_shfl", value, src_lane, width, span=span)


def warp_shfl_up(value: Expr, delta: Expr, width: Expr, span: Span | None = None) -> Call:
    """Read a scalar from a lower-numbered lane in the logical subgroup."""
    _check_constant_operands("warp_shfl_up", DataType.UINT32, delta)
    _check_constant_operands("warp_shfl_up", DataType.INT32, width)
    return _create_simt_call("warp_shfl_up", value, delta, width, span=span)


def warp_shfl_down(value: Expr, delta: Expr, width: Expr, span: Span | None = None) -> Call:
    """Read a scalar from a higher-numbered lane in the logical subgroup."""
    _check_constant_operands("warp_shfl_down", DataType.UINT32, delta)
    _check_constant_operands("warp_shfl_down", DataType.INT32, width)
    return _create_simt_call("warp_shfl_down", value, delta, width, span=span)


def warp_shfl_xor(value: Expr, lane_mask: Expr, width: Expr, span: Span | None = None) -> Call:
    """Read a scalar from the lane selected by XOR with lane_mask."""
    _check_constant_operands("warp_shfl_xor", DataType.INT32, lane_mask, width)
    return _create_simt_call("warp_shfl_xor", value, lane_mask, width, span=span)


def warp_reduce_add(value: Expr, span: Span | None = None) -> Call:
    """Reduce a scalar sum across active lanes."""
    return _create_simt_call("warp_reduce_add", value, span=span)


def warp_reduce_max(value: Expr, span: Span | None = None) -> Call:
    """Reduce a scalar maximum across active lanes."""
    return _create_simt_call("warp_reduce_max", value, span=span)


def warp_reduce_min(value: Expr, span: Span | None = None) -> Call:
    """Reduce a scalar minimum across active lanes."""
    return _create_simt_call("warp_reduce_min", value, span=span)


def cast(
    value: Expr,
    dtype: _ir_core.DataType,
    mode: _ir_core.RoundMode = _ir_core.RoundMode.CAST_NONE,
    span: Span | None = None,
) -> Call:
    """Build a registered SIMT scalar-cast operation."""
    actual_span = _get_span_or_capture(span)
    return _ir_core.create_op_call(
        "simt.cast",
        [value],
        {"target_type": dtype, "mode": mode},
        actual_span,
    )


def bitcast(value: Expr, dtype: _ir_core.DataType, span: Span | None = None) -> Call:
    """Build a registered SIMT scalar bit-reinterpretation operation."""
    actual_span = _get_span_or_capture(span)
    return _ir_core.create_op_call(
        "simt.bitcast",
        [value],
        {"target_type": dtype},
        actual_span,
    )


def abs(value: Expr, span: Span | None = None) -> Call:
    """Build a supported scalar absolute-value call."""
    return _create_simt_call("abs", value, span=span)


def min(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a same-dtype scalar minimum call."""
    _check_constants_with_runtime_dtype("min", lhs, rhs)
    return _create_simt_call("min", lhs, rhs, span=span)


def max(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a same-dtype scalar maximum call."""
    _check_constants_with_runtime_dtype("max", lhs, rhs)
    return _create_simt_call("max", lhs, rhs, span=span)


def sqrt(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar square-root call."""
    return _create_simt_call("sqrt", value, span=span)


def rsqrt(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar reciprocal-square-root call."""
    return _create_simt_call("rsqrt", value, span=span)


def exp(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar exponential call."""
    return _create_simt_call("exp", value, span=span)


def exp2(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar base-two exponential call."""
    return _create_simt_call("exp2", value, span=span)


def log(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar natural-logarithm call."""
    return _create_simt_call("log", value, span=span)


def log2(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar base-two logarithm call."""
    return _create_simt_call("log2", value, span=span)


def log1p(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar log-one-plus call."""
    return _create_simt_call("log1p", value, span=span)


def sin(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar sine call."""
    return _create_simt_call("sin", value, span=span)


def cos(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar cosine call."""
    return _create_simt_call("cos", value, span=span)


def tanh(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar hyperbolic-tangent call."""
    return _create_simt_call("tanh", value, span=span)


def rint(value: Expr, *, dtype: _ir_core.DataType | None = None, span: Span | None = None) -> Call:
    """Build a scalar round-to-nearest-even call with an optional result dtype."""
    actual_span = _get_span_or_capture(span)
    target_type = value.type.dtype if dtype is None else dtype
    return _ir_core.create_op_call("simt.rint", [value], {"target_type": target_type}, actual_span)


def round(value: Expr, *, dtype: _ir_core.DataType | None = None, span: Span | None = None) -> Call:
    """Build a scalar round-half-away-from-zero call with an optional result dtype."""
    actual_span = _get_span_or_capture(span)
    target_type = value.type.dtype if dtype is None else dtype
    return _ir_core.create_op_call("simt.round", [value], {"target_type": target_type}, actual_span)


def floor(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar floor call."""
    return _create_simt_call("floor", value, span=span)


def ceil(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar ceiling call."""
    return _create_simt_call("ceil", value, span=span)


def trunc(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar truncate-toward-zero call."""
    return _create_simt_call("trunc", value, span=span)


def isnan(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar NaN-classification call."""
    return _create_simt_call("isnan", value, span=span)


def isinf(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar infinity-classification call."""
    return _create_simt_call("isinf", value, span=span)


def isfinite(value: Expr, span: Span | None = None) -> Call:
    """Build an FP16 or FP32 scalar finiteness-classification call."""
    return _create_simt_call("isfinite", value, span=span)


def popcount(value: Expr, span: Span | None = None) -> Call:
    """Build an unsigned scalar population count with an INT32 result."""
    return _create_simt_call("popcount", value, span=span)


def mul_hi(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a same-dtype integer multiply-high call."""
    _check_constants_with_runtime_dtype("mul_hi", lhs, rhs)
    return _create_simt_call("mul_hi", lhs, rhs, span=span)


def exp10(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar base-ten exponential call."""
    return _create_simt_call("exp10", value, span=span)


def log10(value: Expr, span: Span | None = None) -> Call:
    """Build a floating-point scalar base-ten logarithm call."""
    return _create_simt_call("log10", value, span=span)


def rcp(value: Expr, span: Span | None = None) -> Call:
    """Build an FP16 or BF16 scalar reciprocal call."""
    return _create_simt_call("rcp", value, span=span)


def tan(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar tangent call."""
    return _create_simt_call("tan", value, span=span)


def atan(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar arc-tangent call."""
    return _create_simt_call("atan", value, span=span)


def expm1(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar exponential-minus-one call."""
    return _create_simt_call("expm1", value, span=span)


def logb(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar unbiased-exponent call."""
    return _create_simt_call("logb", value, span=span)


def cosh(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar hyperbolic-cosine call."""
    return _create_simt_call("cosh", value, span=span)


def acos(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar arc-cosine call."""
    return _create_simt_call("acos", value, span=span)


def sinh(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar hyperbolic-sine call."""
    return _create_simt_call("sinh", value, span=span)


def asin(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar arc-sine call."""
    return _create_simt_call("asin", value, span=span)


def cbrt(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scalar cube-root call."""
    return _create_simt_call("cbrt", value, span=span)


def max_nan(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP16 or BF16 maximum call that propagates NaN."""
    _check_constants_with_runtime_dtype("max_nan", lhs, rhs)
    return _create_simt_call("max_nan", lhs, rhs, span=span)


def min_nan(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP16 or BF16 minimum call that propagates NaN."""
    _check_constants_with_runtime_dtype("min_nan", lhs, rhs)
    return _create_simt_call("min_nan", lhs, rhs, span=span)


def atan2(y: Expr, x: Expr, span: Span | None = None) -> Call:
    """Build an FP32 quadrant-aware arc-tangent call."""
    _check_constant_operands("atan2", DataType.FP32, y, x)
    return _create_simt_call("atan2", y, x, span=span)


def copysign(magnitude: Expr, sign: Expr, span: Span | None = None) -> Call:
    """Build an FP32 sign-selection call."""
    _check_constant_operands("copysign", DataType.FP32, magnitude, sign)
    return _create_simt_call("copysign", magnitude, sign, span=span)


def nextafter(value: Expr, direction: Expr, span: Span | None = None) -> Call:
    """Build an FP32 next-representable-value call."""
    _check_constant_operands("nextafter", DataType.FP32, value, direction)
    return _create_simt_call("nextafter", value, direction, span=span)


def tanpi(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 tangent-of-pi-multiple call."""
    return _create_simt_call("tanpi", value, span=span)


def atanh(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-hyperbolic-tangent call."""
    return _create_simt_call("atanh", value, span=span)


def cospi(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 cosine-of-pi-multiple call."""
    return _create_simt_call("cospi", value, span=span)


def acosh(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-hyperbolic-cosine call."""
    return _create_simt_call("acosh", value, span=span)


def sinpi(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 sine-of-pi-multiple call."""
    return _create_simt_call("sinpi", value, span=span)


def asinh(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-hyperbolic-sine call."""
    return _create_simt_call("asinh", value, span=span)


def rcbrt(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 reciprocal-cube-root call."""
    return _create_simt_call("rcbrt", value, span=span)


def ilogb(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32-to-INT32 unbiased-exponent call."""
    return _create_simt_call("ilogb", value, span=span)


def signbit(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32-to-INT32 sign-bit call."""
    return _create_simt_call("signbit", value, span=span)


def fmod(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 remainder call with a quotient truncated toward zero."""
    _check_constant_operands("fmod", DataType.FP32, lhs, rhs)
    return _create_simt_call("fmod", lhs, rhs, span=span)


def fma(lhs: Expr, rhs: Expr, addend: Expr, span: Span | None = None) -> Call:
    """Build a same-dtype floating-point fused multiply-add call."""
    _check_constants_with_runtime_dtype("fma", lhs, rhs, addend)
    return _create_simt_call("fma", lhs, rhs, addend, span=span)


def brev(value: Expr, span: Span | None = None) -> Call:
    """Build a UINT32 or UINT64 bit-reversal call."""
    return _create_simt_call("brev", value, span=span)


def byte_perm(lhs: Expr, rhs: Expr, selector: Expr, span: Span | None = None) -> Call:
    """Build a UINT32 byte-permutation call."""
    _check_constant_operands("byte_perm", DataType.UINT32, lhs, rhs, selector)
    return _create_simt_call("byte_perm", lhs, rhs, selector, span=span)


def clz(value: Expr, span: Span | None = None) -> Call:
    """Build an INT32 or INT64 leading-zero count call."""
    return _create_simt_call("clz", value, span=span)


def cyl_bessel_i0(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-zero modified-Bessel call."""
    return _create_simt_call("cyl_bessel_i0", value, span=span)


def cyl_bessel_i1(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-one modified-Bessel call."""
    return _create_simt_call("cyl_bessel_i1", value, span=span)


def equ(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an unordered FP16 or BF16 equality comparison call."""
    _check_constants_with_runtime_dtype("equ", lhs, rhs)
    return _create_simt_call("equ", lhs, rhs, span=span)


def erf(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 error-function call."""
    return _create_simt_call("erf", value, span=span)


def erfc(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 complementary-error-function call."""
    return _create_simt_call("erfc", value, span=span)


def erfcinv(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-complementary-error-function call."""
    return _create_simt_call("erfcinv", value, span=span)


def erfcx(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 scaled-complementary-error-function call."""
    return _create_simt_call("erfcx", value, span=span)


def erfinv(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-error-function call."""
    return _create_simt_call("erfinv", value, span=span)


def fdim(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 positive-difference call."""
    _check_constant_operands("fdim", DataType.FP32, lhs, rhs)
    return _create_simt_call("fdim", lhs, rhs, span=span)


def ffs(value: Expr, span: Span | None = None) -> Call:
    """Build an INT32 or INT64 first-set-bit call."""
    return _create_simt_call("ffs", value, span=span)


def fma_relu(lhs: Expr, rhs: Expr, addend: Expr, span: Span | None = None) -> Call:
    """Build an FP16 or BF16 fused multiply-add with ReLU call."""
    _check_constants_with_runtime_dtype("fma_relu", lhs, rhs, addend)
    return _create_simt_call("fma_relu", lhs, rhs, addend, span=span)


def geu(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an unordered FP16 or BF16 greater-or-equal comparison call."""
    _check_constants_with_runtime_dtype("geu", lhs, rhs)
    return _create_simt_call("geu", lhs, rhs, span=span)


def gtu(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an unordered FP16 or BF16 greater-than comparison call."""
    _check_constants_with_runtime_dtype("gtu", lhs, rhs)
    return _create_simt_call("gtu", lhs, rhs, span=span)


def hadd(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a signed or unsigned integer average call."""
    _check_constants_with_runtime_dtype("hadd", lhs, rhs)
    return _create_simt_call("hadd", lhs, rhs, span=span)


def hypot(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 overflow-resistant hypotenuse call."""
    _check_constant_operands("hypot", DataType.FP32, lhs, rhs)
    return _create_simt_call("hypot", lhs, rhs, span=span)


def j0(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-zero Bessel-J call."""
    return _create_simt_call("j0", value, span=span)


def j1(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-one Bessel-J call."""
    return _create_simt_call("j1", value, span=span)


def jn(order: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an integer-order FP32 Bessel-J call."""
    _check_constant_operands("jn", DataType.INT32, order)
    _check_constant_operands("jn", DataType.FP32, value)
    return _create_simt_call("jn", order, value, span=span)


def ldexp(value: Expr, exponent: Expr, span: Span | None = None) -> Call:
    """Build an FP32/INT32 power-of-two scaling call."""
    _check_constant_operands("ldexp", DataType.FP32, value)
    _check_constant_operands("ldexp", DataType.INT32, exponent)
    return _create_simt_call("ldexp", value, exponent, span=span)


def leu(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an unordered FP16 or BF16 less-or-equal comparison call."""
    _check_constants_with_runtime_dtype("leu", lhs, rhs)
    return _create_simt_call("leu", lhs, rhs, span=span)


def lgamma(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 log-absolute-Gamma call."""
    return _create_simt_call("lgamma", value, span=span)


def ltu(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an unordered FP16 or BF16 less-than comparison call."""
    _check_constants_with_runtime_dtype("ltu", lhs, rhs)
    return _create_simt_call("ltu", lhs, rhs, span=span)


def mul24(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a signed or unsigned low-24-bit multiplication call."""
    _check_constants_with_runtime_dtype("mul24", lhs, rhs)
    return _create_simt_call("mul24", lhs, rhs, span=span)


def mul_i32_to_i64(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a widening INT32 or UINT32 multiplication call."""
    _check_constants_with_runtime_dtype("mul_i32_to_i64", lhs, rhs)
    return _create_simt_call("mul_i32_to_i64", lhs, rhs, span=span)


def norm3d(x: Expr, y: Expr, z: Expr, span: Span | None = None) -> Call:
    """Build an overflow-resistant three-dimensional FP32 norm call."""
    _check_constant_operands("norm3d", DataType.FP32, x, y, z)
    return _create_simt_call("norm3d", x, y, z, span=span)


def norm4d(x: Expr, y: Expr, z: Expr, w: Expr, span: Span | None = None) -> Call:
    """Build an overflow-resistant four-dimensional FP32 norm call."""
    _check_constant_operands("norm4d", DataType.FP32, x, y, z, w)
    return _create_simt_call("norm4d", x, y, z, w, span=span)


def normcdf(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 standard-normal-CDF call."""
    return _create_simt_call("normcdf", value, span=span)


def normcdfinv(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 inverse-standard-normal-CDF call."""
    return _create_simt_call("normcdfinv", value, span=span)


def pow(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 power call."""
    _check_constant_operands("pow", DataType.FP32, lhs, rhs)
    return _create_simt_call("pow", lhs, rhs, span=span)


def remainder(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 nearest-even remainder call."""
    _check_constant_operands("remainder", DataType.FP32, lhs, rhs)
    return _create_simt_call("remainder", lhs, rhs, span=span)


def rhadd(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build a signed or unsigned upward-rounded integer average call."""
    _check_constants_with_runtime_dtype("rhadd", lhs, rhs)
    return _create_simt_call("rhadd", lhs, rhs, span=span)


def rhypot(lhs: Expr, rhs: Expr, span: Span | None = None) -> Call:
    """Build an FP32 reciprocal-hypotenuse call."""
    _check_constant_operands("rhypot", DataType.FP32, lhs, rhs)
    return _create_simt_call("rhypot", lhs, rhs, span=span)


def rnorm3d(x: Expr, y: Expr, z: Expr, span: Span | None = None) -> Call:
    """Build a reciprocal three-dimensional FP32 norm call."""
    _check_constant_operands("rnorm3d", DataType.FP32, x, y, z)
    return _create_simt_call("rnorm3d", x, y, z, span=span)


def rnorm4d(x: Expr, y: Expr, z: Expr, w: Expr, span: Span | None = None) -> Call:
    """Build a reciprocal four-dimensional FP32 norm call."""
    _check_constant_operands("rnorm4d", DataType.FP32, x, y, z, w)
    return _create_simt_call("rnorm4d", x, y, z, w, span=span)


def sad(lhs: Expr, rhs: Expr, addend: Expr, span: Span | None = None) -> Call:
    """Build a signed or unsigned sum-of-absolute-difference call."""
    if not (_is_numeric_constant(lhs) and _is_numeric_constant(rhs)):
        _check_constants_with_runtime_dtype("sad", lhs, rhs)
        _check_constant_operands("sad", DataType.UINT32, addend)
    return _create_simt_call("sad", lhs, rhs, addend, span=span)


def saturate(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 saturate-to-unit-interval call."""
    return _create_simt_call("saturate", value, span=span)


def scalbn(value: Expr, exponent: Expr, span: Span | None = None) -> Call:
    """Build an FP32 power-of-two scaling call with an INT32 or INT64 exponent."""
    _check_constant_operands("scalbn", DataType.FP32, value)
    _check_constant_operands("scalbn", DataType.INT64, exponent)
    return _create_simt_call("scalbn", value, exponent, span=span)


def tgamma(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 Gamma-function call."""
    return _create_simt_call("tgamma", value, span=span)


def y0(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-zero Bessel-Y call."""
    return _create_simt_call("y0", value, span=span)


def y1(value: Expr, span: Span | None = None) -> Call:
    """Build an FP32 order-one Bessel-Y call."""
    return _create_simt_call("y1", value, span=span)


def yn(order: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an integer-order FP32 Bessel-Y call."""
    _check_constant_operands("yn", DataType.INT32, order)
    _check_constant_operands("yn", DataType.FP32, value)
    return _create_simt_call("yn", order, value, span=span)


def _create_atomic_call(op: str, container: Expr, offset: Expr, *operands: Expr, span: Span | None) -> Call:
    container_type = container.type
    if isinstance(container_type, _ir_core.PtrType) and isinstance(container_type.type, _ir_core.ScalarType):
        _check_constant_operands(op, container_type.type.dtype, *operands)
    elif isinstance(container_type, (_ir_core.TileType, _ir_core.TensorType)):
        _check_constant_operands(op, container_type.dtype, *operands)
    return _create_simt_call(op, container, offset, *operands, span=span)


def atomic_add(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic add on one element of a SIMT Tile, Tensor, or GM Ptr."""
    return _create_atomic_call("atomic_add", container, offset, value, span=span)


def atomic_sub(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic subtract on one element of a SIMT Tile, Tensor, or GM Ptr."""
    return _create_atomic_call("atomic_sub", container, offset, value, span=span)


def atomic_exch(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic exchange on one element of a SIMT Tile, Tensor, or GM Ptr."""
    return _create_atomic_call("atomic_exch", container, offset, value, span=span)


def atomic_max(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic maximum on one element of a SIMT Tile, Tensor, or GM Ptr."""
    return _create_atomic_call("atomic_max", container, offset, value, span=span)


def atomic_min(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic minimum on one element of a SIMT Tile, Tensor, or GM Ptr."""
    return _create_atomic_call("atomic_min", container, offset, value, span=span)


def atomic_inc(container: Expr, offset: Expr, limit: Expr, span: Span | None = None) -> Call:
    """Build an atomic wrapping increment on one SIMT counter element."""
    return _create_atomic_call("atomic_inc", container, offset, limit, span=span)


def atomic_dec(container: Expr, offset: Expr, limit: Expr, span: Span | None = None) -> Call:
    """Build an atomic wrapping decrement on one SIMT counter element."""
    return _create_atomic_call("atomic_dec", container, offset, limit, span=span)


def atomic_cas(
    container: Expr,
    offset: Expr,
    compare: Expr,
    value: Expr,
    span: Span | None = None,
) -> Call:
    """Build an atomic compare-and-swap on one SIMT element."""
    return _create_atomic_call("atomic_cas", container, offset, compare, value, span=span)


def atomic_and(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic bitwise AND on one SIMT element."""
    return _create_atomic_call("atomic_and", container, offset, value, span=span)


def atomic_or(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic bitwise OR on one SIMT element."""
    return _create_atomic_call("atomic_or", container, offset, value, span=span)


def atomic_xor(container: Expr, offset: Expr, value: Expr, span: Span | None = None) -> Call:
    """Build an atomic bitwise XOR on one SIMT element."""
    return _create_atomic_call("atomic_xor", container, offset, value, span=span)


def launch(
    callee: Function,
    *,
    threads: Expr | tuple[Expr, ...],
    args: Sequence[Expr],
    span: Span | None = None,
) -> Call:
    """Build a SIMT launch call.

    Normal DSL source is parsed specially so the callee Function is retained in
    the enclosing Program. This builder is primarily useful for direct IR tests.
    """
    actual_span = _get_span_or_capture(span)
    thread_dims = list(threads) if isinstance(threads, tuple) else [threads]
    if not 1 <= len(thread_dims) <= 3:
        raise InvalidShape("SIMT launch threads must contain one to three dimensions")
    thread_dims.extend(_ir_core.ConstInt(1, _ir_core.DataType.INT64, actual_span) for _ in range(3 - len(thread_dims)))
    return _ir_core.create_op_call(
        "simt.launch",
        [*thread_dims, *args],
        {"callee": callee.name, "max_threads": callee.get_attr("max_threads")},
        actual_span,
    )


# DSL operation registration


@op_impl("simt.this_thread_block")
def _build_this_thread_block(self, *, span: Span) -> Expr:
    return _create_simt_call("group.this_thread_block", span=span)


@op_impl("simt.this_grid")
def _build_this_grid(self, *, span: Span) -> Expr:
    if self._simt_entry_type != _ir_core.FunctionType.SimtKernel:
        raise InvalidOperation(
            "this_grid() requires a standalone SIMT kernel",
            span=span,
            hint='Use @pypto_pro.language.jit(mode="simt") or a SIMT helper called from it.',
        )
    return _create_simt_call("group.this_grid", span=span)


@op_impl("simt.tiled_partition")
def _build_tiled_partition(self, parent: Expr, size: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "group.tiled_partition", parent, size, span=span)


@op_impl("simt.coalesced_threads")
def _build_coalesced_threads(self, *, span: Span) -> Expr:
    return _create_simt_call("group.coalesced_threads", span=span)


@op_impl("simt.binary_partition")
def _build_binary_partition(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "group.binary_partition", group, predicate, span=span)


def _build_group_dim3(self, op_name: str, group: Expr, span: Span) -> Expr:
    return self.make_named_tuple(
        _make_dim3_components(op_name, span, group), _DIM3_FIELDS, span, name=_DIM3_CONTEXT_NAME,
    )


# ThreadBlock


@op_impl("simt.ThreadBlock.sync")
def _build_thread_block_sync(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block.sync", group, span=span)


@op_impl("simt.ThreadBlock.thread_rank")
def _build_thread_block_thread_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block.thread_rank", group, span=span)


@op_impl("simt.ThreadBlock.group_index")
def _build_thread_block_group_index(self, group: Expr, /, *, span: Span) -> Expr:
    return _build_group_dim3(self, "simt.thread_block.group_index", group, span)


@op_impl("simt.ThreadBlock.thread_index")
def _build_thread_block_thread_index(self, group: Expr, /, *, span: Span) -> Expr:
    return _build_group_dim3(self, "simt.thread_block.thread_index", group, span)


@op_impl("simt.ThreadBlock.group_dim")
def _build_thread_block_group_dim(self, group: Expr, /, *, span: Span) -> Expr:
    return _build_group_dim3(self, "simt.thread_block.group_dim", group, span)


@op_impl("simt.ThreadBlock.size")
def _build_thread_block_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block.size", group, span=span)


# ThreadBlockTile


@op_impl("simt.ThreadBlockTile.sync")
def _build_thread_block_tile_sync(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.sync", group, span=span)


@op_impl("simt.ThreadBlockTile.thread_rank")
def _build_thread_block_tile_thread_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.thread_rank", group, span=span)


@op_impl("simt.ThreadBlockTile.size")
def _build_thread_block_tile_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.size", group, span=span)


@op_impl("simt.ThreadBlockTile.meta_group_rank")
def _build_thread_block_tile_meta_group_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.meta_group_rank", group, span=span)


@op_impl("simt.ThreadBlockTile.meta_group_size")
def _build_thread_block_tile_meta_group_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.meta_group_size", group, span=span)


@op_impl("simt.ThreadBlockTile.shfl")
def _build_thread_block_tile_shfl(self, group: Expr, value: Expr, src_rank: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.shfl", group, value, src_rank, span=span)


@op_impl("simt.ThreadBlockTile.shfl_up")
def _build_thread_block_tile_shfl_up(self, group: Expr, value: Expr, delta: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.shfl_up", group, value, delta, span=span)


@op_impl("simt.ThreadBlockTile.shfl_down")
def _build_thread_block_tile_shfl_down(self, group: Expr, value: Expr, delta: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.shfl_down", group, value, delta, span=span)


@op_impl("simt.ThreadBlockTile.shfl_xor")
def _build_thread_block_tile_shfl_xor(self, group: Expr, value: Expr, lane_mask: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.shfl_xor", group, value, lane_mask, span=span)


@op_impl("simt.ThreadBlockTile.any")
def _build_thread_block_tile_any(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.any", group, predicate, span=span)


@op_impl("simt.ThreadBlockTile.all")
def _build_thread_block_tile_all(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.all", group, predicate, span=span)


@op_impl("simt.ThreadBlockTile.ballot")
def _build_thread_block_tile_ballot(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "thread_block_tile.ballot", group, predicate, span=span)


# CoalescedGroup


@op_impl("simt.CoalescedGroup.sync")
def _build_coalesced_group_sync(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.sync", group, span=span)


@op_impl("simt.CoalescedGroup.thread_rank")
def _build_coalesced_group_thread_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.thread_rank", group, span=span)


@op_impl("simt.CoalescedGroup.size")
def _build_coalesced_group_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.size", group, span=span)


@op_impl("simt.CoalescedGroup.meta_group_rank")
def _build_coalesced_group_meta_group_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.meta_group_rank", group, span=span)


@op_impl("simt.CoalescedGroup.meta_group_size")
def _build_coalesced_group_meta_group_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.meta_group_size", group, span=span)


@op_impl("simt.CoalescedGroup.shfl")
def _build_coalesced_group_shfl(self, group: Expr, value: Expr, src_rank: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.shfl", group, value, src_rank, span=span)


@op_impl("simt.CoalescedGroup.shfl_up")
def _build_coalesced_group_shfl_up(self, group: Expr, value: Expr, delta: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.shfl_up", group, value, delta, span=span)


@op_impl("simt.CoalescedGroup.shfl_down")
def _build_coalesced_group_shfl_down(self, group: Expr, value: Expr, delta: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.shfl_down", group, value, delta, span=span)


@op_impl("simt.CoalescedGroup.any")
def _build_coalesced_group_any(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.any", group, predicate, span=span)


@op_impl("simt.CoalescedGroup.all")
def _build_coalesced_group_all(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.all", group, predicate, span=span)


@op_impl("simt.CoalescedGroup.ballot")
def _build_coalesced_group_ballot(self, group: Expr, predicate: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "coalesced_group.ballot", group, predicate, span=span)


# GridGroup


@op_impl("simt.GridGroup.is_valid")
def _build_grid_group_is_valid(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.is_valid", group, span=span)


@op_impl("simt.GridGroup.sync")
def _build_grid_group_sync(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.sync", group, span=span)


@op_impl("simt.GridGroup.thread_rank")
def _build_grid_group_thread_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.thread_rank", group, span=span)


@op_impl("simt.GridGroup.block_rank")
def _build_grid_group_block_rank(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.block_rank", group, span=span)


@op_impl("simt.GridGroup.size")
def _build_grid_group_size(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.size", group, span=span)


@op_impl("simt.GridGroup.num_blocks")
def _build_grid_group_num_blocks(self, group: Expr, /, *, span: Span) -> Expr:
    return _simt_builder(_create_simt_call, "grid_group.num_blocks", group, span=span)


@op_impl("simt.GridGroup.group_dim")
def _build_grid_group_group_dim(self, group: Expr, /, *, span: Span) -> Expr:
    return _build_group_dim3(self, "simt.grid_group.group_dim", group, span)


@op_impl("simt.GridGroup.block_index")
def _build_grid_group_block_index(self, group: Expr, /, *, span: Span) -> Expr:
    return _build_group_dim3(self, "simt.grid_group.block_index", group, span)


@op_impl("simt.thread_idx")
def _build_thread_idx(self, *, span: Span) -> Expr:
    return self.make_named_tuple(
        _make_dim3_components("simt.thread_idx", span), _DIM3_FIELDS, span, name=_DIM3_CONTEXT_NAME,
    )


@op_impl("simt.block_dim")
def _build_block_dim(self, *, span: Span) -> Expr:
    return self.make_named_tuple(
        _make_dim3_components("simt.block_dim", span), _DIM3_FIELDS, span, name=_DIM3_CONTEXT_NAME,
    )


@op_impl("simt.block_idx")
def _build_block_idx(self, *, span: Span) -> Expr:
    return self.make_named_tuple(
        _make_dim3_components("simt.block_idx", span), _DIM3_FIELDS, span, name=_DIM3_CONTEXT_NAME,
    )


@op_impl("simt.grid_dim")
def _build_grid_dim(self, *, span: Span) -> Expr:
    return self.make_named_tuple(
        _make_dim3_components("simt.grid_dim", span), _DIM3_FIELDS, span, name=_DIM3_CONTEXT_NAME,
    )


@op_impl("simt.rint")
def _build_simt_rint(self, value: Expr, *, dtype=None, span: Span) -> Expr:
    return _build_rint_round(rint, value, dtype, span)


@op_impl("simt.round")
def _build_simt_round(self, value: Expr, *, dtype=None, span: Span) -> Expr:
    return _build_rint_round(round, value, dtype, span)


@op_impl("simt.cast")
def _build_cast(self, value: Expr, dtype, mode=_ir_core.RoundMode.CAST_NONE, *, span: Span) -> Expr:
    return _simt_builder(cast, value, dtype, mode, span=span)


@op_impl("simt.bitcast")
def _build_bitcast(self, value: Expr, dtype, *, span: Span) -> Expr:
    return _simt_builder(bitcast, value, dtype, span=span)


@op_impl("simt.abs")
def _build_simt_abs(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(abs, value, span=span)


@op_impl("simt.min")
def _build_simt_min(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(min, lhs, rhs, span=span)


@op_impl("simt.max")
def _build_simt_max(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(max, lhs, rhs, span=span)


@op_impl("simt.sqrt")
def _build_simt_sqrt(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(sqrt, value, span=span)


@op_impl("simt.rsqrt")
def _build_simt_rsqrt(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(rsqrt, value, span=span)


@op_impl("simt.exp")
def _build_simt_exp(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(exp, value, span=span)


@op_impl("simt.exp2")
def _build_simt_exp2(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(exp2, value, span=span)


@op_impl("simt.log")
def _build_simt_log(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(log, value, span=span)


@op_impl("simt.log2")
def _build_simt_log2(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(log2, value, span=span)


@op_impl("simt.log1p")
def _build_simt_log1p(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(log1p, value, span=span)


@op_impl("simt.sin")
def _build_simt_sin(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(sin, value, span=span)


@op_impl("simt.cos")
def _build_simt_cos(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cos, value, span=span)


@op_impl("simt.tanh")
def _build_simt_tanh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(tanh, value, span=span)


@op_impl("simt.floor")
def _build_simt_floor(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(floor, value, span=span)


@op_impl("simt.ceil")
def _build_simt_ceil(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(ceil, value, span=span)


@op_impl("simt.trunc")
def _build_simt_trunc(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(trunc, value, span=span)


@op_impl("simt.isnan")
def _build_simt_isnan(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(isnan, value, span=span)


@op_impl("simt.isinf")
def _build_simt_isinf(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(isinf, value, span=span)


@op_impl("simt.isfinite")
def _build_simt_isfinite(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(isfinite, value, span=span)


@op_impl("simt.popcount")
def _build_simt_popcount(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(popcount, value, span=span)


@op_impl("simt.mul_hi")
def _build_simt_mul_hi(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(mul_hi, lhs, rhs, span=span)


@op_impl("simt.exp10")
def _build_simt_exp10(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(exp10, value, span=span)


@op_impl("simt.log10")
def _build_simt_log10(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(log10, value, span=span)


@op_impl("simt.rcp")
def _build_simt_rcp(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(rcp, value, span=span)


@op_impl("simt.tan")
def _build_simt_tan(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(tan, value, span=span)


@op_impl("simt.atan")
def _build_simt_atan(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(atan, value, span=span)


@op_impl("simt.expm1")
def _build_simt_expm1(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(expm1, value, span=span)


@op_impl("simt.logb")
def _build_simt_logb(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(logb, value, span=span)


@op_impl("simt.cosh")
def _build_simt_cosh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cosh, value, span=span)


@op_impl("simt.acos")
def _build_simt_acos(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(acos, value, span=span)


@op_impl("simt.sinh")
def _build_simt_sinh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(sinh, value, span=span)


@op_impl("simt.asin")
def _build_simt_asin(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(asin, value, span=span)


@op_impl("simt.cbrt")
def _build_simt_cbrt(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cbrt, value, span=span)


@op_impl("simt.max_nan")
def _build_simt_max_nan(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(max_nan, lhs, rhs, span=span)


@op_impl("simt.min_nan")
def _build_simt_min_nan(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(min_nan, lhs, rhs, span=span)


@op_impl("simt.atan2")
def _build_simt_atan2(self, y: Expr, x: Expr, *, span: Span) -> Expr:
    return _simt_builder(atan2, y, x, span=span)


@op_impl("simt.copysign")
def _build_simt_copysign(self, magnitude: Expr, sign: Expr, *, span: Span) -> Expr:
    return _simt_builder(copysign, magnitude, sign, span=span)


@op_impl("simt.nextafter")
def _build_simt_nextafter(self, value: Expr, direction: Expr, *, span: Span) -> Expr:
    return _simt_builder(nextafter, value, direction, span=span)


@op_impl("simt.tanpi")
def _build_simt_tanpi(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(tanpi, value, span=span)


@op_impl("simt.atanh")
def _build_simt_atanh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(atanh, value, span=span)


@op_impl("simt.cospi")
def _build_simt_cospi(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cospi, value, span=span)


@op_impl("simt.acosh")
def _build_simt_acosh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(acosh, value, span=span)


@op_impl("simt.sinpi")
def _build_simt_sinpi(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(sinpi, value, span=span)


@op_impl("simt.asinh")
def _build_simt_asinh(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(asinh, value, span=span)


@op_impl("simt.rcbrt")
def _build_simt_rcbrt(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(rcbrt, value, span=span)


@op_impl("simt.ilogb")
def _build_simt_ilogb(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(ilogb, value, span=span)


@op_impl("simt.signbit")
def _build_simt_signbit(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(signbit, value, span=span)


@op_impl("simt.brev")
def _build_simt_brev(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(brev, value, span=span)


@op_impl("simt.byte_perm")
def _build_simt_byte_perm(self, lhs: Expr, rhs: Expr, selector: Expr, *, span: Span) -> Expr:
    return _simt_builder(byte_perm, lhs, rhs, selector, span=span)


@op_impl("simt.clz")
def _build_simt_clz(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(clz, value, span=span)


@op_impl("simt.cyl_bessel_i0")
def _build_simt_cyl_bessel_i0(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cyl_bessel_i0, value, span=span)


@op_impl("simt.cyl_bessel_i1")
def _build_simt_cyl_bessel_i1(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(cyl_bessel_i1, value, span=span)


@op_impl("simt.equ")
def _build_simt_equ(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(equ, lhs, rhs, span=span)


@op_impl("simt.erf")
def _build_simt_erf(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(erf, value, span=span)


@op_impl("simt.erfc")
def _build_simt_erfc(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(erfc, value, span=span)


@op_impl("simt.erfcinv")
def _build_simt_erfcinv(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(erfcinv, value, span=span)


@op_impl("simt.erfcx")
def _build_simt_erfcx(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(erfcx, value, span=span)


@op_impl("simt.erfinv")
def _build_simt_erfinv(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(erfinv, value, span=span)


@op_impl("simt.fdim")
def _build_simt_fdim(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(fdim, lhs, rhs, span=span)


@op_impl("simt.ffs")
def _build_simt_ffs(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(ffs, value, span=span)


@op_impl("simt.fma_relu")
def _build_simt_fma_relu(self, lhs: Expr, rhs: Expr, addend: Expr, *, span: Span) -> Expr:
    return _simt_builder(fma_relu, lhs, rhs, addend, span=span)


@op_impl("simt.geu")
def _build_simt_geu(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(geu, lhs, rhs, span=span)


@op_impl("simt.gtu")
def _build_simt_gtu(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(gtu, lhs, rhs, span=span)


@op_impl("simt.hadd")
def _build_simt_hadd(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(hadd, lhs, rhs, span=span)


@op_impl("simt.hypot")
def _build_simt_hypot(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(hypot, lhs, rhs, span=span)


@op_impl("simt.j0")
def _build_simt_j0(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(j0, value, span=span)


@op_impl("simt.j1")
def _build_simt_j1(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(j1, value, span=span)


@op_impl("simt.jn")
def _build_simt_jn(self, order: Expr, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(jn, order, value, span=span)


@op_impl("simt.ldexp")
def _build_simt_ldexp(self, value: Expr, exponent: Expr, *, span: Span) -> Expr:
    return _simt_builder(ldexp, value, exponent, span=span)


@op_impl("simt.leu")
def _build_simt_leu(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(leu, lhs, rhs, span=span)


@op_impl("simt.lgamma")
def _build_simt_lgamma(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(lgamma, value, span=span)


@op_impl("simt.ltu")
def _build_simt_ltu(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(ltu, lhs, rhs, span=span)


@op_impl("simt.mul24")
def _build_simt_mul24(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(mul24, lhs, rhs, span=span)


@op_impl("simt.mul_i32_to_i64")
def _build_simt_mul_i32_to_i64(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(mul_i32_to_i64, lhs, rhs, span=span)


@op_impl("simt.norm3d")
def _build_simt_norm3d(self, x: Expr, y: Expr, z: Expr, *, span: Span) -> Expr:
    return _simt_builder(norm3d, x, y, z, span=span)


@op_impl("simt.norm4d")
def _build_simt_norm4d(self, x: Expr, y: Expr, z: Expr, w: Expr, *, span: Span) -> Expr:
    return _simt_builder(norm4d, x, y, z, w, span=span)


@op_impl("simt.normcdf")
def _build_simt_normcdf(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(normcdf, value, span=span)


@op_impl("simt.normcdfinv")
def _build_simt_normcdfinv(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(normcdfinv, value, span=span)


@op_impl("simt.pow")
def _build_simt_pow(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(pow, lhs, rhs, span=span)


@op_impl("simt.remainder")
def _build_simt_remainder(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(remainder, lhs, rhs, span=span)


@op_impl("simt.rhadd")
def _build_simt_rhadd(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(rhadd, lhs, rhs, span=span)


@op_impl("simt.rhypot")
def _build_simt_rhypot(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(rhypot, lhs, rhs, span=span)


@op_impl("simt.rnorm3d")
def _build_simt_rnorm3d(self, x: Expr, y: Expr, z: Expr, *, span: Span) -> Expr:
    return _simt_builder(rnorm3d, x, y, z, span=span)


@op_impl("simt.rnorm4d")
def _build_simt_rnorm4d(self, x: Expr, y: Expr, z: Expr, w: Expr, *, span: Span) -> Expr:
    return _simt_builder(rnorm4d, x, y, z, w, span=span)


@op_impl("simt.sad")
def _build_simt_sad(self, lhs: Expr, rhs: Expr, addend: Expr, *, span: Span) -> Expr:
    return _simt_builder(sad, lhs, rhs, addend, span=span)


@op_impl("simt.saturate")
def _build_simt_saturate(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(saturate, value, span=span)


@op_impl("simt.scalbn")
def _build_simt_scalbn(self, value: Expr, exponent: Expr, *, span: Span) -> Expr:
    return _simt_builder(scalbn, value, exponent, span=span)


@op_impl("simt.tgamma")
def _build_simt_tgamma(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(tgamma, value, span=span)


@op_impl("simt.y0")
def _build_simt_y0(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(y0, value, span=span)


@op_impl("simt.y1")
def _build_simt_y1(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(y1, value, span=span)


@op_impl("simt.yn")
def _build_simt_yn(self, order: Expr, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(yn, order, value, span=span)


@op_impl("simt.fmod")
def _build_simt_fmod(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _simt_builder(fmod, lhs, rhs, span=span)


@op_impl("simt.fma")
def _build_simt_fma(self, lhs: Expr, rhs: Expr, addend: Expr, *, span: Span) -> Expr:
    return _simt_builder(fma, lhs, rhs, addend, span=span)


@op_impl("simt.warp_reduce_add")
def _build_simt_warp_reduce_add(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_reduce_add, value, span=span)


@op_impl("simt.warp_reduce_max")
def _build_simt_warp_reduce_max(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_reduce_max, value, span=span)


@op_impl("simt.warp_reduce_min")
def _build_simt_warp_reduce_min(self, value: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_reduce_min, value, span=span)


@op_impl("simt.lane_id")
def _build_lane_id(self, *, span: Span):
    return lane_id(span=span)


@op_impl("simt.lanemask_eq")
def _build_lanemask_eq(self, *, span: Span):
    return lanemask_eq(span=span)


@op_impl("simt.lanemask_le")
def _build_lanemask_le(self, *, span: Span):
    return lanemask_le(span=span)


@op_impl("simt.lanemask_lt")
def _build_lanemask_lt(self, *, span: Span):
    return lanemask_lt(span=span)


@op_impl("simt.lanemask_ge")
def _build_lanemask_ge(self, *, span: Span):
    return lanemask_ge(span=span)


@op_impl("simt.lanemask_gt")
def _build_lanemask_gt(self, *, span: Span):
    return lanemask_gt(span=span)


@op_impl("simt.warp_active_mask")
def _build_warp_active_mask(self, *, span: Span):
    return warp_active_mask(span=span)


@op_impl("simt.warp_all")
def _build_warp_all(self, predicate: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_all, predicate, span=span)


@op_impl("simt.warp_any")
def _build_warp_any(self, predicate: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_any, predicate, span=span)


@op_impl("simt.warp_ballot")
def _build_warp_ballot(self, predicate: Expr, *, span: Span) -> Expr:
    return _simt_builder(warp_ballot, predicate, span=span)


@op_impl("simt.warp_shfl")
def _build_warp_shfl(self, value: Expr, src_lane: Expr, width: Expr | None = None, *, span: Span) -> Expr:
    if width is None:
        width = _ir_core.ConstInt(32, DataType.INT32, span)
    return _simt_builder(warp_shfl, value, src_lane, width, span=span)


@op_impl("simt.warp_shfl_up")
def _build_warp_shfl_up(self, value: Expr, delta: Expr, width: Expr | None = None, *, span: Span) -> Expr:
    if width is None:
        width = _ir_core.ConstInt(32, DataType.INT32, span)
    return _simt_builder(warp_shfl_up, value, delta, width, span=span)


@op_impl("simt.warp_shfl_down")
def _build_warp_shfl_down(self, value: Expr, delta: Expr, width: Expr | None = None, *, span: Span) -> Expr:
    if width is None:
        width = _ir_core.ConstInt(32, DataType.INT32, span)
    return _simt_builder(warp_shfl_down, value, delta, width, span=span)


@op_impl("simt.warp_shfl_xor")
def _build_warp_shfl_xor(self, value: Expr, lane_mask: Expr, width: Expr | None = None, *, span: Span) -> Expr:
    if width is None:
        width = _ir_core.ConstInt(32, DataType.INT32, span)
    return _simt_builder(warp_shfl_xor, value, lane_mask, width, span=span)


@op_impl("simt.atomic_add")
def _build_atomic_add(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_add, target, offset, (value,), span)


@op_impl("simt.atomic_sub")
def _build_atomic_sub(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_sub, target, offset, (value,), span)


@op_impl("simt.atomic_exch")
def _build_atomic_exch(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_exch, target, offset, (value,), span)


@op_impl("simt.atomic_max")
def _build_atomic_max(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_max, target, offset, (value,), span)


@op_impl("simt.atomic_min")
def _build_atomic_min(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_min, target, offset, (value,), span)


@op_impl("simt.atomic_and")
def _build_atomic_and(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_and, target, offset, (value,), span)


@op_impl("simt.atomic_or")
def _build_atomic_or(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_or, target, offset, (value,), span)


@op_impl("simt.atomic_xor")
def _build_atomic_xor(self, target: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_xor, target, offset, (value,), span)


@op_impl("simt.atomic_inc")
def _build_atomic_inc(self, target: Expr, offset: Expr, limit: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_inc, target, offset, (limit,), span)


@op_impl("simt.atomic_dec")
def _build_atomic_dec(self, target: Expr, offset: Expr, limit: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_dec, target, offset, (limit,), span)


@op_impl("simt.atomic_cas")
def _build_atomic_cas(self, target: Expr, offset: Expr, compare: Expr, value: Expr, *, span: Span) -> Expr:
    return _build_atomic_call(self, atomic_cas, target, offset, (compare, value), span)


@op_impl("simt.linear_thread_idx")
def _build_linear_thread_idx(self, *, span: Span):
    return linear_thread_idx(span=span)


@op_impl("simt.warp_size")
def _build_warp_size(self, *, span: Span):
    return warp_size(span=span)


@op_impl("simt.syncthreads")
def _build_syncthreads(self, *, span: Span):
    return syncthreads(span=span)


@op_impl("simt.threadfence_block")
def _build_threadfence_block(self, *, span: Span):
    return threadfence_block(span=span)


@op_impl("simt.threadfence")
def _build_threadfence(self, *, span: Span):
    return threadfence(span=span)


@op_impl("simt.nop")
def _build_nop(self, n, *, span: Span):
    require_const_int(n, subject="n", lower_bound=0, upper_bound=INT32_MAX)
    return nop(n, span=span)
