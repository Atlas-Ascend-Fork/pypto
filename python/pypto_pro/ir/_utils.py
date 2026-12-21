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

"""Utility functions for IR construction."""

from __future__ import annotations

__all__ = [
    "_const_int_value",
    "_const_int_values",
    "_const_scalar_value",
    "_contains_reference_type",
    "_get_span_or_capture",
    "_is_array_type",
    "_is_int",
    "_is_int_type",
    "_is_none",
    "_is_reference_type",
    "_is_struct_type",
    "_normalize_expr",
    "_normalize_shape",
    "_span",
    "_to_make_tuple",
    "require_const_bool",
    "require_const_int",
    "require_const_int_list",
    "require_const_number",
    "require_dtype_in",
    "require_dtypes_match",
    "require_enum",
    "require_int",
    "require_list",
    "require_scalar_dtype",
    "require_scalar_with_dtype",
    "require_struct_type",
    "unwrap_type",
]


from collections.abc import Sequence
import inspect
from typing import TypeVar

from pypto.pypto_impl import ir as _ir
from pypto.pypto_impl.ir import DataType

from .._errors import InvalidType, InvalidVal, NotSupported, get_current_span

_EnumT = TypeVar("_EnumT")


def require_scalar_dtype(dtype: DataType, *, subject: str) -> None:
    """Reject storage-only formats at a scalar construction or access boundary."""
    if dtype.is_storage_only():
        raise NotSupported(
            f"{subject} dtype {dtype}; low-precision types are storage-only "
            "and cannot be used in scalar expressions",
            hint="Use a supported scalar dtype; for supported FP8/FP4 register conversions, use pl.Vf.astype",
            parser_retry=True,
        )


def _is_none(value: object) -> bool:
    return value is None or isinstance(value, _ir.Expr) and isinstance(value.type, _ir.NoneType)


def _const_scalar_value(value: object):
    """Unwrap a scalar constant; leave runtime expressions unchanged."""
    if isinstance(value, _ir.ConstBool):
        return bool(value.value)
    if isinstance(value, _ir.ConstInt):
        return bool(value.value) if value.type.dtype == DataType.BOOL else int(value.value)
    if isinstance(value, _ir.ConstFloat):
        return float(value.value)
    if isinstance(value, _ir.Cast):
        operand = _const_scalar_value(value.operand)
        if isinstance(operand, (bool, int, float)):
            dtype = value.type.dtype
            if dtype == DataType.BOOL:
                return bool(operand)
            if dtype.is_int():
                return int(operand)
            if dtype.is_float():
                return float(operand)
    return value


def _const_int_value(value: _ir.Expr) -> int | None:
    """Extract an IR integer constant; return None for other inputs."""
    if isinstance(value, _ir.ConstInt):
        return int(_const_scalar_value(value))
    return None


def _const_int_values(values: Sequence[_ir.Expr]) -> list[int] | None:
    """Extract IR integer dimensions; return None if any element is not constant."""
    constants = [_const_int_value(value) for value in values]
    return None if any(value is None for value in constants) else constants


def require_const_int(
    value: _ir.Expr,
    *,
    subject: str,
    lower_bound: int | None = None,
    upper_bound: int | None = None,
    alignment: int | None = None,
    multiple: bool = False,
    hint: str | None = None,
) -> int:
    """Require a compile-time integer and validate its inclusive bounds and alignment."""
    const_value = _const_scalar_value(value) if isinstance(value, _ir.Expr) else None
    if not _is_int(const_value):
        raise InvalidType(f"{subject} must be a compile-time integer constant", hint=hint)
    if lower_bound is not None and const_value < lower_bound:
        raise InvalidVal(f"{subject} must be at least {lower_bound}, got {const_value}", hint=hint)
    if upper_bound is not None and const_value > upper_bound:
        raise InvalidVal(f"{subject} must be at most {upper_bound}, got {const_value}", hint=hint)
    if alignment is not None and const_value % alignment != 0:
        kind = "multiple" if multiple else "aligned address"
        raise InvalidVal(f"{subject} must be a {alignment}-byte {kind}, got {const_value}", hint=hint)
    return const_value


def require_int(
    value: _ir.Expr,
    *,
    subject: str,
    lower_bound: int | None = None,
    upper_bound: int | None = None,
    hint: str | None = None,
) -> int | None:
    """Require an integer scalar and validate constant values when available.

    Runtime integer expressions are accepted and return ``None`` because their
    bounds cannot be checked while constructing the IR.
    """
    if _const_int_value(value) is not None:
        return require_const_int(
            value,
            subject=subject,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            hint=hint,
        )

    if _is_int_type(getattr(value, "type", None)):
        return None
    raise InvalidType(f"{subject} must be an integer scalar", hint=hint)


def require_list(
    value: _ir.Expr,
    *,
    subject: str,
    min_length: int = 0,
) -> list:
    """Read an IR tuple without emitting statements; reject Python containers."""
    if not isinstance(value, _ir.Expr) or not isinstance(value.type, _ir.TupleType):
        raise InvalidType(f"{subject} must be an IR tuple")
    elements = list(_to_make_tuple(value, get_current_span()).elements)
    if len(elements) < min_length:
        raise InvalidVal(f"{subject} must contain at least {min_length} elements, got {len(elements)}")
    return elements


def require_const_int_list(
    value: _ir.Expr,
    *,
    subject: str,
    lower_bound: int | None = None,
    upper_bound: int | None = None,
    min_length: int = 0,
) -> list[int]:
    """Require integer constants and check each element against inclusive bounds."""
    elements = require_list(value, subject=subject, min_length=min_length)
    constants = []
    for index, element in enumerate(elements):
        constants.append(require_const_int(
            element, subject=f"{subject}[{index}]", lower_bound=lower_bound, upper_bound=upper_bound,
        ))
    return constants


def require_const_bool(value: _ir.Expr, *, subject: str, hint: str | None = None) -> bool:
    """Require a boolean constant without accepting integer 0/1."""
    constant = _const_scalar_value(value) if isinstance(value, _ir.Expr) else None
    if not isinstance(constant, bool):
        raise InvalidType(f"{subject} must be a compile-time bool", hint=hint)
    return constant


def require_const_number(
    value: _ir.Expr,
    *,
    subject: str,
    lower_bound: int | float | None = None,
    upper_bound: int | float | None = None,
) -> int | float:
    """Require a numeric constant, excluding bool, and check inclusive bounds."""
    constant = _const_scalar_value(value) if isinstance(value, _ir.Expr) else None
    if isinstance(constant, bool) or not isinstance(constant, (int, float)):
        raise InvalidType(f"{subject} must be a compile-time number")
    if lower_bound is not None and constant < lower_bound:
        raise InvalidVal(f"{subject} must be at least {lower_bound}, got {constant}")
    if upper_bound is not None and constant > upper_bound:
        raise InvalidVal(f"{subject} must be at most {upper_bound}, got {constant}")
    return constant


def require_enum(
    value: object, enum_class: type[_EnumT], *, subject: str,
) -> _EnumT:
    """Require an instance of the specified enum class; integers are not converted."""
    if not isinstance(value, enum_class):
        raise InvalidType(
            f"{subject} must be a {enum_class.__name__}, got {type(value).__name__}",
        )
    return value


def require_dtype_in(
    dtype: DataType | None, allowed_dtypes: tuple[DataType, ...], *, subject: str,
) -> None:
    """Check a known dtype against the caller's supported types."""
    if dtype is not None and dtype not in allowed_dtypes:
        allowed_names = ", ".join(str(d) for d in allowed_dtypes)
        raise InvalidType(
            f"{subject}: unsupported dtype {dtype}, supported: {allowed_names}",
        )


def require_dtypes_match(
    dtypes: Sequence[DataType | None], expected_dtype: DataType | None, *, subject: str,
) -> None:
    """Require each known dtype in the sequence to match expected_dtype."""
    for index, dtype in enumerate(dtypes):
        if dtype is not None and dtype != expected_dtype:
            raise InvalidType(
                f"{subject}: dtype mismatch at index {index}: expected {expected_dtype}, got {dtype}",
            )


def require_scalar_with_dtype(
    value: _ir.Expr,
    expected_dtype: DataType | None,
    *,
    subject: str,
) -> None:
    """Require a scalar operand and check it against *expected_dtype*.

    An integer *expected_dtype* requires an integer constant, even when a floating
    constant has no fractional part. Other literal constants settle in IR storage
    dtypes, so their values are checked for representability in *expected_dtype*.
    A runtime scalar must match *expected_dtype* exactly; any other operand is
    rejected as not a scalar. A ``None`` expected dtype leaves the operand unchecked.
    """
    if expected_dtype is None:
        return
    if expected_dtype.is_int() and isinstance(value, _ir.ConstFloat):
        raise InvalidType(f"{subject} must be an integer scalar")
    if isinstance(value, (_ir.ConstInt, _ir.ConstFloat)):
        from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

        check_const_expr_fits_dtype(value, expected_dtype, subject=subject)
        return
    value_type = getattr(value, "type", None)
    if not isinstance(value_type, _ir.ScalarType):
        raise InvalidType(f"{subject} must be a scalar operand, got {value_type}")
    require_dtype_in(value_type.dtype, (expected_dtype,), subject=subject)


def unwrap_type(ty: _ir.Type) -> _ir.Type:
    """Project a tile value type to the data properties checked by an op."""
    if isinstance(ty, _ir.MutexTileType):
        return _ir.TileType(ty.shape, ty.dtype, ty.memref, ty.tile_view, ty.hardware_info)
    return ty


def _span() -> _ir.Span:
    return _ir.Span.unknown()


def _get_span_or_capture(span: _ir.Span | None = None, frame_offset: int = 1) -> _ir.Span:
    """Get explicit span or capture from caller.

    Args:
        span: Explicit span if provided
        frame_offset: Additional frames to skip beyond immediate caller

    Returns:
        Provided span or captured span from call site
    """
    if span is not None:
        return span

    frame = inspect.currentframe()
    if frame is not None:
        frame = frame.f_back

    for _ in range(frame_offset):
        if frame is None:
            break
        frame = frame.f_back

    if frame is not None:
        info = inspect.getframeinfo(frame)
        return _ir.Span(info.filename, info.lineno, -1)

    return _ir.Span.unknown()


def _is_int(value: object) -> bool:
    """Whether *value* is a plain integer (bool is not, despite subclassing int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_struct_type(ty: _ir.Type | None, name: str | None = None) -> bool:
    """A kernel-local struct storage reference: ``ptr<StructType>``, optionally named."""
    return (
        isinstance(ty, _ir.PtrType)
        and isinstance(ty.type, _ir.StructType)
        and (name is None or ty.type.name == name)
    )


def require_struct_type(ty: _ir.Type | None, *, subject: str, name: str | None = None) -> _ir.StructType:
    """Require a kernel-local struct storage reference, optionally of a named struct."""
    if not _is_struct_type(ty, name=name):
        kind = f"{name} storage reference" if name is not None else "struct storage reference"
        raise InvalidType(f"{subject} must be a {kind}")
    return ty.type


def _is_array_type(ty: _ir.Type | None) -> bool:
    """A kernel-local aggregate array storage reference: ``ptr<ArrayType>``."""
    return isinstance(ty, _ir.PtrType) and isinstance(ty.type, _ir.ArrayType)


def _is_reference_type(ty: _ir.Type | None) -> bool:
    """A kernel-local struct or aggregate array address."""
    return _is_struct_type(ty) or _is_array_type(ty)


def _contains_reference_type(ty: _ir.Type | None) -> bool:
    if isinstance(ty, _ir.TupleType):
        return any(_contains_reference_type(element) for element in ty.types)
    return _is_reference_type(ty)


def _is_int_type(value_type: object) -> bool:
    """Whether an IR type describes an integer scalar."""
    return isinstance(value_type, _ir.ScalarType) and value_type.dtype.is_int()


def _normalize_expr(
    value: int | float | _ir.Expr,
    span: _ir.Span | None = None,
    int_dtype: DataType | None = None,
    float_dtype: DataType = DataType.FP32,
) -> _ir.Expr:
    """Convert Python values to IR expressions.

    Args:
        value: Python int/float or existing Expr
        span: Optional span for created constants
        int_dtype: Explicit data type for integer constants. By default, use
            INT64 unless the value requires UINT64.
        float_dtype: Data type to use for float constants (default: FP32)

    Returns:
        IR expression node

    Raises:
        InvalidType: If value is not int, float, or ir.Expr
        OutOfRange: If an integer is outside the range the IR can carry
    """
    if isinstance(value, _ir.Expr):
        return value

    actual_span = span if span is not None else _ir.Span.unknown()

    if isinstance(value, int):
        from pypto_pro.language.parser.diagnostics import make_const_int

        return make_const_int(value, int_dtype, span=actual_span)
    elif isinstance(value, float):
        return _ir.ConstFloat(value, float_dtype, actual_span)
    else:
        raise InvalidType(f"Cannot convert {type(value)} to IR expression")


def _normalize_shape(
    shape: Sequence[int | _ir.Expr],
    span: _ir.Span | None = None,
) -> list[_ir.Expr]:
    """Convert shape dimensions to IR expressions.

    Args:
        shape: Sequence of integers or Expr nodes representing shape dimensions
        span: Optional span for created constants

    Returns:
        List of IR expression nodes

    Raises:
        TypeError: If shape contains non-int, non-Expr values
    """
    return [_normalize_expr(dim, span, int_dtype=DataType.INT64) for dim in shape]


def _to_make_tuple(
    value: _ir.MakeTuple | Sequence[int | float | _ir.Expr],
    span: _ir.Span | None = None,
) -> _ir.MakeTuple:
    """Normalize a sequence or MakeTuple into a MakeTuple IR node.

    Args:
        value: Either an existing MakeTuple (returned as-is) or a sequence
            of ints/floats/Exprs to wrap
        span: Optional span for created constants

    Returns:
        MakeTuple IR expression
    """
    if isinstance(value, _ir.MakeTuple):
        return value
    actual_span = span if span is not None else _ir.Span.unknown()
    # A tuple-typed Expr (e.g. a helper-function parameter bound to a ``[i, j]`` offset
    # list at the call site) is not a Python sequence and cannot be iterated directly.
    # Expand it into per-element ``GetItemExpr`` accesses so offsets can be passed through
    # helper functions.
    if isinstance(value, _ir.Expr):
        value_type = getattr(value, "type", None)
        if isinstance(value_type, _ir.TupleType):
            elements = [
                _ir.GetItemExpr(value, _ir.ConstInt(i, DataType.INT64, actual_span), actual_span)
                for i in range(len(value_type.types))
            ]
            return _ir.MakeTuple(elements, actual_span)
        raise InvalidType(
            f"Cannot convert Expr of type {value_type} to an offset tuple; expected a MakeTuple or a tuple-typed value"
        )
    elements = [_normalize_expr(v, actual_span) for v in value]
    return _ir.MakeTuple(elements, actual_span)
