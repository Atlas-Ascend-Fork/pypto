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

"""Pointer, tensor view, and dynamic-input descriptor operations for PyPTO IR.

These ops emit PTO MLIR instructions (pto.addptr, pto.make_tensor_view)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import Call, DataType, Expr, Span

from ..._errors import InvalidShape, InvalidType, NotSupported
from .._operators import make_binary
from .._utils import (
    _const_int_value,
    _get_span_or_capture,
    _is_int,
    _normalize_expr,
    _to_make_tuple,
)
from ._op_registry import op_impl


def make_tensor(
    ptr: Expr,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    stride: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    dtype: DataType | None = None,
    span: Span | None = None,
) -> Call:
    """Create a tensor view from a raw pointer or an existing tensor.

    Emits ``ptr.make_tensor``. In the ptoas codegen this lowers to
    ``pto.make_tensor_view``; in the CCE codegen the view is materialized as a
    ``TensorWrapper`` (handled exactly like a ``pl.Tensor`` parameter).

    The first argument may be either:

    - a raw pointer (``pl.Ptr[dtype]``), or
    - an existing ``pl.Tensor`` — in which case the new view reuses the source
      tensor's underlying data pointer but with the given ``shape``/``stride``
      (and optionally a different ``dtype``).

    Args:
        ptr: Raw pointer expression (PtrType) or source tensor (TensorType)
        shape: New shape dimensions (int or Expr per dimension), or a MakeTuple
        stride: Optional stride per dimension (int or Expr), or a MakeTuple.
            If omitted, the IR records an implicit contiguous row-major layout;
            codegen derives the stride from ``shape`` when needed.
        dtype: Optional element dtype for the view. If omitted, it is derived
            from the source pointer/tensor's element type; if given, the view is
            created with this dtype (the source is reinterpreted as ``dtype``).
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression creating a tensor view with the given shape and strides
    """
    actual_span = _get_span_or_capture(span)
    shape_tuple = _to_make_tuple(shape, actual_span)
    if stride is None:
        stride_tuple = _ir_core.MakeTuple([], actual_span)
    else:
        stride_tuple = _to_make_tuple(stride, actual_span)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return _ir_core.create_op_call("ptr.make_tensor", [ptr, shape_tuple, stride_tuple], kwargs, actual_span)


def tensor_data_ptr(tensor: Expr, span: Span | None = None) -> Call:
    return _ir_core.create_op_call("tensor.data_ptr", [tensor], {}, _get_span_or_capture(span))


def make_ptr(ptr: Expr, dtype: DataType | None = None, span: Span | None = None) -> Expr:
    """Return a raw pointer, casting only when the requested element type differs."""
    actual_span = _get_span_or_capture(span)
    source = ptr.type
    if isinstance(source, _ir_core.TensorType):
        source_dtype = source.dtype
        ptr = tensor_data_ptr(ptr, actual_span)
    elif isinstance(source, _ir_core.PtrType) and isinstance(source.type, _ir_core.ScalarType):
        source_dtype = source.type.dtype
    else:
        raise InvalidType("pl.make_ptr requires a Tensor or a pointer to a scalar element", span=actual_span)
    if dtype is None or dtype == source_dtype:
        return ptr
    return _ir_core.create_op_call("ptr.make_ptr", [ptr], {"dtype": dtype}, actual_span)


def as_ptr(value: Expr, *, subject: str, span: Span | None = None) -> Expr:
    """A raw pointer operand: ``Ptr`` passes through, a tensor parameter becomes its base pointer."""
    if isinstance(value, _ir_core.Expr) and isinstance(value.type, _ir_core.PtrType):
        return value
    if isinstance(value, _ir_core.Var) and isinstance(value.type, _ir_core.TensorType):
        return tensor_data_ptr(value, span)
    raise InvalidType(f"{subject} must be a kernel tensor parameter or a pl.Ptr")


def tensor_extent(tensor: Expr, axis: int, span: Span) -> Expr:
    extent = tensor.type.shape[axis]
    if _const_int_value(extent) == -1:
        return _ir_core.create_op_call("tensor.shape", [tensor], {"axis": axis}, span)
    return extent


def tensor_shape(tensor: Expr, span: Span) -> list[Expr]:
    return [tensor_extent(tensor, i, span) for i in range(len(tensor.type.shape))]


def tensor_stride(tensor: Expr, axis: int, span: Span) -> Expr:
    view = tensor.type.tensor_view
    if not view.stride:
        raise InvalidType(f"tensor.stride of a {view.layout} tensor requires an explicit stride", span=span)
    stride = view.stride[axis]
    if _const_int_value(stride) == -1:
        return _ir_core.create_op_call("tensor.stride", [tensor], {"axis": axis}, span)
    return stride


def tensor_strides(tensor: Expr, span: Span) -> list[Expr]:
    return [tensor_stride(tensor, i, span) for i in range(len(tensor.type.shape))]


def _linear_coordinate(coords: Sequence[Expr], strides: Sequence[int | Expr], span: Span) -> Expr:
    """Row-major linear element offset of per-axis coordinates."""
    total: int | Expr = 0
    for coord, stride in zip(coords, strides):
        coord_value = _const_int_value(coord)
        stride_value = stride if _is_int(stride) else _const_int_value(stride)
        term: int | Expr = (
            coord_value * stride_value
            if coord_value is not None and stride_value is not None
            else make_binary("mul", _normalize_expr(coord, span), _normalize_expr(stride, span), span)
        )
        if isinstance(total, int) and isinstance(term, int):
            total += term
        else:
            total = make_binary("add", _normalize_expr(total, span), _normalize_expr(term, span), span)
    return _normalize_expr(total, span)


def tensor_view(
    tensor: Expr,
    offset: Sequence[int | Expr] | int | Expr,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    span: Span | None = None,
) -> Call:
    """Create a no-copy sub-view of an ND GM tensor.

    Emits ``ptr.make_tensor`` over the tensor's data pointer advanced by ``offset``,
    so the ptoas codegen lowers it to ``pto.make_tensor_view`` and the CCE codegen
    materializes the view as a ``TensorWrapper`` exactly like ``pl.make_tensor``.
    The view keeps the source tensor's element dtype and per-axis strides, so it
    addresses a window of the source's layout without a copy. For a packed
    sub-byte dtype the linear element offset must
    land on a byte boundary.

    Args:
        tensor: Source tensor (TensorType) to view into
        offset: Per-axis element coordinates (one per source axis), or a scalar
            linear element offset
        shape: Extent of the sub-view per axis, same rank as the source
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression creating the sub-view
    """
    actual_span = _get_span_or_capture(span)
    tensor_type = tensor.type if isinstance(tensor, Expr) else None
    if not isinstance(tensor_type, _ir_core.TensorType):
        source_kind = type(tensor_type).__name__ if tensor_type is not None else type(tensor).__name__
        raise InvalidType(
            f"pl.tensor_view source must be a GM tensor (pl.Tensor), but got {source_kind}",
            span=actual_span,
        )
    view = tensor_type.tensor_view
    if view.layout != _ir_core.Layout.ND:
        raise NotSupported(f"pl.tensor_view requires an ND source, got {view.layout}", span=actual_span)

    source_rank = len(tensor_type.shape)
    shape_tuple = _to_make_tuple(shape, actual_span)
    if len(shape_tuple.elements) != source_rank:
        raise InvalidShape(
            f"pl.tensor_view shape rank ({len(shape_tuple.elements)}) must match the source "
            f"tensor rank ({source_rank}); use pl.make_tensor to reshape",
            span=actual_span,
        )
    strides = tensor_strides(tensor, actual_span)

    if isinstance(getattr(offset, "type", None), _ir_core.TupleType):
        coords = list(_to_make_tuple(offset, actual_span).elements)
        if len(coords) != source_rank:
            raise InvalidShape(
                f"pl.tensor_view offset has {len(coords)} coordinates, but the source tensor "
                f"has {source_rank} axes",
                span=actual_span,
            )
        linear_offset = _linear_coordinate(coords, strides, actual_span)
    else:
        linear_offset = _normalize_expr(offset, actual_span)

    dtype = tensor_type.dtype
    packed = 0 < dtype.get_bit() < 8
    ptr = make_ptr(tensor, dtype=DataType.UINT8 if packed else None, span=actual_span)
    ptr = _add_tensor_offset(ptr, linear_offset, dtype, actual_span)
    if packed:
        ptr = make_ptr(ptr, dtype=dtype, span=actual_span)
    return make_tensor(ptr, shape_tuple, strides, span=actual_span)


def _add_tensor_offset(ptr: Expr, offset: int | Expr, dtype: DataType, span: Span) -> Call:
    """Advance by logical elements of the view dtype. Packed views use a byte pointer."""
    offset = _normalize_expr(offset, span)
    bits = dtype.get_bit()
    if 0 < bits < 8:
        elements_per_byte = 8 // bits
        constant = _const_int_value(offset)
        if constant is None:
            offset = make_binary("floordiv", offset, _normalize_expr(elements_per_byte, span), span)
        else:
            offset = _normalize_expr(constant // elements_per_byte, span)
    return addptr(ptr, offset, span=span)


def _check_addptr_dtype(ptr: Expr) -> None:
    """Reject pointer arithmetic on sub-byte element types.

    ``pl.addptr`` (and ``ptr + offset``) advance a pointer by a whole number of
    *elements*. For the 4-bit dtypes (``DT_INT4``/``DT_UINT4``/``DT_FP4``/``DT_HF4``)
    two elements share a byte, so an element offset cannot address a half-byte.
    Forbid it with a clear error instead of miscompiling.
    """
    ptr_type = ptr.type
    if not isinstance(ptr_type, _ir_core.PtrType):
        return
    elem_type = ptr_type.type
    if isinstance(elem_type, _ir_core.ScalarType) and elem_type.dtype.get_bit() < 8:
        raise InvalidType(
            f"pl.addptr / pointer arithmetic is not supported on sub-byte element type "
            f"'{elem_type.dtype.to_string()}': offsetting by elements cannot address a "
            f"half-byte. Reinterpret the pointer as a byte-addressable dtype via "
            f"pl.make_ptr (e.g. pl.DT_UINT8) before doing pointer arithmetic."
        )


def addptr(ptr: Expr, offset: Expr, span: Span | None = None) -> Call:
    """Advance a raw pointer by an integer offset.

    Emits ``pto.addptr`` in the ptoas codegen.

    Args:
        ptr: Raw pointer expression (must have PtrType)
        offset: IR expression with integer/index ScalarType
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression for pointer arithmetic (same PtrType as input)
    """
    _check_addptr_dtype(ptr)
    actual_span = _get_span_or_capture(span)
    return _ir_core.create_op_call("ptr.addptr", [ptr, offset], {}, actual_span)


@op_impl("make_tensor")
def _build_make_tensor(
    self, ptr: Expr, shape: Expr, stride: Expr | None = None, dtype: DataType | None = None, *, span: Span,
) -> Call:
    return make_tensor(ptr, shape, stride, dtype, span=span)


@op_impl("make_ptr")
def _build_make_ptr(self, ptr: Expr, dtype: DataType | None = None, *, span: Span) -> Expr:
    return make_ptr(ptr, dtype, span=span)


@op_impl("tensor_view")
def _build_tensor_view(self, tensor: Expr, offset: Expr, shape: Expr, *, span: Span) -> Call:
    return tensor_view(tensor, offset, shape, span=span)


@op_impl("addptr")
def _build_addptr(self, ptr: Expr, offset: Expr, *, span: Span) -> Call:
    return addptr(ptr, offset, span=span)


@op_impl("dynamic_input_ptr")
def _build_dynamic_input_ptr(self, x: Expr, i: Expr, /, *, span: Span) -> Expr:
    return _ir_core.create_op_call("dynamic_input_ptr", [x, i], {}, span)


@op_impl("dynamic_input_dim")
def _build_dynamic_input_dim(self, x: Expr, i: Expr, axis: Expr, /, *, span: Span) -> Expr:
    return _ir_core.create_op_call("dynamic_input_dim", [x, i, axis], {}, span)
