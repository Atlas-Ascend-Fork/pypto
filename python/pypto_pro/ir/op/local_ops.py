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

"""Kernel-local logical storage operations for PyPTO IR."""

from __future__ import annotations

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import Call, Expr, Span, Type

from .._utils import _get_span_or_capture


def alloc(type_: Type, span: Span | None = None) -> Call:
    """Create kernel-local storage for aggregate *type_*; result is ``ptr<type_>``."""
    return _ir_core.create_op_call("local.alloc", [], {"type": type_}, _get_span_or_capture(span))


def field(base: Expr, name: str, span: Span | None = None) -> Call:
    """Select struct field *name* from ``ptr<Struct>`` *base*; result is ``ptr<FieldType>``."""
    return _ir_core.create_op_call("ptr.field", [base], {"field": name}, _get_span_or_capture(span))


def index(base: Expr, index: Expr, span: Span | None = None) -> Call:
    """Select array element *index* from ``ptr<Array<T, N>>`` *base*; result is ``ptr<T>``."""
    return _ir_core.create_op_call("ptr.index", [base, index], {}, _get_span_or_capture(span))


def load(src: Expr, span: Span | None = None) -> Call:
    """Read a scalar value from ``ptr<Scalar>`` *src*."""
    return _ir_core.create_op_call("ptr.load", [src], {}, _get_span_or_capture(span))


def store(dst: Expr, value: Expr, span: Span | None = None) -> Call:
    """Write scalar *value* to ``ptr<Scalar>`` *dst*."""
    return _ir_core.create_op_call("ptr.store", [dst, value], {}, _get_span_or_capture(span))


def copy(dst: Expr, src: Expr, span: Span | None = None) -> Call:
    """Copy aggregate contents from ``src`` to ``dst``; both must point at the same type."""
    return _ir_core.create_op_call("ptr.copy", [dst, src], {}, _get_span_or_capture(span))
