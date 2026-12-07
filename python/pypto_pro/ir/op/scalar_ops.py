# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scalar arithmetic, type conversion, and constant construction."""

from __future__ import annotations

import ast

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import Expr, Span

from ..._errors import InvalidType, NotSupported
from .._utils import require_scalar_dtype
from ._op_registry import op_impl, op_impl_ast


@op_impl("min")
def _build_min(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    result = _ir_core.min_(lhs, rhs, span)
    folded = self._fold_const_binop("min", result, span) if isinstance(result, _ir_core.BinaryExpr) else None
    return result if folded is None else folded


@op_impl("max")
def _build_max(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    result = _ir_core.max_(lhs, rhs, span)
    folded = self._fold_const_binop("max", result, span) if isinstance(result, _ir_core.BinaryExpr) else None
    return result if folded is None else folded


@op_impl("scalar_abs")
def _build_scalar_abs(self, x: Expr, *, span: Span) -> Expr:
    result = _ir_core.abs_(x, span)
    folded = self._fold_const_unaryop("abs", result, span)
    return result if folded is None else folded


@op_impl("ceil")
def _build_scalar_ceil(self, x: Expr, *, span: Span) -> Expr:
    result = _ir_core.ceil(x, span)
    folded = self._fold_const_unaryop("ceil", result, span)
    return result if folded is None else folded


@op_impl("floor")
def _build_scalar_floor(self, x: Expr, *, span: Span) -> Expr:
    result = _ir_core.floor(x, span)
    folded = self._fold_const_unaryop("floor", result, span)
    return result if folded is None else folded


@op_impl("ceildiv")
def _build_ceildiv(self, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    # Floating-point ceiling division lowers to fmod-driven scalar math, which the VF vector scope
    # cannot hold; integer operands keep the truncating-quotient form and stay supported there.
    if self._in_simd_vf_body() and (lhs.type.dtype.is_float() or rhs.type.dtype.is_float()):
        raise NotSupported(
            "Floating-point 'pl.ceildiv' is not supported inside a vector function",
            span=span,
            hint="Use integer scalars, or hoist the division to the kernel level.",
        )
    result = _ir_core.ceildiv(lhs, rhs, span)
    folded = self._fold_const_binop("ceildiv", result, span) if isinstance(result, _ir_core.BinaryExpr) else None
    return result if folded is None else folded


# Keep AST registration: construct literals directly in the requested dtype so
# values such as FP64 1e200 are not rejected by default expression range checks.
# This also preserves the existing numeric-literal syntax restriction.
@op_impl_ast("const")
def _parse_typed_constant(self, call: ast.Call) -> Expr:
    from pypto_pro.language.parser.diagnostics import check_fits_dtype, make_const_int

    span = self.span_tracker.get_span(call)
    node = call.args[0]
    literal = node.operand if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) else node
    if not isinstance(literal, ast.Constant) or not isinstance(literal.value, (int, float)):
        raise InvalidType(
            "pl.const() first argument must be a numeric literal",
            hint="Use an int or float literal: pl.const(42, pl.DT_INT32)",
        )
    value = -literal.value if literal is not node else literal.value
    dtype = self.parse_expression(call.args[1])
    self._check_declared_types("const", [value, dtype], {})
    require_scalar_dtype(dtype, subject="pl.const() does not support")
    if dtype == _ir_core.DataType.BOOL:
        check_fits_dtype(value, dtype, subject="value", api="pl.const")
        return _ir_core.ConstBool(bool(value), span)
    if dtype.is_float():
        check_fits_dtype(float(value), dtype, subject="value", api="pl.const")
        return _ir_core.ConstFloat(float(value), dtype, span)
    return make_const_int(int(value), dtype, span=span, subject="value", api="pl.const")


@op_impl("astype")
def _build_scalar_astype(self, value: Expr, dtype, /, *, span: Span) -> Expr:
    for role, scalar_dtype in (("source", value.type.dtype), ("destination", dtype)):
        require_scalar_dtype(
            scalar_dtype, subject=f"pl.astype() does not support {role}",
        )
    return _ir_core.cast(value, dtype, span)
