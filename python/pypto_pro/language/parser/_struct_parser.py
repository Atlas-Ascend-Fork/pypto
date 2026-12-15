# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Struct parsing helpers for ASTParser (pl.struct / pl.struct_array / pl.make_tuple)."""

from __future__ import annotations

import ast
from typing import Any

from pypto.pypto_impl import ir
from pypto.pypto_impl.ir import DataType
from pypto_pro.ir._utils import (
    _contains_reference_type,
    _is_reference_type,
    _is_struct_type,
    require_const_int,
)
from pypto_pro.ir.op._op_registry import op_impl_ast

from ..._errors import InvalidArgument, InvalidOperation, InvalidType, InvalidVal, NotSupported
from .._cpp_keywords import CPP_KEYWORDS as _CPP_KEYWORDS
from ..typing.struct import _struct_type_of, _struct_types


def _dtype_keyword(dtype: DataType) -> str:
    """The frontend ``pl.DT_*`` spelling of *dtype*."""
    return "DT_BF16" if dtype == DataType.BF16 else f"DT_{str(dtype).upper()}"


class StructParserMixin:
    """Mixin containing ``pl.struct`` / ``pl.struct_array`` / ``pl.make_tuple`` helpers."""

    def _check_cpp_identifier(self, name: str, what: str, span: ir.Span) -> None:
        """Reject a struct type name / field name that is a C++ keyword.

        The name is emitted verbatim into the generated C++, so a C++ keyword
        would produce uncompilable code. Reject it here with a clear diagnostic.
        """
        if name in _CPP_KEYWORDS:
            raise InvalidOperation(
                f"{what} '{name}' is a C++ keyword and cannot be used as a struct "
                f"type name or field name",
                span=span,
                hint=f"Rename it, e.g. '{name}_'",
            )

    # ------------------------------------------------------------------
    # Declared @pl.struct storage handling
    # ------------------------------------------------------------------

    def _new_storage(self, type_: ir.Type, span: ir.Span, prefix: str) -> ir.Var:
        """Create kernel-local storage for *type_* and return the pointer to it.

        The ``local.alloc`` statement is not emitted at the constructor. It is placed first in the
        body of the scope that owns the storage (the function, or the innermost iterating loop), so
        a reference to the storage is valid wherever the constructor is written. The field
        initialization is emitted separately, at the constructor.
        """
        name = f"{prefix}_{self._struct_tmp_counter}"
        self._struct_tmp_counter += 1
        alloc = ir.create_op_call("local.alloc", [], {"type": type_}, span)
        var = self.builder.var(name, alloc.type, span)
        self._storage_scopes[-1].append(ir.AssignStmt([var], alloc, span))
        self._storage_origins[var] = (self._storage_scopes[-1],)
        return var

    def _bind_value(self, name: str, value: ir.Expr, span: ir.Span, var_type=None) -> ir.Var:
        """A second name for an existing aggregate address needs no new SSA definition."""
        if var_type is None and isinstance(value, ir.Var) and _is_reference_type(value.type):
            return value
        var = self.builder.let(name, value, var_type=var_type, span=span)
        self._inherit_storage_origins(var, value)
        return var

    def _inherit_storage_origins(self, target: ir.Expr, *sources: ir.Expr | None) -> None:
        """Record the storage extents *target* may point into, inherited from *sources*."""
        origins = self._storage_origins_of(sources)
        if origins:
            self._storage_origins[target] = origins

    def _storage_origins_of(self, exprs) -> tuple[list[ir.AssignStmt], ...]:
        """The distinct storage extents the given expressions may point into."""
        found: dict[int, list[ir.AssignStmt]] = {}
        for expr in exprs:
            self._collect_storage_origins(expr, found, set())
        return tuple(found.values())

    def _collect_storage_origins(
        self,
        expr,
        found: dict[int, list[ir.AssignStmt]],
        seen: set[int],
    ) -> None:
        """Walk one expression for the storage extents its aggregate references point into.

        The walk is structural: a bound reference answers directly, and a tuple, a tuple item,
        and the base of a pointer projection all forward their source's extents. A value that
        carries no aggregate reference contributes nothing.
        """
        if not isinstance(expr, ir.Expr) or not _contains_reference_type(getattr(expr, "type", None)):
            return
        if id(expr) in seen:
            return
        seen.add(id(expr))
        owner = self._storage_origins.get(expr)
        if owner is not None:
            for extent in owner:
                found[id(extent)] = extent
            return
        if isinstance(expr, ir.MakeTuple):
            for element in expr.elements:
                self._collect_storage_origins(element, found, seen)
        elif isinstance(expr, ir.GetItemExpr):
            self._collect_storage_origins(expr.value, found, seen)
        elif isinstance(expr, ir.Call):
            for argument in expr.args:
                self._collect_storage_origins(argument, found, seen)

    def _reject_storage_escape(self, name: str, carried, storage, span: ir.Span) -> None:
        """Reject a loop merge that would carry a reference out of the iteration owning it.

        Storage created in a loop body is declared at the top of that body, so it is
        destroyed at the end of every iteration; a reference to it that the loop carries
        to the next iteration or out of the loop would dangle.
        """
        origins = self._storage_origins_of(carried)
        if not any(extent is storage for extent in origins):
            return
        raise NotSupported(
            f"Aggregate reference '{name}' points into storage created inside the loop and "
            "escapes its iteration; that storage is destroyed at the end of every iteration",
            span=span,
            hint="Declare the storage before the loop, or copy the value with pl.copy() into "
            "storage that outlives it.",
        )

    def _validate_ref_merge(self, merged_type: ir.Type | None, span: ir.Span) -> None:
        """Check one control-flow merge of a value that may carry aggregate references.

        A merge of aggregate references is a merge of pointers and needs no copy: every incoming
        reference is valid where it is merged, whatever storage it points to. A value tuple
        carrying references merges the same way, element by element.
        """
        # An undefined incoming path makes the merge result NoneType; the name is
        # then simply not bound after the construct, so there is no reference to check.
        if merged_type is None or isinstance(merged_type, ir.NoneType):
            return
        # Only SIMD vector functions lack support for runtime pointer phis.
        if self._in_simd_vf_body() and _contains_reference_type(merged_type):
            raise NotSupported("Logical reference merges are not supported inside vector functions", span=span)

    @staticmethod
    def _pointee_struct_type(base: ir.Expr, span: ir.Span, what: str) -> ir.StructType:
        base_type = getattr(base, "type", None)
        if _is_struct_type(base_type):
            return base_type.type
        raise InvalidType(
            f"{what} requires a struct storage reference, got {base_type}",
            span=span,
        )

    def _resolve_struct_field(
        self, struct_type: ir.StructType, field_name: str, span: ir.Span
    ) -> ir.Type:
        field_type = struct_type.get_field(field_name)
        if field_type is None:
            available = ", ".join(field.name for field in struct_type.fields)
            raise InvalidVal(
                f"Struct '{struct_type.name}' has no field '{field_name}'; "
                f"available fields: {available or '<none>'}",
                span=span,
            )
        return field_type

    def _coerce_scalar_value(
        self, value: Any, element_type: ir.ScalarType, subject: str, span: ir.Span
    ) -> ir.Expr:
        """Apply the shared dtype rule to a scalar destination."""
        if not isinstance(value, ir.Expr) or not isinstance(value.type, ir.ScalarType):
            got = value.type if isinstance(value, ir.Expr) else type(value).__name__
            raise InvalidType(f"{subject} expects a scalar, got {got}", span=span)
        if value.type.dtype == element_type.dtype:
            return value
        literal = (
            self._const_scalar_value(value)
            if isinstance(value, (ir.ConstInt, ir.ConstFloat, ir.ConstBool))
            else None
        )
        if literal is None:
            raise InvalidType(
                f"{subject} expects dtype {element_type.dtype}, got {value.type.dtype}",
                span=span,
                hint=f"Convert explicitly with pl.astype(value, pl.{_dtype_keyword(element_type.dtype)}).",
            )
        # Literal constants adopt the destination dtype after the existing range checks.
        return self._make_scalar_constant(literal, element_type.dtype, span)

    @op_impl_ast("array")
    def _parse_array_call(self, call: ast.Call) -> ir.Expr:
        """Parse ``pl.array``: scalar dtypes stay legacy, aggregates become storage."""
        span = self.span_tracker.get_span(call)
        if len(call.args) != 1:
            raise InvalidArgument(
                "pl.array() requires exactly one positional size argument",
                span=span,
            )
        type_kw = next((kw for kw in call.keywords if kw.arg == "type"), None)
        if type_kw is None:
            raise InvalidArgument(
                "pl.array() requires the type= keyword",
                span=span,
            )
        success, type_value = self.expr_evaluator.try_eval_expr(type_kw.value)
        if not success:
            raise InvalidType(
                f"Cannot resolve pl.array() type: {ast.unparse(type_kw.value)}",
                span=self.span_tracker.get_span(type_kw.value),
            )
        if isinstance(type_value, ir.DataType):
            if isinstance(call.args[0], (ast.Tuple, ast.List)):
                raise NotSupported(
                    "Multidimensional pl.array storage requires an aggregate element type",
                    span=span,
                )
            size_expr = self.parse_expression(call.args[0])
            from pypto_pro.ir.op.memory_ops import _build_array

            return _build_array(self, size_expr, type=type_value, span=span)
        element_type = _struct_type_of(type_value)
        if element_type is None:
            element_type = type_value if isinstance(type_value, ir.Type) else None
        if not isinstance(element_type, (ir.StructType, ir.ArrayType)):
            raise InvalidType(
                f"pl.array() type must be a scalar dtype or a storable aggregate type, "
                f"got {type_value!r}",
                span=self.span_tracker.get_span(type_kw.value),
            )
        array_type = element_type
        for dim in reversed(self._parse_array_dims(call.args[0], span)):
            array_type = ir.ArrayType(array_type, dim)
        return self._declare_aggregate_array(array_type, span)

    def _parse_array_dims(self, node: ast.expr, span: ir.Span) -> list[int]:
        nodes = node.elts if isinstance(node, (ast.Tuple, ast.List)) else [node]
        dims: list[int] = []
        for dim_node in nodes:
            success, value = self.expr_evaluator.try_eval_expr(dim_node)
            if success:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise InvalidVal(
                        f"pl.array() dimensions must be positive integers, got {value!r}",
                        span=self.span_tracker.get_span(dim_node),
                    )
                dims.append(value)
                continue
            dim_expr = self.parse_expression(dim_node)
            dims.append(
                require_const_int(dim_expr, subject="pl.array() size", lower_bound=1)
            )
        if not dims:
            raise InvalidArgument("pl.array() requires at least one dimension", span=span)
        return dims

    def _declare_aggregate_array(self, array_type: ir.ArrayType, span: ir.Span) -> ir.Expr:
        """Create uninitialized storage for one declared aggregate array."""
        element_type = array_type.type
        if self._type_contains_pointer(array_type):
            raise NotSupported(
                "Arrays of pointer fields are not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        if not isinstance(element_type, (ir.StructType, ir.ArrayType)):
            raise NotSupported(
                f"Array element type {type(element_type).__name__} is not supported yet",
                span=span,
                hint="Scalar arrays keep their existing pl.array behavior.",
            )
        root = self._new_storage(array_type, span, "_array")
        return root

    @staticmethod
    def _type_contains_pointer(type_: ir.Type) -> bool:
        if isinstance(type_, ir.PtrType):
            return True
        if isinstance(type_, ir.StructType):
            return any(StructParserMixin._type_contains_pointer(field.type) for field in type_.fields)
        if isinstance(type_, ir.ArrayType):
            return StructParserMixin._type_contains_pointer(type_.type)
        return False

    def _is_struct_constructor_call(self, node: ast.expr, expected: ir.StructType) -> bool:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return False
        resolved = self.expr_evaluator.closure_vars.get(node.func.id)
        struct_type = _struct_type_of(resolved)
        return struct_type is not None and ir.structural_equal(
            struct_type, expected, enable_auto_mapping=False
        )

    def _parse_initializer(self, node: ast.expr, ty: ir.Type, subject: str) -> Any:
        """Evaluate initializer leaves in source order before writing the destination."""
        span = self.span_tracker.get_span(node)
        if isinstance(ty, ir.ScalarType):
            return self._coerce_scalar_value(self.parse_expression(node), ty, subject, span)
        if isinstance(ty, ir.ArrayType):
            if not isinstance(node, (ast.List, ast.Tuple)):
                raise NotSupported(f"{subject} must be initialized with a list or tuple literal", span=span)
            if len(node.elts) != ty.length:
                raise InvalidVal(f"{subject} expects {ty.length} elements, got {len(node.elts)}", span=span)
            return [
                self._parse_initializer(element, ty.type, f"{subject}[{index}]")
                for index, element in enumerate(node.elts)
            ]

        if not self._is_struct_constructor_call(node, ty):
            raise NotSupported(f"{subject} must be initialized with a '{ty.name}(...)' constructor", span=span)
        if node.args:
            raise NotSupported(
                f"Struct '{ty.name}' constructor accepts keyword arguments only",
                span=span,
                hint=f"Use {ty.name}(field=value, ...) or {ty.name}().",
            )
        values = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise NotSupported(f"Struct '{ty.name}' constructor does not support **kwargs", span=span)
            field_span = self.span_tracker.get_span(kw.value)
            field_type = self._resolve_struct_field(ty, kw.arg, field_span)
            field_subject = f"Struct '{ty.name}' field '{kw.arg}'"
            if kw.arg in values:
                raise InvalidVal(f"{field_subject} is initialized more than once", span=field_span)
            values[kw.arg] = self._parse_initializer(kw.value, field_type, field_subject)

        missing = [field.name for field in ty.fields if field.name not in values]
        if missing:
            raise InvalidVal(
                f"Struct '{ty.name}' constructor requires every field; missing: {', '.join(missing)}",
                span=span,
                hint="Use an empty constructor for uninitialized storage or supply every field.",
            )
        return values

    def _emit_ptr_store(self, dst: ir.Expr, value: ir.Expr, span: ir.Span) -> None:
        store = ir.create_op_call("ptr.store", [dst, value], {}, span)
        self.builder.emit(ir.AssignStmt([], store, span))

    def _emit_initializer(self, dst: ir.Expr, value: Any, span: ir.Span) -> None:
        """Store the evaluated leaves in declaration order without allocating nested objects."""
        ty = dst.type.type
        if isinstance(ty, ir.StructType):
            for field in ty.fields:
                ptr = ir.create_op_call("ptr.field", [dst], {"field": field.name}, span)
                self._emit_initializer(ptr, value[field.name], span)
        elif isinstance(ty, ir.ArrayType):
            for index, element in enumerate(value):
                offset = ir.ConstInt(index, DataType.INT64, span)
                ptr = ir.create_op_call("ptr.index", [dst, offset], {}, span)
                self._emit_initializer(ptr, element, span)
        else:
            self._emit_ptr_store(dst, value, span)

    def _emit_aggregate_copy(self, source: ir.Expr, span: ir.Span, dst: ir.Expr | None = None) -> ir.Expr:
        """Copy into a field or element, allocating a destination only for pl.copy."""
        source_type = getattr(source, "type", None)
        if not _is_reference_type(source_type):
            message = (
                "pl.copy() requires a struct or aggregate-array storage reference"
                if dst is None else "Aggregate assignment requires a storage reference on the right-hand side"
            )
            raise InvalidType(message, span=span)
        ty = source_type.type
        if dst is not None and not ir.structural_equal(ty, dst.type.type, enable_auto_mapping=False):
            raise InvalidType(f"Aggregate assignment expects type {dst.type.type}, got {ty}", span=span)
        if self._type_contains_pointer(ty):
            raise NotSupported(
                "Copying a struct or array that contains a pointer field is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        if dst is None:
            dst = self._new_storage(ty, span, "_copy")
        copy_call = ir.create_op_call("ptr.copy", [dst, source], {}, span)
        self.builder.emit(ir.AssignStmt([], copy_call, span))
        return dst

    @op_impl_ast("copy")
    def _parse_pl_copy_expr(self, call: ast.Call) -> ir.Expr:
        span = self.span_tracker.get_span(call)
        if len(call.args) != 1 or call.keywords:
            raise InvalidArgument(
                "pl.copy() requires exactly one positional aggregate argument",
                span=span,
            )
        source = self.parse_expression(call.args[0], nested=False)
        return self._emit_aggregate_copy(source, span)

    def parse_struct_constructor(
        self, call: ast.Call, struct_type: ir.StructType, span: ir.Span
    ) -> ir.Expr:
        """Lower ``Rec()`` / ``Rec(field=value, ...)`` to local storage plus stores."""
        if self._type_contains_pointer(struct_type):
            raise NotSupported(
                f"Constructing struct '{struct_type.name}' with a pointer field is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        if not call.args and not call.keywords:
            return self._new_storage(struct_type, span, "_struct")
        values = self._parse_initializer(call, struct_type, f"Struct '{struct_type.name}'")
        return self._construct_storage_struct(struct_type, values, span)

    def _lower_struct_field_read(
        self,
        base: ir.Expr,
        field_name: str,
        span: ir.Span,
    ) -> ir.Expr:
        struct_type = self._pointee_struct_type(base, span, f"read of field '{field_name}'")
        field_type = self._resolve_struct_field(struct_type, field_name, span)
        field_ptr = ir.create_op_call("ptr.field", [base], {"field": field_name}, span)
        if isinstance(field_type, ir.PtrType):
            raise NotSupported(
                f"Access to pointer field '{field_name}' of '{struct_type.name}' is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        if not isinstance(field_type, ir.ScalarType):
            return field_ptr
        return ir.create_op_call("ptr.load", [field_ptr], {}, span)

    def _store_struct_field(
        self,
        base: ir.Expr,
        field_name: str,
        value: ir.Expr,
        span: ir.Span,
    ) -> None:
        struct_type = self._pointee_struct_type(base, span, f"write of field '{field_name}'")
        field_type = self._resolve_struct_field(struct_type, field_name, span)
        if isinstance(field_type, ir.PtrType):
            raise NotSupported(
                f"Access to pointer field '{field_name}' of '{struct_type.name}' is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        field_ptr = ir.create_op_call("ptr.field", [base], {"field": field_name}, span)
        if not isinstance(field_type, ir.ScalarType):
            if isinstance(value, ir.MakeTuple):
                self._store_array_field_literal(
                    field_ptr, field_type, value, struct_type, field_name, span
                )
            elif not _is_reference_type(getattr(value, "type", None)):
                raise InvalidType(
                    f"Struct field '{field_name}' expects type {field_type}, got {value.type}",
                    span=span,
                    hint="Assign another aggregate reference or a matching list literal.",
                )
            else:
                self._emit_aggregate_copy(value, span, field_ptr)
            return
        value = self._coerce_scalar_value(
            value, field_type, f"Struct '{struct_type.name}' field '{field_name}'", span
        )
        self._emit_ptr_store(field_ptr, value, span)

    def _store_array_field_literal(
        self,
        field_ptr: ir.Expr,
        field_type: ir.Type,
        value: ir.MakeTuple,
        struct_type: ir.StructType,
        field_name: str,
        span: ir.Span,
    ) -> None:
        """Write a whole array field from a literal, element by element."""
        subject = f"Struct field '{field_name}'"
        element_type = field_type.type if isinstance(field_type, ir.ArrayType) else None
        if (
            element_type is None
            or not isinstance(element_type, ir.ScalarType)
            or len(value.elements) != field_type.length
        ):
            raise InvalidType(
                f"{subject} expects type {field_type}, got {value.type}",
                span=span,
                hint=f"Assign a storage reference of type {field_type}, or a literal with "
                f"{getattr(field_type, 'length', len(value.elements))} elements.",
            )
        elements = [
            self._coerce_scalar_value(
                element, element_type, f"Struct '{struct_type.name}' field '{field_name}'[{index}]", span
            )
            for index, element in enumerate(value.elements)
        ]
        self._emit_initializer(field_ptr, elements, span)

    def _lower_storage_subscript(
        self,
        base: ir.Expr,
        array_type: ir.ArrayType,
        slice_node: ast.expr,
        span: ir.Span,
    ) -> ir.Expr:
        index = self._parse_array_index(array_type, slice_node, span)
        element_type = array_type.type
        if isinstance(element_type, ir.PtrType):
            raise NotSupported(
                "Reading a pointer array element is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        index_call = ir.create_op_call("ptr.index", [base, index], {}, span)
        if isinstance(element_type, ir.ScalarType):
            return ir.create_op_call("ptr.load", [index_call], {}, span)
        if isinstance(element_type, (ir.StructType, ir.ArrayType)):
            return index_call
        raise NotSupported(
            f"Array element type {type(element_type).__name__} is not supported yet",
            span=span,
        )

    def _store_array_element(
        self,
        base: ir.Expr,
        array_type: ir.ArrayType,
        slice_node: ast.expr,
        value: ir.Expr,
        span: ir.Span,
    ) -> None:
        index = self._parse_array_index(array_type, slice_node, span)
        element_type = array_type.type
        if isinstance(element_type, ir.PtrType):
            raise NotSupported(
                "Writing a pointer array element is not supported yet",
                span=span,
                hint="Pointer-valued storage belongs to a separate ABI slice.",
            )
        index_call = ir.create_op_call("ptr.index", [base, index], {}, span)
        if not isinstance(element_type, ir.ScalarType):
            self._emit_aggregate_copy(value, span, index_call)
            return
        value = self._coerce_scalar_value(value, element_type, "array element", span)
        self._emit_ptr_store(index_call, value, span)

    def _check_scalar_or_array_field(self, field_name: str, elem: ir.Expr, span: ir.Span) -> None:
        """Reject a struct field value that is not a scalar or a uniform 1-D scalar array.

        A valid field is either a scalar (ScalarType) or a fixed-size array literal
        (MakeTuple of same-dtype scalars). Anything else -- a tensor/tile value, or a
        nested/multi-dimensional list -- would produce a ``fields=Unsupported``
        struct.create and later break codegen, so reject it here with a clear message.
        Nested named struct/tuple values are already rejected earlier via named_fields.
        """
        if not isinstance(elem, ir.MakeTuple):
            # Non-array field value: must be a scalar.
            if not isinstance(elem.type, ir.ScalarType):
                raise InvalidType(
                    f"struct field '{field_name}' must be a scalar or a fixed-size array; "
                    f"got a non-scalar value (e.g. tensor/tile)",
                    span=span,
                    hint="Use a scalar or a 1-D array of scalars.",
                )
            return
        # Array field literal: must be non-empty, one-dimensional, uniform scalar dtype.
        elems = elem.elements
        if not elems:
            raise InvalidVal(
                f"array field '{field_name}' is empty; a fixed-size array field "
                f"must have at least one element",
                span=span,
                hint="Provide initial values, e.g. [0, 0, 0, 0]",
            )
        for e in elems:
            if not isinstance(e.type, ir.ScalarType):
                raise InvalidType(
                    f"array field '{field_name}' has non-scalar elements; "
                    f"struct array fields must be one-dimensional with scalar elements",
                    span=span,
                    hint="Use a scalar or a 1-D array of scalars.",
                )
        first_dtype = elems[0].type.dtype
        for e in elems[1:]:
            if e.type.dtype != first_dtype:
                raise InvalidVal(
                    f"array field '{field_name}' has mixed element types; "
                    f"all elements must be the same scalar type",
                    span=span,
                    hint="Use a single dtype, e.g. [1.0, 2.5, 3.0] or [1, 2, 3]",
                )

    def _parse_struct_fields(
        self, keywords: list[ast.keyword], ctx: str, span: ir.Span
    ) -> tuple[list[str], list[ir.Expr]]:
        """Parse and validate ``field=value`` kwargs shared by struct / struct_array.

        ``ctx`` is the API name used in error messages ("pl.struct()" /
        "pl.struct_array()"). Returns (field_names, field value expressions).
        """
        field_names: list[str] = []
        elements: list[ir.Expr] = []
        for kw in keywords:
            if kw.arg is None:
                raise NotSupported(f"{ctx} does not support **kwargs", span=span)
            self._check_cpp_identifier(kw.arg, "struct field name", span)
            elem = self.parse_expression(kw.value, nested=True)
            elem_type = getattr(elem, "type", None)
            if self.named_fields(elem) or _is_struct_type(elem_type):
                raise NotSupported(
                    f"{ctx} field '{kw.arg}' is a nested named tuple/struct, which is not "
                    f"supported; struct fields must be scalars or fixed-size arrays "
                    f"(list literals like [0, 0, 0, 0])",
                    span=self.span_tracker.get_span(kw.value),
                    hint="Use a scalar or a 1-D array of scalars.",
                )
            self._check_scalar_or_array_field(kw.arg, elem, span)
            field_names.append(kw.arg)
            elements.append(elem)
        return field_names, elements

    def _make_struct_create(
        self, elements: list[ir.Expr], struct_name: str, field_names: list[str], span: ir.Span
    ) -> ir.Expr:
        """Build a legacy ``struct.create`` named tuple and register its name + fields.

        Internal cursors of tile and tensor groups are plain value tuples, not declared
        aggregate storage, so they keep the tuple-backed struct form.
        """
        call = ir.create_op_call(
            "struct.create",
            elements,
            {"name": struct_name, "fields": field_names},
            span,
        )
        return self.register_struct_type(call, struct_name, field_names)

    def _infer_call_struct(
        self, struct_name: str, keywords: list[ast.keyword], ctx: str, span: ir.Span
    ) -> tuple[ir.StructType, dict[str, Any]]:
        """Infer the nominal schema of a call-form struct from its field values.

        Every value has already been validated by :meth:`_parse_struct_fields`: a scalar
        field becomes a ``ScalarType`` and a non-empty uniform scalar list becomes an
        ``ArrayType``. Same-name schemas are scoped to this function.
        """
        field_names, elements = self._parse_struct_fields(keywords, ctx, span)
        fields: list[ir.StructField] = []
        values: dict[str, Any] = {}
        for field_name, elem in zip(field_names, elements):
            if isinstance(elem, ir.MakeTuple):
                field_type = ir.ArrayType(elem.elements[0].type, len(elem.elements))
                values[field_name] = list(elem.elements)
            else:
                field_type = elem.type
                values[field_name] = elem
            fields.append(ir.StructField(field_name, field_type))

        candidate = ir.StructType(struct_name, fields)
        declared = _struct_types.get(struct_name)
        if declared is not None and not ir.structural_equal(declared, candidate, enable_auto_mapping=False):
            raise InvalidVal(
                f"pl.struct() layout for '{struct_name}' conflicts with its @pl.struct "
                f"declaration at {declared.span}",
                span=span,
                hint="Match the declared fields or give the call-form struct another name.",
            )
        registered = self._call_struct_types.get(struct_name)
        if registered is None:
            self._call_struct_types[struct_name] = candidate
            return candidate, values
        if not ir.structural_equal(registered, candidate, enable_auto_mapping=False):
            raise InvalidVal(
                f"Conflicting definitions for struct type '{struct_name}' in one function",
                span=span,
                hint="Use one field layout per struct name in a function; declare a second name for a second layout.",
            )
        return registered, values

    def _construct_storage_struct(
        self, struct_type: ir.StructType, values: dict[str, Any], span: ir.Span
    ) -> ir.Expr:
        """Lower a fully initialized struct to local storage plus stores."""
        root = self._new_storage(struct_type, span, "_struct")
        self._emit_initializer(root, values, span)
        return root

    # Keep AST registration: keyword names are user fields, including "span" and
    # "self", so framework parameters must not be injected into those fields.
    @op_impl_ast("make_tuple")
    def _parse_pl_make_tuple_expr(self, call: ast.Call) -> ir.Expr:
        span = self.span_tracker.get_span(call)
        if call.args:
            raise InvalidArgument(
                "pl.make_tuple() does not accept positional arguments; use keyword args",
                span=span,
            )
        if not call.keywords:
            raise InvalidArgument(
                "pl.make_tuple() requires at least one keyword argument (field=value)",
                span=span,
            )
        field_names: list[str] = []
        elements: list[ir.Expr] = []
        for kw in call.keywords:
            if kw.arg is None:
                raise NotSupported("pl.make_tuple() does not support **kwargs", span=span)
            field_names.append(kw.arg)
            elements.append(self.parse_expression(kw.value, nested=True))
        return self.make_named_tuple(elements, field_names, span)

    # Keep AST registration to preserve the string-literal name check and user
    # fields such as "span", which must not collide with framework parameters.
    @op_impl_ast("struct")
    def _parse_pl_struct_expr(self, call: ast.Call) -> ir.Expr:
        span = self.span_tracker.get_span(call)
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
            raise InvalidVal(
                'pl.struct("Name", ...) requires exactly one string struct name as first argument',
                span=self.span_tracker.call_argument_span(call, 0, span),
                hint='Use pl.struct("Name", field1=val1, ...)',
            )
        struct_name = call.args[0].value
        self._check_cpp_identifier(struct_name, "struct type name", span)
        if not call.keywords:
            raise InvalidVal(
                'pl.struct("Name", ...) requires at least one keyword field',
                span=span,
            )
        struct_type, values = self._infer_call_struct(struct_name, call.keywords, "pl.struct()", span)
        return self._construct_storage_struct(struct_type, values, span)

    # Keep AST registration to check size/name literals before parsing fields;
    # user field names such as "span" must remain independent of framework parameters.
    @op_impl_ast("struct_array")
    def _parse_struct_array_expr(self, call: ast.Call) -> ir.Expr:
        """Handle ``var = pl.struct_array(N, "StructName", field1=val1, ...)``.

        Lowers to one ``local.alloc(array<StructType, N>)`` plus per-slot field
        initialization. The caller (_parse_name_assignment) emits the final let-binding.
        """
        span = self.span_tracker.get_span(call)
        if not call.args or not isinstance(call.args[0], ast.Constant):
            raise InvalidType(
                "pl.struct_array() requires an integer size as first argument",
                span=self.span_tracker.call_argument_span(call, 0, span),
                hint='Use pl.struct_array(N, "Name", field1=0, field2=0, ...)',
            )
        arr_size = call.args[0].value
        if not isinstance(arr_size, int) or arr_size < 1:
            raise InvalidType(
                f"pl.struct_array() size must be a positive integer, got {arr_size}",
                span=self.span_tracker.call_argument_span(call, 0, span),
            )
        if not (len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str)):
            raise InvalidVal(
                'pl.struct_array(N, "Name", ...) requires a string struct name as second arg',
                span=self.span_tracker.call_argument_span(call, 1, span),
            )
        struct_name = call.args[1].value
        self._check_cpp_identifier(struct_name, "struct type name", span)
        if len(call.args) > 2:
            raise InvalidArgument(
                f"pl.struct_array() accepts exactly two positional arguments "
                f"(size and name), got {len(call.args)}",
                span=span,
            )
        if not call.keywords:
            raise InvalidVal(
                'pl.struct_array(N, "Name", ...) requires at least one keyword field',
                span=span,
            )
        struct_type, values = self._infer_call_struct(
            struct_name, call.keywords, "pl.struct_array()", span
        )
        array_type = ir.ArrayType(struct_type, arr_size)
        root = self._declare_aggregate_array(array_type, span)
        self._emit_initializer(root, [values] * arr_size, span)
        return root
