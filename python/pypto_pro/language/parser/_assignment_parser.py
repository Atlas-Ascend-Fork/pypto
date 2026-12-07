# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Assignment parsing helpers for ASTParser."""

from __future__ import annotations

import ast

from pypto.pypto_impl import ir
from pypto.pypto_impl.ir import DataType

from ..._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
    OutOfRange,
    current_span,
)
from ._tuple_type_registry import TupleTypeKind


class _InlineReturnAssign(ast.Assign):
    """Parser-private assignment standing for one inline helper return.

    The inline-return lowerer creates it and marks the synthetic fall-through
    return through the instance's ``fallback`` attribute.
    """


class AssignmentParserMixin:
    """Mixin containing assignment parsing methods for ``ASTParser``."""

    def parse_annotated_assignment(self, stmt: ast.AnnAssign) -> None:
        """Parse annotated assignment: var: type = value.

        Args:
            stmt: AnnAssign AST node
        """
        if not isinstance(stmt.target, ast.Name):
            raise NotSupported(
                "Only simple variable assignments supported",
                hint="Use a simple variable name for assignment targets",
            )

        var_name = stmt.target.id
        span = self.span_tracker.get_span(stmt)

        # Parse value expression
        if stmt.value is None:
            raise InvalidArgument(
                "Annotated assignment with no value is not supported",
                hint="Provide a value for the assignment",
                parser_retry=True,
            )
        value_expr = self.parse_expression(stmt.value, nested=False)

        # Use annotation type as override when it carries memref info
        annotation_type = self.type_resolver.resolve_type_if_memref(stmt.annotation)
        var = self.builder.let(var_name, value_expr, var_type=annotation_type, span=span)
        self._mark_make_tuple_anchor(value_expr)
        self._transfer_tile_group_metadata(var, value_expr)
        self._register_ref_binding(var, value_expr, span)

        # Register in scope
        self.scope_manager.define_var(var_name, var, span=span)
        self._update_var_envs(var, value_expr)

    def parse_assignment(self, stmt: ast.Assign) -> None:
        """Parse regular assignment: var = value or tuple unpacking.

        Args:
            stmt: Assign AST node
        """
        if len(stmt.targets) != 1:
            raise NotSupported(
                f"Unsupported assignment: {ast.unparse(stmt)}",
                hint="Use simple variable assignments or tuple unpacking",
            )

        target = stmt.targets[0]
        span = self.span_tracker.get_span(stmt)

        if isinstance(target, ast.Tuple):
            self._parse_tuple_unpacking(target, stmt)
            return

        if isinstance(target, ast.Name):
            self._parse_name_assignment(target.id, stmt)
            return

        if isinstance(target, ast.Attribute):
            self._parse_struct_field_assignment(target, stmt, span)
            return

        if isinstance(target, ast.Subscript):
            self._parse_subscript_assignment(target, stmt, span)
            return

        raise NotSupported(
            f"Unsupported assignment target: {ast.unparse(stmt)}",
            hint="Only `var = ...`, `a.field = ...` (struct), `tensor[i] = ...`, "
            "or tuple unpacking are supported",
        )

    def _parse_tuple_unpacking(self, target: ast.Tuple, stmt: ast.Assign) -> None:
        span = self.span_tracker.get_span(stmt)
        value_expr = self.parse_expression(stmt.value, nested=False)
        if not isinstance(value_expr, ir.Expr) or not isinstance(value_expr.type, ir.TupleType):
            raise InvalidType(
                f"Cannot unpack non-tuple value: {ast.unparse(stmt.value)}",
                parser_retry=True,
            )
        expected = len(value_expr.type.types)
        actual = len(target.elts)
        if actual != expected:
            raise InvalidShape(
                f"Cannot unpack tuple with {expected} items into {actual} targets",
                parser_retry=True,
            )
        tuple_var = self.builder.let(f"_tuple_tmp_{self._tuple_idx_counter}", value_expr, span=span)
        self._transfer_tile_group_metadata(tuple_var, value_expr)
        self._mark_make_tuple_anchor(value_expr)
        self._tuple_idx_counter += 1
        for i, elt in enumerate(target.elts):
            if not isinstance(elt, ast.Name):
                raise InvalidType(
                    f"Tuple unpacking target must be a variable name, got {ast.unparse(elt)}",
                    hint="Use simple variable names in tuple unpacking: a, b, c = func()",
                )
            if elt.id == "_":
                continue
            item_expr = ir.GetItemExpr(
                tuple_var,
                ir.ConstInt(i, DataType.INT64, ir.Span.unknown()),
                span,
            )
            self._reject_tuple_held_reference(item_expr, span)
            self._transfer_tile_group_metadata(item_expr, tuple_var)
            var = self.builder.let(elt.id, item_expr, span=span)
            const_item = value_expr.elements[i] if isinstance(value_expr, ir.MakeTuple) else item_expr
            self._transfer_tile_group_metadata(var, const_item)
            self._update_var_envs(var, const_item)
            self.scope_manager.define_var(elt.id, var, span=span)

    def _parse_name_assignment(self, var_name: str, stmt: ast.Assign) -> None:
        span = self.span_tracker.get_span(stmt)
        self.current_target_name = var_name
        value_expr = self.parse_expression(stmt.value, nested=False)
        # A synthetic helper-return assignment is the single place its value is
        # parsed; an aggregate return is copied by value instead of bound here.
        if isinstance(stmt, _InlineReturnAssign) and self._lower_inline_return(value_expr, stmt, span):
            return
        if value_expr is None:
            raise InvalidOperation(
                f"Cannot assign void function result to '{var_name}'",
                hint="Functions used as expressions must return a value",
                parser_retry=True,
            )
        from ...ir.op.dist_ops import _BufferChannelCreate, _ChannelCreate
        from ..distribute import BufferChannel, Channel

        if isinstance(value_expr, _ChannelCreate):
            # pld.channel defers the binding until the target name is known: emit the
            # token assignment here, then bind the Python name to the parse-time handle.
            token = self.builder.let(var_name, value_expr.call, span=span)
            self.scope_manager.define_var(
                var_name,
                Channel(value_expr.window, value_expr.ub_addr, token),
                span=span,
            )
            return
        if isinstance(value_expr, _BufferChannelCreate):
            # Same deferral for pld.buffer_channel: bind the derived token, keep the
            # base channel handle for token-level queries.
            token = self.builder.let(var_name, value_expr.call, span=span)
            self.scope_manager.define_var(
                var_name,
                BufferChannel(value_expr.base, value_expr.buf_addr, value_expr.buf_bytes, token),
                span=span,
            )
            return
        if isinstance(value_expr, ir.Expr):
            var = self.builder.let(var_name, value_expr, span=span)
            self._mark_make_tuple_anchor(value_expr)
            self._transfer_tile_group_metadata(var, value_expr)
            self._register_ref_binding(var, value_expr, span)
            self.scope_manager.define_var(var_name, var, span=span)
            self._update_var_envs(var, value_expr)
        else:
            self.scope_manager.define_var(var_name, value_expr, span=span)

    def _is_array_field(self, field_type: ir.Type) -> bool:
        """True when *field_type* is a 1-D array field (plain nested TupleType)."""
        return (
            isinstance(field_type, ir.TupleType)
            and self.classify_tuple_type(field_type).kind == TupleTypeKind.TUPLE
        )

    def _is_struct_value(self, expr) -> bool:
        """True when *expr* is a mutable ``pl.struct`` / struct_array slot."""
        return (
            isinstance(getattr(expr, "type", None), ir.TupleType)
            and self.classify_tuple_type(expr.type).kind == TupleTypeKind.STRUCT
        )

    def _parse_struct_field_assignment(self, target: ast.Attribute, stmt: ast.Assign, span: ir.Span) -> None:
        """Lower ``base.field = rhs`` to ``AssignStmt([], struct.set(base, rhs, field=...))``.

        The field name (not an index) is carried on the call, mirroring struct.create's
        ``fields``; codegen emits ``base.field = rhs;``. This keeps the write off the
        AssignStmt left-value, which is restricted to plain Vars.
        """
        base = self.parse_expression(target.value)
        field_name = target.attr
        if self._is_logical_reference_type(getattr(base, "type", None)):
            self._store_struct_field(base, field_name, stmt, span)
            return
        if not self._is_struct_value(base):
            raise InvalidOperation(
                f"Cannot assign field '{field_name}': the target is not a struct",
                hint="Field assignment is only supported on pl.struct() or pl.struct_array() elements, "
                "e.g. s.field = v or arr[i].field = v.",
                parser_retry=True,
            )
        fields = self.named_fields(base)
        if field_name not in fields:
            raise InvalidVal(
                f"Struct has no field '{field_name}'",
                parser_retry=True,
            )
        value_expr = self.parse_expression(stmt.value)
        if not isinstance(value_expr, ir.Expr):
            raise InvalidVal(
                f"Right-hand side of '{ast.unparse(target)}' must be an IR expression",
                parser_retry=True,
            )
        field_idx = fields.index(field_name)
        field_type = base.type.types[field_idx]
        self._check_scalar_or_array_field(field_name, value_expr, span)
        if not ir.structural_equal(field_type, value_expr.type, enable_auto_mapping=False):
            raise InvalidType(
                f"Struct field '{field_name}' expects type {field_type}, got {value_expr.type}",
                hint="Assign a value whose type matches the field.",
            )
        if self._is_array_field(field_type):
            for j, elem in enumerate(value_expr.elements):
                idx_const = ir.ConstInt(j, DataType.INT64, span)
                call = ir.create_op_call(
                    "struct.set", [base, idx_const, elem],
                    {"field": field_name}, span,
                )
                self.builder.emit(ir.AssignStmt([], call, span))
            return
        call = ir.create_op_call("struct.set", [base, value_expr], {"field": field_name}, span)
        self.builder.emit(ir.AssignStmt([], call, span))

    def _parse_subscript_assignment(self, target: ast.Subscript, stmt: ast.Assign, span: ir.Span) -> None:
        value_expr = self.parse_expression(stmt.value)
        if not isinstance(value_expr, ir.Expr):
            raise InvalidType(
                "Right-hand side of subscript assignment must be an IR expression",
                parser_retry=True,
            )
        # Struct (or struct_array element) array-field element write:
        # base.field[idx] = val, e.g. s.arr[i] = v or a[i].b[j] = v.
        if isinstance(target.value, ast.Attribute):
            base = self.parse_expression(target.value.value)
            if (
                isinstance(getattr(base, "type", None), ir.PtrType)
                and isinstance(base.type.type, ir.StructType)
            ):
                field_name = target.value.attr
                field_type = self._resolve_struct_field(base.type.type, field_name, span)
                if not isinstance(field_type, ir.ArrayType):
                    raise InvalidOperation(
                        f"Cannot subscript struct field '{field_name}': field is not an array",
                        hint="Only array fields (e.g. field=[0, 0, 0, 0]) support element assignment",
                        parser_retry=True,
                    )
            field_name = target.value.attr
            fields = self.named_fields(base)
            if fields:
                if not self._is_struct_value(base):
                    raise InvalidOperation(
                        f"Cannot assign field '{field_name}': the target is not a struct",
                        hint="Field assignment is only supported on pl.struct() or pl.struct_array() elements, "
                        "e.g. s.field = v or arr[i].field = v.",
                        parser_retry=True,
                    )
                if field_name not in fields:
                    raise InvalidVal(
                        f"Struct has no field '{field_name}'",
                        parser_retry=True,
                    )
                field_type = base.type.types[fields.index(field_name)]
                # An array field is a plain nested TupleType. A nested named tuple or
                # struct has a TupleTypeInfo entry and is not subscript-writable.
                if not self._is_array_field(field_type):
                    raise InvalidOperation(
                        f"Cannot subscript struct field '{field_name}': field is not an array",
                        hint="Only array fields (e.g. field=[0, 0, 0, 0]) support element assignment",
                        parser_retry=True,
                    )
                # Single scalar index only; mirror the read path's tuple-subscript rules.
                if isinstance(target.slice, ast.Tuple):
                    raise InvalidShape(
                        "Multi-dimensional subscript is not supported for struct array fields",
                        hint="Use a scalar index like s.arr[0]",
                    )
                index_expr = self.parse_expression(target.slice)
                if isinstance(index_expr, ir.ConstInt) and not (
                    0 <= index_expr.value < len(field_type.types)
                ):
                    raise OutOfRange(
                        f"Array field '{field_name}' index {index_expr.value} out of bounds "
                        f"for {len(field_type.types)} elements",
                    )
                elem_type = field_type.types[0]
                if not ir.structural_equal(elem_type, value_expr.type, enable_auto_mapping=False):
                    raise InvalidType(
                        f"Struct field '{field_name}' expects type {elem_type}, got {value_expr.type}",
                        hint="Assign a value whose type matches the field.",
                    )
                call = ir.create_op_call(
                    "struct.set", [base, index_expr, value_expr], {"field": field_name}, span,
                )
                self.builder.emit(ir.AssignStmt([], call, span))
                return

        container_expr = self.parse_expression(target.value)
        container_type = container_expr.type

        # Declared aggregate array storage: scalar elements use ptr.store; a
        # struct/aggregate element assignment is a copy (handled later).
        if isinstance(container_type, ir.PtrType) and isinstance(container_type.type, ir.ArrayType):
            self._store_array_element(
                container_expr, container_type.type, target.slice, value_expr, span
            )
            return

        # Fixed-length array write: datas[i] = value lowers to array.store. The
        # store is C-like: a literal is converted to the element dtype, and any
        # other scalar is cast by codegen (the pl.setval contract).
        if isinstance(container_type, ir.ArrayType):
            element_type = container_type.type
            if not isinstance(element_type, ir.ScalarType):
                raise InvalidType(
                    f"Array element store supports scalar elements, got {element_type}",
                    span=span,
                    parser_retry=True,
                )
            index_expr = self._parse_array_index(container_type, target.slice, span)
            if not isinstance(value_expr.type, ir.ScalarType):
                raise InvalidType(
                    f"Array element store expects a scalar value, got {value_expr.type}",
                    span=span,
                    hint="Assign a scalar, e.g. datas[0] = 7",
                    parser_retry=True,
                )
            if isinstance(value_expr, (ir.ConstInt, ir.ConstFloat, ir.ConstBool)):
                literal = self._const_scalar_value(value_expr)
                if literal is not None:
                    with current_span(span):
                        value_expr = self._make_scalar_constant(literal, element_type.dtype, span)
            store_call = ir.create_op_call("array.store", [container_expr, index_expr, value_expr], {}, span)
            self.builder.emit(ir.AssignStmt([], store_call, span))
            return

        if not isinstance(container_type, (ir.TileType, ir.TensorType)):
            raise InvalidType(
                f"Subscript assignment requires Tile or Tensor, got {type(container_type).__name__}",
                hint="Only Tile and Tensor support element assignment via A[i] = v",
                parser_retry=True,
            )
        index_expr = self._parse_scalar_subscript_index(container_expr, target.slice, span)
        from pypto_pro.ir.op.block_ops import _ir_setval
        setval_call = _ir_setval(container_expr, index_expr, value_expr, span=span)
        self.builder.emit(ir.AssignStmt([], setval_call, span))
        self._record_op_access("setval", [(0, None, container_expr)], (), span)
