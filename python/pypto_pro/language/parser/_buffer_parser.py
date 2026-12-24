# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tensor groups describe GM slots; tile groups contain bound tiles and an optional rotating cursor.

Mutex IDs are operands of each internal make_mutex_tile call. Runtime selection selects
the tile descriptor and its IDs together.
"""


from __future__ import annotations

import ast
from dataclasses import dataclass, field
from math import prod

from pypto.pypto_impl import ir
from pypto.pypto_impl.ir import DataType
from pypto_pro.ir._utils import (
    _const_int_value,
    _is_none,
    _to_make_tuple,
    require_const_int,
    require_const_int_list,
    require_list,
)
from pypto_pro.ir.op._op_registry import op_impl
from pypto_pro.ir.op.ptr_ops import _add_tensor_offset, make_ptr, make_tensor, tensor_shape, tensor_strides
from pypto_pro.ir.op.system_ops import MAX_MUTEX_ID
from pypto_pro.ir.op.tile_ops import TileType as _TileType
from pypto_pro.ir.op.tile_ops import _ir_reinterpret
from pypto_pro.ir.op.tile_ops import make_mutex_tile_expr as _make_mutex_tile_expr
from pypto_pro.ir.op.tile_ops import tile_slot_size as _tile_slot_size

from ..._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    OutOfRange,
    PyptoProError,
    message_of,
)
from ._tuple_type_registry import TupleTypeKind

_TILE_GROUP_TYPE_NAME = "tile_group"
_TENSOR_GROUP_TYPE_NAME = "tensor_group"


@dataclass(frozen=True)
class GroupFacts:
    """Declaration facts shared by on-chip groups and GM pipeline channels."""

    memory: ir.MemorySpace
    depth: int
    fwd_ids: tuple[int, ...] | None  # None when the keyword is absent
    bwd_ids: tuple[int, ...] | None
    span: ir.Span
    site: tuple[int, int] | None  # (lineno, col_offset) of the kernel-body statement or call parsing it


@dataclass(frozen=True)
class TileGroupFacts(GroupFacts):
    """On-chip groups also have static byte ranges for address reuse."""

    addrs: tuple[int, ...]
    slot_size: int


@dataclass(frozen=True)
class TensorGroupFacts(GroupFacts):
    """A GM channel uses runtime pointers rather than static tile addresses."""

    memory: ir.MemorySpace = field(init=False, default=ir.MemorySpace.DDR)


def _event_ids(value, subject: str) -> tuple[int, ...] | None:
    """Resolve the declaration here. The pipeline checks ID range and count."""
    if _is_none(value):
        return None
    return tuple(require_const_int_list(value, subject=subject, min_length=1))


class BufferParserMixin:
    """Lower tile and tensor group declarations to named IR tuples."""

    # --- helpers --------------------------------------------------------------

    def _transfer_auto_mutex_type(self, target: ir.Expr, source: ir.Expr) -> None:
        """Propagate AUTO provenance to a view's newly deduced type."""
        if id(source.type) in self._auto_mutex_types:
            self._auto_mutex_types[id(target.type)] = target.type

    @staticmethod
    def _normalize_mutex_ids(mutex_ids) -> tuple[tuple[int, ...], ...]:
        """Check already parsed mutex ID groups for a consistent per-slot layout."""
        for tile_mutex_ids in mutex_ids:
            if not tile_mutex_ids:
                raise InvalidVal(
                    "make_tile_group() mutex ID sequence for a tile must not be empty",
                    parser_retry=True,
                )
            if len(set(tile_mutex_ids)) != len(tile_mutex_ids):
                raise InvalidVal(
                    f"make_tile_group() mutex IDs for one tile must not contain duplicates: {tile_mutex_ids}",
                    parser_retry=True,
                )

        expected_mutex_id_count = len(mutex_ids[0])
        for tile_mutex_ids in mutex_ids[1:]:
            if len(tile_mutex_ids) != expected_mutex_id_count:
                raise InvalidArgument(
                    f"all tiles in a tile group must have the same mutex ID count: "
                    f"{expected_mutex_id_count} and {len(tile_mutex_ids)}",
                    parser_retry=True,
                )
        return mutex_ids


    def _parse_mutex_ids_and_depth(
        self,
        raw_mutex_ids,
        depth: int | None,
        span: ir.Span,
    ) -> tuple[ir.MakeTuple | None, int]:
        """Validate and lower one tile group's mutex IDs, inferring depth when omitted."""

        if not self._auto_mutex and (
            raw_mutex_ids == "auto" or isinstance(raw_mutex_ids, (list, tuple)) and raw_mutex_ids
        ):
            raise InvalidOperation(
                "Configuring mutex_ids requires @pl.jit(auto_mutex=True)",
                parser_retry=True,
            )

        if isinstance(raw_mutex_ids, str):
            if raw_mutex_ids != "auto":
                raise InvalidArgument(
                    'make_tile_group() string mutex_ids only supports "auto", '
                    f"got {raw_mutex_ids!r}",
                    parser_retry=True,
                )
            if depth is None:
                raise InvalidArgument(
                    'make_tile_group() depth is required when mutex_ids is "auto", None, or empty',
                    parser_retry=True,
                )
            auto_mutex_ids = []
            for _ in range(depth):
                placeholder = ir.Var(
                    f"__pypto_auto_mutex_id_{self._auto_mutex_placeholder_counter}",
                    ir.ScalarType(DataType.INT64),
                    span,
                )
                self._auto_mutex_placeholder_counter += 1
                auto_mutex_ids.append(_to_make_tuple([placeholder], span))
            return _to_make_tuple(auto_mutex_ids, span), depth

        if raw_mutex_ids is None or (
            isinstance(raw_mutex_ids, (list, tuple)) and not raw_mutex_ids
        ):
            if depth is None:
                raise InvalidArgument(
                    'make_tile_group() depth is required when mutex_ids is "auto", None, or empty',
                    parser_retry=True,
                )
            return None, depth

        normalized_mutex_ids = self._normalize_mutex_ids(raw_mutex_ids)
        if depth is None:
            depth = len(normalized_mutex_ids)
        elif len(normalized_mutex_ids) != depth:
            raise InvalidShape(
                f"make_tile_group() mutex_ids length {len(normalized_mutex_ids)} must equal depth {depth}",
                parser_retry=True,
            )
        return (
            _to_make_tuple(
                [_to_make_tuple(tile_mutex_ids, span) for tile_mutex_ids in normalized_mutex_ids],
                span,
            ),
            depth,
        )

    @staticmethod
    def _tile_type_slot_size(tile_type: _TileType) -> int:
        """Per-tile byte size derived from the TileType static shape and dtype.

        Same helper make_tile() uses for its byte span, so a group slot is
        exactly as wide as a standalone tile of the same TileType.
        """
        try:
            return _tile_slot_size(tile_type.shape, tile_type.dtype)
        except PyptoProError as exc:
            raise InvalidVal(f"make_tile_group() {message_of(exc)}", parser_retry=True) from exc

    def _group_op_prefix(self, value_type: ir.Type) -> str | None:
        if not isinstance(value_type, ir.TupleType):
            return None
        info = self.classify_tuple_type(value_type)
        if info.kind == TupleTypeKind.NAMED_TUPLE:
            if info.name == _TILE_GROUP_TYPE_NAME:
                return "TileGroup"
            if info.name == _TENSOR_GROUP_TYPE_NAME:
                return "TensorGroup"
        return None

    def is_tile_group_type(self, value_type: ir.Type) -> bool:
        return self._group_op_prefix(value_type) == "TileGroup"

    def is_tile_group(self, expr) -> bool:
        return isinstance(expr, ir.Expr) and self.is_tile_group_type(expr.type)

    def is_buffer_group(self, expr) -> bool:
        """Identify the group handle itself, excluding slots and tuples of groups."""
        return isinstance(expr, ir.Expr) and self._group_op_prefix(expr.type) is not None

    def _contains_group_type(self, value_type: ir.Type) -> bool:
        if self._group_op_prefix(value_type) is not None:
            return True
        return isinstance(value_type, ir.TupleType) and any(
            self._contains_group_type(element_type) for element_type in value_type.types
        )

    # --- factory --------------------------------------------------------------
    @staticmethod
    def _tensor_source_dtype(source: ir.Expr, subject: str) -> DataType:
        ty = source.type
        if isinstance(ty, ir.PtrType):
            return ty.type.dtype
        if isinstance(ty, ir.TensorType):
            view = ty.tensor_view
            if view.layout != ir.Layout.ND:
                raise InvalidType(f"{subject} must have ND layout, got {view.layout}")
            return ty.dtype
        raise InvalidType(f"{subject} must be a GM pointer or ND tensor, got {type(ty).__name__}")

    def _tensor_group_pointers(self, sources, dtype, prefix: str, span: ir.Span) -> tuple[list[ir.Expr], DataType]:
        """Normalize all sources to the pointer type used by the group."""
        pointers = []
        tensor_sequence = isinstance(sources[0].type, ir.TensorType)
        source_dtype = self._tensor_source_dtype(sources[0], "make_tensor_group ptr[0]")
        view_dtype = dtype if dtype is not None else source_dtype
        ptr_dtype = DataType.UINT8 if 0 < view_dtype.get_bit() < 8 else view_dtype
        for i, source in enumerate(sources):
            if isinstance(source.type, ir.TensorType) != tensor_sequence:
                raise InvalidType(f"make_tensor_group ptr[{i}]: cannot mix Ptr and Tensor in one sequence")
            element_dtype = self._tensor_source_dtype(source, f"make_tensor_group ptr[{i}]")
            if element_dtype != source_dtype:
                raise InvalidType(f"make_tensor_group ptr[{i}] has dtype {element_dtype}, expected {source_dtype}")
            if tensor_sequence or ptr_dtype != source_dtype:
                ptr = make_ptr(source, dtype=ptr_dtype, span=span)
                source = self.builder.let(f"{prefix}_ptr_{i}", ptr, span=span)
            pointers.append(source)
        return pointers, view_dtype

    @staticmethod
    def _tensor_group_view(ptr: ir.Expr, shape, stride, view_dtype: DataType, span: ir.Span) -> ir.Expr:
        """Infer the view dtype from the pointer unless the table uses byte storage."""
        dtype = None if ptr.type.type.dtype == view_dtype else view_dtype
        return make_tensor(ptr, shape, stride, dtype=dtype, span=span)

    @op_impl("make_tensor_group")
    def _build_make_tensor_group(
        self,
        ptr,
        shape,
        stride=None,
        dtype=None,
        *,
        depth=None,
        fwd_ids=None,
        bwd_ids=None,
        span: ir.Span,
    ) -> ir.Expr:
        is_ptr_sequence = isinstance(ptr.type, ir.TupleType)
        if _is_none(depth):
            if not is_ptr_sequence:
                raise InvalidArgument("make_tensor_group requires depth for a single base")
            depth = len(ptr.type.types)
        else:
            depth = require_const_int(depth, subject="depth", lower_bound=1)
        dtype = None if _is_none(dtype) else dtype
        shape = _to_make_tuple(shape, span)
        stride = ir.MakeTuple([], span) if _is_none(stride) else _to_make_tuple(stride, span)

        fwd_ids = _event_ids(fwd_ids, "fwd_ids")
        bwd_ids = _event_ids(bwd_ids, "bwd_ids")
        prefix = f"_tsg_{self.current_target_name}"
        if is_ptr_sequence:
            if self.classify_tuple_type(ptr.type).kind != TupleTypeKind.TUPLE:
                raise InvalidType("make_tensor_group ptr must be a pointer, ND tensor, list or tuple")
            sources = require_list(ptr, subject="make_tensor_group ptr", min_length=1)
            if depth != len(sources):
                raise InvalidShape(f"make_tensor_group ptr length {len(sources)} must equal depth {depth}")
        else:
            sources = [ptr]

        pointers, view_dtype = self._tensor_group_pointers(sources, dtype, prefix, span)
        tensor_base = self._tensor_group_view(pointers[0], shape, stride, view_dtype, span)
        if not is_ptr_sequence and depth > 1:
            extent = self._tensor_group_extent(shape.elements, stride.elements)
            if isinstance(extent, ir.Expr):
                extent = self.builder.let(f"{prefix}_extent", extent, span=span)
            base = pointers[0]
            for i in range(1, depth):
                address = _add_tensor_offset(base, i * extent, view_dtype, span)
                pointers.append(self.builder.let(f"{prefix}_ptr_{i}", address, span=span))

        tensor_ptrs = self.builder.let(f"{prefix}_tensor_ptrs", ir.MakeTuple(pointers, span), span=span)
        elements = [self.builder.let(f"{prefix}_tensor_base", tensor_base, span=span), tensor_ptrs]
        fields = ["tensor_base", "tensor_ptrs"]
        if depth > 1:
            elements.append(self._make_group_cursor(prefix, "_TensorGroupCursor", depth, span))
            fields.append("cursor")
        result = self.make_named_tuple(elements, fields, span, name=_TENSOR_GROUP_TYPE_NAME)
        self.tensor_group_meta[result] = depth
        # Unmarked GM groups keep their ordinary view semantics, including
        # declarations inside loops. Only pipeline channels need provenance.
        if self.auto_pipeline_enabled and (fwd_ids is not None or bwd_ids is not None):
            self.parse_facts.buffer_decls[result] = TensorGroupFacts(
                depth=depth,
                fwd_ids=fwd_ids,
                bwd_ids=bwd_ids,
                span=span,
                site=self._access_site,
            )
        return result

    @op_impl("make_tile_group")
    def _build_make_tile_group(
        self,
        *,
        type,
        addrs,
        mutex_ids=None,
        depth=None,
        bwd_ids=None,
        fwd_ids=None,
        span: ir.Span,
    ) -> ir.Expr:
        tile_type = type
        group_target = (
            ir.SectionKind.Vector
            if tile_type.target_memory == ir.MemorySpace.Vec
            else ir.SectionKind.Cube
        )
        parse_mutex_ids = group_target == self.target or self.include_all_sections
        if _is_none(mutex_ids):
            mutex_ids = None
        elif not isinstance(mutex_ids, str):
            check_bounds = parse_mutex_ids and self._auto_mutex
            mutex_id_groups = []
            rows = require_list(mutex_ids, subject="mutex_ids")
            for index, row in enumerate(rows):
                subject = f"mutex_ids[{index}]"
                if isinstance(row.type, ir.TupleType):
                    ids = require_const_int_list(
                        row, subject=subject, lower_bound=0 if check_bounds else None,
                        upper_bound=MAX_MUTEX_ID if check_bounds else None,
                    )
                else:
                    ids = (require_const_int(
                        row, subject=subject, lower_bound=0 if check_bounds else None,
                        upper_bound=MAX_MUTEX_ID if check_bounds else None,
                    ),)
                mutex_id_groups.append(tuple(ids))
            mutex_ids = tuple(mutex_id_groups)
        depth = None if _is_none(depth) else require_const_int(
            depth, subject="depth", lower_bound=1,
        )

        # Both sections need mutex IDs when they share one program.
        if parse_mutex_ids:
            mutex_id_irs, depth = self._parse_mutex_ids_and_depth(
                mutex_ids,
                depth,
                span,
            )
        else:
            mutex_id_irs = None
            if depth is not None:
                if isinstance(mutex_ids, (list, tuple)) and mutex_ids and len(mutex_ids) != depth:
                    raise InvalidShape(
                        f"make_tile_group() mutex_ids length {len(mutex_ids)} must equal depth {depth}",
                        parser_retry=True,
                    )
            elif isinstance(mutex_ids, (list, tuple)) and mutex_ids:
                depth = len(mutex_ids)
            else:
                raise InvalidArgument(
                    'make_tile_group() depth is required when mutex_ids is "auto", None, or empty',
                    parser_retry=True,
                )

        slot_size = self._tile_type_slot_size(tile_type)
        # addrs: a single base address -> contiguous tiles (base + i*slot_size);
        # a list -> one explicit address per tile (non-contiguous).
        try:
            if isinstance(addrs.type, ir.TupleType):
                addrs = require_const_int_list(
                    addrs, subject="addrs", lower_bound=0, min_length=1,
                )
            else:
                addrs = require_const_int(
                    addrs, subject="addrs", lower_bound=0,
                )
        except InvalidType as error:
            error.hint = (
                "addrs is fixed while parsing; pass a literal, or a variable bound to "
                "literals/constants — not a runtime value such as a tensor shape or loop index"
            )
            raise
        if isinstance(addrs, list):
            tile_addrs = list(addrs)
            if len(tile_addrs) != depth:
                raise InvalidShape(
                    f"make_tile_group() addrs length {len(tile_addrs)} must equal "
                    f"depth/len(mutex_ids) {depth}",
                    parser_retry=True,
                )
        else:
            tile_addrs = [addrs + i * slot_size for i in range(depth)]

        # fwd_ids/bwd_ids take no part in the IR; they are resolved into the
        # TileGroupFacts below, which the automatic pipeline transform reads.
        fwd_ids = _event_ids(fwd_ids, "fwd_ids")
        bwd_ids = _event_ids(bwd_ids, "bwd_ids")
        result = self._build_tile_group_ir(
            tile_type,
            tile_addrs,
            depth,
            mutex_id_irs,
            slot_size,
            span,
        )
        self.parse_facts.buffer_decls[result] = TileGroupFacts(
            memory=tile_type.target_memory,
            depth=depth,
            addrs=tuple(tile_addrs),
            slot_size=slot_size,
            fwd_ids=fwd_ids,
            bwd_ids=bwd_ids,
            span=span,
            site=self._access_site,
        )
        return result


    def _build_tile_group_ir(
        self, tile_type, tile_addrs, depth, mutex_id_irs, slot_size, span: ir.Span
    ) -> ir.Expr:
        """Build bound tile elements and preserve the existing rotating cursor."""
        var_name = self.current_target_name
        tile_vars = []
        for i, addr in enumerate(tile_addrs):
            ids = mutex_id_irs.elements[i] if mutex_id_irs is not None else ()
            tile = _make_mutex_tile_expr(
                shape=tile_type.shape, dtype=tile_type.dtype,
                target_memory=tile_type.target_memory, layout=tile_type.layout,
                fractal=tile_type.fractal, pad=tile_type.pad, compact=tile_type.compact,
                valid_shape=tile_type.valid_shape, strides=tile_type.strides, addr=addr, size=slot_size,
                mutex_ids=ids, span=span,
            )
            self._record_tile_high_water(tile)
            # TileGroup declarations are the only source of AUTO placeholders.
            if mutex_id_irs is not None and isinstance(ids.elements[0], ir.Var):
                self._auto_mutex_types[id(tile.type)] = tile.type
            value = self.builder.let(f"_tg_{var_name}_tiles_{i}", tile, span=span)
            tile_vars.append(value)
        tiles = ir.MakeTuple(tile_vars, span)
        tiles_var = self.builder.let(f"_tg_{var_name}_tiles", tiles, span=span)
        elements, fields = [tiles_var], ["tiles"]
        if depth > 1:
            elements.append(self._make_group_cursor(f"_tg_{var_name}", "_TileGroupCursor", depth, span))
            fields.append("cursor")
        result = self.make_named_tuple(elements, fields, span, name=_TILE_GROUP_TYPE_NAME)
        self.tile_group_meta[result] = (depth, mutex_id_irs, tile_type.target_memory)
        return result

    def _cursor_fields(self) -> tuple[str, ...]:
        """Keep independent section positions in a single cursor on unified cores."""
        return ("cube", "vector") if self.include_all_sections else ("cursor",)

    def _make_group_cursor(self, prefix: str, struct_name: str, depth: int, span: ir.Span) -> ir.Expr:
        fields = list(self._cursor_fields())
        initial = [ir.ConstInt(depth - 1, DataType.INT64, span) for _ in fields]
        cursor = self._make_struct_create(initial, struct_name, fields, span)
        return self.builder.let(f"{prefix}_cursor", cursor, span=span)

    def _active_cursor_fields(self) -> tuple[str, ...]:
        # Code outside a section runs in both programs on split cores. Mirror that
        # advance on unified cores, retaining Cube as the result for a shared read.
        if not self.include_all_sections or self._current_section_kind is None:
            return self._cursor_fields()
        return ("vector",) if self._current_section_kind == ir.SectionKind.Vector else ("cube",)

    def _build_reinterpreted_group(self, group, kwargs: dict, span: ir.Span) -> ir.Expr:
        """Create independent descriptors while retaining the source cursor."""
        depth, mutex_ids, memory = self._tile_group_meta(group)
        tiles = self.lower_attr_access(group, "tiles", span)
        values = []
        for i in range(depth):
            source = ir.GetItemExpr(tiles, ir.ConstInt(i, DataType.INT64, span), span)
            call = _ir_reinterpret(source, **kwargs, span=span)
            self._transfer_auto_mutex_type(call, source)
            value = self.builder.let(f"_tg_{self.current_target_name}_tiles_{i}", call, span=span)
            values.append(value)
        tiles = ir.MakeTuple(values, span)
        tiles_var = self.builder.let(f"_tg_{self.current_target_name}_tiles", tiles, span=span)
        elements, fields = [tiles_var], ["tiles"]
        if depth > 1:
            elements.append(self.lower_attr_access(group, "cursor", span))
            fields.append("cursor")
        result = self.make_named_tuple(elements, fields, span, name=_TILE_GROUP_TYPE_NAME)
        self.tile_group_meta[result] = (depth, mutex_ids, memory)
        self._bind_buffer_ref(result, group, None)
        return result

    def _emit_cursor_advance(self, cursor_struct: ir.Expr, field: str, span: ir.Span) -> None:
        cursor = self.lower_attr_access(cursor_struct, field, span)
        new_val = cursor + ir.ConstInt(1, DataType.INT64, span)
        update = ir.create_op_call("struct.set", [cursor_struct, new_val], {"field": field}, span)
        self.builder.emit(ir.AssignStmt([], update, span))

    def _tile_group_meta(self, group_var) -> tuple:
        meta = self.tile_group_meta.get(group_var)
        if meta is None:
            raise InvalidType(
                "tile group handle has no group metadata; it must come directly from pl.make_tile_group()",
                parser_retry=True,
            )
        return meta

    def _group_depth(self, group_var: ir.Expr, *, is_tile_group: bool, span: ir.Span) -> int:
        if is_tile_group:
            return self._tile_group_meta(group_var)[0]
        depth = self.tensor_group_meta.get(group_var)
        if depth is None:
            raise InvalidType("Tensor group handle has no declaration metadata", span=span)
        return depth

    @op_impl("TensorGroup.next")
    @op_impl("TileGroup.next")
    def _build_group_next(self, group: ir.Expr, /, *, span: ir.Span) -> ir.Expr:
        return self._lower_group_accessor(group, "next", span)

    @op_impl("TensorGroup.current")
    @op_impl("TileGroup.current")
    def _build_group_current(self, group: ir.Expr, /, *, span: ir.Span) -> ir.Expr:
        return self._lower_group_accessor(group, "current", span)

    @op_impl("TensorGroup.previous")
    @op_impl("TileGroup.previous")
    def _build_group_previous(self, group: ir.Expr, /, *, span: ir.Span) -> ir.Expr:
        return self._lower_group_accessor(group, "previous", span)

    def _lower_group_accessor(self, group_var, method_name: str, span: ir.Span):
        tiles = self.lower_attr_access(group_var, "tiles", span)
        depth = self._group_depth(group_var, is_tile_group=tiles is not None, span=span)
        if depth == 1:
            index = ir.ConstInt(0, DataType.INT64, span)
        else:
            cursor_struct = self.lower_attr_access(group_var, "cursor", span)
            fields = self._active_cursor_fields()
            if method_name == "next":
                for field in fields:
                    self._emit_cursor_advance(cursor_struct, field, span)
            cursor = self.lower_attr_access(cursor_struct, fields[0], span)
            if method_name == "previous":
                cursor = cursor + ir.ConstInt(depth - 1, DataType.INT64, span)
            index = cursor % ir.ConstInt(depth, DataType.INT64, span)
        return self._select_group_slot(group_var, tiles, index, span)

    def lower_group_subscript(self, group_var, slice_node: ast.expr, span: ir.Span) -> ir.Expr:
        """Select by the explicit index without advancing or wrapping it."""
        tiles = self.lower_attr_access(group_var, "tiles", span)
        index = self._reject_non_index_subscript(slice_node, "tile" if tiles is not None else "tensor")
        if tiles is not None:
            depth = self._group_depth(group_var, is_tile_group=True, span=span)
            if isinstance(index, ir.ConstInt) and not 0 <= index.value < depth:
                raise OutOfRange(
                    f"tile group index {index.value} is out of range for a "
                    f"{depth}-tile group",
                    hint=f"Valid indices are in [0, {depth})",
                    parser_retry=True,
                )
        return self._select_group_slot(group_var, tiles, index, span)

    def _select_group_slot(self, group, tiles, index: ir.Expr, span: ir.Span) -> ir.Expr:
        const_index = _const_int_value(index)
        if const_index is None:
            # Capture the index before another access can change the cursor.
            index = self.builder.let(f"_bufidx_{self._tuple_idx_counter}", index, span=span)
            self._tuple_idx_counter += 1
        else:
            index = ir.ConstInt(const_index, DataType.INT64, span)

        if tiles is not None:
            tile = ir.GetItemExpr(tiles, index, span)
            self._bind_buffer_ref(tile, group, const_index)
            return tile

        # Slot zero reuses the base view, including all depth-one accesses.
        # Both paths must preserve the group when the view flows into a load/store.
        tensor_base = self.lower_attr_access(group, "tensor_base", span)
        if const_index == 0:
            tensor = tensor_base
        else:
            tensor_ptrs = self.lower_attr_access(group, "tensor_ptrs", span)
            ty = tensor_base.type
            strides = tensor_strides(tensor_base, span)
            shape = tensor_shape(tensor_base, span)
            ptr = ir.GetItemExpr(tensor_ptrs, index, span)
            tensor = self._tensor_group_view(ptr, shape, strides, ty.dtype, span)

        self._bind_buffer_ref(tensor, group, const_index)
        return tensor

    @staticmethod
    def _tensor_group_extent(shape, strides) -> int | ir.Expr:
        """Distance in logical elements between consecutive tensor starts."""
        def offset_operand(value: ir.Expr) -> int | ir.Expr:
            """Use Python integers for constants so static offsets fold during parsing."""
            constant = _const_int_value(value)
            return value if constant is None else constant

        dims = [offset_operand(dim) for dim in shape]
        if strides:
            axis_offsets = ((dim - 1) * offset_operand(step) for dim, step in zip(dims, strides))
            return sum(axis_offsets, 1)
        return prod(dims)

    def _reject_non_index_subscript(self, slice_node: ast.expr, group_kind: str) -> ir.Expr:
        """Parse and validate one integer group index."""
        index_expr = self.parse_expression(slice_node)
        index_type = getattr(index_expr, "type", None)
        if not (isinstance(index_type, ir.ScalarType) and index_type.dtype.is_int()):
            actual_type = index_type if index_type is not None else type(index_expr).__name__
            raise InvalidType(
                f"{group_kind} group index must be an integer scalar, but got {actual_type}",
                hint="Use an integer scalar expression, for example g[0] or g[i]",
                parser_retry=True,
            )
        return index_expr
