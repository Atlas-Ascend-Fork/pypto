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
"""Tests for tuple literal and subscript syntax in parser."""

from pypto_pro import ir
from pypto_pro._errors import InvalidType
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest


def test_parse_empty_tuple():
    """Test parsing empty tuple literal."""

    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        _ = ()

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    # Verify function was created
    assert func is not None


def test_parse_tuple_with_two_elements():
    """Test parsing tuple with two elements."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.Tensor[[10], pl.DT_FP32], y: pl.DT_INT64):
        _ = (x, y)

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_parse_tuple_with_constants():
    """Test parsing tuple with constant values."""

    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        _ = (1, 2, 3)

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_parse_nested_tuple():
    """Test parsing nested tuples."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64):
        inner = (x, x)
        _ = (inner, x)

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_parse_singleton_tuple():
    """Test parsing single element tuple."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64):
        _ = (x,)

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_parse_nested_subscript():
    """Test parsing nested tuple subscript."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_FP32):
        inner = (x, x)
        nested = (inner, y)
        _ = nested[0]
        _ = nested[0][1]

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_static_subscript_of_let_bound_tuple_is_folded():
    """Immutable tuples retain static-element folding after let binding."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64):
        values = (x, 7)
        selected = values[1]  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    selected = next(
        stmt
        for stmt in func.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets)) and stmt.targets[0].name == "selected_0"
    )
    assert isinstance(selected.value, ir.ConstInt)


def test_struct_array_static_subscript_remains_storage_index():
    """Struct arrays use one allocation for static and dynamic access."""

    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        slots = pl.struct_array(2, "Slot", value=0)
        slot = slots[0]  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    alloc = next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.name == "local.alloc"
    )
    slot = next(
        stmt
        for stmt in func.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets)) and stmt.targets[0].name == "slot_0"
    )
    assert isinstance(slot.value, ir.Call)
    assert slot.value.name == "ptr.index"
    # ``slots`` names the allocation itself, so the static index selects from that storage.
    assert slot.value.args[0] is alloc.targets[0]


def test_named_tuple_static_field_is_folded_with_runtime_fields():
    """A static named-tuple field folds even when another field is runtime."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64):
        info = pl.make_tuple(flag=False, size=x)
        if info.flag:
            selected = (1, 2)[3]
        else:
            selected = info.size  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert all(not isinstance(stmt, ir.IfStmt) for stmt in func.body.stmts)


def test_named_tuple_with_tiles_field_is_not_a_tile_group():
    @pl.jit(auto_mutex=False)
    def func(value: pl.DT_INT64):
        info = pl.make_tuple(tiles=(value,))
        values = info[0]
        _test_result = values[0]

    program = parse_target_program(func, ir.SectionKind.Vector).program

    assert isinstance(program.get_function(func.__name__), ir.Function)


def test_variable_index_homogeneous_tuple():
    """Variable index on a homogeneous tuple generates valid IR."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_INT64, idx: pl.DT_INT64):
        my_tuple = (x, y)
        _ = my_tuple[idx]

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assert isinstance(func, ir.Function)


def test_variable_index_heterogeneous_tuple_raises():
    """Variable index on heterogeneous tuple raises an error."""
    with pytest.raises(Exception):

        @pl.jit(auto_mutex=False)
        def func(x: pl.DT_INT64, y: pl.DT_FP32, idx: pl.DT_INT64):
            my_tuple = (x, y)
            _ = my_tuple[idx]

        parse_target_program(func, ir.SectionKind.Vector)


def test_variable_index_generates_get_item_expr():
    """Variable index generates a GetItemExpr with a non-constant slice in the IR.

    The CCE codegen handles this via array pre-declaration.
    """

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_INT64, idx: pl.DT_INT64):
        my_tuple = (x, y)
        _ = my_tuple[idx]

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    body_stmts = func.body.stmts
    # Find AssignStmts whose RHS is a GetItemExpr with a dynamic (non-ConstInt) slice
    dyn_gi = []
    for s in body_stmts:
        if (
            (isinstance(s, ir.AssignStmt) and bool(s.targets))
            and isinstance(s.value, ir.GetItemExpr)
            and not isinstance(s.value.slice, ir.ConstInt)
        ):
            dyn_gi.append(s.value)
    assert len(dyn_gi) >= 1, "Expected at least one GetItemExpr with dynamic slice"


def test_constant_tuple_dynamic_index_uses_tuple_anchor_var():
    """A dynamic read uses the tuple's SSA owner as its GetItemExpr base."""

    @pl.jit(auto_mutex=False)
    def func(idx: pl.DT_INT64):
        event_ids = (3, 7)
        _ = event_ids[idx]

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    body_stmts = func.body.stmts
    tuple_assignments = [
        stmt
        for stmt in body_stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets)) and isinstance(stmt.value, ir.MakeTuple)
    ]
    assert len(tuple_assignments) == 1
    dynamic_reads = []
    for stmt in body_stmts:
        if (
            (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))
            and isinstance(stmt.value, ir.GetItemExpr)
            and not isinstance(stmt.value.slice, ir.ConstInt)
        ):
            dynamic_reads.append(stmt.value)
    assert len(dynamic_reads) == 1
    assert isinstance(dynamic_reads[0].value, ir.Var)
    assert dynamic_reads[0].value is tuple_assignments[0].targets[0]


def test_tuple_alias_dynamic_index_uses_alias_ssa_var():
    """Tuple knowledge follows an alias while IR keeps the alias as a Var."""

    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_INT64, idx: pl.DT_INT64):
        values = (x, y)
        alias = values
        selected = alias[idx]  # noqa: F841

    program = parse_target_program(func, ir.SectionKind.Vector).program
    func_ir = program.get_function(func.__name__)
    assignments = [
        stmt for stmt in func_ir.body.stmts if isinstance(stmt, ir.AssignStmt) and bool(stmt.targets)
    ]
    alias = next(stmt for stmt in assignments if stmt.targets[0].name == "alias_0")
    selected = next(stmt for stmt in assignments if stmt.targets[0].name == "selected_0")

    assert isinstance(alias.value, ir.Var)
    assert isinstance(selected.value, ir.GetItemExpr)
    assert selected.value.value is alias.targets[0]


def test_dynamic_index_keeps_tuple_anchor_through_base_expression():
    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_INT64, idx: pl.DT_INT64):
        primary = (x, y)
        fallback = (x, y)
        pair = (primary, fallback)
        selector = 0
        selected = pair[selector][idx]  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    dynamic_read = None
    for stmt in func.body.stmts:
        if (
            (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))
            and stmt.targets[0].name == "selected_0"
            and isinstance(stmt.value, ir.GetItemExpr)
        ):
            dynamic_read = stmt.value
            break
    assert isinstance(dynamic_read.value, ir.Var)


def test_nested_tuple_uses_anchor_var_for_nested_element():
    @pl.jit(auto_mutex=False)
    def func(x: pl.DT_INT64, y: pl.DT_INT64):
        outer = (x, (x, y))  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assignments = [stmt for stmt in func.body.stmts if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))]
    outer = next(stmt for stmt in assignments if stmt.targets[0].name == "outer_0")
    assert isinstance(outer.value, ir.MakeTuple)
    nested = outer.value.elements[1]
    assert isinstance(nested, ir.Var)
    anchors = [stmt for stmt in assignments if stmt.targets[0].name.startswith("_tuple_anchor_")]
    assert len(anchors) == 1
    assert anchors[0].targets[0] is nested
    assert isinstance(anchors[0].value, ir.MakeTuple)


def test_constant_tuple_index_is_direct_element():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        event_ids = (3, 7)
        selected = event_ids[1]  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    assignments = [stmt for stmt in func.body.stmts if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))]
    assert isinstance(assignments[-1].value, ir.ConstInt)
    assert assignments[-1].value.value == 7


def test_tile_factories_accept_propagated_constant_kwargs():
    """Tile factory kwargs accept parser-propagated dtype and shape constants."""

    @pl.jit(auto_mutex=True)
    def func(_jit_entry: pl.DT_INT64):
        dtype_selector = 0
        if dtype_selector == 0:
            if dtype_selector + 1 == 1:
                dtype = pl.DT_FP16
            else:
                dtype = pl.DT_BF16
        else:
            dtype = pl.DT_BF16

        shape_selector = 1
        if shape_selector == 1:
            if shape_selector * 64 == 64:
                shape = [64, 64]
            else:
                shape = [128, 128]
        else:
            shape = [128, 128]

        valid_shape_selector = 2
        if valid_shape_selector == 2:
            if valid_shape_selector * 16 == 32:
                valid_shape = [32, 64]
            else:
                valid_shape = [64, 64]
        else:
            valid_shape = [64, 64]
        tile_type = pl.TileType(shape=shape, valid_shape=valid_shape, dtype=dtype)
        tile = pl.make_tile(tile_type, addr=0)  # noqa: F841
        group = pl.make_tile_group(type=tile_type, addrs=0x2000, mutex_ids=[0, 1])  # noqa: F841

    func_program = parse_target_program(func, ir.SectionKind.Vector).program
    func = func_program.get_function(func.__name__)

    tile_assignments = [
        stmt
        for stmt in func.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets)) and isinstance(stmt.targets[0].type, ir.TileType)
    ]
    # One explicit tile plus the two slots created for the tile group.
    assert len(tile_assignments) == 3
    for tile_assignment in tile_assignments:
        tile_type = tile_assignment.targets[0].type
        assert tile_type.dtype == pl.DT_FP16
        assert all(isinstance(element, ir.ConstInt) for element in tile_type.shape)
        assert [element.value for element in tile_type.shape] == [64, 64]
        assert isinstance(tile_assignment.value, ir.Call)
        valid_shape = tile_assignment.value.args[1]
        assert isinstance(valid_shape, ir.MakeTuple)
        assert [element.value for element in valid_shape.elements] == [32, 64]


# ---------------------------------------------------------------------------
# Compile-time-only kwargs reject runtime values
# ---------------------------------------------------------------------------
# TileType shape/valid_shape and the load/store `order` axes are consumed while
# parsing, so a runtime value in them cannot be lowered at all: a scalar var
# would leak its name into the generated C++ tile declaration, which is hoisted
# above the point where that var is defined. They are resolved through the
# strict compile-time accessor rather than the permissive kwarg resolver, which
# passes runtime IR through by design.
#
# The tests below pin the *diagnostic*, not just the rejection. Routing these
# positions through the permissive resolver still rejects all four cases, but
# the error degrades to a raw TypeError / pybind cast failure from inside the
# builder, with no span and no hint.


def test_tile_type_shape_rejects_runtime_value():
    """A runtime tensor dimension is not a usable TileType shape."""
    with pytest.raises(InvalidType, match="must be a compile-time integer"):

        @pl.jit(auto_mutex=False)
        def func(x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16]):
            m = x.shape[0]
            tile_type = pl.TileType(  # noqa: F841
                shape=[m, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat
            )

        parse_target_program(func, ir.SectionKind.Vector)


def test_tile_type_valid_shape_rejects_runtime_value():
    """Same for valid_shape — pl.set_validshape() is the runtime form."""
    with pytest.raises(InvalidType, match="must be a compile-time integer"):

        @pl.jit(auto_mutex=False)
        def func(x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16]):
            m = x.shape[0]
            tile_type = pl.TileType(  # noqa: F841
                shape=[128, 128],
                valid_shape=[m, 128],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Mat,
            )

        parse_target_program(func, ir.SectionKind.Vector)


def _parse_order_kernel(kernel):
    return parse_target_program(kernel, ir.SectionKind.Vector).program


def test_order_kwarg_selects_the_tensor_axes():
    """A constant `order` reaches the builder and becomes the load's tile_dims."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0], order=[0, 2])

    assert "tile_dims=[0, 2]" in str(_parse_order_kernel(k))


def test_order_kwarg_accepts_a_kernel_local_axis_list():
    """The axes only have to be known while parsing, not spelled as a literal."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16]):
        axes = [0, 2]
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0], order=axes)

    assert "tile_dims=[0, 2]" in str(_parse_order_kernel(k))


def test_load_without_order_is_left_alone():
    """The order hook is a no-op when the call does not pass the kwarg."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0])

    ir_str = str(_parse_order_kernel(k))
    assert "block.load" in ir_str
    assert "tile_dims" not in ir_str


def test_order_kwarg_rejects_bool_axes():
    """bool subclasses int, but ``True`` is not an axis."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0], order=[True, 2])

    with pytest.raises(InvalidType, match=r"order\[0\] must be a compile-time integer"):
        _parse_order_kernel(k)


def test_order_kwarg_rejects_runtime_axis():
    """`order` selects tensor axes at parse time, so an axis may not be runtime."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16], axis: pl.DT_INT32):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0], order=[axis, 2])

    with pytest.raises(InvalidType, match=r"order\[0\] must be a compile-time integer"):
        _parse_order_kernel(k)


def test_order_kwarg_rejects_float_axes():
    """A constant `order` still has to be integral."""

    @pl.jit(auto_mutex=True)
    def k(a: pl.Tensor[[2, 128, 128], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        group = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[0, 1])
        pl.load(group.next(), a, [0, 0, 0], order=[1.5, 2])

    with pytest.raises(InvalidType, match=r"order\[0\] must be a compile-time integer"):
        _parse_order_kernel(k)
