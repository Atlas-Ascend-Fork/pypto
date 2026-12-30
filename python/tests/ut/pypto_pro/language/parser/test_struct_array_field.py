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
"""Unit tests for array field support in pl.struct and pl.struct_array."""

from __future__ import annotations

from pypto_pro import ir
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program

from pypto.pypto_impl.ir import DataType


def _parse(kernel):
    kernel_program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return kernel_program.get_function(kernel.__name__)


def _struct_alloc(func):
    return next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.targets and stmt.targets[0].name.startswith("_struct_")
    )


def _struct_schema(func):
    allocated = _struct_alloc(func)
    assert isinstance(allocated.targets[0].type, ir.PtrType)
    struct_type = allocated.targets[0].type.type
    assert isinstance(struct_type, ir.StructType)
    return struct_type


def _op_name(expr):
    return expr.name if isinstance(expr, ir.Call) else None


def _assign_stmt(func, name):
    return next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.targets and stmt.targets[0].name.startswith(name)
    )


def _resolve(func, expr):
    if isinstance(expr, ir.Var):
        return _assign_stmt(func, expr.name).value
    return expr


def test_struct_array_field_lowers_to_nested_tuple():
    """A list-valued field in pl.struct becomes an ArrayType field of a StructType."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", x=0, arr=[0, 0, 0, 0])
        val: pl.DT_INT64 = s.arr[0]
        _test_result = val

    struct_type = _struct_schema(_parse(kernel))
    assert [field.name for field in struct_type.fields] == ["x", "arr"]
    assert isinstance(struct_type.fields[0].type, ir.ScalarType)
    assert isinstance(struct_type.fields[1].type, ir.ArrayType)
    assert struct_type.fields[1].type.length == 4


def test_struct_array_field_read_produces_ptr_chain():
    """s.arr[idx] lowers to ptr.load(ptr.index(ptr.field(s, ...), idx))."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", x=0, arr=[0, 0, 0, 0])
        val: pl.DT_INT64 = s.arr[2]
        _test_result = val

    func = _parse(kernel)
    result = _assign_stmt(func, "val_0")
    assert _op_name(result.value) == "ptr.load"
    index = result.value.args[0]
    assert _op_name(index) == "ptr.index"
    field = _resolve(func, index.args[0])
    assert _op_name(field) == "ptr.field"
    assert field.kwargs["field"] == "arr"


def test_struct_array_field_dynamic_whole_assign_expands():
    """A dynamic list anchored as a Var still expands into element stores."""

    @pl.jit(auto_mutex=False)
    def kernel(index: pl.DT_INT64):
        s = pl.struct("S", arr=[0, 0])
        s.arr = [index, index + 1]
        _test_result = s.arr[0]

    func = _parse(kernel)
    field_stores = [
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and not stmt.targets
        and "field=arr" in str(stmt.value)
    ]
    assert len(field_stores) == 4


def test_struct_mixed_scalar_and_array_fields():
    """pl.struct with both scalar and array fields."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", n=0, offsets=[0, 0, 0], scale=0.0)
        val: pl.DT_INT64 = s.offsets[1]
        _test_result = val

    struct_type = _struct_schema(_parse(kernel))
    assert [field.name for field in struct_type.fields] == ["n", "offsets", "scale"]
    assert isinstance(struct_type.fields[0].type, ir.ScalarType)
    assert isinstance(struct_type.fields[1].type, ir.ArrayType)
    assert struct_type.fields[1].type.length == 3
    assert isinstance(struct_type.fields[2].type, ir.ScalarType)


def test_struct_multiple_array_fields():
    """pl.struct with multiple array fields."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", a=[0, 0], b=[0, 0, 0, 0], c=0)
        val: pl.DT_INT64 = s.b[3]
        _test_result = val

    struct_type = _struct_schema(_parse(kernel))
    assert [field.name for field in struct_type.fields] == ["a", "b", "c"]
    assert isinstance(struct_type.fields[0].type, ir.ArrayType)
    assert struct_type.fields[0].type.length == 2
    assert isinstance(struct_type.fields[1].type, ir.ArrayType)
    assert struct_type.fields[1].type.length == 4


def test_struct_array_with_array_field():
    """pl.struct_array lowers to one allocation of an array of the inferred struct."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.struct_array(2, "Slot", x=0, vals=[0, 0, 0, 0])
        val: pl.DT_INT64 = arr[0].vals[1]
        _test_result = val

    func = _parse(kernel)
    allocated = _assign_stmt(func, "_array_0_0")
    array_type = allocated.targets[0].type
    assert isinstance(array_type, ir.PtrType)
    assert isinstance(array_type.type, ir.ArrayType)
    assert array_type.type.length == 2
    struct_type = array_type.type.type
    assert isinstance(struct_type, ir.StructType)
    assert struct_type.name == "Slot"
    assert [field.name for field in struct_type.fields] == ["x", "vals"]
    assert isinstance(struct_type.fields[1].type, ir.ArrayType)
    assert struct_type.fields[1].type.length == 4


def test_struct_array_array_field_read():
    """arr[0].arr_field[idx] read access on struct_array."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.struct_array(3, "Slot", x=0, data=[0, 0, 0])
        val: pl.DT_INT64 = arr[1].data[2]
        _test_result = val

    func = _parse(kernel)
    result = _assign_stmt(func, "val_0")
    assert _op_name(result.value) == "ptr.load"
    index = result.value.args[0]
    assert _op_name(index) == "ptr.index"
    field = _resolve(func, index.args[0])
    assert _op_name(field) == "ptr.field"


def test_struct_array_attribute_on_subscript_read():
    """arr[0].field read access on struct_array (scalar field)."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.struct_array(2, "Slot", x=0, y=0)
        val: pl.DT_INT64 = arr[0].x
        _test_result = val

    func = _parse(kernel)
    result = _assign_stmt(func, "val_0")
    assert _op_name(result.value) == "ptr.load"
    field = _resolve(func, result.value.args[0])
    assert _op_name(field) == "ptr.field"
    index = _resolve(func, field.args[0])
    assert _op_name(index) == "ptr.index"


def test_struct_array_field_dynamic_index_read():
    """s.arr[i] with a loop variable as index."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", arr=[0, 0, 0, 0])
        total: pl.DT_INT64 = 0
        for i in pl.range(0, 4):
            total = total + s.arr[i]
        _test_result = total

    kernel_program = parse_target_program(kernel, ir.SectionKind.Vector).program
    kernel = kernel_program.get_function(kernel.__name__)

    assert isinstance(kernel, ir.Function)


def test_struct_array_field_all_indices_accessible():
    """All indices of an array field are accessible."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", arr=[0, 0, 0])
        a: pl.DT_INT64 = s.arr[0]
        b: pl.DT_INT64 = s.arr[1]
        c: pl.DT_INT64 = s.arr[2]
        _test_result = a + b + c

    kernel_program = parse_target_program(kernel, ir.SectionKind.Vector).program
    kernel = kernel_program.get_function(kernel.__name__)

    assert isinstance(kernel, ir.Function)


def test_struct_float_array_field():
    """pl.struct with a float array field."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", x=0, farr=[0.0, 0.0, 0.0])
        val: pl.DT_FP32 = s.farr[1]
        _test_result = val

    arr_type = _struct_schema(_parse(kernel)).fields[1].type
    assert isinstance(arr_type, ir.ArrayType)
    assert arr_type.type.dtype == DataType.FP32
    assert arr_type.length == 3


def test_struct_bool_array_field():
    """pl.struct with a bool array field."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", x=0, barr=[True, False, True])
        val: pl.DT_INT64 = s.barr[0]
        _test_result = val

    arr_type = _struct_schema(_parse(kernel)).fields[1].type
    assert isinstance(arr_type, ir.ArrayType)
    assert arr_type.type.dtype == DataType.BOOL
    assert arr_type.length == 3


def test_struct_mixed_dtype_array_fields():
    """pl.struct with int, float, and bool array fields simultaneously."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", ints=[0, 0], floats=[0.0, 0.0], bools=[True, False])
        iv: pl.DT_INT64 = s.ints[0]
        fv: pl.DT_FP32 = s.floats[1]
        bv: pl.DT_INT64 = s.bools[0]
        _test_result = pl.astype(iv, pl.DT_FP32) + fv + pl.astype(bv, pl.DT_FP32)

    types = [field.type for field in _struct_schema(_parse(kernel)).fields]
    assert all(isinstance(t, ir.ArrayType) for t in types)
    assert [t.type.dtype for t in types] == [DataType.INT64, DataType.FP32, DataType.BOOL]
    assert [t.length for t in types] == [2, 2, 2]


def test_struct_array_field_length_1():
    """Single-element array field produces a TupleType of length 1."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", x=0, arr=[0])
        val: pl.DT_INT64 = s.arr[0]
        _test_result = val

    arr_type = _struct_schema(_parse(kernel)).fields[1].type
    assert isinstance(arr_type, ir.ArrayType)
    assert arr_type.length == 1


def test_struct_array_field_length_8():
    """Eight-element array field produces a TupleType of length 8."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", arr=[0, 0, 0, 0, 0, 0, 0, 0])
        val: pl.DT_INT64 = s.arr[7]
        _test_result = val

    arr_type = _struct_schema(_parse(kernel)).fields[0].type
    assert isinstance(arr_type, ir.ArrayType)
    assert arr_type.length == 8


def test_struct_array_field_read_last_index():
    """The last index of an array field is accessible."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        s = pl.struct("S", arr=[10, 20, 30, 40])
        val: pl.DT_INT64 = s.arr[3]
        _test_result = val

    result = _assign_stmt(_parse(kernel), "val_0")
    assert _op_name(result.value) == "ptr.load"
    assert result.value.args[0].args[1].value == 3


def test_struct_array_declared_inside_section_stays_visible_after_it():
    """Sections inline without a new parser scope, so the allocation lives for the function."""

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            arr = pl.struct_array(2, "S", v=0)
        with pl.section_vector():
            arr[1].v = 7
            val: pl.DT_INT64 = arr[1].v
        _test_result = val

    func = _parse(kernel)
    array_type = _assign_stmt(func, "_array_0_0").targets[0].type
    assert isinstance(array_type.type, ir.ArrayType)
    assert array_type.type.type.name == "S"
    result = _assign_stmt(func, "val_0")
    assert _op_name(result.value) == "ptr.load"
