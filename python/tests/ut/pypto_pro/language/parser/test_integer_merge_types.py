# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Integer promotion and loop-carried types in the device workloads."""

from pypto_pro import ir
from pypto_pro._errors import InvalidVal
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from st.pypto_pro.frontend.control_flow import test_if as branches
from st.pypto_pro.frontend.control_flow import test_loop_carried_values as loop_cases
from st.pypto_pro.frontend.control_flow import test_nested_integer_merge as nested
from st.pypto_pro.frontend.vf_api import test_vf_control_flow as vf_cases


def _parse(kernel, function_name=None):
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    assert parsed.matched
    return parsed.program.get_function(function_name or kernel.__name__)


def _walk_stmts(stmt):
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _walk_stmts(child)
    elif isinstance(stmt, ir.SectionStmt):
        yield from _walk_stmts(stmt.body)
    elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt)):
        yield stmt
        yield from _walk_stmts(stmt.body)
    elif isinstance(stmt, ir.IfStmt):
        yield stmt
        yield from _walk_stmts(stmt.then_body)
        if stmt.else_body is not None:
            yield from _walk_stmts(stmt.else_body)
    else:
        yield stmt


def test_for_integer_promotion_rejects_wider_body_value():
    with pytest.raises(InvalidVal, match="Inconsistent types in control flow"):
        parse_target_program(loop_cases._for_rejects_wider_body_kernel, ir.SectionKind.Vector)


def test_for_integer_promotion_ir_types():
    func = _parse(loop_cases._for_integer_promotion_kernel)
    loop_types = [
        (
            stmt.iter_args[0].iterVar.type.dtype,
            stmt.return_vars[0].type.dtype,
        )
        for stmt in _walk_stmts(func.body)
        if isinstance(stmt, ir.ForStmt)
    ]
    assert loop_types == [
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT32, ir.DataType.INT32),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT32, ir.DataType.INT32),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
    ]


def test_if_integer_promotion_ir_types():
    func = _parse(branches.if_integer_promotion_kernel)
    dtypes = [
        stmt.return_vars[0].type.dtype
        for stmt in _walk_stmts(func.body)
        if isinstance(stmt, ir.IfStmt)
    ]
    assert dtypes == [
        ir.DataType.INT32,
        ir.DataType.INT64,
        ir.DataType.INT64,
        ir.DataType.INT64,
        ir.DataType.INT32,
        ir.DataType.INT64,
        ir.DataType.INT32,
        ir.DataType.INT64,
        ir.DataType.INT64,
    ]


def _if_scalar_dtypes(func):
    return [
        var.type.dtype
        for stmt in _walk_stmts(func.body)
        if isinstance(stmt, ir.IfStmt)
        for var in stmt.return_vars
        if isinstance(var.type, ir.ScalarType)
    ]


def _loop_carry(for_stmt, name):
    for arg, ret in zip(for_stmt.iter_args, for_stmt.return_vars):
        var_name = arg.iterVar.name
        if var_name == name or var_name.startswith(name + "_"):
            return arg.iterVar.type.dtype, ret.type.dtype
    raise AssertionError(
        f"loop does not carry {name!r}; carried names: "
        f"{[arg.iterVar.name for arg in for_stmt.iter_args]}"
    )


def test_nested_if_integer_merge_ir_types():
    func = _parse(nested.nested_if_kernel)
    assert _if_scalar_dtypes(func) == [
        ir.DataType.INT64,
        ir.DataType.INT32,
        ir.DataType.INT64,
        ir.DataType.INT32,
        ir.DataType.INT32,
        ir.DataType.INT32,
    ]


def test_nested_for_integer_merge_ir_types():
    func = _parse(nested.nested_for_kernel)
    loops = [stmt for stmt in _walk_stmts(func.body) if isinstance(stmt, ir.ForStmt)]
    loop_types = [
        _loop_carry(loops[0], "total"),
        _loop_carry(loops[1], "inner"),
        _loop_carry(loops[2], "outer32"),
        _loop_carry(loops[3], "inner32"),
        _loop_carry(loops[4], "broke"),
        _loop_carry(loops[5], "broke"),
    ]
    assert loop_types == [
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT32, ir.DataType.INT32),
        (ir.DataType.INT32, ir.DataType.INT32),
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
    ]


def test_if_wraps_for_integer_merge_ir_types():
    func = _parse(nested.if_wraps_for_kernel)
    loops = [stmt for stmt in _walk_stmts(func.body) if isinstance(stmt, ir.ForStmt)]
    assert _loop_carry(loops[0], "total") == (ir.DataType.INT64, ir.DataType.INT64)
    assert _loop_carry(loops[1], "count") == (ir.DataType.INT64, ir.DataType.INT64)
    assert _if_scalar_dtypes(func) == [ir.DataType.INT64, ir.DataType.INT64]


def test_for_wraps_if_integer_merge_ir_types():
    func = _parse(nested.for_wraps_if_kernel)
    loops = [stmt for stmt in _walk_stmts(func.body) if isinstance(stmt, ir.ForStmt)]
    assert _loop_carry(loops[0], "total") == (ir.DataType.INT64, ir.DataType.INT64)
    assert _loop_carry(loops[1], "acc") == (ir.DataType.INT32, ir.DataType.INT32)
    assert _if_scalar_dtypes(func) == [ir.DataType.INT32, ir.DataType.INT32]


def test_vf_if_integer_promotion_ir_types():
    vf_func = _parse(vf_cases._if_integer_promote_kernel, "_if_integer_promote_vf")
    dtypes = [
        stmt.return_vars[0].type.dtype
        for stmt in _walk_stmts(vf_func.body)
        if isinstance(stmt, ir.IfStmt)
    ]
    assert dtypes == [ir.DataType.INT32, ir.DataType.INT64]


def test_vf_loop_carry_narrow_ir_type():
    vf_func = _parse(vf_cases._loop_carry_narrow_kernel, "_loop_carry_narrow_vf")
    for_stmt = next(stmt for stmt in _walk_stmts(vf_func.body) if isinstance(stmt, ir.ForStmt))
    assert for_stmt.iter_args[0].iterVar.type.dtype == ir.DataType.INT64


def test_vf_loop_carry_narrow_variants_ir_types():
    for kernel, name in (
        (vf_cases._loop_carry_const_kernel, "_loop_carry_const_vf"),
        (vf_cases._loop_carry_break_kernel, "_loop_carry_break_vf"),
    ):
        vf_func = _parse(kernel, name)
        for_stmt = next(stmt for stmt in _walk_stmts(vf_func.body) if isinstance(stmt, ir.ForStmt))
        assert for_stmt.iter_args[0].iterVar.type.dtype == ir.DataType.INT64
        assert for_stmt.return_vars[0].type.dtype == ir.DataType.INT64
        if name == "_loop_carry_break_vf":
            break_stmt = next(stmt for stmt in _walk_stmts(vf_func.body) if isinstance(stmt, ir.BreakStmt))
            assert break_stmt.value[0].type.dtype == ir.DataType.UINT16


def test_vf_loop_rejects_wider_body_value():
    with pytest.raises(InvalidVal, match="Inconsistent types in control flow"):
        parse_target_program(vf_cases._loop_carry_wider_body_kernel, ir.SectionKind.Vector)


def test_vf_loop_carry_nested_ir_types():
    vf_func = _parse(vf_cases._loop_carry_nested_kernel, "_loop_carry_nested_vf")
    loop_types = [
        (stmt.iter_args[0].iterVar.type.dtype, stmt.return_vars[0].type.dtype)
        for stmt in _walk_stmts(vf_func.body)
        if isinstance(stmt, ir.ForStmt)
    ]
    assert loop_types == [
        (ir.DataType.INT64, ir.DataType.INT64),
        (ir.DataType.INT64, ir.DataType.INT64),
    ]


def test_vf_nested_if_integer_promotion_ir_types():
    vf_func = _parse(vf_cases._nested_if_promote_kernel, "_nested_if_promote_vf")
    dtypes = [
        stmt.return_vars[0].type.dtype
        for stmt in _walk_stmts(vf_func.body)
        if isinstance(stmt, ir.IfStmt)
    ]
    assert dtypes == [ir.DataType.INT64, ir.DataType.INT32]


def test_vf_loop_carry_nested_int32_ir_types():
    vf_func = _parse(vf_cases._loop_carry_nested_int32_kernel, "_loop_carry_nested_int32_vf")
    loop_types = [
        (stmt.iter_args[0].iterVar.type.dtype, stmt.return_vars[0].type.dtype)
        for stmt in _walk_stmts(vf_func.body)
        if isinstance(stmt, ir.ForStmt)
    ]
    assert loop_types == [
        (ir.DataType.INT32, ir.DataType.INT32),
        (ir.DataType.INT32, ir.DataType.INT32),
    ]
