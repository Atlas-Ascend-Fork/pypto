# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify the mutex plan for each SSA workload independently of its runtime inputs."""

from pypto_pro.runtime.kernel import parse_target_program
from st.pypto_pro.frontend.bufferid import test_auto_mutex_containment_ssa as cases

from pypto.pypto_impl import ir

ROWS = cases.ROWS
HALF = cases.HALF
_EXPECTED_IF_COUNTS = {
    "ssa_if_trees_kernel": 2,
    "ssa_dynamic_if_kernel": 1,
    "ssa_dynamic_tuple_kernel": 1,
    "ssa_for_tuple_kernel": 2,
    "ssa_while_exits_kernel": 1,
    "ssa_while_jumps_kernel": 3,
    "ssa_nested_loops_kernel": 5,
    "ssa_views_kernel": 1,
    "ssa_named_state_kernel": 2,
}


def _statements(stmt):
    yield stmt
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _statements(child)
    elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt)):
        yield from _statements(stmt.body)
    elif isinstance(stmt, ir.IfStmt):
        yield from _statements(stmt.then_body)
        if stmt.else_body is not None:
            yield from _statements(stmt.else_body)


def _check_plan(kernel, expected, assert_golden):
    """Check every declaration by (address, rows), independently of SSA names.

    Tuple values specify exact manual/forced ID sets; integers specify counts.
    Checking all declarations catches accidental joins with an unrelated leaf.
    """
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    assert_golden(program)
    statements = list(_statements(program[kernel.__name__].body))
    branches = [stmt for stmt in statements if isinstance(stmt, ir.IfStmt)]
    assert len(branches) == _EXPECTED_IF_COUNTS[kernel.__name__]
    assert all(not isinstance(branch.condition, (ir.ConstBool, ir.ConstInt)) for branch in branches)
    assert any(isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
               and stmt.value.name == "block.getval" for stmt in statements)
    actual = {}
    for stmt in statements:
        if not isinstance(stmt, ir.AssignStmt) or not isinstance(stmt.value, ir.Call):
            continue
        call = stmt.value
        if call.name != "block.make_mutex_tile":
            continue
        key = (call.kwargs["memref_addr"], call.type.shape[0].value)
        assert key not in actual, key
        ids = tuple(value.value for value in call.args[2].elements)
        assert len(ids) == len(set(ids)) == call.type.mutex_count
        assert all(0 <= value < 32 for value in ids)
        actual[key] = ids
    assert actual.keys() == expected.keys(), (actual, expected)
    for key, value in expected.items():
        if isinstance(value, tuple):
            assert actual[key] == value, (key, actual[key], value)
        else:
            assert len(actual[key]) == value, (key, actual[key], value)
    assert "__pypto_auto_mutex_id_" not in str(program)
    diagnostics = ir.IRVerifier.create_default().verify(program)
    assert not diagnostics, ir.IRVerifier.generate_report(diagnostics)
    return program


def test_ssa_if_trees_plan(assert_golden):
    plan = {(0, ROWS): (8, 9), (0, HALF): 1, (0x0800, HALF): 1,
            (0x2000, ROWS): 2, (0x4000, ROWS): (4,), (0x6000, ROWS): 1}
    _check_plan(cases.ssa_if_trees_kernel, plan, assert_golden)


def test_ssa_dynamic_if_plan(assert_golden):
    plan = {(0, ROWS): (8, 9), (0x2000, ROWS): (10, 11),
            (0, HALF): 1, (0x0800, HALF): 1, (0x2000, HALF): 1, (0x2800, HALF): 1,
            (0x4000, ROWS): 2, (0x6000, ROWS): 2}
    program = _check_plan(cases.ssa_dynamic_if_kernel, plan, assert_golden)
    statements = list(_statements(program[cases.ssa_dynamic_if_kernel.__name__].body))
    definitions = {
        stmt.targets[0]: stmt.value
        for stmt in statements if isinstance(stmt, ir.AssignStmt) and len(stmt.targets) == 1
    }
    branch, = [stmt for stmt in statements if isinstance(stmt, ir.IfStmt)]
    assert len(branch.return_vars) == 1
    assert branch.return_vars[0].type.mutex_count == 2
    for body in (branch.then_body, branch.else_body):
        terminator = body.stmts[-1]
        assert isinstance(terminator, ir.YieldStmt)
        value = terminator.value[0]
        while isinstance(value, ir.Var) and value in definitions:
            value = definitions[value]
        assert isinstance(value, ir.GetItemExpr)
        assert isinstance(value.slice, ir.Var)
        assert value.type.mutex_count == 2
        assert [tile.mutex_count for tile in value.value.type.types] == [2, 2]


def test_ssa_dynamic_tuple_plan(assert_golden):
    plan = {(0, ROWS): (8, 9, 10, 11), (0, HALF): (8, 9), (0x0800, HALF): (10, 11),
            (0x2000, ROWS): 4, (0x4000, ROWS): 4, (0x6000, ROWS): 1, (0x8000, ROWS): ()}
    _check_plan(cases.ssa_dynamic_tuple_kernel, plan, assert_golden)


def test_ssa_for_tuple_plan(assert_golden):
    plan = {(0, ROWS): (16, 17, 18), (0, HALF): 1, (0x0800, HALF): 1,
            (0x2000, ROWS): 3, (0x4000, ROWS): 1}
    _check_plan(cases.ssa_for_tuple_kernel, plan, assert_golden)


def test_ssa_while_exits_plan(assert_golden):
    plan = {(0, ROWS): (5, 6), (0, HALF): (5,), (0x0800, HALF): (6,), (0x2000, ROWS): 1}
    _check_plan(cases.ssa_while_exits_kernel, plan, assert_golden)


def test_ssa_while_jumps_plan(assert_golden):
    plan = {(0, ROWS): (12, 13), (0, HALF): 1, (0x0800, HALF): 1, (0x2000, ROWS): 2}
    _check_plan(cases.ssa_while_jumps_kernel, plan, assert_golden)


def test_ssa_nested_loops_plan(assert_golden):
    plan = {(0, ROWS): (20, 21, 22), (0, HALF): 1, (0x0800, HALF): 1,
            (0x2000, ROWS): 3, (0x4000, ROWS): (7,), (0x6000, ROWS): 1}
    _check_plan(cases.ssa_nested_loops_kernel, plan, assert_golden)


def test_ssa_views_plan(assert_golden):
    plan = {(0, ROWS): (20, 21), (0, HALF): 1, (0x0800, HALF): 1,
            (0x2000, ROWS): 2, (0x4000, ROWS): 2}
    program = _check_plan(cases.ssa_views_kernel, plan, assert_golden)
    for op in ("block.reinterpret", "block.subview"):
        assert op in str(program)


def test_ssa_named_state_plan(assert_golden):
    plan = {(0, ROWS): (24, 25), (0, HALF): (24,), (0x0800, HALF): (25,),
            (0, 16): (24,), (0x0400, 16): (24,), (0x0800, 16): (25,), (0x0C00, 16): (25,),
            (0x2000, ROWS): 2, (0x4000, ROWS): (6,), (0x6000, ROWS): 1}
    _check_plan(cases.ssa_named_state_kernel, plan, assert_golden)
