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
"""Tests for scalar operation dispatch in the DSL parser.

Verifies that pl.min, pl.max dispatch to scalar IR ops
when called with scalar arguments.
"""

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import ir


@pytest.mark.parametrize(
    "dtype,expected",
    [(pl.DT_INT8, pl.DT_INT64), (pl.DT_UINT32, pl.DT_INT64),
     (pl.DT_UINT64, pl.DT_UINT64), (pl.DT_FP32, pl.DT_FP32)],
)
@pytest.mark.parametrize("use_tile", [False, True], ids=["tensor", "tile"])
def test_simd_element_reads_keep_scalar_promotion(dtype, expected, use_tile):
    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[1, 32], dtype]):
        with pl.section_vector():
            if use_tile:
                container = pl.make_tile(
                    pl.TileType(shape=[1, 32], dtype=dtype, target_memory=pl.MemorySpace.Vec), addr=0
                )
            else:
                container = data
            first = pl.getval(container, 0)
            second = container[0, 1]
            pl.setval(container, 2, first + second)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    loads = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.getval"
    ]
    assert len(loads) == 2
    assert all(load.type.dtype == expected for load in loads)
    stores = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.setval"
    ]
    assert len(stores) == 1
    assert isinstance(stores[0].type, ir.NoneType)


@pytest.mark.soc("950")
def test_setval_literal_forms_keep_the_same_ir_dtype_and_codegen():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1, 32], pl.DT_INT8]):
        with pl.section_vector():
            tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0)
            pl.setval(tile, 0, 1)
            pl.setval(tile, offset=1, value=1)
            pl.store(out, tile, [0, 0])

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    stores = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.setval"
    ]
    assert len(stores) == 2
    assert all(isinstance(store.args[2], ir.ConstInt) for store in stores)
    assert all(store.args[2].type.dtype == pl.DT_INT64 for store in stores)

    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    source = _assemble_cv_source(cube, vector).content
    setval_lines = [line.strip() for line in source.splitlines() if ".SetValue(" in line]
    assert len(setval_lines) == 2
    values = [line.rsplit(",", 1)[1].removesuffix(");").strip() for line in setval_lines]
    assert values[0] == values[1]


def test_expands_literal_forms_keep_the_same_ir_dtype():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1, 32], pl.DT_INT32]):
        with pl.section_vector():
            tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0)
            pl.expands(tile, 3)
            pl.expands(tile, scalar=3)
            pl.store(out, tile, [0, 0])

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    expands = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.expands"
    ]
    assert len(expands) == 2
    assert all(isinstance(call.args[1], ir.ConstInt) for call in expands)
    assert expands[0].args[1].type.dtype == expands[1].args[1].type.dtype == pl.DT_INT64


def test_simd_subscript_store_materializes_rhs_call():
    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[1, 32], pl.DT_INT32]):
        with pl.section_vector():
            data[0, 1] = pl.getval(data, 0)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    statements = list(program.get_function("kernel").body.stmts)
    loads = [
        (index, stmt) for index, stmt in enumerate(statements)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.getval"
    ]
    stores = [
        (index, stmt.value) for index, stmt in enumerate(statements)
        if isinstance(stmt, ir.AssignStmt) and not stmt.targets and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.setval"
    ]
    assert len(loads) == len(stores) == 1
    load_index, assignment = loads[0]
    store_index, store = stores[0]
    assert load_index < store_index
    assert assignment.targets[0].type.dtype == pl.DT_INT64
    assert isinstance(store.args[2], ir.Var)
    assert ir.structural_equal(store.args[2], assignment.targets[0], enable_auto_mapping=False)

def test_simd_integer_reads_merge_as_int64_across_branches():
    @pl.jit(auto_mutex=False)
    def kernel(
        narrow: pl.Tensor[[1], pl.DT_INT8],
        unsigned: pl.Tensor[[1], pl.DT_UINT32],
        out: pl.Tensor[[1], pl.DT_INT64],
        flag: pl.DT_BOOL,
    ):
        with pl.section_vector():
            if flag:
                value = narrow[0]
            else:
                value = pl.getval(unsigned, 0)
            out[0] = value

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    branch = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.IfStmt))
    assert len(branch.return_vars) == 1
    assert branch.return_vars[0].type.dtype == pl.DT_INT64
    for body in (branch.then_body, branch.else_body):
        loads = [stmt.value for stmt in body.stmts if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))]
        load = next(value for value in loads if isinstance(value, ir.Call) and value.name == "block.getval")
        assert load.type.dtype == pl.DT_INT64


def test_tile_min_still_works():
    """Ensure pl.min(tile, axis=...) still works as tile reduction."""

    @pl.jit(auto_mutex=False)
    def test_tile_min(
        x: pl.Tensor[[32, 32], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        reduced_type = pl.TileType(shape=[32, 1], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0)
        tmp = pl.make_tile(tile_type, addr=4096)
        tile_c = pl.make_tile(reduced_type, addr=8192)
        pl.load(tile_a, x, [0, 0])
        pl.minimum(tile_a, tmp, tile_c, dim=0)
        out: pl.Tensor[[32, 32], pl.DT_FP32] = pl.store(x, tile_c, [0, 0])
        _test_result = out

    test_tile_min_program, _ = test_tile_min.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    test_tile_min = test_tile_min_program.get_function(test_tile_min.__name__)

    assert isinstance(test_tile_min, ir.Function)


def test_scalar_bf16_element_copy_is_still_allowed():
    """A bf16 element read and write is a plain copy: no conversion to lower."""

    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[1, 32], pl.DT_BF16]):
        with pl.section_vector():
            value = pl.getval(data, 0)
            pl.setval(data, 2, value)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    loads = [
        stmt.value for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.name == "block.getval"
    ]
    assert len(loads) == 1
    assert loads[0].type.dtype == pl.DT_BF16


def test_tile_level_bf16_ops_are_still_allowed():
    """bf16 tiles lower to vector intrinsics, and a bf16 constant is a folded literal."""

    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[1, 32], pl.DT_BF16]):
        with pl.section_vector():
            tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
            lhs = pl.make_tile(tile_type, addr=0)
            rhs = pl.make_tile(tile_type, addr=64)
            out = pl.make_tile(tile_type, addr=128)
            pl.minimum(out, lhs, rhs)
            pl.setval(out, 0, pl.const(1.5, pl.DT_BF16))
            pl.store(data, out, [0, 0])

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    calls = [
        stmt.value.name for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and isinstance(stmt.value, ir.Call)
    ]
    assert "block.minimum" in calls


def test_tile_scalar_op_keeps_a_runtime_bf16_scalar():
    """A tile-scalar op takes the scalar in the tile element type: no conversion to lower."""

    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[1, 32], pl.DT_BF16], out: pl.Tensor[[1, 32], pl.DT_BF16]):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0)
        dst = pl.make_tile(tile_type, addr=64)
        with pl.section_vector():
            pl.load(src, data, [0, 0])
            value = pl.getval(data, 0)
            pl.add(dst, src, value)
            pl.store(out, dst, [0, 0])

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("kernel")
    adds = [
        stmt.value for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.adds"
    ]
    assert len(adds) == 1
    assert any(isinstance(arg.type, ir.ScalarType) and arg.type.dtype == pl.DT_BF16 for arg in adds[0].args)


def test_simt_function_keeps_scalar_bf16():
    """A SIMT function has a native scalar bf16."""

    @pl.vector_function(mode="simt", max_threads=1)
    def vf_body(dst, src):
        lhs = src[0, 0]
        rhs = src[0, 1]
        pl.simt.atomic_add(dst, [0, 0], lhs + rhs)
        pl.simt.atomic_add(dst, [0, 1], pl.simt.min(lhs, rhs))

    @pl.jit
    def kernel(dst: pl.Tensor[[1, 32], pl.DT_BF16], src: pl.Tensor[[1, 32], pl.DT_BF16]):
        with pl.section_vector():
            vf_body[1](dst, src)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("vf_body")
    assigns = [stmt.value for stmt in function.body.stmts if isinstance(stmt, ir.AssignStmt)]
    assert any(isinstance(value, ir.Add) and value.type.dtype == pl.DT_BF16 for value in assigns)
    assert any(isinstance(value, ir.Call) and value.name == "simt.min" for value in assigns)
