# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scalar representation and range diagnostics for the tile-scalar workloads."""

from pypto_pro import ir
from pypto_pro._errors import OutOfRange
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from st.pypto_pro.frontend.element_wise import test_scalar_range_validation as cases

DYN = pl.DYNAMIC
TILE_M = cases.TILE_M
TILE_N64 = cases.TILE_N64
UINT64_MAX = 2**64 - 1


def _walk_stmts(stmt):
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _walk_stmts(child)
    elif isinstance(stmt, ir.SectionStmt):
        yield from _walk_stmts(stmt.body)
    else:
        yield stmt


def _assert_ir_scalar(kernel, op_name, value, dtype, index):
    """Check the scalar encoding and destination dtype independently of SSA variable names."""
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    calls = [
        stmt.value
        for func in program.functions.values()
        for stmt in _walk_stmts(func.body)
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == op_name
    ]
    assert len(calls) == 1
    call = calls[0]
    assert call.args[0].type.dtype == dtype
    assert isinstance(call.args[index], ir.ConstInt)
    assert call.args[index].value == value


@pl.jit()
def kernel_expands_uint64_above_band(
    out: pl.Tensor[[DYN, DYN], pl.DT_UINT64],
):
    tf = pl.TileType(shape=[TILE_M, TILE_N64], dtype=pl.DT_UINT64, target_memory=pl.MemorySpace.Vec)
    tc = pl.make_tile_group(type=tf, addrs=0, mutex_ids=[6])

    with pl.section_vector():
        tile = tc.next()
        pl.expands(tile, 18446744073709551616)  # UINT64_MAX + 1
        pl.store(out, tile, [0, 0])


@pl.jit()
def kernel_expands_uint64_boundary(
    out: pl.Tensor[[DYN, DYN], pl.DT_UINT64],
):
    tf = pl.TileType(shape=[TILE_M, TILE_N64], dtype=pl.DT_UINT64, target_memory=pl.MemorySpace.Vec)
    tc = pl.make_tile_group(type=tf, addrs=0, mutex_ids=[6])
    with pl.section_vector():
        tile = tc.next()
        pl.expands(tile, 18446744073709551615)  # UINT64_MAX
        pl.store(out, tile, [0, 0])


@pl.jit()
def kernel_expands_int64_above_max(
    out: pl.Tensor[[DYN, DYN], pl.DT_INT64],
):
    tf = pl.TileType(shape=[TILE_M, TILE_N64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec)
    tc = pl.make_tile_group(type=tf, addrs=0, mutex_ids=[6])
    with pl.section_vector():
        tile = tc.next()
        pl.expands(tile, 9223372036854775808)  # INT64_MAX + 1
        pl.store(out, tile, [0, 0])


def test_expands_uint64_rejects_scalar_above_the_storage_band():
    """UINT64_MAX + 1 cannot be carried by ir.ConstInt at all, whatever the tile dtype."""
    with pytest.raises(
        OutOfRange,
        match=r"must be in \[-9223372036854775808, 18446744073709551615\], got 18446744073709551616",
    ):
        parse_target_program(kernel_expands_uint64_above_band, ir.SectionKind.Vector)


def test_expands_int64_rejects_scalar_above_the_dtype_max():
    """INT64_MAX + 1 fits the storage band as a uint64 constant; only the dtype check rejects it."""
    with pytest.raises(
        OutOfRange,
        match=(
            r"pl\.expands: scalar operand must be representable in int64, "
            r"i\.e\. in \[-9223372036854775808, 9223372036854775807\], got 9223372036854775808"
        ),
    ):
        parse_target_program(kernel_expands_int64_above_max, ir.SectionKind.Vector)


def test_expands_uint64_boundary_scalar_is_emitted_as_an_unsigned_literal(assert_kernel_source):
    """UINT64_MAX is stored folded as the int64 image -1 and must come back out unsigned.

    This is the one case the design's int64-plus-dtype encoding exists for, so the assertion is on
    the IR and the generated code rather than on device values: torch_npu cannot allocate a
    DT_UINT64 tensor (it is absent from aclnn's dtype support list), so a host round-trip is not
    possible. The two halves of the encoding are asserted separately: the IR holds the folded int64
    image, and only the tile dtype recorded next to it tells codegen to read that image unsigned.
    """
    _assert_ir_scalar(kernel_expands_uint64_boundary, "block.expands", -1, pl.DT_UINT64, index=1)

    cpp = assert_kernel_source(kernel_expands_uint64_boundary)

    assert f"TEXPANDS(_tg_tc_tiles_0[0].tile, {UINT64_MAX}uLL);" in cpp


def test_device_boundary_scalars_in_ir():
    _assert_ir_scalar(cases.kernel_and_int8_boundary, "block.ands", 127, pl.DT_INT8, index=2)
    _assert_ir_scalar(cases.kernel_and_uint8_boundary, "block.ands", 255, pl.DT_UINT8, index=2)
    _assert_ir_scalar(cases.kernel_expands_int64_boundary, "block.expands", cases.INT64_MAX, pl.DT_INT64, index=1)
