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
"""block.move_many records one TileAccess pair per element, like block.move.

Without the table entry the batch op was silently skipped, so a batch move
contributed no bounds records. Each pair records the source at offset 0 and the
destination at offset 0 with the destination's runtime valid_shape as window.
"""

from pypto_pro import ir
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest

FRACTAL = 2560  # 5 x 512B diagonal step


def _statements(stmt):
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _statements(child)
    elif isinstance(stmt, ir.SectionStmt):
        yield from _statements(stmt.body)
    else:
        yield stmt


def _instrument(kernel, section=ir.SectionKind.Cube):
    program = parse_target_program(kernel, section).program
    result = ir.Pass.sanitizer()(program)
    entries = [f for f in result.functions.values() if f.func_type == ir.FunctionType.Opaque]
    assert len(entries) == 1
    return list(_statements(entries[0].body))


def _log_fields(stmt):
    assert isinstance(stmt, ir.AssignStmt) and not stmt.targets
    log = stmt.value
    assert isinstance(log, ir.Call) and log.name == "block.sanitizer_log"
    assert log.args[0].value & 0xFFFF == 2
    names = [name for name, _ in ir.sanitizer_record_layouts()[2][1]]
    return dict(zip(names[:-1], log.args[1:-3], strict=True))


def _tile_access_records(statements):
    return [_log_fields(stmt) for stmt in statements
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
            and stmt.value.name == "block.sanitizer_log" and (stmt.value.args[0].value & 0xFFFF) == 2]


def _move_tuple_kernel(pairs):
    if pairs == 4:
        @pl.jit(auto_mutex=False)
        def kernel(_t: pl.Tensor[[64, 64], pl.DT_FP16]):
            mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
            d0 = pl.make_tile(lt, addr=0 * FRACTAL)
            d1 = pl.make_tile(lt, addr=1 * FRACTAL)
            d2 = pl.make_tile(lt, addr=2 * FRACTAL)
            d3 = pl.make_tile(lt, addr=3 * FRACTAL)
            s0 = pl.make_tile(mt, addr=0 * FRACTAL)
            s1 = pl.make_tile(mt, addr=1 * FRACTAL)
            s2 = pl.make_tile(mt, addr=2 * FRACTAL)
            s3 = pl.make_tile(mt, addr=3 * FRACTAL)
            with pl.section_cube():
                pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))
        return kernel

    @pl.jit(auto_mutex=False)
    def kernel(_t: pl.Tensor[[64, 64], pl.DT_FP16]):
        mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        d0 = pl.make_tile(lt, addr=0 * FRACTAL)
        d1 = pl.make_tile(lt, addr=1 * FRACTAL)
        s0 = pl.make_tile(mt, addr=0 * FRACTAL)
        s1 = pl.make_tile(mt, addr=1 * FRACTAL)
        with pl.section_cube():
            pl.move((d0, d1), (s0, s1))
    return kernel


@pytest.mark.parametrize("pairs", [2, 4])
def test_move_many_records_one_pair_per_element(pairs):
    statements = _instrument(_move_tuple_kernel(pairs))
    records = _tile_access_records(statements)
    assert len(records) == 2 * pairs
    for fields in records:
        assert fields["dim_row"].value == 16
        assert fields["dim_col"].value == 16
        assert fields["off_row"].value == 0
        assert fields["off_col"].value == 0
        window = fields["acc_row"]
        assert isinstance(window, ir.Call) and window.name == "block.tile_valid_shape"
        assert window.kwargs["axis"] == 0
        assert isinstance(fields["acc_col"], ir.Call) and fields["acc_col"].kwargs["axis"] == 1


def test_move_many_records_precede_the_call_in_pair_order():
    statements = _instrument(_move_tuple_kernel(4))
    call_position = next(position for position, stmt in enumerate(statements)
                         if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
                         and stmt.value.name == "block.move_many")
    call = statements[call_position].value
    dsts, srcs = call.args[0].elements, call.args[1].elements
    assert len(dsts) == len(srcs) == 4
    for pair in range(4):
        src_fields, dst_fields = _log_fields(statements[call_position - 2 * 4 + 2 * pair]), \
            _log_fields(statements[call_position - 2 * 4 + 2 * pair + 1])
        # window = the pair's destination valid shape, on both records
        for fields in (src_fields, dst_fields):
            assert ir.structural_equal(fields["acc_row"].args[0], dsts[pair])
            assert ir.structural_equal(fields["acc_col"].args[0], dsts[pair])
