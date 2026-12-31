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
"""Unit tests for explicit-output block operations."""

import inspect
from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import (
    InvalidArgument,
    InvalidFormat,
    InvalidOperation,
    InvalidShape,
    InvalidTile,
    InvalidType,
    InvalidVal,
    NotSupported,
    OutOfRange,
)
from pypto_pro.ir.op import memory_ops, reduction_ops, tile_ops
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

from pypto.pypto_impl import ir as _ir

_GOLDEN_DIR = Path(__file__).with_suffix("")


def _program_ir(func: ir.Function) -> str:
    return str(func)


def _find_call(func: ir.Function, name: str):
    return next(
        stmt.value
        for stmt in func.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and stmt.value.name == name
    )


def test_coordinate_apis_use_sequence_parameters():
    assert list(inspect.signature(pl.insert).parameters) == [
        "dst_tile",
        "src_tile",
        "offset",
        "relu_pre_mode",
        "scale",
        "phase",
    ]
    assert list(inspect.signature(pl.set_validshape).parameters) == ["tile", "shape"]


def test_matmul_acc_rejects_mismatched_acc_shape():
    with pytest.raises(InvalidType, match=r"acc_tile type must match dst_tile type"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(
                shape=[64, 64],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            )
            acc_type = pl.TileType(
                shape=[32, 64],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            )
            lhs_type = pl.TileType(
                shape=[64, 64],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
            )
            rhs_type = pl.TileType(
                shape=[64, 64],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            )
            dst = pl.make_tile(dst_type, addr=0x0000)
            acc = pl.make_tile(acc_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            pl.matmul_acc(dst, acc, lhs, rhs)

        parse_target_program(main, ir.SectionKind.Cube)


def test_matmul_rejects_sliced_lhs():
    # L0A/L0B slicing is allowed for pl.move, but matmul has no stride parameter.
    with pytest.raises(InvalidOperation, match="sub-view of an L0A/L0B tile"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                   layout=pl.NZ, fractal=1024)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right,
                                   layout=pl.ZN)
            dst = pl.make_tile(dst_type, addr=0)
            lhs = pl.make_tile(lhs_type, addr=0)
            rhs = pl.make_tile(rhs_type, addr=0)
            pl.matmul(dst, lhs[0:16, 0:16], rhs)

        parse_target_program(main, ir.SectionKind.Cube)


def test_matmul_rejects_sliced_rhs():
    with pytest.raises(InvalidOperation, match="sub-view of an L0A/L0B tile"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                   layout=pl.NZ, fractal=1024)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right,
                                   layout=pl.ZN)
            dst = pl.make_tile(dst_type, addr=0)
            lhs = pl.make_tile(lhs_type, addr=0)
            rhs = pl.make_tile(rhs_type, addr=0)
            pl.matmul(dst, lhs, rhs[16:32, 16:32])

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("slice_lhs", [True, False])
def test_matmul_acc_rejects_sliced_operand(slice_lhs):
    operand = "lhs_tile" if slice_lhs else "rhs_tile"
    with pytest.raises(InvalidOperation, match=f"matmul_acc: {operand} is a sub-view of an L0A/L0B tile"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                   layout=pl.NZ, fractal=1024)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right,
                                   layout=pl.ZN)
            dst = pl.make_tile(dst_type, addr=0)
            lhs = pl.make_tile(lhs_type, addr=0)
            rhs = pl.make_tile(rhs_type, addr=0)
            if slice_lhs:
                pl.matmul_acc(dst, dst, lhs[0:16, 0:16], rhs)
            else:
                pl.matmul_acc(dst, dst, lhs, rhs[32:48, 16:32])

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("slice_lhs", [True, False])
def test_matmul_mx_rejects_sliced_operand(slice_lhs):
    operand = "lhs_tile" if slice_lhs else "rhs_tile"
    with pytest.raises(InvalidOperation, match=f"matmul_mx: {operand} is a sub-view of an L0A/L0B tile"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                   layout=pl.NZ, fractal=1024)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Right,
                                   layout=pl.ZN)
            scale_a_type = pl.TileType(shape=[64, 2], dtype=pl.DT_FP8E8M0,
                                       target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ)
            scale_b_type = pl.TileType(shape=[2, 64], dtype=pl.DT_FP8E8M0,
                                       target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN)
            dst = pl.make_tile(dst_type, addr=0)
            lhs = pl.make_tile(lhs_type, addr=0)
            rhs = pl.make_tile(rhs_type, addr=0)
            scale_a = pl.make_tile(scale_a_type, addr=0)
            scale_b = pl.make_tile(scale_b_type, addr=0)
            if slice_lhs:
                pl.matmul_mx(dst, lhs[0:16, 0:16], rhs, scale_a=scale_a, scale_b=scale_b)
            else:
                pl.matmul_mx(dst, lhs, rhs[32:48, 16:32], scale_a=scale_a, scale_b=scale_b)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("slice_lhs", [True, False])
def test_matmul_mx_acc_rejects_sliced_operand(slice_lhs):
    operand = "lhs_tile" if slice_lhs else "rhs_tile"
    with pytest.raises(InvalidOperation, match=f"matmul_mx_acc: {operand} is a sub-view of an L0A/L0B tile"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                   layout=pl.NZ, fractal=1024)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Right,
                                   layout=pl.ZN)
            scale_a_type = pl.TileType(shape=[64, 2], dtype=pl.DT_FP8E8M0,
                                       target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ)
            scale_b_type = pl.TileType(shape=[2, 64], dtype=pl.DT_FP8E8M0,
                                       target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN)
            dst = pl.make_tile(dst_type, addr=0)
            lhs = pl.make_tile(lhs_type, addr=0)
            rhs = pl.make_tile(rhs_type, addr=0)
            scale_a = pl.make_tile(scale_a_type, addr=0)
            scale_b = pl.make_tile(scale_b_type, addr=0)
            if slice_lhs:
                pl.matmul_mx_acc(dst, dst, lhs[0:16, 0:16], rhs, scale_a=scale_a, scale_b=scale_b)
            else:
                pl.matmul_mx_acc(dst, dst, lhs, rhs[32:48, 16:32], scale_a=scale_a, scale_b=scale_b)

        parse_target_program(main, ir.SectionKind.Cube)


def test_manual_add():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        b: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x0000)
        tile_b = pl.make_tile(tile_type, addr=0x1000)
        tile_out = pl.make_tile(tile_type, addr=0x2000)
        pl.load(tile_a, a, [0, 0])
        pl.load(tile_b, b, [0, 0])
        pl.add(tile_out, tile_a, tile_b)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.add" in _program_ir(main)


def test_manual_mul_scalar():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x3000)
        tile_out = pl.make_tile(tile_type, addr=0x4000)
        pl.load(tile_a, a, [0, 0])
        pl.mul(tile_out, tile_a, 2.0)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.muls" in _program_ir(main)


def test_manual_add_scalar():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x3000)
        tile_out = pl.make_tile(tile_type, addr=0x4000)
        pl.load(tile_a, a, [0, 0])
        pl.add(tile_out, tile_a, 1.0)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.adds" in _program_ir(main)


def test_manual_maximum_scalar():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x3000)
        tile_out = pl.make_tile(tile_type, addr=0x4000)
        pl.load(tile_a, a, [0, 0])
        pl.maximum(tile_out, tile_a, 0.0)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.maxs" in _program_ir(main)


def test_manual_relu():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x5000)
        tile_out = pl.make_tile(tile_type, addr=0x6000)
        pl.load(tile_a, a, [0, 0])
        pl.relu(tile_out, tile_a)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.relu" in _program_ir(main)


def test_manual_cmp():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        b: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_UINT8],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x7000)
        tile_b = pl.make_tile(tile_type, addr=0x8000)
        mask_type = pl.TileType(shape=[32, 32], dtype=pl.DT_UINT8)
        tile_out = pl.make_tile(mask_type, addr=0x9000)
        pl.load(tile_a, a, [0, 0])
        pl.load(tile_b, b, [0, 0])
        pl.eq(tile_out, tile_a, tile_b)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.cmp" in _program_ir(main)


def test_fixed_axis_legacy_spellings_remain_registered():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        row_tt = pl.TileType(shape=[16, 1], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, layout=pl.DN)
        col_tt = pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt, addr=0)
        out = pl.make_tile(tt, addr=0x400)
        tmp = pl.make_tile(tt, addr=0x800)
        row = pl.make_tile(row_tt, addr=0xC00)
        col = pl.make_tile(col_tt, addr=0xD00)
        with pl.section_vector():
            pl.row_max(row, src, tmp)
            pl.row_min(row, src, tmp)
            pl.row_prod(row, src, tmp)
            pl.col_max(col, src, tmp)
            pl.col_min(col, src, tmp)
            pl.col_prod(col, src, tmp)
            pl.row_expand_sub(out, src, row)
            pl.row_expand_mul(out, src, row)
            pl.row_expand_div(out, src, row)
            pl.col_expand_sub(out, src, col)
            pl.col_expand_mul(out, src, col)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    function = program.get_function(main.__name__)
    for name in (
        "row_max", "row_min", "row_prod", "col_max", "col_min", "col_prod",
        "row_expand_sub", "row_expand_mul", "row_expand_div", "col_expand_sub", "col_expand_mul",
    ):
        assert _find_call(function, "block." + name) is not None


def test_manual_row_max():
    @pl.jit(auto_mutex=False)
    def main(
        inp: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 1], pl.DT_FP32],
    ):
        in_type = pl.TileType(shape=[32, 128], dtype=pl.DT_FP32)
        out_type = pl.TileType(shape=[32, 1], dtype=pl.DT_FP32)
        tile_in = pl.make_tile(in_type, addr=0xA000)
        tmp = pl.make_tile(out_type, addr=0xE000)
        tile_out = pl.make_tile(out_type, addr=0x12000)
        pl.load(tile_in, inp, [0, 0])
        pl.maximum(tile_out, tile_in, tmp, dim=0)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.row_max" in _program_ir(main)


def test_manual_col_expand_mul():
    @pl.jit(auto_mutex=False)
    def main(
        col: pl.Tensor[[128, 128], pl.DT_FP32],
        tile: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        col_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x13000)
        tile_col = pl.make_tile(col_type, addr=0x14000)
        tile_out = pl.make_tile(tile_type, addr=0x15000)
        pl.load(tile_a, tile, [0, 0])
        pl.load(tile_col, col, [0, 0])
        pl.expand_mul(tile_out, tile_a, tile_col, dim=1)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.col_expand_mul" in _program_ir(main)


def test_manual_col_expand_div():
    @pl.jit(auto_mutex=False)
    def main(
        col: pl.Tensor[[128, 128], pl.DT_FP32],
        tile: pl.Tensor[[128, 128], pl.DT_FP32],
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        col_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32)
        tile_a = pl.make_tile(tile_type, addr=0x13000)
        tile_col = pl.make_tile(col_type, addr=0x14000)
        tile_out = pl.make_tile(tile_type, addr=0x15000)
        pl.load(tile_a, tile, [0, 0])
        pl.load(tile_col, col, [0, 0])
        pl.expand_div(tile_out, tile_a, tile_col, dim=1)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.col_expand_div" in _program_ir(main)


def test_manual_and_scalar():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_INT32],
        output: pl.Tensor[[128, 128], pl.DT_INT32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT32)
        tile_a = pl.make_tile(tile_type, addr=0x16000)
        tile_out = pl.make_tile(tile_type, addr=0x17000)
        pl.load(tile_a, a, [0, 0])
        pl.and_(tile_out, tile_a, 7)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.ands" in _program_ir(main)


def test_manual_xor():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_INT32],
        b: pl.Tensor[[128, 128], pl.DT_INT32],
        output: pl.Tensor[[128, 128], pl.DT_INT32],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT32)
        tile_a = pl.make_tile(tile_type, addr=0x18000)
        tile_b = pl.make_tile(tile_type, addr=0x19000)
        tmp = pl.make_tile(tile_type, addr=0x1A000)
        tile_out = pl.make_tile(tile_type, addr=0x1B000)
        pl.load(tile_a, a, [0, 0])
        pl.load(tile_b, b, [0, 0])
        pl.xor(tile_out, tile_a, tile_b, tmp)
        _test_result = pl.store(output, tile_out, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.xor" in _program_ir(main)


def test_load_with_dynamic_valid_shape():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP32],
        rows: pl.DT_INT64,
        cols: pl.DT_INT64,
        output: pl.Tensor[[128, 128], pl.DT_FP32],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP32, valid_shape=[-1, -1])
        tile = pl.make_tile(tile_type, addr=0x20000)
        pl.load(tile, a, [0, 0])
        pl.set_validshape(tile, [rows, cols])
        _test_result = pl.store(output, tile, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.load" in ir_str
    assert "block.set_validshape" in ir_str


def _parse_fillpad_tiles(dst_type, src_type, mode=pl.FillPadMode.NORMAL):
    dst_addr = 0 if mode == pl.FillPadMode.INPLACE else 4096
    src_shape, dst_shape = tuple(src_type.shape), tuple(dst_type.shape)
    src_dtype, dst_dtype = src_type.dtype, dst_type.dtype
    src_space, dst_space = src_type.target_memory, dst_type.target_memory
    src_valid, dst_valid = src_type.valid_shape, dst_type.valid_shape
    src_layout, dst_layout = src_type.layout, dst_type.layout
    src_fractal, dst_fractal = src_type.fractal, dst_type.fractal
    src_pad, dst_pad = src_type.pad, dst_type.pad
    src_compact, dst_compact = src_type.compact, dst_type.compact

    @pl.jit(arch="3510", auto_mutex=True)
    def fillpad_kernel(_jit_entry: pl.DT_INT64):
        src_tile_type = pl.TileType(
            shape=src_shape, dtype=src_dtype, target_memory=src_space,
            valid_shape=src_valid, layout=src_layout, fractal=src_fractal,
            pad=src_pad, compact=src_compact,
        )
        dst_tile_type = pl.TileType(
            shape=dst_shape, dtype=dst_dtype, target_memory=dst_space,
            valid_shape=dst_valid, layout=dst_layout, fractal=dst_fractal,
            pad=dst_pad, compact=dst_compact,
        )
        src = pl.make_tile(src_tile_type, addr=0)
        dst_group = pl.make_tile_group(type=dst_tile_type, addrs=dst_addr, mutex_ids=[[1, 2]])
        dst = dst_group.current()
        pl.fillpad(dst, src, mode=mode)

    kind = ir.SectionKind.Cube if dst_space == pl.MemorySpace.Mat else ir.SectionKind.Vector
    return parse_target_program(fillpad_kernel, kind).program


@pytest.mark.parametrize("valid_shape", [None, [-1, -1], [5, 7]])
def test_fillpad_mat_accepts_distinct_tiles_with_matching_types(valid_shape):
    dst = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
        valid_shape=valid_shape, pad=pl.TilePad.zero,
    )
    src = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
        valid_shape=[-1, -1] if valid_shape is None else valid_shape, pad=pl.TilePad.zero,
    )
    _parse_fillpad_tiles(dst, src)


@pytest.mark.parametrize(
    "change",
    [
        {"shape": [32, 32]},
        {"dtype": pl.DT_BF16},
        {"pad": pl.TilePad.null},
        {"valid_shape": [5, 7]},
        {"fractal": 1024},
        {"compact": 0},
    ],
)
def test_fillpad_mat_rejects_different_tile_types(change):
    fields = dict(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, pad=pl.TilePad.zero,
    )
    dst = pl.TileType(**fields)
    src = pl.TileType(**{**fields, **change})
    with pytest.raises(InvalidType, match=r"src and out Mat \(L1\) tile types must match"):
        _parse_fillpad_tiles(dst, src)


@pytest.mark.parametrize("mode,dst_shape", [
    (pl.FillPadMode.NORMAL, [8, 32]),
    (pl.FillPadMode.NORMAL, [16, 16]),
    (pl.FillPadMode.INPLACE, [32, 32]),
    (pl.FillPadMode.INPLACE, [16, 64]),
])
def test_fillpad_vec_rejects_different_physical_shape(dst_shape, mode):
    dst = pl.TileType(
        shape=dst_shape, dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero,
    )
    src = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    with pytest.raises(InvalidShape, match="src and out tile rows/cols must match"):
        _parse_fillpad_tiles(dst, src, mode)


@pytest.mark.parametrize("dst_space,src_space", [
    (pl.MemorySpace.Vec, pl.MemorySpace.Mat),
    (pl.MemorySpace.Mat, pl.MemorySpace.Vec),
    (pl.MemorySpace.Acc, pl.MemorySpace.Acc),
])
def test_fillpad_rejects_invalid_memory_spaces(dst_space, src_space):
    dst = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16, target_memory=dst_space, pad=pl.TilePad.zero)
    src = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16, target_memory=src_space, pad=pl.TilePad.zero)
    with pytest.raises(InvalidOperation, match="src and out must use the same Vec or Mat memory space"):
        _parse_fillpad_tiles(dst, src)


@pytest.mark.parametrize("layout", [pl.ND, pl.DN, pl.ZN])
def test_fillpad_mat_rejects_non_nz_layout(layout):
    tile_type = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
        layout=layout, pad=pl.TilePad.zero,
    )
    with pytest.raises(InvalidArgument, match=r"Mat \(L1\) tiles must use NZ layout"):
        _parse_fillpad_tiles(tile_type, tile_type)


@pytest.mark.parametrize("pad", [pl.TilePad.max, pl.TilePad.min])
def test_fillpad_mat_rejects_nonzero_pad(pad):
    tile_type = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, pad=pad,
    )
    with pytest.raises(InvalidArgument, match="pad must be TilePad.null or TilePad.zero"):
        _parse_fillpad_tiles(tile_type, tile_type)


@pytest.mark.parametrize("mode", [pl.FillPadMode.NORMAL, pl.FillPadMode.INPLACE, pl.FillPadMode.EXPAND])
def test_fillpad_vec_allows_different_pad_and_valid_shape(mode):
    dst = pl.TileType(
        shape=[32, 32] if mode == pl.FillPadMode.EXPAND else [16, 32],
        dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero,
    )
    src = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec,
        valid_shape=[5, 7], pad=pl.TilePad.null,
    )
    assert "block.fillpad" in str(_parse_fillpad_tiles(dst, src, mode))


@pytest.mark.parametrize("mode,src_valid,dst_valid", [
    (pl.FillPadMode.NORMAL, [8, 16], [4, 32]),
    (pl.FillPadMode.INPLACE, [8, 16], [4, 32]),
    (pl.FillPadMode.EXPAND, [8, 16], [4, 32]),
    (pl.FillPadMode.NORMAL, [8, -1], [4, -1]),
])
def test_fillpad_rejects_static_valid_rows_exceeding_destination(mode, src_valid, dst_valid):
    src = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec,
        valid_shape=src_valid, pad=pl.TilePad.null,
    )
    dst = pl.TileType(
        shape=[32, 32] if mode == pl.FillPadMode.EXPAND else [16, 32],
        dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec,
        valid_shape=dst_valid, pad=pl.TilePad.zero,
    )
    with pytest.raises(InvalidShape, match=r"src valid rows .* must not exceed out valid rows"):
        _parse_fillpad_tiles(dst, src, mode)


@pytest.mark.parametrize("src_valid,dst_valid", [
    ([8, 16], [8, 32]),
    ([4, 24], [8, 8]),
    (None, [4, 32]),
    ([8, 16], None),
    ([-1, 16], [4, 32]),
    ([8, 16], [-1, 32]),
])
def test_fillpad_accepts_valid_or_unknown_valid_rows(src_valid, dst_valid):
    src = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec,
        valid_shape=src_valid, pad=pl.TilePad.null,
    )
    dst = pl.TileType(
        shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec,
        valid_shape=dst_valid, pad=pl.TilePad.zero,
    )
    _parse_fillpad_tiles(dst, src)


def test_fillpad_accepts_empty_valid_region_from_tile_group():
    @pl.jit(arch="3510", auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(
            shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1], pad=pl.TilePad.zero,
        )
        src_group = pl.make_tile_group(type=tile_type, addrs=0, depth=1)
        dst_group = pl.make_tile_group(type=tile_type, addrs=256, depth=1)
        with pl.section_vector():
            src = src_group.current()
            dst = dst_group.current()
            pl.set_validshape(src, [0, 0])
            pl.fillpad(dst, src)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    function = program.get_function(main.__name__)
    call = _find_call(function, "block.set_validshape")
    assert [dim.value for dim in call.args[1:]] == [0, 0]
    assert _find_call(function, "block.fillpad") is not None


def test_set_validshape_rejects_static_declared_valid_shape():
    with pytest.raises(InvalidOperation, match="cannot modify a TileType with static valid_shape"):

        @pl.jit(auto_mutex=False)
        def main(rows: pl.DT_INT64, cols: pl.DT_INT64):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, valid_shape=[32, 32])
            tile = pl.make_tile(tile_type, addr=0)
            pl.set_validshape(tile, [rows, cols])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("row,error,match", [
    (-1, InvalidVal, r"set_validshape dim\[0\] must be at least 0"),
    (65, InvalidVal, r"set_validshape dim\[0\] must be at most 64"),
    (1.5, InvalidType, r"set_validshape dim\[0\] must be an integer scalar"),
])
def test_set_validshape_checks_integer_dimensions(row, error, match):
    from pypto_pro.ir.op.tile_ops import _ir_set_validshape

    span = ir.Span.unknown()
    tile = ir.Var("tile", ir.TileType([64, 32], ir.DataType.FP32), span)
    with pytest.raises(error, match=match):
        _ir_set_validshape(tile, [row, 0], span=span)


@pytest.mark.parametrize("shape", ["constant", "mixed"])
def test_set_validshape_preserves_normalized_integer_operands(shape):
    from pypto_pro.ir.op.tile_ops import _ir_set_validshape

    span = ir.Span.unknown()
    tile = ir.Var("tile", ir.TileType([64, 32], ir.DataType.FP32), span)
    row = ir.ConstInt(64, ir.DataType.INT64, span) if shape == "constant" else ir.Var(
        "row", ir.ScalarType(ir.DataType.INT64), span,
    )
    col = ir.ConstInt(0, ir.DataType.INT64, span)
    call = _ir_set_validshape(tile, ir.MakeTuple([row, col], span), span=span)
    assert ir.structural_equal(call.args[1], row)
    assert ir.structural_equal(call.args[2], col)


def test_fillpad_modes_lower_to_one_block_op_with_mode_attr():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[8, 8],
            valid_shape=[-1, -1],
            dtype=pl.DT_INT32,
            target_memory=pl.MemorySpace.Vec,
        )
        dst_type = pl.TileType(
            shape=[8, 8],
            dtype=pl.DT_INT32,
            target_memory=pl.MemorySpace.Vec,
            pad=pl.TilePad.zero,
        )
        expanded_type = pl.TileType(
            shape=[8, 16],
            dtype=pl.DT_INT32,
            target_memory=pl.MemorySpace.Vec,
            pad=pl.TilePad.zero,
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0100)
        expanded = pl.make_tile(expanded_type, addr=0x0200)
        inplace_src = pl.make_tile(src_type, addr=0x0400)
        inplace_dst = pl.make_tile(dst_type, addr=0x0400)

        pl.fillpad(dst, src)
        pl.fillpad(expanded, src, mode=pl.FillPadMode.EXPAND)
        pl.fillpad(inplace_dst, inplace_src, mode=pl.FillPadMode.INPLACE)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    function = program.get_function(main.__name__)
    calls = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and stmt.value.name == "block.fillpad"
    ]

    assert len(calls) == 3
    assert [call.kwargs["mode"] for call in calls] == [0, 1, 2]


def test_fillpad_normal_supports_inplace_l1_nz_tile():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(
            shape=[16, 16],
            valid_shape=[8, 8],
            dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat,
            pad=pl.TilePad.zero,
        )
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.fillpad(tile, tile)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    function = program.get_function(main.__name__)
    assert _find_call(function, "block.fillpad") is not None


def test_fillpad_inplace_requires_aliased_storage():
    with pytest.raises(InvalidOperation, match="src and out must share backing storage"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
            dst_type = pl.TileType(
                shape=[8, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0100)
            pl.fillpad(dst, src, mode=pl.FillPadMode.INPLACE)

        parse_target_program(main, ir.SectionKind.Vector)


def test_fillpad_rejects_null_destination_pad():
    with pytest.raises(InvalidArgument, match="pad must not be TilePad.null"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x0100)
            pl.fillpad(dst, src)

        parse_target_program(main, ir.SectionKind.Vector)


def test_fillpad_expand_rejects_smaller_destination():
    with pytest.raises(InvalidShape, match="out tile rows/cols must be >= src tile rows/cols"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[8, 16], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
            dst_type = pl.TileType(
                shape=[8, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0100)
            pl.fillpad(dst, src, mode=pl.FillPadMode.EXPAND)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("mode", [pl.FillPadMode.EXPAND, pl.FillPadMode.INPLACE])
def test_fillpad_l1_rejects_unsupported_modes(mode):
    with pytest.raises(InvalidArgument, match=r"Mat \(L1\) tiles only support NORMAL mode"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[16, 16],
                valid_shape=[8, 8],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Mat,
                pad=pl.TilePad.zero,
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x0000)
            pl.fillpad(dst, src, mode=mode)

        parse_target_program(main, ir.SectionKind.Cube)


def test_insert_with_offset_sequence():
    @pl.jit(auto_mutex=False)
    def main(
        output: pl.Tensor[[32, 32], pl.DT_FP32],
    ):
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        src_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32)
        dst = pl.make_tile(dst_type, addr=0x30200)
        src = pl.make_tile(src_type, addr=0x31200)
        pl.insert(dst, src, [8, 16])
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.insert" in ir_str


def test_acc_to_mat_move_with_scalar_offset_preserves_quantization_and_phase():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, [16, 16], scale=0.5, phase=pl.STPhase.Final)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.move")

    assert len(call.args) == 4
    assert isinstance(call.args[2], ir.MakeTuple)
    assert isinstance(call.args[3], ir.ConstInt)
    assert "phase" in call.kwargs


def test_acc_to_mat_move_with_scaling_tile_offset_builds_move():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        scale_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling, layout=pl.ND)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        scale = pl.make_tile(scale_type, addr=0x0000)
        pl.move(dst, src, [16, 16], scale=scale)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.move")

    assert len(call.args) == 4
    assert isinstance(call.args[2], ir.MakeTuple)
    assert call.args[3].type.memref.memory_space_ == ir.MemorySpace.Scaling


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("layout", [pl.ND, pl.DN, pl.NZ])
@pytest.mark.parametrize("scale_kind", ["constant", "runtime", "tile"])
def test_acc_to_vec_fp32_move_rejects_scale(monkeypatch, arch, layout, scale_kind):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=False)
    def main(scale_value: pl.DT_FP32):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=layout, fractal=1024
        )
        src = pl.make_tile(src_type, addr=0)
        dst = pl.make_tile(dst_type, addr=0)
        if scale_kind == "tile":
            scale_type = pl.TileType(
                shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling, layout=pl.ND
            )
            scale = pl.make_tile(scale_type, addr=0)
        elif scale_kind == "runtime":
            scale = scale_value
        else:
            scale = 2.0
        pl.move(dst, src, scale=scale, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)

    with pytest.raises(InvalidType, match="move: unsupported quantized layout/dtype combination"):
        parse_target_program(main, ir.SectionKind.Cube)


def test_scaling_tile_move_rejects_unsupported_memory_path():
    with pytest.raises(NotSupported, match="Scaling Tile scale only supports Acc-to-Vec or Acc-to-Mat"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            dst_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left)
            scale_type = pl.TileType(shape=[1, 16], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            scale = pl.make_tile(scale_type, addr=0x0000)
            pl.move(dst, src, scale=scale)

        parse_target_program(main, ir.SectionKind.Cube)


def test_move_insert_dispatch_validates_fused_parameters_in_insert():
    with pytest.raises(NotSupported, match="only supported for Acc-to-Mat inserts"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            pl.move(dst, src, [0, 0], scale=0.5)

        parse_target_program(main, ir.SectionKind.Cube)


def test_move_rejects_non_2d_offset():
    with pytest.raises(InvalidArgument, match="move: offset must contain exactly 2 elements"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32)
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x1000)
            pl.move(dst, src, [0])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "offset,error,match",
    [
        ([-1, 0], InvalidVal, r"move: offset\[0\] must be at least 0"),
        ([0, -1], InvalidVal, r"move: offset\[1\] must be at least 0"),
        ([8.1, 0], InvalidType, r"move: offset\[0\] must be an integer scalar"),
    ],
)
def test_move_rejects_invalid_offset_element(offset, error, match):
    with pytest.raises(error, match=match):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x1000)
            pl.move(dst, src, offset)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("offset", [[48, 8], [8, 40]])
def test_move_allows_static_window_to_exceed_shape(offset):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, offset)

    parse_target_program(main, ir.SectionKind.Vector)


def test_move_allows_window_that_fits_runtime_valid_shape():
    @pl.jit(arch="3510", auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[128, 192], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        )
        dst_type = pl.TileType(
            shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.set_validshape(dst, [128, 96])
        pl.move(dst, src, [0, 96])

    parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("offset", [[48, 8], [8, 40]])
def test_insert_allows_static_window_to_exceed_shape(offset):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.insert(dst, src, offset)

    parse_target_program(main, ir.SectionKind.Vector)


def test_insert_transpose_checks_destination_axes_in_source_order():
    @pl.jit(arch="3510", auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ
        )
        dst_type = pl.TileType(
            shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.insert(dst, src, [0, 16])

    parse_target_program(main, ir.SectionKind.Vector)


def test_insert_accepts_tile_slice_window():
    @pl.jit(arch="3510", auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[16, 4096], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[64, 256], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.insert(dst, src[:, :256], [0, 0])

    parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dtype", [pl.DT_FP4E2M1, pl.DT_FP4E1M2])
def test_vec_nd_fp4_extract_requires_aligned_column_offset(dtype):
    with pytest.raises(InvalidVal, match=r"move: offset\[1\] must be a multiple of 64, got 32"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 128], dtype=dtype, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            dst_type = pl.TileType(
                shape=[32, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x2000)
            pl.move(dst, src, [0, 32])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "offset,error,match",
    [
        ([-1, 0], InvalidVal, r"insert: offset\[0\] must be at least 0"),
        ([0, -1], InvalidVal, r"insert: offset\[1\] must be at least 0"),
        ([8.1, 0], InvalidType, r"insert: offset\[0\] must be an integer scalar"),
    ],
)
def test_insert_rejects_invalid_offset_element(offset, error, match):
    with pytest.raises(error, match=match):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            dst_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x1000)
            pl.insert(dst, src, offset)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.fixture
def acc_local_tiles(monkeypatch, request):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", getattr(request, "param", "3510"))

    def make(dtype, memory, fractal, *, dst_shape=(32, 32), dst_dtype=None, layout=pl.NZ):
        src = tile_ops.make_mutex_tile_expr(
            [32, 32], dtype, pl.MemorySpace.Acc, addr=0, layout=pl.NZ, fractal=1024,
        )
        dst = tile_ops.make_mutex_tile_expr(
            dst_shape, dtype if dst_dtype is None else dst_dtype, memory, addr=0,
            layout=layout, fractal=fractal,
        )
        return dst, src

    return make


@pytest.mark.parametrize("acc_local_tiles", ["3510", "9201"], indirect=True)
@pytest.mark.parametrize("fractal", [None, 512])
@pytest.mark.parametrize("memory", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
@pytest.mark.parametrize("operation", ["move", "insert", "move_insert"])
def test_acc_local_nz_rejects_int32_fractal_512(acc_local_tiles, fractal, memory, operation):
    dst_shape = [32, 32] if operation == "move" else [64, 64]
    dst, src = acc_local_tiles(pl.DT_INT32, memory, fractal, dst_shape=dst_shape)
    with pytest.raises(InvalidFormat, match=r"destination Tile requires fractal=1024, got 512"):
        if operation == "insert":
            memory_ops._ir_insert(dst, src, [16, 16])
        else:
            memory_ops._ir_move(dst, src, [16, 16] if operation == "move_insert" else None)


@pytest.mark.parametrize("acc_local_tiles", ["3510", "9201"], indirect=True)
@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_INT32])
@pytest.mark.parametrize("memory", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
@pytest.mark.parametrize("operation", ["move", "insert"])
def test_acc_local_nz_accepts_32bit_fractal_1024(acc_local_tiles, dtype, memory, operation):
    dst, src = acc_local_tiles(dtype, memory, 1024)
    if operation == "insert":
        memory_ops._ir_insert(dst, src, [0, 0])
    else:
        memory_ops._ir_move(dst, src)


@pytest.mark.parametrize("fractal", [None, 512])
@pytest.mark.parametrize("mode", [pl.AccToVecMode.DualModeSplitM, pl.AccToVecMode.DualModeSplitN])
def test_acc_to_vec_dual_move_rejects_nz_fractal_512(acc_local_tiles, fractal, mode):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Vec, fractal)
    with pytest.raises(InvalidFormat, match=r"move: .*requires fractal=1024, got 512"):
        memory_ops._ir_move(dst, src, acc_to_vec_mode=mode)


@pytest.mark.parametrize("mode", [pl.AccToVecMode.DualModeSplitM, pl.AccToVecMode.DualModeSplitN])
def test_acc_to_vec_dual_move_accepts_nz_fractal_1024(acc_local_tiles, mode):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Vec, 1024)
    memory_ops._ir_move(dst, src, acc_to_vec_mode=mode)


@pytest.mark.parametrize("fractal", [None, 512])
@pytest.mark.parametrize("memory", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
@pytest.mark.parametrize("operation", ["move", "insert", "move_insert"])
def test_acc_local_nz_accepts_fp32_fractal_512(acc_local_tiles, fractal, memory, operation):
    dst_shape = [32, 32] if operation == "move" else [64, 64]
    dst, src = acc_local_tiles(pl.DT_FP32, memory, fractal, dst_shape=dst_shape)
    if operation == "insert":
        memory_ops._ir_insert(dst, src, [16, 16])
    else:
        memory_ops._ir_move(dst, src, [16, 16] if operation == "move_insert" else None)


@pytest.mark.parametrize("fractal", [None, 512])
@pytest.mark.parametrize("mode", [pl.AccToVecMode.SingleModeVec0, pl.AccToVecMode.SingleModeVec1])
def test_acc_to_vec_single_move_accepts_nz_fractal_512(acc_local_tiles, fractal, mode):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Vec, fractal)
    memory_ops._ir_move(dst, src, acc_to_vec_mode=mode)


@pytest.mark.parametrize("memory", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_FP16])
def test_acc_local_nz_rejects_fractal_32(acc_local_tiles, memory, dtype):
    dst, src = acc_local_tiles(pl.DT_FP32, memory, 32, dst_dtype=dtype)
    with pytest.raises(InvalidFormat, match=r"requires fractal=512 or 1024, got 32"):
        memory_ops._ir_move(dst, src)


@pytest.mark.parametrize("dtype,fractal,allowed", [
    (pl.DT_FP32, 32, "512 or 1024"),
    (pl.DT_INT32, 512, "1024"),
])
def test_acc_to_vec_extract_checks_nz_fractal(acc_local_tiles, dtype, fractal, allowed):
    dst, src = acc_local_tiles(dtype, pl.MemorySpace.Vec, fractal, dst_shape=[16, 16])
    with pytest.raises(InvalidFormat, match=rf"move: destination Tile requires fractal={allowed}, got {fractal}"):
        memory_ops._ir_move(dst, src, [16, 16])


@pytest.mark.parametrize("fractal", [None, 512])
@pytest.mark.parametrize("relu", [None, pl.ReluPreMode.NormalRelu])
def test_acc_to_mat_fp32_extract_accepts_nz_fractal_512(acc_local_tiles, fractal, relu):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Mat, fractal, dst_shape=[16, 16])
    memory_ops._ir_move(dst, src, [16, 16], relu_pre_mode=relu, phase=pl.STPhase.Final)


@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_BF16])
def test_acc_to_mat_scaled_extract_rejects_half_nz1024(acc_local_tiles, dtype):
    scale = ir.ConstFloat(0.5, pl.DT_FP32, ir.Span.unknown())
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Mat, 1024, dst_shape=[16, 32], dst_dtype=dtype)
    with pytest.raises(InvalidFormat, match=r"requires fractal=512, got 1024"):
        memory_ops._ir_move(dst, src, [16, 0], scale=scale)

    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Mat, 512, dst_shape=[16, 32], dst_dtype=dtype)
    memory_ops._ir_move(dst, src, [16, 0], scale=scale)


@pytest.mark.parametrize("acc_local_tiles", ["3510", "9201"], indirect=True)
@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_BF16])
@pytest.mark.parametrize("memory", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
@pytest.mark.parametrize("operation", [
    pytest.param(memory_ops._ir_insert, id="insert"),
    pytest.param(memory_ops._ir_move, id="move_insert"),
])
def test_acc_local_nz_insert_requires_half_fractal_512(acc_local_tiles, dtype, memory, operation):
    dst, src = acc_local_tiles(pl.DT_FP32, memory, 1024, dst_shape=[64, 64], dst_dtype=dtype)
    with pytest.raises(InvalidFormat, match=r"insert: destination Tile requires fractal=512, got 1024"):
        operation(dst, src, [16, 32])

    dst, src = acc_local_tiles(pl.DT_FP32, memory, 512, dst_shape=[64, 64], dst_dtype=dtype)
    operation(dst, src, [16, 32])


@pytest.mark.parametrize("acc_local_tiles", ["3510", "9201"], indirect=True)
@pytest.mark.parametrize("fractal", [None, 512, 1024])
def test_acc_to_mat_int32_extract_preserves_nz512_support(acc_local_tiles, fractal):
    dst, src = acc_local_tiles(pl.DT_INT32, pl.MemorySpace.Mat, fractal, dst_shape=[16, 16])
    memory_ops._ir_move(dst, src, [16, 16], phase=pl.STPhase.Final)


def test_acc_to_mat_int32_extract_with_relu_requires_nz1024(acc_local_tiles):
    dst, src = acc_local_tiles(pl.DT_INT32, pl.MemorySpace.Mat, 512, dst_shape=[16, 16])
    with pytest.raises(InvalidFormat, match=r"move: .*requires fractal=1024, got 512"):
        memory_ops._ir_move(dst, src, [16, 16], relu_pre_mode=pl.ReluPreMode.NormalRelu)

    dst, src = acc_local_tiles(pl.DT_INT32, pl.MemorySpace.Mat, 1024, dst_shape=[16, 16])
    memory_ops._ir_move(dst, src, [16, 16], relu_pre_mode=pl.ReluPreMode.NormalRelu)


@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_BF16, pl.DT_INT8])
@pytest.mark.parametrize("operation", ["move", "insert"])
def test_acc_local_nz_preserves_narrow_fractal_512(acc_local_tiles, dtype, operation):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Mat, 512, dst_dtype=dtype)
    scale = ir.ConstFloat(0.5, pl.DT_FP32, ir.Span.unknown()) if dtype == pl.DT_INT8 else None
    if operation == "insert":
        memory_ops._ir_insert(dst, src, [0, 0], scale=scale)
    else:
        memory_ops._ir_move(dst, src, scale=scale)


@pytest.mark.parametrize("layout", [pl.ND, pl.DN])
def test_acc_local_32bit_linear_layouts_do_not_require_fractal_1024(acc_local_tiles, layout):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Vec, None, layout=layout)
    memory_ops._ir_move(dst, src)


@pytest.mark.parametrize("acc_local_tiles", ["9201"], indirect=True)
@pytest.mark.parametrize("fractal", [512, 1024])
@pytest.mark.parametrize("mode", [pl.AccToVecMode.DualModeSplitM, pl.AccToVecMode.DualModeSplitN])
def test_acc_to_vec_dual_move_rejects_9201(acc_local_tiles, fractal, mode):
    dst, src = acc_local_tiles(pl.DT_FP32, pl.MemorySpace.Vec, fractal)
    with pytest.raises(NotSupported, match="not yet supported on arch '9201'"):
        memory_ops._ir_move(dst, src, acc_to_vec_mode=mode)


def test_acc_to_mat_insert_preserves_scale_relu_and_phase():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.insert(
            dst,
            src,
            [16, 32],
            scale=0.5,
            relu_pre_mode=pl.ReluPreMode.NormalRelu,
            phase=pl.STPhase.Final,
        )

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.insert")

    assert len(call.args) == 5
    assert isinstance(call.args[4], ir.ConstInt)
    assert "relu_pre_mode" in call.kwargs
    assert "phase" in call.kwargs


def test_acc_to_mat_move_insert_dispatch_preserves_phase():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, [16, 16], phase=pl.STPhase.Final)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.insert")

    assert "phase" in call.kwargs


def test_acc_to_mat_whole_move_preserves_phase():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, phase=pl.STPhase.Final)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.move")

    assert "phase" in call.kwargs


def test_acc_to_mat_insert_with_scaling_tile_preserves_operand():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        scale_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling, layout=pl.ND)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        scale = pl.make_tile(scale_type, addr=0x0000)
        pl.insert(dst, src, [16, 32], scale=scale)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.insert")

    assert len(call.args) == 5
    assert call.args[4].type.memref.memory_space_ == ir.MemorySpace.Scaling


@pytest.mark.parametrize("layout", [pl.ND, pl.DN])
@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_modern_acc_to_mat_move_accepts_supported_destination_layouts(monkeypatch, arch, layout, assert_golden):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=layout)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    assert_golden(program.get_function(main.__name__))
    assert "block.move" in _program_ir(program.get_function(main.__name__))


@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype", "with_scale"),
    [
        pytest.param(pl.DT_FP32, pl.DT_FP32, False, id="fp32_to_fp32"),
        pytest.param(pl.DT_FP32, pl.DT_FP16, False, id="fp32_to_fp16"),
        pytest.param(pl.DT_FP32, pl.DT_BF16, False, id="fp32_to_bf16"),
        pytest.param(pl.DT_INT32, pl.DT_INT32, False, id="int32_to_int32"),
        pytest.param(pl.DT_FP32, pl.DT_INT8, True, id="fp32_to_int8_quant"),
        pytest.param(pl.DT_FP32, pl.DT_UINT8, True, id="fp32_to_uint8_quant"),
        pytest.param(pl.DT_FP32, pl.DT_FP16, True, id="fp32_to_fp16_quant"),
        pytest.param(pl.DT_FP32, pl.DT_BF16, True, id="fp32_to_bf16_quant"),
        pytest.param(pl.DT_FP32, pl.DT_HF8, True, id="fp32_to_hf8_quant"),
        pytest.param(pl.DT_FP32, pl.DT_FP8E4M3FN, True, id="fp32_to_fp8e4m3fn_quant"),
        pytest.param(pl.DT_INT32, pl.DT_INT8, True, id="int32_to_int8_quant"),
        pytest.param(pl.DT_INT32, pl.DT_UINT8, True, id="int32_to_uint8_quant"),
        pytest.param(pl.DT_INT32, pl.DT_FP16, True, id="int32_to_fp16_quant"),
        pytest.param(pl.DT_INT32, pl.DT_BF16, True, id="int32_to_bf16_quant"),
    ],
)
def test_acc_to_mat_move_accepts_supported_dtype_matrix(src_dtype, dst_dtype, with_scale):
    dst_fractal = 1024 if dst_dtype == pl.DT_INT32 else None

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=src_dtype, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(
            shape=[32, 32], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, fractal=dst_fractal
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        if with_scale:
            pl.move(dst, src, scale=0.5)
        else:
            pl.move(dst, src)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    assert "block.move" in _program_ir(program.get_function(main.__name__))


def test_acc_to_mat_move_rejects_acc_to_vec_mode():
    with pytest.raises(NotSupported, match="only supported for Acc-to-Vec"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
            dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)

        parse_target_program(main, ir.SectionKind.Cube)


def test_vec_to_vec_move_rejects_acc_to_vec_mode():
    with pytest.raises(NotSupported, match="acc_to_vec_mode is only supported for Acc-to-Vec"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x2000)
            pl.move(dst, src, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)

        parse_target_program(main, ir.SectionKind.Vector)


def test_vec_to_vec_move_rejects_relu_pre_mode():
    with pytest.raises(NotSupported, match="relu_pre_mode is only supported for Acc-to-Vec or Acc-to-Mat"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x2000)
            pl.move(dst, src, relu_pre_mode=pl.ReluPreMode.NormalRelu)

        parse_target_program(main, ir.SectionKind.Vector)


def test_acc_to_mat_move_accepts_relu_pre_mode():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, relu_pre_mode=pl.ReluPreMode.NormalRelu)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.move")

    assert "relu_pre_mode" in call.kwargs


def test_acc_to_vec_move_accepts_acc_to_vec_mode_and_relu_pre_mode():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(
            dst,
            src,
            acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
            relu_pre_mode=pl.ReluPreMode.NormalRelu,
        )

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.move")

    assert "acc_to_vec_mode" in call.kwargs
    assert "relu_pre_mode" in call.kwargs


@pytest.mark.parametrize(
    "mode,shape",
    [(pl.AccToVecMode.DualModeSplitM, [16, 32]), (pl.AccToVecMode.DualModeSplitN, [32, 16])],
)
def test_acc_to_vec_move_rejects_dual_mode_with_relu_pre_mode(mode, shape, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=shape, dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src, acc_to_vec_mode=mode, relu_pre_mode=pl.ReluPreMode.NormalRelu)

    with pytest.raises(NotSupported, match="relu_pre_mode cannot be combined with dual-mode"):
        parse_target_program(kernel, ir.SectionKind.Cube)


_ATOMIC_ADD_DTYPES = (pl.DT_INT8, pl.DT_FP16, pl.DT_BF16, pl.DT_INT16, pl.DT_FP32, pl.DT_INT32)
_UNSUPPORTED_DTYPES = [
    getattr(ir.DataType, name) for name in dir(ir.DataType)
    if name.isupper() and getattr(ir.DataType, name) not in _ATOMIC_ADD_DTYPES
]


@pytest.fixture(params=["store", "store_tile"])
def store_op(request):
    return getattr(memory_ops, "_ir_" + request.param)


def _operands(src_dtype, dst_dtype, memory=pl.MemorySpace.Vec):
    tile = tile_ops.make_mutex_tile_expr(
        [64, 64], src_dtype, memory, addr=0,
        layout=pl.NZ if memory == pl.MemorySpace.Acc else pl.ND,
    )
    tensor = ir.Var("dst", ir.TensorType([64, 64], dst_dtype), ir.Span.unknown())
    return tensor, tile


@pytest.mark.parametrize("dtype", _UNSUPPORTED_DTYPES, ids=str)
def test_atomic_add_rejects_unsupported_destination_dtype(store_op, dtype):
    tensor, tile = _operands(pl.DT_FP32, dtype)
    with pytest.raises(InvalidType, match=r"AtomicAdd destination: unsupported dtype"):
        store_op(tensor, tile, [0, 0], atomic=pl.AtomicType.AtomicAdd)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [(dtype, dtype) for dtype in _ATOMIC_ADD_DTYPES] + [(pl.DT_UINT32, pl.DT_INT32)],
    ids=str,
)
def test_atomic_add_accepts_supported_destination_dtype(store_op, src_dtype, dst_dtype):
    tensor, tile = _operands(src_dtype, dst_dtype)
    call = store_op(tensor, tile, [0, 0], atomic=pl.AtomicType.AtomicAdd)
    assert call.name == "block.store"
    assert "atomic" in call.kwargs


@pytest.mark.parametrize("dtype", [pl.DT_INT64, pl.DT_UINT8, pl.DT_UINT16, pl.DT_UINT32, pl.DT_UINT64], ids=str)
def test_plain_store_accepts_dtypes_without_atomic_add_support(store_op, dtype):
    tensor, tile = _operands(dtype, dtype)
    call = store_op(tensor, tile, [0, 0])
    assert call.name == "block.store"
    assert "atomic" not in call.kwargs


def test_per_channel_scale_atomic_add(store_op):
    tensor, tile = _operands(pl.DT_FP32, pl.DT_INT8, pl.MemorySpace.Acc)
    scale = tile_ops.make_mutex_tile_expr([1, 64], pl.DT_INT64, pl.MemorySpace.Scaling, addr=0, layout=pl.ND)
    call = store_op(tensor, tile, [0, 0], scale=scale, atomic=pl.AtomicType.AtomicAdd)
    assert call.name == "block.store"
    assert len(call.args) == 4
    assert int(call.kwargs["atomic"]) == int(pl.AtomicType.AtomicAdd)


def test_scalar_scale_atomic_add_checks_destination_dtype(store_op):
    tensor, tile = _operands(pl.DT_FP32, pl.DT_INT8, pl.MemorySpace.Acc)
    scale = ir.ConstFloat(0.5, pl.DT_FP32, ir.Span.unknown())
    call = store_op(tensor, tile, [0, 0], scale=scale, atomic=pl.AtomicType.AtomicAdd)
    assert call.name == "block.store"
    assert len(call.args) == 4
    assert "atomic" in call.kwargs


@pytest.mark.parametrize("auto_mutex", [False, True])
@pytest.mark.parametrize("store_tile", [False, True])
def test_int64_atomic_add_is_rejected_at_the_dsl_call(auto_mutex, store_tile):
    @pl.jit(arch="3510", auto_mutex=auto_mutex)
    def kernel(dst: pl.Tensor[[64, 64], pl.DT_INT64]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0)
        if store_tile:
            pl.store_tile(dst, tile, [0, 0], atomic=pl.AtomicType.AtomicAdd)
        else:
            pl.store(dst, tile, [0, 0], atomic=pl.AtomicType.AtomicAdd)

    with pytest.raises(InvalidType, match=r"AtomicAdd destination: unsupported dtype") as caught:
        parse_target_program(kernel, ir.SectionKind.Vector)
    location = caught.value.span
    assert location["filename"] == __file__
    with open(__file__, encoding="utf-8") as source:
        assert "atomic=pl.AtomicType.AtomicAdd" in source.readlines()[location["line"] - 1]


def test_acc_store_accepts_relu_pre_mode():
    @pl.jit(auto_mutex=False)
    def main(output: pl.Tensor[[128, 128], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.store(output, tile, [0, 0], relu_pre_mode=pl.ReluPreMode.NormalRelu)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.store")

    assert "relu_pre_mode" in call.kwargs


def test_vec_store_rejects_relu_pre_mode():
    with pytest.raises(NotSupported, match="relu_pre_mode is only supported for Acc"):

        @pl.jit(auto_mutex=False)
        def main(output: pl.Tensor[[128, 128], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.store(output, tile, [0, 0], relu_pre_mode=pl.ReluPreMode.NormalRelu)

        parse_target_program(main, ir.SectionKind.Vector)


def test_vec_store_tile_rejects_relu_pre_mode():
    with pytest.raises(NotSupported, match="relu_pre_mode is only supported for Acc"):

        @pl.jit(auto_mutex=False)
        def main(output: pl.Tensor[[128, 128], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.store_tile(output, tile, [0, 0], relu_pre_mode=pl.ReluPreMode.NormalRelu)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "src_layout,dst_layout",
    [
        (pl.NZ, pl.ND),
        (pl.ND, pl.DN),
        (pl.DN, pl.ND),
        (pl.DN, pl.DN),
        (pl.DN, pl.NZ),
    ],
)
def test_vec_to_vec_move_rejects_unsupported_layout_conversion(src_layout, dst_layout):
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=src_layout
            )
            dst_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=dst_layout
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x2000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Vector)


def test_vec_to_vec_move_with_offset_rejects_tmov_only_layout_conversion():
    """ND -> NZ is a TMOV conversion; an offset selects TEXTRACT instead."""
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            dst_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.NZ
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_mat_to_cube_move_with_offset_rejects_tmov_only_layout_conversion():
    """Mat ND-to-Right ZN is supported by TMOV but rejected by TEXTRACT."""
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 32],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ND,
            )
            dst_type = pl.TileType(
                shape=[32, 32],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            pl.move(dst, src, [0, 0])

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize(
    "src_layout,dst_memory,dst_layout",
    [
        (pl.ND, pl.MemorySpace.Left, pl.NZ),
        (pl.ND, pl.MemorySpace.Right, pl.ZN),
        (pl.ZN, pl.MemorySpace.Right, pl.ZN),
    ],
)
def test_mat_to_cube_move_without_offset_uses_move_layout_rules(
    monkeypatch, arch, src_layout, dst_memory, dst_layout, assert_golden
):
    """Without an offset, both architectures use the TMOV layout rules."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=src_layout
        )
        dst_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP16, target_memory=dst_memory, layout=dst_layout
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.move(dst, src)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    assert_golden(program.get_function(main.__name__))


@pytest.mark.parametrize(
    "src_layout,dst_memory,dst_layout",
    [
        (pl.NZ, pl.MemorySpace.Left, pl.NZ),
        (pl.ZN, pl.MemorySpace.Right, pl.ZN),
    ],
)
def test_mat_to_cube_move_without_offset_rejects_mismatched_shape(src_layout, dst_memory, dst_layout):
    with pytest.raises(InvalidShape, match="a Mat-source move requires equal shapes"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=src_layout
            )
            dst_type = pl.TileType(
                shape=[32, 64], dtype=pl.DT_FP16, target_memory=dst_memory, layout=dst_layout
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize(
    "dst_memory,dst_layout",
    [(pl.MemorySpace.Left, pl.NZ), (pl.MemorySpace.Right, pl.ZN)],
)
@pytest.mark.parametrize(
    "offset",
    [pytest.param(None, id="move"), pytest.param([0, 0], id="extract")],
)
def test_mat_to_cube_move_and_extract_reject_fp8e8m0(dst_memory, dst_layout, offset):
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
            )
            dst_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP8E8M0, target_memory=dst_memory, layout=dst_layout
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            if offset is None:
                pl.move(dst, src)
            else:
                pl.move(dst, src, offset=offset)

        parse_target_program(main, ir.SectionKind.Cube)


def test_vec_to_vec_move_rejects_unsupported_int64_dtype():
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            dst = pl.make_tile(tile_type, addr=0x2000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Vector)


def test_vec_to_mat_move_allows_physical_copy_to_different_layout():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.move(dst, src)

    parse_target_program(main, ir.SectionKind.Vector)


def test_vec_to_mat_insert_allows_physical_copy_to_different_layout():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x0000)
        pl.insert(dst, src, [0, 0])

    parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_acc_to_mat_move_rejects_unsupported_layout(monkeypatch, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
            dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.ZN)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_acc_to_mat_move_rejects_unsupported_dtype_conversion(monkeypatch, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
            dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("layout", [pl.ND, pl.DN])
def test_acc_to_mat_extract_rejects_non_nz_destination_layout(layout):
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
            dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=layout)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src, [0, 0])

        parse_target_program(main, ir.SectionKind.Cube)


def test_acc_to_vec_extract_rejects_dn_destination_layout():
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ
            )
            dst_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.move(dst, src, [0, 0])

        parse_target_program(main, ir.SectionKind.Cube)


def test_acc_to_mat_insert_rejects_unsupported_dtype_conversion():
    with pytest.raises(InvalidType, match="insert: unsupported quantized layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP8E5M2, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.insert(dst, src, [16, 32], scale=0.5)

        parse_target_program(main, ir.SectionKind.Cube)


def test_manual_transpose():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        src_type = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16)
        dst_type = pl.TileType(shape=[32, 16], dtype=pl.DT_FP16)
        src = pl.make_tile(src_type, addr=0x30000)
        dst = pl.make_tile(dst_type, addr=0x30100)
        pl.load(src, a, [0, 0])
        pl.transpose(dst, src)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "block.transpose" in _program_ir(main)


def test_transpose_rejects_a_non_transposed_out_shape():
    with pytest.raises(InvalidShape, match="is not the transpose of src shape"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16)
            dst_type = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0020)
            pl.transpose(dst, src)

        parse_target_program(main, ir.SectionKind.Vector)


def test_get_block_idx_without_prefix():
    @pl.jit(auto_mutex=False)
    def main(output: pl.Tensor[[1], pl.DT_INT64]):
        _ = pl.get_block_idx()
        _test_result = output

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "get_block_idx" in _program_ir(main)


def test_get_cycle_without_prefix():
    @pl.jit(auto_mutex=False)
    def main(output: pl.Tensor[[1], pl.DT_INT64]):
        _ = pl.get_cycle()
        _test_result = output

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert "get_cycle" in _program_ir(main)


def test_set_validshape_tile_group_4buf():
    @pl.jit(auto_mutex=True)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        rows: pl.DT_INT64,
        cols: pl.DT_INT64,
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, valid_shape=[-1, -1])
        a_db = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0, 1, 2, 3])
        pl.set_validshape(a_db, shape=[rows, cols])
        tile_a = a_db.next()
        pl.load(tile_a, a, [0, 0])
        _test_result = pl.store(output, tile_a, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.set_validshape" in ir_str
    vs_pos = ir_str.index("block.set_validshape")
    load_pos = ir_str.index("block.load")
    assert vs_pos < load_pos


def test_set_validshape_tile_group_single_tile():
    @pl.jit(auto_mutex=True)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        cols: pl.DT_INT64,
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, valid_shape=[-1, -1])
        a_db = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
        pl.set_validshape(a_db, [128, cols])
        tile_a = a_db.next()
        pl.load(tile_a, a, [0, 0])
        _test_result = pl.store(output, tile_a, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.set_validshape" in ir_str
    vs_pos = ir_str.index("block.set_validshape")
    load_pos = ir_str.index("block.load")
    assert vs_pos < load_pos


def test_move_to_insert_subblock():
    @pl.jit(auto_mutex=False)
    def main(
        output: pl.Tensor[[32, 32], pl.DT_FP32],
    ):
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        src_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32)
        dst = pl.make_tile(dst_type, addr=0x30200)
        src = pl.make_tile(src_type, addr=0x31200)
        pl.move(dst, src, [8, 8])
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.insert" in ir_str
    assert "block.move" not in ir_str


def test_move_equal_shape_stays_move():
    @pl.jit(auto_mutex=False)
    def main(
        output: pl.Tensor[[32, 32], pl.DT_FP32],
    ):
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        dst = pl.make_tile(dst_type, addr=0x30200)
        src = pl.make_tile(src_type, addr=0x31200)
        pl.move(dst, src, [0, 0])
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.move" in ir_str


def test_move_src_larger_stays_move():
    @pl.jit(auto_mutex=False)
    def main(
        output: pl.Tensor[[32, 32], pl.DT_FP32],
    ):
        dst_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32)
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
        dst = pl.make_tile(dst_type, addr=0x30200)
        src = pl.make_tile(src_type, addr=0x31200)
        pl.move(dst, src, [0, 0])
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert "block.move" in ir_str


def test_move_with_offset_rejects_incomparable_shapes_as_invalid_shape():
    with pytest.raises(InvalidShape, match="dst dim 0 .* exceeds src dim"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 16], dtype=pl.DT_FP32)
            src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32)
            dst = pl.make_tile(dst_type, addr=0x30200)
            src = pl.make_tile(src_type, addr=0x31200)
            pl.move(dst, src, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_make_tile_missing_addr_rejected():
    # Python spells the bind() TypeError differently per version: 3.10
    # "missing 1 required keyword-only argument", 3.11 "missing a required
    # argument", 3.12+ "missing a required keyword-only argument".
    with pytest.raises(InvalidArgument, match=r"missing (?:a|1) required(?: keyword-only)? argument: 'addr'"):

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[128, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_make_tile_size_is_derived_from_tile_type():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
        tile_a = pl.make_tile(tile_type, addr=0x0000)
        pl.load(tile_a, a, [0, 0])
        _test_result = pl.store(output, tile_a, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    # 128 * 128 elements * 2 bytes (FP16)
    assert 'memref_size=32768' in _program_ir(main)


def test_make_tile_runtime_addr_rejected_with_compile_time_hint():
    with pytest.raises(InvalidType) as excinfo:

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type, addr=a.shape[0] * 32)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)

    assert "compile-time integer" in str(excinfo.value)
    assert "runtime value" in str(excinfo.value)


def test_make_tile_addr_after_tile_type():
    """The documented prototype: pl.make_tile(tile_type, *, addr)."""

    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
        tile_a = pl.make_tile(tile_type, addr=0x1000)
        pl.load(tile_a, a, [0, 0])
        _test_result = pl.store(output, tile_a, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    ir_str = _program_ir(main)
    assert 'memref_addr=4096' in ir_str
    assert 'memref_size=32768' in ir_str


def test_make_tile_builder_form_rejected():
    """make_tile(shape, dtype, target_memory, ...) is the IR builder, not the DSL op.

    The declaration takes one positional argument, so the builder's form is turned
    away on its shape before the first argument is ever looked at.
    """

    with pytest.raises(InvalidArgument, match="too many positional arguments"):

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[128, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_a = pl.make_tile([128, 128], pl.DT_FP16, pl.MemorySpace.Vec, 0x2000, 32768)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_make_tile_misaligned_addr_rejected():
    """addr reaches the alignment check as a plain int, whatever expression wrote it."""

    with pytest.raises(InvalidTile, match="32-byte aligned"):

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[128, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type, addr=0x1)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_make_tile_runtime_addr_rejected_quoting_source():
    with pytest.raises(InvalidType) as excinfo:

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type, addr=a.shape[0] * 32)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)

    assert "compile-time integer" in str(excinfo.value)
    # the offending expression, not a repr of the parsed IR object
    assert "a.shape[0] * 32" in str(excinfo.value)


def test_make_tile_positional_addr_rejected():
    """The tile type is the only positional argument; addr is keyword-only."""

    with pytest.raises(InvalidArgument, match="too many positional arguments"):

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[128, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type, 0x1000)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_make_tile_extra_positional_args_rejected_with_addr_keyword_hint():
    """The rejection carries the fix, so the call site does not have to guess."""

    with pytest.raises(InvalidArgument) as excinfo:

        @pl.jit(auto_mutex=False)
        def main(
            a: pl.Tensor[[128, 128], pl.DT_FP16],
            output: pl.Tensor[[128, 128], pl.DT_FP16],
        ):
            tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
            tile_a = pl.make_tile(tile_type, 0x0000, 32768)
            pl.load(tile_a, a, [0, 0])
            _test_result = pl.store(output, tile_a, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)

    assert "too many positional arguments" in str(excinfo.value)
    # the hint spells out the accepted spelling
    assert "pl.make_tile(tile_type, addr=...)" in str(excinfo.value)


VEC_BASE = 0x1000


def test_make_tile_addr_from_constant_expression():
    """addr goes through the full compile-time path, not just literals."""

    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor[[128, 128], pl.DT_FP16],
        output: pl.Tensor[[128, 128], pl.DT_FP16],
    ):
        tile_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16)
        tile_a = pl.make_tile(tile_type, addr=VEC_BASE + 0x20)
        pl.load(tile_a, a, [0, 0])
        _test_result = pl.store(output, tile_a, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    assert 'memref_addr=4128' in _program_ir(main)


@pytest.mark.parametrize("memory", [pl.MemorySpace.Left, pl.MemorySpace.Right, pl.MemorySpace.Acc])
@pytest.mark.parametrize("layout", [pl.ZZ, pl.NN])
@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_modern_rejects_zz_nn_for_cube_buffers(monkeypatch, arch, memory, layout):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    with pytest.raises(InvalidVal, match="do not support"):

        @pl.jit(auto_mutex=False)
        def create_tile(_jit_entry: pl.DT_INT64):
            tt = pl.TileType(
                shape=[128, 128],
                dtype=pl.DT_FP16,
                target_memory=memory,
                layout=layout,
            )
            tile = pl.make_tile(tt, addr=0x00000)  # noqa: F841

        parse_target_program(create_tile, ir.SectionKind.Vector)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_modern_allows_regular_cube_buffer_layouts(monkeypatch, arch, assert_golden):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=False)
    def create_tile(_jit_entry: pl.DT_INT64):
        tt = pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
        )
        tile = pl.make_tile(tt, addr=0x00000)  # noqa: F841

    create_tile_program = parse_target_program(create_tile, ir.SectionKind.Vector).program
    create_tile = create_tile_program.get_function(create_tile.__name__)
    assert_golden(create_tile)

    body = create_tile.body
    (tile_type,) = (
        target.type
        for stmt in getattr(body, "stmts", (body,))
        if isinstance(stmt, _ir.AssignStmt)
        for target in stmt.targets
        if target.name.removesuffix("_0") == "tile"
    )
    assert isinstance(tile_type.hardware_info, _ir.HardwareInfo)


@pytest.mark.parametrize(
    "memory",
    [
        pl.MemorySpace.Left,
        pl.MemorySpace.Right,
        pl.MemorySpace.ScaleLeft,
        pl.MemorySpace.ScaleRight,
    ],
)
def test_dump_data_rejects_l0a_l0b_buffers(monkeypatch, memory):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    with pytest.raises(NotSupported, match=rf"does not support {memory.name} tiles"):

        @pl.jit(auto_mutex=False)
        def main():
            tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=memory)
            tile = pl.make_tile(tt, addr=0x0000)
            pl.dump_data(tile)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("dtype", [pl.DT_INT4, pl.DT_UINT4, pl.DT_FP4, pl.DT_HF4])
def test_dump_data_rejects_unsupported_dtypes(dtype):
    with pytest.raises(NotSupported, match=rf"does not support DT_{dtype.to_string().upper()}"):

        @pl.jit(auto_mutex=False)
        def main(inp: pl.Tensor[[32], dtype]):
            pl.dump_data(inp)

        parse_target_program(main, ir.SectionKind.Vector)


def test_high_dimensional_nz_load_store_use_last_two_axes_by_default():
    @pl.jit(auto_mutex=False)
    def main(
        inp: pl.Tensor[[2, 3, 64, 64], pl.DT_FP16, pl.NZ],
        out: pl.Tensor[[2, 3, 64, 64], pl.DT_FP16, pl.NZ],
    ):
        tile_type = pl.TileType(
            shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ
        )
        tile = pl.make_tile(tile_type, addr=0x1000)
        pl.load(tile, inp, [1, 2, 16, 16])
        pl.store(out, tile, [1, 2, 16, 16])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)
    ir_text = _program_ir(main)
    assert "block.load" in ir_text
    assert "block.store" in ir_text


def test_store_and_store_tile_with_scaling_tile_use_store_op(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @pl.jit(auto_mutex=False)
    def main(out: pl.Tensor[[64, 64], pl.DT_INT8]):
        acc_type = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024
        )
        scale_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
        acc = pl.make_tile(acc_type, addr=0x0000)
        scale = pl.make_tile(scale_type, addr=0x0000)
        pl.store(out, acc, [0, 0], scale=scale)
        pl.store_tile(out, acc, [0, 0], scale=scale)

    main_program = parse_target_program(main, ir.SectionKind.Cube).program
    main = main_program.get_function(main.__name__)
    ir_text = _program_ir(main)
    assert ir_text.count("block.store") == 2


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("operation_name", ["load", "load_tile"])
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [(pl.DT_FP16, pl.DT_BF16), (pl.DT_INT16, pl.DT_UINT16), (pl.DT_FP32, pl.DT_INT32)],
)
@pytest.mark.parametrize(
    "src_layout,dst_layout,order",
    [
        (pl.ND, pl.NZ, [0, 1]),
        (pl.ND, pl.NZ, [1, 0]),
        (pl.ND, pl.ZN, [1, 0]),
        (pl.NZ, pl.NZ, [0, 1]),
        (pl.ND, pl.ND, [0, 1]),
        (pl.ND, pl.DN, [1, 0]),
    ],
)
def test_mat_load_rejects_dtype_mismatch(
    monkeypatch, arch, operation_name, src_dtype, dst_dtype, src_layout, dst_layout, order,
):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    operation = getattr(pl, operation_name)

    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], src_dtype, src_layout]):
        tile_type = pl.TileType(
            shape=[32, 32], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat, layout=dst_layout
        )
        tile = pl.make_tile(tile_type, addr=0)
        operation(tile, x, [0, 0], order=order)

    with pytest.raises(InvalidType, match=rf"{operation_name}: unsupported layout/dtype combination"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("operation_name", ["load", "load_tile"])
@pytest.mark.parametrize("layout,order", [(pl.ND, [0, 1]), (pl.DN, [1, 0])])
@pytest.mark.parametrize(
    "dtype",
    [
        pl.DT_INT8,
        pl.DT_UINT8,
        pl.DT_FP16,
        pl.DT_BF16,
        pl.DT_INT16,
        pl.DT_UINT16,
        pl.DT_FP32,
        pl.DT_INT32,
        pl.DT_UINT32,
        pl.DT_INT64,
        pl.DT_UINT64,
    ],
)
def test_mat_load_accepts_same_layout_and_dtype(monkeypatch, arch, operation_name, layout, order, dtype):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    operation = getattr(pl, operation_name)

    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], dtype]):
        tile_type = pl.TileType(shape=[32, 32], dtype=dtype, target_memory=pl.MemorySpace.Mat, layout=layout)
        tile = pl.make_tile(tile_type, addr=0)
        operation(tile, x, [0, 0], order=order)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    assert call.args[0].type.dtype == dtype
    assert call.args[1].type.dtype == dtype
    assert bool(ir.get_attributes(call).get("is_transpose", False)) == (layout == pl.DN)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("operation_name", ["load", "load_tile"])
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [(pl.DT_FP16, pl.DT_BF16), (pl.DT_INT16, pl.DT_UINT16), (pl.DT_FP32, pl.DT_INT32)],
)
def test_vec_load_accepts_same_width_dtype_mismatch(monkeypatch, arch, operation_name, src_dtype, dst_dtype):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    operation = getattr(pl, operation_name)

    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], src_dtype]):
        tile_type = pl.TileType(shape=[32, 32], dtype=dst_dtype, target_memory=pl.MemorySpace.Vec, layout=pl.ND)
        tile = pl.make_tile(tile_type, addr=0)
        operation(tile, x, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    assert call.args[0].type.dtype == dst_dtype
    assert call.args[1].type.dtype == src_dtype


def test_high_dimensional_nz_load_rejects_non_final_transfer_axes():
    with pytest.raises(InvalidFormat, match="NZ transfer only supports the last two tensor axes"):

        @pl.jit(auto_mutex=False)
        def main(
            inp: pl.Tensor[[2, 64, 64, 64], pl.DT_FP16, pl.NZ],
        ):
            tile_type = pl.TileType(
                shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ
            )
            tile = pl.make_tile(tile_type, addr=0x1000)
            pl.load(tile, inp, [0, 0, 0, 0], order=[1, 3])

        parse_target_program(main, ir.SectionKind.Vector)


def test_high_dimensional_nz_store_rejects_non_final_transfer_axes():
    with pytest.raises(InvalidFormat, match="NZ transfer only supports the last two tensor axes"):

        @pl.jit(auto_mutex=False)
        def main(
            out: pl.Tensor[[2, 64, 64, 64], pl.DT_FP16, pl.NZ],
        ):
            tile_type = pl.TileType(
                shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ
            )
            tile = pl.make_tile(tile_type, addr=0x1000)
            pl.store(out, tile, [0, 0, 0, 0], order=[1, 3])

        parse_target_program(main, ir.SectionKind.Vector)


def test_single_column_vec_tile_rejects_explicit_nd_with_dn_hint():
    with pytest.raises(
        InvalidFormat,
        match=r"requires layout DN, got ND.*Use layout=pl\.DN",
    ):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(
                shape=[32, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, x, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_single_column_mat_tile_rejects_explicit_nd_with_dn_hint(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    with pytest.raises(
        InvalidFormat,
        match=r"requires layout DN, got ND.*Use layout=pl\.DN, or widen the tile",
    ):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[32, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.ND
            )
            pl.make_tile(tile_type, addr=0x0000)

        parse_target_program(main, ir.SectionKind.Cube)


def test_non_column_dn_load_requires_descending_order():
    with pytest.raises(InvalidFormat, match="load: DN Tile requires a descending order mapping"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, x, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_nz_tensor_to_non_column_dn_tile_reports_layout_incompatibility(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    with pytest.raises(InvalidType, match="load: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP32, pl.NZ]):
            tile_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, x, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_non_column_dn_load_tile_rejects_ascending_order():
    with pytest.raises(InvalidFormat, match="load_tile: DN Tile requires a descending order mapping"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load_tile(tile, x, [0, 0], order=[0, 1])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("operation_name", ["load", "load_tile"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize(
    "memory_space,fractal", [(pl.MemorySpace.Vec, None), (pl.MemorySpace.Vec, 32), (pl.MemorySpace.Mat, None)]
)
def test_load_rejects_strided_contiguous_axis(operation_name, transposed, memory_space, fractal):
    operation = getattr(pl, operation_name)
    tile_shape = [64, 16] if transposed else [16, 64]
    if memory_space == pl.MemorySpace.Mat:
        layout = pl.ZN if transposed else pl.NZ
        section = ir.SectionKind.Cube
    else:
        layout = pl.DN if transposed else pl.ND
        section = ir.SectionKind.Vector
    order = [1, 0] if transposed else [0, 1]

    @pl.jit(arch="3510", auto_mutex=False)
    def main(x: pl.Tensor[[16, 128], pl.DT_FP32]):
        view = pl.make_tensor(x, [16, 64], [128, 2])
        tile_type = pl.TileType(
            shape=tile_shape, dtype=pl.DT_FP32, target_memory=memory_space, layout=layout, fractal=fractal
        )
        tile = pl.make_tile(tile_type, addr=0)
        operation(tile, view, [0, 0], order=order)

    with pytest.raises(InvalidArgument, match=rf"{operation_name}: .*contiguous axis 1, got 2"):
        parse_target_program(main, section)


@pytest.mark.parametrize("memory_space", [pl.MemorySpace.Vec, pl.MemorySpace.Mat])
def test_load_stride_accepts_dynamic_contiguous_stride(memory_space):
    span = ir.Span.unknown()
    inner_stride = ir.ConstInt(-1, pl.DT_INT64, span)
    view = ir.TensorView([ir.ConstInt(128, pl.DT_INT64, span), inner_stride], ir.Layout.ND)
    tensor = ir.Var("x", ir.TensorType([16, 128], pl.DT_FP32, None, view), span)
    layout = pl.NZ if memory_space == pl.MemorySpace.Mat else pl.ND
    tile = tile_ops.make_mutex_tile_expr([16, 64], pl.DT_FP32, memory_space, addr=0, layout=layout)
    memory_ops._validate_load_stride(tile, tensor, [0, 1], False, "load")


@pytest.mark.parametrize(
    "tensor_shape,strides,tile_shape,tile_dims,is_transpose,layout",
    [
        ([2, 128], [128, 1], [2, 64], [0, 1], False, pl.ND),
        ([2, 128], [128, 1], [64, 2], [0, 1], True, pl.DN),
        ([2, 4, 128], [512, 2, 1], [2, 64], [0, 2], False, pl.ND),
        ([2, 128, 4], [512, 1, 2], [2, 64], [0, 1], False, pl.ND),
        ([128, 2], [1, 128], [64, 1], [0, 1], False, pl.DN),
        ([128], [1], [1, 64], None, False, pl.ND),
    ],
)
def test_vec_load_stride_accepts_contiguous_access(
    tensor_shape, strides, tile_shape, tile_dims, is_transpose, layout
):
    span = ir.Span.unknown()
    stride_exprs = [ir.ConstInt(value, pl.DT_INT64, span) for value in strides]
    view = ir.TensorView(stride_exprs, ir.Layout.ND)
    tensor = ir.Var("x", ir.TensorType(tensor_shape, pl.DT_FP32, None, view), span)
    tile = tile_ops.make_mutex_tile_expr(
        tile_shape, pl.DT_FP32, pl.MemorySpace.Vec, addr=0, layout=layout
    )
    memory_ops._validate_load_stride(tile, tensor, tile_dims, is_transpose, "load")


def test_vec_load_stride_rejects_strided_single_column():
    span = ir.Span.unknown()
    view = ir.TensorView([ir.ConstInt(value, pl.DT_INT64, span) for value in [2, 1]], ir.Layout.ND)
    tensor = ir.Var("x", ir.TensorType([128, 2], pl.DT_FP32, None, view), span)
    tile = tile_ops.make_mutex_tile_expr(
        [64, 1], pl.DT_FP32, pl.MemorySpace.Vec, addr=0, layout=pl.DN
    )
    with pytest.raises(InvalidArgument, match=r"load: .*contiguous axis 0, got 2"):
        memory_ops._validate_load_stride(tile, tensor, [0, 1], False, "load")


@pytest.mark.parametrize("transposed", [False, True])
def test_mat_load_stride_accepts_contiguous_access(transposed):
    span = ir.Span.unknown()
    view = ir.TensorView([ir.ConstInt(value, pl.DT_INT64, span) for value in [128, 1]], ir.Layout.ND)
    tensor = ir.Var("x", ir.TensorType([16, 128], pl.DT_FP32, None, view), span)
    shape = [64, 16] if transposed else [16, 64]
    layout = pl.ZN if transposed else pl.NZ
    tile = tile_ops.make_mutex_tile_expr(shape, pl.DT_FP32, pl.MemorySpace.Mat, addr=0, layout=layout)
    memory_ops._validate_load_stride(tile, tensor, [0, 1], transposed, "load")


def test_load_stride_preserves_mx_scale_phase_layout():
    span = ir.Span.unknown()
    view = ir.TensorView([ir.ConstInt(value, pl.DT_INT64, span) for value in [8, 2, 1]], ir.Layout.ND)
    tensor = ir.Var("x", ir.TensorType([16, 4, 2], pl.DT_FP8E8M0, None, view), span)
    tile = tile_ops.make_mutex_tile_expr(
        [16, 8], pl.DT_FP8E8M0, pl.MemorySpace.Mat, addr=0, layout=pl.ZZ, fractal=32
    )
    memory_ops._validate_load_stride(tile, tensor, [0, 1], False, "load")


def test_non_column_dn_load_accepts_descending_order():
    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
        )
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.load(tile, x, [0, 0], order=[1, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    function = program.get_function(main.__name__)
    assert_ir_matches_dump(_find_call(function, "block.load"), _GOLDEN_DIR / "non_column_dn_load.pypto")


def test_non_column_dn_load_tile_accepts_descending_order():
    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(
            shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
        )
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.load_tile(tile, x, [0, 0], order=[1, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    function = program.get_function(main.__name__)
    assert_ir_matches_dump(_find_call(function, "block.load"), _GOLDEN_DIR / "non_column_dn_load.pypto")


@pytest.mark.parametrize("auto_mutex", [False, True])
@pytest.mark.parametrize(
    "order,layout,tile_offsets,expected",
    [
        ([1, 0], pl.ZN, [1, 0], [128, 0]),
        ([1, 0], pl.ZN, [0, 1], [0, 64]),
        ([1, 0], pl.ZN, [1, 1], [128, 64]),
        ([1, 0], pl.ZN, [0, 3], [0, 192]),
        ([0, 1], pl.NZ, [1, 1], [64, 128]),
    ],
)
def test_load_tile_nonsquare_offsets(auto_mutex, order, layout, tile_offsets, expected):
    @pl.jit(auto_mutex=auto_mutex)
    def main(x: pl.Tensor[[256, 256], pl.DT_FP16]):
        tile_type = pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=layout
        )
        tile = pl.make_tile(tile_type, addr=0)
        pl.load_tile(tile, x, tile_offsets, order=order)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    assert [offset.value for offset in call.args[2].elements] == expected
    attrs = ir.get_attributes(call)
    assert bool(attrs.get("is_transpose", False)) == (order == [1, 0])
    assert list(attrs["tile_dims"]) == [0, 1]


@pytest.mark.parametrize("auto_mutex", [False, True])
def test_load_tile_nonsquare_offsets_with_default_order(auto_mutex):
    @pl.jit(auto_mutex=auto_mutex)
    def main(x: pl.Tensor[[256, 256], pl.DT_FP16]):
        tile_type = pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        )
        tile = pl.make_tile(tile_type, addr=0)
        pl.load_tile(tile, x, [1, 1])

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    assert [offset.value for offset in call.args[2].elements] == [64, 128]
    attrs = ir.get_attributes(call)
    assert "is_transpose" not in attrs
    assert "tile_dims" not in attrs


def test_load_tile_transposed_high_dim_offsets():
    @pl.jit(auto_mutex=True)
    def main(x: pl.Tensor[[2, 256, 3, 256], pl.DT_FP16]):
        tile_type = pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN, valid_shape=[32, 64],
        )
        tile = pl.make_tile(tile_type, addr=0)
        pl.load_tile(tile, x, [1, 1, 2, 1], order=[3, 1])

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    assert [offset.value for offset in call.args[2].elements] == [1, 128, 2, 64]
    attrs = ir.get_attributes(call)
    assert attrs["is_transpose"]
    assert list(attrs["tile_dims"]) == [1, 3]


def test_if_merged_non_column_dn_load_requires_descending_order():
    with pytest.raises(InvalidFormat, match="load: DN Tile requires a descending order mapping"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP32], flag: pl.Tensor[[1, 1], pl.DT_INT32]):
            tile_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            a = pl.make_tile(tile_type, addr=0x0000)
            b = pl.make_tile(tile_type, addr=0x1000)
            if flag[0, 0] > 0:
                tile = a
            else:
                tile = b
            pl.load(tile, x, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


# ===========================================================================
# order kwarg length / rank-1 validation (load / store paths)
# ===========================================================================


def test_load_rejects_length1_order():
    with pytest.raises(InvalidShape, match=r"load: order must name 2 axes .*got \[0\]"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0, 0], order=[0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_rejects_empty_order():
    with pytest.raises(InvalidShape, match=r"load: order must name 2 axes .*got \[\]"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0, 0], order=[])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_rejects_merged_order_for_vec_destination():
    """Three-axis loads require L1 and diagnose unsupported UB destinations."""
    with pytest.raises(InvalidArgument, match=r"load: merged-row loads currently require a Mat \(L1\) destination"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[4, 64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0, 0, 0], order=[0, 1, 2])

        parse_target_program(main, ir.SectionKind.Vector)


def test_store_rejects_length1_order():
    with pytest.raises(InvalidShape, match=r"store: order must name 2 axes, got \[0\]"):

        @pl.jit(auto_mutex=False)
        def main(out: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.store(out, tile, [0, 0], order=[0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_rejects_order_on_rank1_tensor():
    """Rank-1 tensors express the axis mapping through the Tile shape; order has no meaning."""
    with pytest.raises(InvalidArgument, match="load: order is not supported for rank-1 Tensors"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[1024], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[1, 1024], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0], order=[0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_rank1_load_without_order_accepted():
    """The no-order rank-1 path must keep working: the axis mapping comes from the tile shape."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[1024], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 1024], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.load(tile, a, [0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    ir_str = _program_ir(main_program.get_function(main.__name__))
    assert "block.load" in ir_str
    assert "tile_dims" not in ir_str


def test_load_accepts_explicit_2_element_order():
    """A spelled-out legal order is preserved into the IR kwargs verbatim."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.load(tile, a, [0, 0], order=[0, 1])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    ir_str = _program_ir(main_program.get_function(main.__name__))
    assert "block.load" in ir_str
    assert "tile_dims=[0, 1]" in ir_str


def test_load_order_value_range_still_enforced():
    with pytest.raises(InvalidShape, match="order axis 2 is out of range for Tensor rank 2"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0, 0], order=[0, 2])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_order_uniqueness_still_enforced():
    with pytest.raises(InvalidShape, match="order axes must be unique"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load(tile, a, [0, 0], order=[0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_tile_rejects_length1_order():
    with pytest.raises(InvalidShape, match=r"load_tile: order must name 2 axes, got \[0\]"):

        @pl.jit(auto_mutex=False)
        def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.load_tile(tile, a, [0, 0], order=[0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_load_tile_accepts_explicit_2_element_order():
    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.load_tile(tile, a, [0, 0], order=[0, 1])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    ir_str = _program_ir(main_program.get_function(main.__name__))
    assert "block.load" in ir_str
    assert "tile_dims=[0, 1]" in ir_str


def test_store_accepts_explicit_2_element_order():
    @pl.jit(auto_mutex=False)
    def main(out: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.store(out, tile, [0, 0], order=[0, 1])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    ir_str = _program_ir(main_program.get_function(main.__name__))
    assert "block.store" in ir_str


def test_store_tile_rejects_length1_order():
    with pytest.raises(InvalidShape, match=r"store_tile: order must name 2 axes, got \[0\]"):

        @pl.jit(auto_mutex=False)
        def main(out: pl.Tensor[[64, 64], pl.DT_FP32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.store_tile(out, tile, [0, 0], order=[0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_store_tile_accepts_explicit_2_element_order():
    @pl.jit(auto_mutex=False)
    def main(out: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.store_tile(out, tile, [0, 0], order=[0, 1])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    ir_str = _program_ir(main_program.get_function(main.__name__))
    assert "block.store" in ir_str


# ---------------------------------------------------------------------------
# Expand scalar dtype contract
# ---------------------------------------------------------------------------


def test_expand_mul_rejects_scalar_dtype_mismatch():
    with pytest.raises(InvalidType, match="expand_mul: dtype mismatch"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            scalar_type = pl.TileType(shape=[128, 1], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            out_type = pl.TileType(shape=[128, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            src = pl.make_tile(src_type, addr=0x0000)
            scalar = pl.make_tile(scalar_type, addr=0x10000)
            out = pl.make_tile(out_type, addr=0x20000)
            pl.expand_mul(out, src, scalar, dim=0)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dst_dtype", [pl.DT_FP8E4M3FN, pl.DT_FP8E5M2])
@pytest.mark.parametrize(
    "mode",
    [
        pl.RoundMode.CAST_ROUND,
        pl.RoundMode.CAST_FLOOR,
        pl.RoundMode.CAST_CEIL,
        pl.RoundMode.CAST_TRUNC,
        pl.RoundMode.CAST_ODD,
    ],
)
def test_cast_fp32_to_fp8_rejects_direction_rounding(mode, dst_dtype):
    # The f32->fp8 CCE intrinsic takes ROUND_R only, so pto-isa's cast32to8 drops the mode.
    # Requesting anything else has to fail here instead of silently rounding to nearest even.
    with pytest.raises(InvalidType, match=r"only supports CAST_RINT/CAST_NONE"):

        @pl.jit(auto_mutex=False)
        def main(src: pl.Tensor[[1, 64], pl.DT_FP32], output: pl.Tensor[[1, 64], dst_dtype]):
            src_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32)
            dst_type = pl.TileType(shape=[1, 64], dtype=dst_dtype)
            src_tile = pl.make_tile(src_type, addr=0x0000)
            dst_tile = pl.make_tile(dst_type, addr=0x0100)
            pl.load(src_tile, src, [0, 0])
            pl.cast(dst_tile, src_tile, mode=mode)
            _test_result = pl.store(output, dst_tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_cast_fp32_to_fp8_defaults_to_rint():
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[1, 64], pl.DT_FP32], output: pl.Tensor[[1, 64], pl.DT_FP8E5M2]):
        src_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32)
        dst_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP8E5M2)
        src_tile = pl.make_tile(src_type, addr=0x0000)
        dst_tile = pl.make_tile(dst_type, addr=0x0100)
        pl.load(src_tile, src, [0, 0])
        pl.cast(dst_tile, src_tile)
        _test_result = pl.store(output, dst_tile, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.cast")

    assert int(call.kwargs["mode"]) == int(pl.RoundMode.CAST_RINT)


@pytest.mark.parametrize("mode", [pl.RoundMode.CAST_NONE, pl.RoundMode.CAST_RINT])
def test_cast_fp32_to_fp8_accepts_explicit_nearest_even_modes(mode):
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[1, 64], pl.DT_FP32], output: pl.Tensor[[1, 64], pl.DT_FP8E5M2]):
        src_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32)
        dst_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP8E5M2)
        src_tile = pl.make_tile(src_type, addr=0x0000)
        dst_tile = pl.make_tile(dst_type, addr=0x0100)
        pl.load(src_tile, src, [0, 0])
        pl.cast(dst_tile, src_tile, mode=mode)
        _test_result = pl.store(output, dst_tile, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.cast")

    assert int(call.kwargs["mode"]) == int(mode)


def test_cast_fp32_to_fp16_keeps_direction_rounding():
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[1, 64], pl.DT_FP32], output: pl.Tensor[[1, 64], pl.DT_FP16]):
        src_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32)
        dst_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP16)
        src_tile = pl.make_tile(src_type, addr=0x0000)
        dst_tile = pl.make_tile(dst_type, addr=0x0100)
        pl.load(src_tile, src, [0, 0])
        pl.cast(dst_tile, src_tile, mode=pl.RoundMode.CAST_FLOOR)
        _test_result = pl.store(output, dst_tile, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.cast")

    assert int(call.kwargs["mode"]) == int(pl.RoundMode.CAST_FLOOR)


def test_axpy_rejects_multiplier_the_half_scalar_cannot_hold():
    # TAXPY keeps the multiplier in the src dtype on the fp16->fp32 path, so an FP32-finite
    # 70000.0 saturates to inf in the fp16 scalar.
    with pytest.raises(OutOfRange, match=r"pl\.axpy"):

        @pl.jit(auto_mutex=False)
        def main(src: pl.Tensor[[64, 64], pl.DT_FP16], output: pl.Tensor[[64, 64], pl.DT_FP32]):
            src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16)
            out_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32)
            src_tile = pl.make_tile(src_type, addr=0x0000)
            out_tile = pl.make_tile(out_type, addr=0x4000)
            pl.load(src_tile, src, [0, 0])
            pl.axpy(out_tile, src_tile, 70000.0)
            _test_result = pl.store(output, out_tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_cast_rejects_src_valid_region_smaller_than_out():
    # cast.md: src's valid region must cover the out.valid_shape conversion region.
    with pytest.raises(InvalidShape, match=r"does not cover"):

        @pl.jit(auto_mutex=False)
        def main(src: pl.Tensor[[64, 64], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP32]):
            src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, valid_shape=[64, 64])
            dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, valid_shape=[64, 128])
            src_tile = pl.make_tile(src_type, addr=0x0000)
            dst_tile = pl.make_tile(dst_type, addr=0x4000)
            pl.load(src_tile, src, [0, 0])
            pl.cast(dst_tile, src_tile, mode=pl.RoundMode.CAST_NONE)
            _test_result = pl.store(output, dst_tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "out_dtype, expected_mode",
    [
        (pl.DT_FP8E4M3FN, pl.RoundMode.CAST_RINT),
        (pl.DT_FP8E5M2, pl.RoundMode.CAST_RINT),
        (pl.DT_FP16, pl.RoundMode.CAST_ROUND),
    ],
)
def test_cast_explicit_none_mode_resolves_like_omitted(out_dtype, expected_mode):
    # An explicitly passed None arrives as the argument checker's NoneType placeholder,
    # not as the Python None of an omitted kwarg; it must resolve through the same
    # per-path default instead of leaking the placeholder into the op call.
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[1, 64], pl.DT_FP32], output: pl.Tensor[[1, 64], out_dtype]):
        src_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32)
        dst_type = pl.TileType(shape=[1, 64], dtype=out_dtype)
        src_tile = pl.make_tile(src_type, addr=0x0000)
        dst_tile = pl.make_tile(dst_type, addr=0x0100)
        pl.load(src_tile, src, [0, 0])
        pl.cast(dst_tile, src_tile, mode=None)
        _test_result = pl.store(output, dst_tile, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.cast")

    assert int(call.kwargs["mode"]) == int(expected_mode)


# ---------------------------------------------------------------------------
# histogram layout contract
# ---------------------------------------------------------------------------


def test_histogram_u16_idx_requires_dn():
    with pytest.raises(InvalidFormat, match=r"histogram: idx must use layout DN"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[32, 128], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            idx_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            dst_type = pl.TileType(
                shape=[32, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(src_type, addr=0x0000)
            idx = pl.make_tile(idx_type, addr=0x3000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.histogram(dst, src, idx, is_msb=False)

        parse_target_program(main, ir.SectionKind.Vector)


def test_histogram_u32_lsb_idx_requires_nd():
    with pytest.raises(InvalidFormat, match=r"histogram: idx must use layout ND"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            idx_type = pl.TileType(
                shape=[32, 64], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            dst_type = pl.TileType(
                shape=[64, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(src_type, addr=0x0000)
            idx = pl.make_tile(idx_type, addr=0x4000)
            dst = pl.make_tile(dst_type, addr=0x5000)
            pl.histogram(dst, src, idx, is_msb=False)

        parse_target_program(main, ir.SectionKind.Vector)


def test_histogram_src_requires_nd():
    with pytest.raises(InvalidFormat, match=r"histogram: src must use layout ND"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[32, 128], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            idx_type = pl.TileType(
                shape=[32, 1], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec, layout=pl.DN
            )
            dst_type = pl.TileType(
                shape=[32, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
            )
            src = pl.make_tile(src_type, addr=0x0000)
            idx = pl.make_tile(idx_type, addr=0x3000)
            dst = pl.make_tile(dst_type, addr=0x4000)
            pl.histogram(dst, src, idx, is_msb=False)

        parse_target_program(main, ir.SectionKind.Vector)


def test_histogram_u16_msb_skips_idx_layout():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[32, 128], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        idx_type = pl.TileType(
            shape=[1, 32], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        dst_type = pl.TileType(
            shape=[32, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        src = pl.make_tile(src_type, addr=0x0000)
        idx = pl.make_tile(idx_type, addr=0x3000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.histogram(dst, src, idx, is_msb=True)

    parse_target_program(main, ir.SectionKind.Vector)


def test_histogram_u32_msb_skips_idx_layout():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[64, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        idx_type = pl.TileType(
            shape=[64, 1], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec, layout=pl.DN
        )
        dst_type = pl.TileType(
            shape=[64, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec, layout=pl.ND
        )
        src = pl.make_tile(src_type, addr=0x0000)
        idx = pl.make_tile(idx_type, addr=0x4000)
        dst = pl.make_tile(dst_type, addr=0x5000)
        pl.histogram(dst, src, idx, is_msb=True)

    parse_target_program(main, ir.SectionKind.Vector)


# ---------------------------------------------------------------------------
# mrgsort block_len contract
# ---------------------------------------------------------------------------


def test_mrgsort_rejects_misaligned_block_len():
    with pytest.raises(InvalidArgument, match=r"block_len \* sizeof.*multiple of 8"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
            )
            dst_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x1000)
            pl.mrgsort(dst, src, block_len=251)

        parse_target_program(main, ir.SectionKind.Vector)


def test_mrgsort_rejects_out_of_range_records():
    with pytest.raises(OutOfRange, match=r"must be in \[1, 4095\]"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
            )
            dst_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x1000)
            pl.mrgsort(dst, src, block_len=0)

        parse_target_program(main, ir.SectionKind.Vector)


def test_mrgsort_accepts_valid_block_len():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(
            shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
        )
        dst_type = pl.TileType(
            shape=[1, 1024], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x1000)
        pl.mrgsort(dst, src, block_len=256)

    parse_target_program(main, ir.SectionKind.Vector)


def test_mrgsort_rejects_fp32_odd_block_len():
    with pytest.raises(InvalidArgument, match=r"block_len \* sizeof.*multiple of 8"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            )
            dst_type = pl.TileType(
                shape=[1, 1024], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x2000)
            pl.mrgsort(dst, src, block_len=3)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dtype", [pl.DT_FP4E2M1, pl.DT_FP4E1M2])
def test_gathermask_rejects_unsupported_dtype(dtype):
    with pytest.raises(InvalidType, match="gathermask: unsupported dtype"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[64, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            out = pl.make_tile(tile_type, addr=0x4000)
            pl.gathermask(out, src, pattern_mode=1)

        parse_target_program(main, ir.SectionKind.Vector)


def _build_gather_index_form(src_dtype, idx_dtype):
    """Trace ``pl.gather(out, src, indices)`` (index form) with the given tile dtypes."""

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[64, 128], dtype=src_dtype, target_memory=pl.MemorySpace.Vec)
        idx_type = pl.TileType(shape=[64, 128], dtype=idx_dtype, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        idx = pl.make_tile(idx_type, addr=0x4000)
        out = pl.make_tile(src_type, addr=0x8000)
        pl.gather(out, src, idx)

    return parse_target_program(main, ir.SectionKind.Vector).program


@pytest.mark.parametrize("src_dtype", [pl.DT_INT8, pl.DT_UINT8])
@pytest.mark.parametrize("idx_dtype", [pl.DT_INT32, pl.DT_UINT32])
def test_gather_rejects_32bit_index_for_8bit_data(src_dtype, idx_dtype):
    """TGATHER expects b16 indices for b8 data, so wider index tiles are rejected up front."""
    with pytest.raises(InvalidType, match="gather: 8-bit data requires a 16-bit index tile"):
        _build_gather_index_form(src_dtype, idx_dtype)


@pytest.mark.parametrize("src_dtype", [pl.DT_INT64, pl.DT_UINT64])
@pytest.mark.parametrize("idx_dtype", [pl.DT_INT16, pl.DT_UINT16])
def test_gather_rejects_16bit_index_for_64bit_data(src_dtype, idx_dtype):
    """TGATHER expects b32 indices for b64 data, so narrower index tiles are rejected up front."""
    with pytest.raises(InvalidType, match="gather: 64-bit data requires a 32-bit index tile"):
        _build_gather_index_form(src_dtype, idx_dtype)


@pytest.mark.parametrize(
    "src_dtype, idx_dtype",
    [
        (pl.DT_INT8, pl.DT_INT16),
        (pl.DT_UINT8, pl.DT_UINT16),
        (pl.DT_INT16, pl.DT_INT32),
        (pl.DT_FP16, pl.DT_INT32),
        (pl.DT_INT32, pl.DT_INT16),
        (pl.DT_INT64, pl.DT_INT32),
    ],
)
def test_gather_accepts_supported_index_widths(src_dtype, idx_dtype):
    """b8 data takes b16 indices, b64 data takes b32 indices and b16/b32 data takes either."""
    program = _build_gather_index_form(src_dtype, idx_dtype)
    assert _find_call(program.get_function("main"), "block.gather") is not None


@pytest.mark.parametrize("src_dtype, idx_dtype", [(pl.DT_INT8, pl.DT_INT16), (pl.DT_FP16, pl.DT_INT32)])
def test_gather_rejects_offset_in_index_form(src_dtype, idx_dtype):
    """offset only applies to the compare form, so passing it in index form is rejected instead of ignored."""

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[64, 128], dtype=src_dtype, target_memory=pl.MemorySpace.Vec)
        idx_type = pl.TileType(shape=[64, 128], dtype=idx_dtype, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        idx = pl.make_tile(idx_type, addr=0x4000)
        out = pl.make_tile(src_type, addr=0x8000)
        pl.gather(out, src, idx, offset=16)

    with pytest.raises(InvalidVal, match="gather: 'offset' is only supported in the compare form"):
        parse_target_program(main, ir.SectionKind.Vector)


def test_gather_cmp_accepts_offset():
    """offset is kept as a compare-form kwarg; it is added to each collected index."""

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src = pl.make_tile(
            pl.TileType(shape=[1, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec), addr=0x0000
        )
        k_value = pl.make_tile(
            pl.TileType(shape=[1, 16], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=0x0400
        )
        out = pl.make_tile(
            pl.TileType(shape=[1, 128], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x0800
        )
        cdst = pl.make_tile(
            pl.TileType(shape=[1, 16], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x0c00
        )
        tmp = pl.make_tile(
            pl.TileType(shape=[1, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x1000
        )
        pl.gather(out, src, k_value, cdst, tmp, cmp_mode=0, offset=16)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert _find_call(program.get_function("main"), "block.gather").kwargs["offset"] == 16


@pytest.mark.parametrize("src_dtype", [pl.DT_FP4E2M1, pl.DT_FP4E1M2, pl.DT_INT4, pl.DT_UINT4, pl.DT_BOOL])
def test_gather_rejects_unsupported_index_form_src_dtype(src_dtype):
    """TGATHER has no overload for sub-byte or bool data, so they are rejected up front."""
    with pytest.raises(InvalidType, match="gather: unsupported dtype"):
        _build_gather_index_form(src_dtype, pl.DT_INT16)


def _build_gather_cmp_form(src_dtype, k_dtype, cdst_dtype, cmp_mode):
    """Trace ``pl.gather(out, src, k, cdst, tmp, cmp_mode=...)`` (compare form) with the given tile dtypes."""

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src = pl.make_tile(
            pl.TileType(shape=[1, 128], dtype=src_dtype, target_memory=pl.MemorySpace.Vec), addr=0x0000
        )
        k_value = pl.make_tile(
            pl.TileType(shape=[1, 16], dtype=k_dtype, target_memory=pl.MemorySpace.Vec), addr=0x0400
        )
        out = pl.make_tile(
            pl.TileType(shape=[1, 128], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x0800
        )
        cdst = pl.make_tile(
            pl.TileType(shape=[1, 16], dtype=cdst_dtype, target_memory=pl.MemorySpace.Vec), addr=0x0c00
        )
        tmp = pl.make_tile(
            pl.TileType(shape=[1, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x1000
        )
        pl.gather(out, src, k_value, cdst, tmp, cmp_mode=cmp_mode)

    return parse_target_program(main, ir.SectionKind.Vector).program


@pytest.mark.parametrize("src_dtype", [pl.DT_INT64, pl.DT_BF16, pl.DT_FP8E4M3FN])
def test_gather_cmp_rejects_unsupported_src_dtype(src_dtype):
    """The compare path has no 64-bit, bfloat16 or fp8 overloads."""
    with pytest.raises(InvalidType, match="gather: unsupported dtype"):
        _build_gather_cmp_form(src_dtype, pl.DT_UINT32, pl.DT_UINT32, 0)


@pytest.mark.parametrize("src_dtype, k_dtype", [(pl.DT_FP32, pl.DT_INT16), (pl.DT_FP16, pl.DT_FP32)])
def test_gather_cmp_rejects_unsupported_k_value_dtype(src_dtype, k_dtype):
    """k_value must use the src dtype or uint16/uint32."""
    with pytest.raises(InvalidType, match="gather: k_value tile must use the src dtype"):
        _build_gather_cmp_form(src_dtype, k_dtype, pl.DT_UINT32, 0)


@pytest.mark.parametrize("cdst_dtype", [pl.DT_INT16, pl.DT_FP32])
def test_gather_cmp_rejects_unsupported_cdst_dtype(cdst_dtype):
    """Row counts are written as 32-bit values, so the counter tile must be int32/uint32."""
    with pytest.raises(InvalidType, match="gather: unsupported dtype"):
        _build_gather_cmp_form(pl.DT_INT16, pl.DT_UINT16, cdst_dtype, 0)


def test_gather_cmp_rejects_gt_mode_for_uint16_data():
    """uint16 data has no greater-than compare path and would fall back to equality."""
    with pytest.raises(InvalidType, match="gather: 16-bit unsigned data supports only cmp_mode=0"):
        _build_gather_cmp_form(pl.DT_UINT16, pl.DT_UINT16, pl.DT_UINT32, 4)


@pytest.mark.parametrize(
    "src_dtype, k_dtype, cmp_mode",
    [
        (pl.DT_INT16, pl.DT_UINT16, 4),
        (pl.DT_INT16, pl.DT_INT16, 0),
        (pl.DT_UINT16, pl.DT_UINT16, 0),
        (pl.DT_FP16, pl.DT_FP16, 4),
        (pl.DT_FP32, pl.DT_UINT32, 0),
        (pl.DT_INT8, pl.DT_UINT32, 4),
    ],
)
def test_gather_cmp_accepts_supported_dtypes(src_dtype, k_dtype, cmp_mode):
    """Compare-form sources pair with a same-dtype or uint16/uint32 k-value tile."""
    program = _build_gather_cmp_form(src_dtype, k_dtype, pl.DT_UINT32, cmp_mode)
    assert _find_call(program.get_function("main"), "block.gather") is not None


def _build_abs(dtype):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[64, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x4000)
        pl.abs(out, src)

    return parse_target_program(main, ir.SectionKind.Vector).program


def _build_neg(dtype):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[64, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x4000)
        pl.neg(out, src)

    return parse_target_program(main, ir.SectionKind.Vector).program


def test_abs_accepts_int64():
    """TABS routes int64 through Int64Unary, so DT_INT64 tiles are accepted."""
    program = _build_abs(pl.DT_INT64)
    assert _find_call(program.get_function("main"), "block.abs") is not None


@pytest.mark.parametrize("dtype", [pl.DT_UINT8, pl.DT_UINT16, pl.DT_UINT32, pl.DT_UINT64, pl.DT_BF16])
def test_abs_rejects_unsupported_dtype(dtype):
    """TABS has no unsigned or bfloat16 overload."""
    with pytest.raises(InvalidType, match="abs: unsupported dtype"):
        _build_abs(dtype)


@pytest.mark.parametrize("dtype", [pl.DT_INT64, pl.DT_UINT64])
def test_neg_accepts_64bit_dtype(dtype):
    """TNEG lowers to TMULS(-1), whose Int64Scalar path covers int64/uint64."""
    program = _build_neg(dtype)
    assert _find_call(program.get_function("main"), "block.neg") is not None


@pytest.mark.parametrize("dtype", [pl.DT_INT8, pl.DT_UINT8])
def test_neg_rejects_unsupported_dtype(dtype):
    """TMULS has no 8-bit scalar path."""
    with pytest.raises(InvalidType, match="neg: unsupported dtype"):
        _build_neg(dtype)


@pytest.mark.parametrize("dtype", [pl.DT_INT64, pl.DT_UINT64])
def test_partmul_rejects_64bit_dtype(dtype):
    with pytest.raises(InvalidType, match="partmul: unsupported dtype"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[64, 128], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            src0 = pl.make_tile(tile_type, addr=0x0000)
            src1 = pl.make_tile(tile_type, addr=0x4000)
            out = pl.make_tile(tile_type, addr=0x8000)
            pl.partmul(out, src0, src1)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dtype", [pl.DT_INT8, pl.DT_UINT8])
def test_expand_mul_rejects_8bit_dtype(dtype):
    with pytest.raises(InvalidType, match="expand_mul: unsupported dtype"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[64, 128], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            vec_type = pl.TileType(
                shape=[64, 1], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            vec = pl.make_tile(vec_type, addr=0x8000)
            out = pl.make_tile(tile_type, addr=0x10000)
            pl.expand_mul(out, src, vec, dim=0)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dtype", [pl.DT_INT8, pl.DT_UINT8, pl.DT_BF16])
def test_expand_div_rejects_unsupported_dtype(dtype):
    with pytest.raises(InvalidType, match="expand_div: unsupported dtype"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(
                shape=[64, 128], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            vec_type = pl.TileType(
                shape=[64, 1], dtype=dtype, target_memory=pl.MemorySpace.Vec
            )
            src = pl.make_tile(tile_type, addr=0x0000)
            vec = pl.make_tile(vec_type, addr=0x8000)
            out = pl.make_tile(tile_type, addr=0x10000)
            pl.expand_div(out, src, vec, dim=0)

        parse_target_program(main, ir.SectionKind.Vector)


# ---------------------------------------------------------------------------
# Shift amount domain (shl/shr)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,value,match",
    [
        (pl.DT_INT8, 100, r"pl\.shl shift amount must be at most 7, got 100"),
        (pl.DT_INT8, 8, r"pl\.shl shift amount must be at most 7, got 8"),
        (pl.DT_INT32, 40, r"pl\.shl shift amount must be at most 31, got 40"),
        (pl.DT_INT32, -1, r"pl\.shl shift amount must be at least 0, got -1"),
        (pl.DT_UINT16, 16, r"pl\.shl shift amount must be at most 15, got 16"),
    ],
)
def test_shl_rejects_literal_outside_lhs_width(dtype, value, match):
    with pytest.raises(InvalidVal, match=match):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[1, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
            lhs = pl.make_tile(tile_type, addr=0x0000)
            out = pl.make_tile(tile_type, addr=0x1000)
            with pl.section_vector():
                pl.shl(out, lhs, value)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "dtype,value,match",
    [
        (pl.DT_INT32, 40, r"pl\.shr shift amount must be at most 31, got 40"),
        (pl.DT_INT32, -1, r"pl\.shr shift amount must be at least 0, got -1"),
    ],
)
def test_shr_rejects_literal_outside_lhs_width(dtype, value, match):
    with pytest.raises(InvalidVal, match=match):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tile_type = pl.TileType(shape=[1, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
            lhs = pl.make_tile(tile_type, addr=0x0000)
            out = pl.make_tile(tile_type, addr=0x1000)
            with pl.section_vector():
                pl.shr(out, lhs, value)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("dtype,value", [(pl.DT_INT32, 0), (pl.DT_INT32, 31), (pl.DT_INT8, 7)])
def test_shl_accepts_literal_inside_lhs_width(dtype, value):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x1000)
        with pl.section_vector():
            pl.shl(out, lhs, value)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.shls" in str(program.get_function(main.__name__))


@pytest.mark.parametrize("value", [0, 31])
def test_shr_accepts_literal_inside_lhs_width(value):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x1000)
        with pl.section_vector():
            pl.shr(out, lhs, value)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.shrs" in str(program.get_function(main.__name__))


def test_shl_runtime_scalar_stays_unchecked():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64, amount: pl.DT_INT32):
        tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x1000)
        with pl.section_vector():
            pl.shl(out, lhs, amount)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.shls" in str(program.get_function(main.__name__))


def test_shr_tile_rhs_stays_unchecked():
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tile_type, addr=0x0000)
        rhs = pl.make_tile(tile_type, addr=0x0800)
        out = pl.make_tile(tile_type, addr=0x1000)
        with pl.section_vector():
            pl.shr(out, lhs, rhs)

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.shr" in str(program.get_function(main.__name__))


# ---------------------------------------------------------------------------
# Runtime scalar dtype contract (axpy / cmps)
# ---------------------------------------------------------------------------


def test_axpy_rejects_runtime_scalar_of_mismatched_dtype():
    # A runtime scalar keeps the dtype it was declared with, so an INT64 Var multiplier
    # against an FP16 src is rejected instead of silently reaching the hardware.
    with pytest.raises(
        InvalidType, match=r"pl\.axpy multiplier: unsupported dtype int64, supported: fp16"
    ):

        @pl.jit(auto_mutex=False)
        def main(src: pl.Tensor[[64, 64], pl.DT_FP16], alpha: pl.DT_INT64, output: pl.Tensor[[64, 64], pl.DT_FP16]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            src_tile = pl.make_tile(tile_type, addr=0x0000)
            out_tile = pl.make_tile(tile_type, addr=0x2000)
            pl.load(src_tile, src, [0, 0])
            pl.axpy(out_tile, src_tile, alpha)
            _test_result = pl.store(output, out_tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_axpy_accepts_runtime_scalar_matching_src_dtype():
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[64, 64], pl.DT_FP16], alpha: pl.DT_FP16, output: pl.Tensor[[64, 64], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src_tile = pl.make_tile(tile_type, addr=0x0000)
        out_tile = pl.make_tile(tile_type, addr=0x2000)
        pl.load(src_tile, src, [0, 0])
        pl.axpy(out_tile, src_tile, alpha)
        _test_result = pl.store(output, out_tile, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.axpy" in str(program.get_function(main.__name__))


def test_axpy_half_upconvert_path_rejects_fp32_runtime_scalar():
    # On the fp16->fp32 path TAXPY keeps a half scalar, so the multiplier's runtime
    # dtype has to stay fp16 (the src dtype) rather than the out dtype.
    with pytest.raises(
        InvalidType, match=r"pl\.axpy multiplier: unsupported dtype fp32, supported: fp16"
    ):

        @pl.jit(auto_mutex=False)
        def main(
            src: pl.Tensor[[64, 64], pl.DT_FP16],
            alpha: pl.DT_FP32,
            output: pl.Tensor[[64, 64], pl.DT_FP32],
        ):
            src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            out_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            src_tile = pl.make_tile(src_type, addr=0x0000)
            out_tile = pl.make_tile(out_type, addr=0x2000)
            pl.load(src_tile, src, [0, 0])
            pl.axpy(out_tile, src_tile, alpha)
            _test_result = pl.store(output, out_tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_axpy_half_upconvert_path_accepts_fp16_runtime_scalar():
    @pl.jit(auto_mutex=False)
    def main(
        src: pl.Tensor[[64, 64], pl.DT_FP16],
        alpha: pl.DT_FP16,
        output: pl.Tensor[[64, 64], pl.DT_FP32],
    ):
        src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        out_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src_tile = pl.make_tile(src_type, addr=0x0000)
        out_tile = pl.make_tile(out_type, addr=0x2000)
        pl.load(src_tile, src, [0, 0])
        pl.axpy(out_tile, src_tile, alpha)
        _test_result = pl.store(output, out_tile, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.axpy" in str(program.get_function(main.__name__))


def test_axpy_runtime_scalar_rejection_keeps_literal_path():
    # A literal settles in the IR storage dtypes, so it keeps being checked by value
    # representability only -- an in-range fp16 multiplier still builds.
    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor[[64, 64], pl.DT_FP16], output: pl.Tensor[[64, 64], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src_tile = pl.make_tile(tile_type, addr=0x0000)
        out_tile = pl.make_tile(tile_type, addr=0x2000)
        pl.load(src_tile, src, [0, 0])
        pl.axpy(out_tile, src_tile, 2.0)
        _test_result = pl.store(output, out_tile, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.axpy" in str(program.get_function(main.__name__))


def test_cmps_rejects_runtime_scalar_of_mismatched_dtype():
    # A runtime comparison operand keeps the dtype it was declared with, so an INT64
    # Var against an FP16 lhs is rejected instead of slipping through the literal check.
    with pytest.raises(
        InvalidType, match=r"pl\.cmps comparison operand: unsupported dtype int64, supported: fp16"
    ):

        @pl.jit(auto_mutex=False)
        def main(
            src: pl.Tensor[[32, 32], pl.DT_FP16],
            scalar: pl.DT_INT64,
            output: pl.Tensor[[32, 32], pl.DT_UINT8],
        ):
            tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            mask_type = pl.TileType(shape=[32, 32], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
            tile_a = pl.make_tile(tile_type, addr=0x0000)
            mask = pl.make_tile(mask_type, addr=0x1000)
            pl.load(tile_a, src, [0, 0])
            pl.eq(mask, tile_a, scalar)
            _test_result = pl.store(output, mask, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


def test_cmps_accepts_runtime_scalar_matching_lhs_dtype():
    @pl.jit(auto_mutex=False)
    def main(
        src: pl.Tensor[[32, 32], pl.DT_FP16],
        scalar: pl.DT_FP16,
        output: pl.Tensor[[32, 32], pl.DT_UINT8],
    ):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        mask_type = pl.TileType(shape=[32, 32], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        tile_a = pl.make_tile(tile_type, addr=0x0000)
        mask = pl.make_tile(mask_type, addr=0x1000)
        pl.load(tile_a, src, [0, 0])
        pl.eq(mask, tile_a, scalar)
        _test_result = pl.store(output, mask, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert "block.cmps" in str(program.get_function(main.__name__))


# ---------------------------------------------------------------------------
# Integer tile scalar operand contract
# ---------------------------------------------------------------------------


def _tile_scalar_kernel(
    operation_name, scalar, *, use_runtime_scalar=False, tile_dtype=pl.DT_INT32, scalar_dtype=pl.DT_FP32
):
    operation = getattr(pl, operation_name)
    is_comparison = operation_name in ("eq", "ne", "lt", "le", "gt", "ge")
    is_select = operation_name == "select"

    @pl.jit(auto_mutex=False)
    def main(
        fp32_amount: pl.DT_FP32,
        int16_amount: pl.DT_INT16,
        int64_amount: pl.DT_INT64,
        uint32_amount: pl.DT_UINT32,
        fp16_amount: pl.DT_FP16,
        int32_amount: pl.DT_INT32,
    ):
        tile_type = pl.TileType(shape=[1, 64], dtype=tile_dtype, target_memory=pl.MemorySpace.Vec)
        mask_type = pl.TileType(shape=[1, 64], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        out = pl.make_tile(tile_type, addr=0x0400)
        tmp = pl.make_tile(tile_type, addr=0x0800)
        mask = pl.make_tile(mask_type, addr=0x0C00)
        with pl.section_vector():
            # Scalar annotations use explicit DT_* names; only runtime parameters are aliased.
            if scalar_dtype == pl.DT_INT16:
                amount = int16_amount
            elif scalar_dtype == pl.DT_INT64:
                amount = int64_amount
            elif scalar_dtype == pl.DT_UINT32:
                amount = uint32_amount
            elif scalar_dtype == pl.DT_FP16:
                amount = fp16_amount
            elif scalar_dtype == pl.DT_INT32:
                amount = int32_amount
            else:
                amount = fp32_amount
            if is_comparison:
                if use_runtime_scalar:
                    operation(mask, src, amount)
                else:
                    operation(mask, src, scalar)
            elif is_select:
                # A valid comparison must not hide a missing check in select.
                pl.eq(mask, src, 1)
                if use_runtime_scalar:
                    operation(out, mask, src, amount, tmp)
                else:
                    operation(out, mask, src, scalar, tmp)
            else:
                if use_runtime_scalar:
                    operation(out, src, amount)
                else:
                    operation(out, src, scalar)

    return main


@pytest.mark.parametrize("operation_name", ("eq", "ne", "lt", "le", "gt", "ge", "select", "maximum", "minimum"))
def test_integer_tile_scalar_rejects_fractional_float(operation_name, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    with pytest.raises(InvalidType, match="must be an integer scalar"):
        kernel = _tile_scalar_kernel(operation_name, 1.5)
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "operation_name,scalar",
    [("eq", 1.0), ("select", 0.0), ("maximum", -1.5), ("minimum", 1.0)],
)
def test_integer_tile_scalar_rejects_integral_or_negative_float(operation_name, scalar, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    with pytest.raises(InvalidType, match="must be an integer scalar"):
        kernel = _tile_scalar_kernel(operation_name, scalar)
        parse_target_program(kernel, ir.SectionKind.Vector)


# Comparisons already check runtime dtypes; all four entries now use exact dtype matching.
@pytest.mark.parametrize("operation_name", ("eq", "select", "maximum"))
def test_integer_tile_scalar_rejects_runtime_float(operation_name, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    with pytest.raises(InvalidType, match="unsupported dtype fp32, supported: int32"):
        kernel = _tile_scalar_kernel(operation_name, 1.5, use_runtime_scalar=True)
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "operation_name,tile_dtype,scalar_dtype",
    [
        ("eq", pl.DT_INT32, pl.DT_INT16),
        ("select", pl.DT_INT32, pl.DT_INT64),
        ("maximum", pl.DT_INT32, pl.DT_UINT32),
        ("minimum", pl.DT_INT32, pl.DT_FP32),
        ("eq", pl.DT_FP32, pl.DT_FP16),
        ("select", pl.DT_FP32, pl.DT_INT32),
    ],
)
def test_tile_scalar_rejects_runtime_dtype_mismatch(operation_name, tile_dtype, scalar_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    expected = f"unsupported dtype {scalar_dtype}, supported: {tile_dtype}"
    with pytest.raises(InvalidType, match=expected):
        kernel = _tile_scalar_kernel(
            operation_name, 1, use_runtime_scalar=True, tile_dtype=tile_dtype, scalar_dtype=scalar_dtype
        )
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_integer_tile_scalar_contract_preserves_valid_ir(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @pl.jit(auto_mutex=False)
    def main(integer_scalar: pl.DT_INT32, float_scalar: pl.DT_FP32):
        integer_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        float_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        mask_type = pl.TileType(shape=[1, 64], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        integer_src = pl.make_tile(integer_type, addr=0x0000)
        integer_rhs = pl.make_tile(integer_type, addr=0x0400)
        integer_out = pl.make_tile(integer_type, addr=0x0800)
        integer_tmp = pl.make_tile(integer_type, addr=0x0C00)
        mask = pl.make_tile(mask_type, addr=0x1000)
        float_src = pl.make_tile(float_type, addr=0x1400)
        float_out = pl.make_tile(float_type, addr=0x1800)
        float_tmp = pl.make_tile(float_type, addr=0x1C00)
        with pl.section_vector():
            # Integer tiles retain both literal and runtime integer operands.
            pl.eq(mask, integer_src, 1)
            pl.eq(mask, integer_src, integer_scalar)
            pl.select(integer_out, mask, integer_src, integer_scalar, integer_tmp)
            pl.maximum(integer_out, integer_src, 1)
            pl.minimum(integer_out, integer_src, integer_scalar)
            # Integer literals are checked by value, not their IR storage INT64 dtype.
            pl.eq(mask, float_src, 1)
            # Floating tiles retain float constants and matching runtime scalars.
            pl.eq(mask, float_src, 1.5)
            pl.eq(mask, float_src, float_scalar)
            pl.select(float_out, mask, float_src, 1.5, float_tmp)
            pl.maximum(float_out, float_src, float_scalar)
            pl.minimum(float_out, float_src, 1.5)
            # Tile-Tile dispatch must not apply the scalar-only restriction.
            pl.eq(mask, integer_src, integer_rhs)
            pl.select(integer_out, mask, integer_src, integer_rhs, integer_tmp)
            pl.maximum(integer_out, integer_src, integer_rhs)
            pl.minimum(integer_out, integer_src, integer_rhs)

    parsed = parse_target_program(main, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    assert_ir_matches_dump(program, _GOLDEN_DIR / "integer_tile_scalar_contract.pypto")


def test_exp_without_algo_keeps_instruction_default():
    """Omitting algo leaves the kwarg out, so codegen keeps the 2-arg TEXP."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        tt = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt, addr=0x0000)
        dst = pl.make_tile(tt, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.exp(dst, src)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.exp")
    assert "algo" not in call.kwargs


def test_exp_algo_high_precision_forwarded():
    """pl.exp(algo=HIGH_PRECISION) forwards AlgoMode::HIGH_PRECISION to block.exp."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        tt = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt, addr=0x0000)
        dst = pl.make_tile(tt, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.exp(dst, src, algo=pl.AlgoMode.HIGH_PRECISION)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.exp")
    assert int(call.kwargs["algo"]) == int(pl.AlgoMode.HIGH_PRECISION)


def test_div_algo_high_precision_forwarded():
    """Tile-tile pl.div(algo=...) forwards AlgoMode to block.div."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], b: pl.Tensor[[64, 128], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_FP32]):
        tt = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tt, addr=0x0000)
        rhs = pl.make_tile(tt, addr=0x2000)
        dst = pl.make_tile(tt, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.div(dst, lhs, rhs, algo=pl.AlgoMode.HIGH_PRECISION)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.div")
    assert int(call.kwargs["algo"]) == int(pl.AlgoMode.HIGH_PRECISION)


def test_div_scalar_algo_high_precision_forwarded():
    """Tile-scalar pl.div(algo=...) forwards AlgoMode to block.divs."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        tt = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(tt, addr=0x0000)
        dst = pl.make_tile(tt, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.div(dst, lhs, 2.0, algo=pl.AlgoMode.HIGH_PRECISION)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.divs")
    assert int(call.kwargs["algo"]) == int(pl.AlgoMode.HIGH_PRECISION)


def test_expand_div_algo_high_precision_forwarded():
    """pl.expand_div(algo=...) forwards AlgoMode to the resolved row/col op."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], r: pl.Tensor[[64, 1], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_FP32]):
        tt_row = pl.TileType(shape=[64, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tt_out = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt_out, addr=0x0000)
        red = pl.make_tile(tt_row, addr=0x4000)
        dst = pl.make_tile(tt_out, addr=0x6000)
        pl.load(src, a, [0, 0])
        pl.load(red, r, [0, 0])
        pl.expand_div(dst, src, red, dim=0, algo=pl.AlgoMode.HIGH_PRECISION)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.row_expand_div")
    assert int(call.kwargs["algo"]) == int(pl.AlgoMode.HIGH_PRECISION)


def test_cast_without_satmode_keeps_path_default():
    """pl.cast without satmode leaves the kwarg out, so codegen keeps the 3-arg TCVT."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_INT32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert "satmode" not in call.kwargs


def test_cast_satmode_on_lowers_to_one():
    """pl.cast(satmode=ON) lowers to block.cast with satmode=ON (1)."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_INT32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert "satmode" in call.kwargs
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_on_allowed_for_int_narrowing():
    """satmode=ON on an int narrowing cast (int32 -> int16) is accepted."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_INT32], output: pl.Tensor[[64, 128], pl.DT_INT16]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_on_is_forwarded_for_type_extension():
    """satmode=ON on a type-extension cast stays in the IR (the hardware ignores it there)."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP16], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_on_allowed_for_float_narrowing():
    """satmode=ON on a float narrowing cast (fp32 -> fp16) is accepted."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP16]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_on_allowed_for_same_width_float():
    """Same-width bf16 -> fp16 can still overflow, so satmode=ON is accepted."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_BF16], output: pl.Tensor[[64, 128], pl.DT_FP16]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_on_is_forwarded_for_same_type():
    """satmode=ON on a same-type (fp32 -> fp32) cast stays in the IR."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_cast_satmode_off_is_forwarded_on_non_saturating_path():
    """Explicit satmode=OFF is accepted on a type-extension path and stays in the IR."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP16], output: pl.Tensor[[64, 128], pl.DT_FP32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.OFF)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.OFF)
    assert int(call.kwargs["satmode"]) == 0


def test_cast_satmode_on_is_forwarded_for_int_widening():
    """satmode=ON on an int widening cast (int16 -> uint32) stays in the IR."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_INT16], output: pl.Tensor[[64, 128], pl.DT_UINT32]):
        src_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0x0000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(src, a, [0, 0])
        pl.cast(dst, src, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main_fn = main_program.get_function(main.__name__)

    call = _find_call(main_fn, "block.cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_add_relu_cast_without_satmode_keeps_path_default():
    """Omitting satmode leaves the kwarg out, so codegen keeps the 3-arg TCVT."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], b: pl.Tensor[[64, 128], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_INT32]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.add_relu_cast(dst, lhs, rhs, target_type=pl.DT_INT32)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.add_relu_cast")
    assert "satmode" not in call.kwargs


def test_add_relu_cast_satmode_on_lowers_to_one():
    """pl.add_relu_cast(satmode=ON) forwards satmode=ON (1) on a narrowing path."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], b: pl.Tensor[[64, 128], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_INT8]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.add_relu_cast(dst, lhs, rhs, target_type=pl.DT_INT8, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.add_relu_cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_sub_relu_cast_satmode_on_lowers_to_one():
    """pl.sub_relu_cast(satmode=ON) forwards satmode=ON (1) on a narrowing path."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], b: pl.Tensor[[64, 128], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_INT8]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.sub_relu_cast(dst, lhs, rhs, target_type=pl.DT_INT8, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.sub_relu_cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_mul_cast_satmode_on_lowers_to_one():
    """pl.mul_cast(satmode=ON) forwards satmode=ON (1) on a narrowing path."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP32], b: pl.Tensor[[64, 128], pl.DT_FP32],
             output: pl.Tensor[[64, 128], pl.DT_INT16]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.mul_cast(dst, lhs, rhs, target_type=pl.DT_INT16, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.mul_cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_fused_cast_satmode_on_is_forwarded_for_type_extension():
    """satmode=ON on a type-extension path stays in the IR, the same as pl.cast."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP16], b: pl.Tensor[[64, 128], pl.DT_FP16],
             output: pl.Tensor[[64, 128], pl.DT_FP32]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.add_relu_cast(dst, lhs, rhs, target_type=pl.DT_FP32, satmode=pl.SaturateMode.ON)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.add_relu_cast")
    assert int(call.kwargs["satmode"]) == int(pl.SaturateMode.ON)


def test_mul_cast_satmode_off_forwarded_on_widening_path():
    """An explicit satmode=OFF is accepted on a widening path and stays in the IR."""

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor[[64, 128], pl.DT_FP16], b: pl.Tensor[[64, 128], pl.DT_FP16],
             output: pl.Tensor[[64, 128], pl.DT_FP32]):
        lhs_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(lhs_type, addr=0x2000)
        dst_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.load(lhs, a, [0, 0])
        pl.load(rhs, b, [0, 0])
        pl.mul_cast(dst, lhs, rhs, target_type=pl.DT_FP32, satmode=pl.SaturateMode.OFF)
        _test_result = pl.store(output, dst, [0, 0])

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    call = _find_call(main_program.get_function(main.__name__), "block.mul_cast")
    assert int(call.kwargs["satmode"]) == 0

_COL_ONLY_SUM_DTYPES = (
    ir.DataType.INT8,
    ir.DataType.UINT8,
    ir.DataType.UINT16,
    ir.DataType.UINT32,
    ir.DataType.BF16,
)


@pytest.mark.parametrize("dtype", _COL_ONLY_SUM_DTYPES)
def test_sum_dim1_accepts_col_sum_dtypes(dtype):
    """dim=1 uses the TCOLSUM dtype whitelist, which is wider than TROWSUM's."""

    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([64, 128], dtype), span)
    out = ir.Var("out", ir.TileType([1, 128], dtype), span)
    tmp = ir.Var("tmp", ir.TileType([64, 128], dtype), span)

    call = reduction_ops._ir_sum(None, out, src, tmp, span=span, dim=1)

    assert call.name == "block.col_sum"


@pytest.mark.parametrize("dtype", _COL_ONLY_SUM_DTYPES)
def test_sum_dim0_rejects_col_only_dtypes(dtype):
    """dim=0 keeps the narrower TROWSUM whitelist."""

    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([64, 128], dtype), span)
    out = ir.Var("out", ir.TileType([64, 1], dtype), span)
    tmp = ir.Var("tmp", ir.TileType([64, 128], dtype), span)

    with pytest.raises(NotSupported, match="sum: dim=0 reduce does not support src dtype"):
        reduction_ops._ir_sum(None, out, src, tmp, span=span, dim=0)


@pytest.mark.parametrize("dtype", _COL_ONLY_SUM_DTYPES)
def test_col_sum_accepts_col_sum_dtypes(dtype):
    """The fixed-axis col_sum builder uses the same TCOLSUM whitelist."""

    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([64, 128], dtype), span)
    out = ir.Var("out", ir.TileType([1, 128], dtype), span)
    tmp = ir.Var("tmp", ir.TileType([64, 128], dtype), span)

    call = reduction_ops._ir_col_sum(None, out, src, tmp, span=span)

    assert call.name == "block.col_sum"


@pytest.mark.parametrize("dtype", _COL_ONLY_SUM_DTYPES)
def test_row_sum_rejects_col_only_dtypes(dtype):
    """The fixed-axis row_sum builder keeps the narrower TROWSUM whitelist."""

    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([64, 128], dtype), span)
    out = ir.Var("out", ir.TileType([64, 1], dtype), span)
    tmp = ir.Var("tmp", ir.TileType([64, 128], dtype), span)

    with pytest.raises(InvalidType, match="row_sum: unsupported dtype"):
        reduction_ops._ir_row_sum(None, out, src, tmp, span=span)


# ---------------------------------------------------------------------------
# 9201 layout x dtype combo tables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["9201"])
@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype", "with_scale"),
    [
        pytest.param(pl.DT_FP32, pl.DT_FP32, False, id="fp32_to_fp32"),
        pytest.param(pl.DT_FP32, pl.DT_FP16, False, id="fp32_to_fp16"),
        pytest.param(pl.DT_FP32, pl.DT_BF16, False, id="fp32_to_bf16"),
        pytest.param(pl.DT_INT32, pl.DT_INT32, False, id="int32_to_int32"),
        pytest.param(pl.DT_FP32, pl.DT_INT8, True, id="fp32_to_int8_quant"),
        pytest.param(pl.DT_INT32, pl.DT_INT8, True, id="int32_to_int8_quant"),
    ],
)
def test_acc_to_mat_move_accepts_supported_dtype_matrix_9201(monkeypatch, arch, src_dtype, dst_dtype, with_scale):
    """9201 accepts the same Acc->Mat dtype matrix as 3510."""
    dst_fractal = 1024 if dst_dtype == pl.DT_INT32 else None
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=src_dtype, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(
            shape=[32, 32], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, fractal=dst_fractal
        )
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        if with_scale:
            pl.move(dst, src, scale=0.5)
        else:
            pl.move(dst, src)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    assert "block.move" in _program_ir(program.get_function(main.__name__))


@pytest.mark.parametrize("arch", ["9201"])
@pytest.mark.parametrize(
    "src_layout,dst_layout",
    [
        (pl.NZ, pl.ND),
        (pl.ND, pl.DN),
        (pl.DN, pl.ND),
        (pl.DN, pl.DN),
        (pl.DN, pl.NZ),
    ],
)
def test_vec_to_vec_move_rejects_unsupported_layout_conversion_9201(monkeypatch, arch, src_layout, dst_layout):
    """9201 rejects the same unsupported Vec->Vec layout conversions as 3510."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=src_layout
            )
            dst_type = pl.TileType(
                shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=dst_layout
            )
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x2000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("arch,accepted", [("3510", True), ("9201", False)])
def test_layout_dtype_selects_arch_specific_move_table(monkeypatch, arch, accepted):
    """The move validator selects the layout/dtype table keyed by the current arch."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    allow = (
        ("Acc", "Mat", memory_ops.Layout.NZ, memory_ops.Layout.NZ, memory_ops.DataType.FP32, memory_ops.DataType.FP16),
    )
    monkeypatch.setitem(
        memory_ops._LAYOUT_DTYPE_COMBOS,
        "move",
        {
            memory_ops.NpuArch.DAV_3510: (allow, None),
            memory_ops.NpuArch.DAV_9201: ((), None),
        },
    )

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        dst_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile(src_type, addr=0x0000)
        dst = pl.make_tile(dst_type, addr=0x4000)
        pl.move(dst, src)

    if accepted:
        parse_target_program(main, ir.SectionKind.Cube)
    else:
        with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):
            parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch,accepted", [("3510", True), ("9201", False)])
def test_layout_dtype_selects_arch_specific_load_table(monkeypatch, arch, accepted):
    """The load validator selects the layout/dtype table keyed by the current arch."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    allow = (
        ("GM", "Vec", memory_ops.Layout.ND, memory_ops.Layout.ND, memory_ops.DataType.FP32, memory_ops.DataType.FP32),
    )
    monkeypatch.setitem(
        memory_ops._LAYOUT_DTYPE_COMBOS,
        "load",
        {
            memory_ops.NpuArch.DAV_3510: (allow, None),
            memory_ops.NpuArch.DAV_9201: ((), None),
        },
    )

    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64, 64], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND)
        tile = pl.make_tile(tile_type, addr=0)
        pl.load(tile, x, [0, 0])

    if accepted:
        parse_target_program(main, ir.SectionKind.Vector)
    else:
        with pytest.raises(InvalidType, match="load: unsupported layout/dtype combination"):
            parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    ("op", "main_table", "quant_table"),
    [
        ("load", "_LOAD_COMBOS", None),
        ("load_tile", "_LOAD_COMBOS", None),
        ("store", "_STORE_COMBOS", "_STORE_QUANT_COMBOS"),
        ("store_tile", "_STORE_COMBOS", "_STORE_QUANT_COMBOS"),
        ("move", "_MOVE_COMBOS", "_MOVE_QUANT_COMBOS"),
        ("extract", "_EXTRACT_COMBOS", "_INSERT_QUANT_COMBOS"),
        ("insert", "_INSERT_COMBOS", "_INSERT_QUANT_COMBOS"),
    ],
)
def test_layout_dtype_wiring_has_arch_keyed_tables(op, main_table, quant_table):
    """Pin the production wiring: every op is keyed by both archs and the 9201 entry
    points at its neutral ``_*_COMBOS`` table (guards against a dropped key, which
    ``_check_layout_dtype`` would silently treat as 'no table, allow')."""
    entry = memory_ops._LAYOUT_DTYPE_COMBOS[op]
    assert memory_ops.NpuArch.DAV_3510 in entry
    assert memory_ops.NpuArch.DAV_9201 in entry
    assert entry[memory_ops.NpuArch.DAV_9201][0] is getattr(memory_ops, main_table)
    if quant_table is None:
        assert entry[memory_ops.NpuArch.DAV_9201][1] is None
    else:
        assert entry[memory_ops.NpuArch.DAV_9201][1] is getattr(memory_ops, quant_table)
        assert entry[memory_ops.NpuArch.DAV_3510][1] is not None


@pytest.mark.parametrize(
    "memory", [pl.MemorySpace.Acc, pl.MemorySpace.Left, pl.MemorySpace.ScaleLeft, pl.MemorySpace.ScaleRight]
)
def test_l5101_rejects_unsupported_tile_spaces(monkeypatch, memory):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidVal, match="not supported on 5101"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=memory)
            pl.make_tile(tt, addr=0x0000)

        parse_target_program(main, ir.SectionKind.Vector)


def test_l5101_rejects_explicit_layout(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidVal, match="explicit layout"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            pl.make_tile(tt, addr=0x0000)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("operation", [pl.load, pl.load_tile])
def test_l5101_int32_mat_load_distinguishes_bias_and_accumulator(monkeypatch, operation):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    def parse(fractal):
        @pl.jit(auto_mutex=False)
        def kernel(x: pl.Tensor[[64, 64], pl.DT_INT32]):
            tt = pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat, fractal=fractal)
            tile = pl.make_tile(tt, addr=0)
            operation(tile, x, [0, 0])

        return parse_target_program(kernel, ir.SectionKind.Cube).program

    assert _find_call(parse(512)["kernel"], "block.load").args[0].type.dtype == pl.DT_INT32
    with pytest.raises(NotSupported, match="cannot load into an INT32 Mat accumulator"):
        parse(1024)


@pytest.mark.parametrize("operation", [pl.store, pl.store_tile])
def test_l5101_rejects_s32_store_to_gm(monkeypatch, operation):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidType, match="s32 may only be consumed by matmul_acc"):

        @pl.jit(auto_mutex=False)
        def main(out: pl.Tensor[[64, 64], pl.DT_INT32]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat)
            tile = pl.make_tile(tile_type, addr=0x0000)
            operation(out, tile, [0, 0])

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "arch,memory,reason",
    [("5101", pl.MemorySpace.Right, "expected Vec or Mat"), ("3510", pl.MemorySpace.Mat, "src tile must be in Vec")],
)
def test_store_rejects_unsupported_source_space(monkeypatch, store_op, arch, memory, reason):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    tile = tile_ops.make_mutex_tile_expr([64, 64], pl.DT_FP16, memory, addr=0)
    tensor = ir.Var("dst", ir.TensorType([64, 64], pl.DT_FP16), ir.Span.unknown())
    with pytest.raises(InvalidOperation, match=reason):
        store_op(tensor, tile, [0, 0])


def test_l5101_store_from_mat_is_allowed(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(out: pl.Tensor[[64, 64], pl.DT_FP16]):
        tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.store(out, tile, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Cube).program
    assert _find_call(program.get_function(main.__name__), "block.store").args[1].type.dtype == pl.DT_FP16


def test_l5101_move_mat_to_right_rejects_int32(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidType, match="move: unsupported layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat)
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Right)
            src = pl.make_tile(src_type, addr=0x0000)
            dst = pl.make_tile(dst_type, addr=0x0000)
            pl.move(dst, src)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_INT32])
def test_l5101_store_vec_to_gm(monkeypatch, dtype):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(out: pl.Tensor[[64, 64], dtype]):
        tile_type = pl.TileType(shape=[64, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0x0000)
        pl.store(out, tile, [0, 0])

    program = parse_target_program(main, ir.SectionKind.Vector).program
    assert _find_call(program.get_function(main.__name__), "block.store").args[1].type.dtype == dtype


def test_l5101_store_quantized_is_rejected(monkeypatch):
    # 9050 的 TSTORE 量化重载全部 static_assert 失败（L1→GM 无 fixpipe），量化表为空即拒绝。
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidType, match="store: unsupported quantized layout/dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(out: pl.Tensor[[64, 64], pl.DT_FP16]):
            tile_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0x0000)
            pl.store(out, tile, [0, 0], scale=1.0)

        parse_target_program(main, ir.SectionKind.Vector)


@pytest.mark.parametrize("operation", [pl.load, pl.load_tile])
def test_l5101_rejects_transposed_load_into_mat(monkeypatch, operation):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidArgument, match="transposed load into Mat"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[64, 64], pl.DT_FP16]):
            tile = pl.make_tile(
                pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
            )
            operation(tile, x, [0, 0], order=[1, 0])

        parse_target_program(main, ir.SectionKind.Cube)


def _l5101_window_program(operation, offset):
    @pl.jit(auto_mutex=False)
    def extract(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        dst_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0)
        dst = pl.make_tile(dst_type, addr=0)
        pl.move(dst, src, offset)

    @pl.jit(auto_mutex=False)
    def insert(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        dst_type = pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(src_type, addr=0)
        dst = pl.make_tile(dst_type, addr=0x2000)
        pl.insert(dst, src, offset)

    kernel = extract if operation == "move" else insert
    return parse_target_program(kernel, ir.SectionKind.Cube, include_all_sections=True).program


@pytest.mark.parametrize("operation", ["move", "insert"])
@pytest.mark.parametrize("offset,axis,limit", [
    ([-1, 0], 0, "at least 0"),
    ([0, -1], 1, "at least 0"),
    ([32, 0], 0, "at most 31"),
    ([0, 64], 1, "at most 63"),
])
def test_l5101_window_start_outside_tile(monkeypatch, operation, offset, axis, limit):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    with pytest.raises(InvalidVal, match=rf"{operation}: offset\[{axis}\] must be {limit}"):
        _l5101_window_program(operation, offset)


@pytest.mark.parametrize("operation", ["move", "insert"])
@pytest.mark.parametrize("offset,valid,overflow_axis", [
    ([0, 0], (16, 16), None),
    ([16, 48], (16, 16), None),
    ([17, 48], (16, 16), 0),
    ([16, 49], (16, 16), 1),
    ([17, 48], (15, 16), None),
    ([31, 63], (1, 1), None),
])
def test_l5101_transfer_window_bounds(monkeypatch, operation, offset, valid, overflow_axis):
    """Starting coordinates are static. Replay uses the effective extent at the transfer."""
    from pypto_pro.runtime.sanitizer_replay import TileAccessRecord
    from sanitizer_test_utils import replay_records

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _l5101_window_program(operation, offset)
    function = ir.Pass.sanitizer()(program).get_function("extract" if operation == "move" else "insert")
    transfer = _find_call(function, f"block.{operation}")
    # TEXTRACT reads a source window sized by dst. TINSERT writes a destination window sized by src.
    window = transfer.args[0 if operation == "move" else 1]
    names = [name for name, _ in ir.sanitizer_record_layouts()[2][1]]
    records = []
    for stmt in function.body.stmts:
        if not isinstance(stmt, ir.AssignStmt) or stmt.targets or not isinstance(stmt.value, ir.Call):
            continue
        log = stmt.value
        if log.name != "block.sanitizer_log" or log.args[0].value & 0xFFFF != 2:
            continue
        fields = dict(zip(names[:-1], log.args[1:-3]))
        for axis, field in enumerate(("acc_row", "acc_col")):
            getter = fields[field]
            assert getter.name == "block.tile_valid_shape" and getter.kwargs["axis"] == axis
            assert ir.structural_equal(getter.args[0], window)
        dims = [fields[k].value for k in ("dim_row", "dim_col", "off_row", "off_col")]
        records.append(TileAccessRecord(dim_row=dims[0], dim_col=dims[1], off_row=dims[2], off_col=dims[3],
                                        acc_row=valid[0], acc_col=valid[1]))

    big = (32, 64, *offset)
    small = (16, 16, 0, 0)
    expected = [big, small] if operation == "move" else [small, big]
    assert [(r.dim_row, r.dim_col, r.off_row, r.off_col) for r in records] == expected
    findings = replay_records(records, "window.py")
    if overflow_axis is None:
        assert findings == []
    else:
        assert [f.kind for f in findings] == ["TILE_OUT_OF_BOUNDS"]
        assert f"dim{overflow_axis}:" in findings[0].message
        assert "over by 1" in findings[0].message


@pytest.mark.parametrize("column", [15, 17])
@pytest.mark.parametrize("extract", [False, True])
def test_l5101_vec_to_mat_rejects_unaligned_column(monkeypatch, column, extract):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    src_shape, dst_shape = ([32, 64], [16, 16]) if extract else ([16, 16], [32, 64])

    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        src_type = pl.TileType(shape=src_shape, dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        dst_type = pl.TileType(shape=dst_shape, dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        src = pl.make_tile(src_type, addr=0)
        dst = pl.make_tile(dst_type, addr=0)
        pl.move(dst, src, [7, column])

    # A larger destination dispatches pl.move to insert before validation.
    op = "move" if extract else "insert"
    with pytest.raises(InvalidVal, match=rf"{op}: offset\[1\] must be a multiple of 16"):
        parse_target_program(kernel, ir.SectionKind.Cube, include_all_sections=True)


# ===========================================================================
# 5101 (kirin9050 / dav-l510) frontend validation
# ===========================================================================


def test_l5101_matmul_rejects_unsupported_dtype_combo(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidType, match="unsupported dtype combination"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs)

        parse_target_program(main, ir.SectionKind.Cube)


def test_l5101_matmul_int32_output_forbids_quant_pre(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidArgument, match="quant_pre must be None for INT32 output"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
            quant_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            quant_pre = pl.make_tile(quant_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs, quant_pre=quant_pre)

        parse_target_program(main, ir.SectionKind.Cube)


def test_l5101_matmul_int8_output_requires_quant_pre(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidArgument, match="quant_pre is required for INT8 output"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs)

        parse_target_program(main, ir.SectionKind.Cube)


def test_l5101_matmul_int8_to_fp16_requires_quant_pre(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidArgument, match="quant_pre is required for INT8"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Right)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs)

        parse_target_program(main, ir.SectionKind.Cube)


def test_l5101_matmul_fp16_to_fp16_forbids_quant_pre(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidArgument, match="quant_pre must be None for FP16"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
            quant_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            quant_pre = pl.make_tile(quant_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs, quant_pre=quant_pre)

        parse_target_program(main, ir.SectionKind.Cube)


def test_l5101_matmul_requires_mat_space(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    with pytest.raises(InvalidOperation, match=r"dst_tile must be in L1 \(Mat\)"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
            rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            pl.matmul(dst, lhs, rhs)

        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("acc_shape", [[64, 64], [64, 32]])
@pytest.mark.parametrize("dst_dtype", [pl.DT_FP16, pl.DT_INT8])
def test_l5101_matmul_acc_s32_partial_differs_from_final_dst(monkeypatch, acc_shape, dst_dtype):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    quantized = dst_dtype == pl.DT_INT8

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        dst_type = pl.TileType(shape=[64, 64], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat)
        acc_type = pl.TileType(shape=acc_shape, dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat)
        lhs_type = pl.TileType(shape=[64, 64], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat)
        rhs_type = pl.TileType(shape=[64, 64], dtype=dst_dtype, target_memory=pl.MemorySpace.Right)
        dst = pl.make_tile(dst_type, addr=0x0000)
        acc = pl.make_tile(acc_type, addr=0x4000)
        lhs = pl.make_tile(lhs_type, addr=0x8000)
        rhs = pl.make_tile(rhs_type, addr=0x0000)
        if quantized:
            scale = pl.make_tile(
                pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling), addr=0
            )
            pl.matmul_acc(dst, acc, lhs, rhs, phase=pl.AccPhase.Final, quant_pre=scale)
        else:
            pl.matmul_acc(dst, acc, lhs, rhs, phase=pl.AccPhase.Final)

    if acc_shape != [64, 64]:
        with pytest.raises(InvalidType, match="acc_tile shape must match dst_tile shape"):
            parse_target_program(main, ir.SectionKind.Cube)
        return

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.matmul_acc")
    assert [tile.type.dtype for tile in call.args[:2]] == [dst_dtype, ir.DataType.INT32]
    assert len(call.args) == (5 if quantized else 4)
    if quantized:
        assert call.args[4].type.memref.memory_space == ir.MemorySpace.Scaling
    assert [tile.type.memref.addr.value for tile in call.args[:2]] == [0, 0x4000]


@pytest.mark.parametrize(
    "dtype, phase, quantized",
    [
        (pl.DT_INT32, pl.AccPhase.Partial, False),
        (pl.DT_INT32, pl.AccPhase.Final, False),
        (pl.DT_INT8, pl.AccPhase.Final, True),
        (pl.DT_FP16, pl.AccPhase.Final, True),
        (pl.DT_FP16, pl.AccPhase.Final, False),
    ],
)
def test_l5101_matmul_acc_in_place_storage(monkeypatch, dtype, phase, quantized):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    input_dtype = pl.DT_FP16 if dtype == pl.DT_FP16 and not quantized else pl.DT_INT8

    def parse(in_place):
        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            out_type = pl.TileType(shape=[64, 64], dtype=dtype, target_memory=pl.MemorySpace.Mat)
            dst = pl.make_tile(out_type, addr=0)
            if in_place:
                acc = dst
            else:
                acc = pl.make_tile(out_type, addr=0x4000)
            lhs = pl.make_tile(
                pl.TileType(shape=[64, 64], dtype=input_dtype, target_memory=pl.MemorySpace.Mat), addr=0x8000
            )
            rhs = pl.make_tile(
                pl.TileType(shape=[64, 64], dtype=input_dtype, target_memory=pl.MemorySpace.Right), addr=0
            )
            if quantized:
                scale = pl.make_tile(
                    pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling), addr=0
                )
                pl.matmul_acc(dst, acc, lhs, rhs, phase=phase, quant_pre=scale)
            else:
                pl.matmul_acc(dst, acc, lhs, rhs, phase=phase)

        return parse_target_program(main, ir.SectionKind.Cube).program

    call = _find_call(parse(True).get_function("main"), "block.matmul_acc")
    assert len(call.args) == (5 if quantized else 4)
    assert ir.structural_equal(call.args[0].type.memref.addr, call.args[1].type.memref.addr)
    with pytest.raises(InvalidOperation, match="acc_tile and dst_tile must share backing storage"):
        parse(False)


def test_l5101_matmul_quant_pre_positive_path(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat)
        lhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat)
        rhs_type = pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Right)
        quant_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
        dst = pl.make_tile(dst_type, addr=0x0000)
        lhs = pl.make_tile(lhs_type, addr=0x0000)
        rhs = pl.make_tile(rhs_type, addr=0x0000)
        quant_pre = pl.make_tile(quant_type, addr=0x0000)
        pl.matmul(dst, lhs, rhs, quant_pre=quant_pre)

    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.matmul")
    assert len(call.args) == 4
    assert call.args[3].type.memref.memory_space == ir.MemorySpace.Scaling


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_matmul_quant_pre_none_follows_jit_target(monkeypatch, arch, accumulate):
    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        mat = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        right = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
        dst = pl.make_tile(mat, addr=0)
        lhs = pl.make_tile(mat, addr=0x4000)
        rhs = pl.make_tile(right, addr=0)
        if accumulate:
            pl.matmul_acc(dst, dst, lhs, rhs, quant_pre=None)
        else:
            pl.matmul(dst, lhs, rhs, quant_pre=None)

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.matmul_acc" if accumulate else "block.matmul")
    assert len(call.args) == (4 if accumulate else 3)

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(NotSupported, match="quant_pre is only supported on 5101"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_non_kirin_matmul_forbids_quant_pre(monkeypatch, arch, accumulate):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    with pytest.raises(NotSupported, match="only supported on 5101"):

        @pl.jit(auto_mutex=False)
        def main(_jit_entry: pl.DT_INT64):
            dst_type = pl.TileType(
                shape=[64, 64],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            )
            lhs_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ
            )
            rhs_type = pl.TileType(
                shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN
            )
            quant_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling)
            dst = pl.make_tile(dst_type, addr=0x0000)
            lhs = pl.make_tile(lhs_type, addr=0x0000)
            rhs = pl.make_tile(rhs_type, addr=0x0000)
            quant_pre = pl.make_tile(quant_type, addr=0x0000)
            if accumulate:
                pl.matmul_acc(dst, dst, lhs, rhs, quant_pre=quant_pre)
            else:
                pl.matmul(dst, lhs, rhs, quant_pre=quant_pre)

        parse_target_program(main, ir.SectionKind.Cube)


def _parse_l5101_matmul(
    dst_shape,
    dst_dtype,
    lhs_shape,
    rhs_shape,
    *,
    lhs_dtype=pl.DT_FP16,
    rhs_dtype=None,
    quant=None,
    bias_dtype=None,
    phase=None,
):
    if rhs_dtype is None:
        rhs_dtype = lhs_dtype
    # 解析器会逐句解释 kernel 函数体，因此：不能用 `xxx is not None`（它只支持 pl.Ptr 参数）、
    # 也不能用参数解包（`pl.matmul(*args)` 直接报 "does not support argument unpacking"）。
    # 这里把可选操作数在 host 侧折成布尔量，kernel 内按固定形态显式调用。
    has_bias = bias_dtype is not None
    has_quant = quant is not None
    has_phase = phase is not None
    bias_shape = [1, dst_shape[1]]
    quant_shape, quant_dtype = quant if has_quant else ([1, 1], pl.DT_INT64)

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        dst = pl.make_tile(
            pl.TileType(shape=dst_shape, dtype=dst_dtype, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=lhs_shape, dtype=lhs_dtype, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=rhs_shape, dtype=rhs_dtype, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        if has_bias:
            bias = pl.make_tile(
                pl.TileType(shape=bias_shape, dtype=bias_dtype, target_memory=pl.MemorySpace.Bias), addr=0x0000
            )
        if has_quant:
            quant_pre = pl.make_tile(
                pl.TileType(shape=quant_shape, dtype=quant_dtype, target_memory=pl.MemorySpace.Scaling),
                addr=0x0000,
            )
        # An omitted phase must stay omitted: the parser treats a captured None as a Var.
        if has_phase:
            if has_bias and has_quant:
                pl.matmul(dst, lhs, rhs, bias, phase=phase, quant_pre=quant_pre)
            elif has_bias:
                pl.matmul(dst, lhs, rhs, bias, phase=phase)
            elif has_quant:
                pl.matmul(dst, lhs, rhs, phase=phase, quant_pre=quant_pre)
            else:
                pl.matmul(dst, lhs, rhs, phase=phase)
        elif has_bias and has_quant:
            pl.matmul(dst, lhs, rhs, bias, quant_pre=quant_pre)
        elif has_bias:
            pl.matmul(dst, lhs, rhs, bias)
        elif has_quant:
            pl.matmul(dst, lhs, rhs, quant_pre=quant_pre)
        else:
            pl.matmul(dst, lhs, rhs)

    return parse_target_program(main, ir.SectionKind.Cube).program


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_matmul_dispatch_follows_current_arch(monkeypatch, arch):
    # The builders are registered once, but the JIT target may change between parses.
    def parse():
        return _parse_l5101_matmul([64, 64], pl.DT_FP16, [64, 16], [16, 64])

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    assert len(_find_call(parse().get_function("main"), "block.matmul").args) == 3
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(InvalidOperation, match=r"dst_tile must be in L0C \(Acc\), got Mat"):
        parse()


def test_l5101_accepts_int32_bias_with_int32_dst(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _parse_l5101_matmul([64, 64], pl.DT_INT32, [64, 16], [16, 64], bias_dtype=pl.DT_INT32)
    call = _find_call(program.get_function("main"), "block.matmul")
    assert len(call.args) == 4
    assert call.args[3].type.memref.memory_space == ir.MemorySpace.Bias


def test_l5101_accepts_fp16_bias_with_fp16_dst(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _parse_l5101_matmul([64, 64], pl.DT_FP16, [64, 16], [16, 64], bias_dtype=pl.DT_FP16)
    call = _find_call(program.get_function("main"), "block.matmul")
    assert len(call.args) == 4
    assert call.args[3].type.memref.memory_space == ir.MemorySpace.Bias


def test_l5101_matmul_keeps_bias_and_quant_pre_in_operand_order(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _parse_l5101_matmul(
        [64, 64],
        pl.DT_INT8,
        [64, 32],
        [32, 64],
        lhs_dtype=pl.DT_INT8,
        bias_dtype=pl.DT_INT8,
        quant=([1, 64], pl.DT_INT64),
    )
    call = _find_call(program.get_function("main"), "block.matmul")
    assert [arg.type.memref.memory_space for arg in call.args] == [
        ir.MemorySpace.Mat,
        ir.MemorySpace.Mat,
        ir.MemorySpace.Right,
        ir.MemorySpace.Bias,
        ir.MemorySpace.Scaling,
    ]


def test_l5101_rejects_int32_bias_with_fp16_dst(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    with pytest.raises(InvalidType, match="bias dtype must be INT32 when C is INT32"):
        _parse_l5101_matmul([64, 64], pl.DT_FP16, [64, 16], [16, 64], bias_dtype=pl.DT_INT32)


def test_l5101_rejects_gemv_and_transposed_a(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    with pytest.raises(InvalidArgument, match="GEMV"):
        _parse_l5101_matmul([1, 64], pl.DT_FP16, [1, 16], [16, 64])
    with pytest.raises(InvalidArgument, match="transposed A"):
        _parse_l5101_matmul([64, 32], pl.DT_FP16, [16, 64], [64, 32])


def test_l5101_accepts_b_transpose_shape(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _parse_l5101_matmul([64, 32], pl.DT_FP16, [64, 16], [32, 16])
    assert len(_find_call(program.get_function("main"), "block.matmul").args) == 3


def test_l5101_quant_pre_at_scaling_capacity(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    program = _parse_l5101_matmul(
        [16, 256], pl.DT_INT8, [16, 32], [32, 256], lhs_dtype=pl.DT_INT8, quant=([1, 256], pl.DT_INT64)
    )
    call = _find_call(program.get_function("main"), "block.matmul")
    assert len(call.args) == 4
    assert call.args[3].type.memref.memory_space == ir.MemorySpace.Scaling
    assert [dim.value for dim in call.args[3].type.shape] == [1, 256]


def test_l5101_quant_pre_shape_and_dtype(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    with pytest.raises(InvalidType, match="quant_pre dtype must be INT64"):
        _parse_l5101_matmul(
            [64, 64], pl.DT_INT8, [64, 32], [32, 64], lhs_dtype=pl.DT_INT8, quant=([1, 64], pl.DT_FP32)
        )
    with pytest.raises(InvalidShape, match=r"quant_pre shape must be \[1, N\]"):
        _parse_l5101_matmul(
            [64, 64], pl.DT_INT8, [64, 32], [32, 64], lhs_dtype=pl.DT_INT8, quant=([2, 64], pl.DT_INT64)
        )
    # [1, 512] int64 = 4096 B，先被 Scaling 的 2048 B 容量检查拦下（比 N <= 256 的前端规则更早生效）。
    with pytest.raises(OutOfRange, match="exceeds Scaling capacity"):
        _parse_l5101_matmul(
            [64, 512], pl.DT_INT8, [64, 32], [32, 512], lhs_dtype=pl.DT_INT8, quant=([1, 512], pl.DT_INT64)
        )
    with pytest.raises(InvalidShape, match="quant_pre N must equal dst N"):
        _parse_l5101_matmul(
            [64, 64], pl.DT_INT8, [64, 32], [32, 64], lhs_dtype=pl.DT_INT8, quant=([1, 32], pl.DT_INT64)
        )


@pytest.mark.parametrize("with_bias, with_quant", [(True, False), (False, True), (True, True)])
def test_l5101_partial_with_optional_operands_requires_int32_dst(monkeypatch, with_bias, with_quant):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    dtype = pl.DT_INT8 if with_quant else pl.DT_FP16
    with pytest.raises(InvalidArgument, match="phase=Partial"):
        _parse_l5101_matmul(
            [64, 64], dtype, [64, 32], [32, 64],
            lhs_dtype=dtype,
            bias_dtype=dtype if with_bias else None,
            quant=([1, 64], pl.DT_INT64) if with_quant else None,
            phase=pl.AccPhase.Partial,
        )


def test_l5101_partial_requires_int32_dst(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    with pytest.raises(InvalidArgument, match="phase=Partial"):
        _parse_l5101_matmul([64, 64], pl.DT_FP16, [64, 16], [16, 64], phase=pl.AccPhase.Partial)
    program = _parse_l5101_matmul([64, 64], pl.DT_INT32, [64, 16], [16, 64], phase=pl.AccPhase.Partial)
    assert len(_find_call(program.get_function("main"), "block.matmul").args) == 3
