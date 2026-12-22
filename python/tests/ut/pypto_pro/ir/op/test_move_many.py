#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""pl.move(tuple, tuple): grouping of equidistant runs into block.move_many.

Pins the pure grouping/eligibility logic in memory_ops: which pairs are merge-eligible,
how runs split at the 255-repeat limit, when a pair falls back to a single block.move,
and that emitted op order follows the written pair order. The Expr stand-in below only
exposes the ``.type`` (TileType + MemRef) that the helpers read, so no kernel is needed.
"""

from pathlib import Path

from pypto_pro._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    NotSupported,
)
from pypto_pro.ir.op import memory_ops
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

from pypto.pypto_impl import ir

SPAN = ir.Span.unknown()
FRACTAL = 2560  # (64 / 16 + 1) * 512B: the diagonal step used by the KDA case


class _TileExpr:
    """Expr stand-in: the grouping helpers only read ``.type``."""

    __slots__ = ("type",)

    def __init__(self, memref, dtype, rows, cols):
        self.type = ir.TileType([rows, cols], dtype, memref)


def _tile(addr, *, space, dtype=ir.DataType.FP16, rows=16, cols=16):
    memref = ir.MemRef(space, ir.ConstInt(addr, ir.DataType.INT64, SPAN), 512, SPAN)
    return _TileExpr(memref, dtype, rows, cols)


def _pair(src_addr, dst_addr, *, src_space=ir.MemorySpace.Mat, dst_space=ir.MemorySpace.Left,
          dtype=ir.DataType.FP16, rows=16, cols=16):
    return (_tile(dst_addr, space=dst_space, dtype=dtype, rows=rows, cols=cols),
            _tile(src_addr, space=src_space, dtype=dtype, rows=rows, cols=cols))


def _equidistant(count, step=FRACTAL, base=0):
    return [_pair(base + index * step, base + index * step) for index in range(count)]


def _attrs(run):
    return memory_ops._move_many_run_attrs(run)


# ---------------------------------------------------------------------------
# Attr computation / eligibility
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("count", [2, 3, 4, 255])
def test_equidistant_run_merges(count):
    assert _attrs(_equidistant(count)) == {"count": count, "src_stride": FRACTAL, "dst_stride": FRACTAL, "m_step": 1}


def test_repeat_limit_is_255():
    assert _attrs(_equidistant(255)) is not None
    assert _attrs(_equidistant(256)) is None


def test_single_pair_never_merges():
    assert _attrs(_equidistant(1)) is None


@pytest.mark.parametrize("step", [-FRACTAL, 300, -300])
def test_negative_or_non_multiple_delta_falls_back(step):
    assert _attrs(_equidistant(2, step=step)) is None


def test_zero_delta_merges_with_zero_stride():
    # Same source/destination repeated: merged exactly as written (stride 0).
    assert _attrs(_equidistant(2, step=0)) == {
        "count": 2, "src_stride": 0, "dst_stride": 0, "m_step": 1}


def test_positive_delta_merges():
    assert _attrs(_equidistant(2, step=512)) == {
        "count": 2, "src_stride": 512, "dst_stride": 512, "m_step": 1}


def test_too_large_stride_falls_back():
    huge = 0x10000 * 512  # one fractal past the uint16 range
    assert _attrs(_equidistant(2, step=huge)) is None


def test_stride_upper_bound_is_inclusive():
    limit = 0xFFFF * 512  # largest uint16 fractal stride
    assert _attrs(_equidistant(2, step=limit)) == {
        "count": 2, "src_stride": limit, "dst_stride": limit, "m_step": 1}


def test_unequal_deltas_fall_back():
    run = [_pair(0, 0), _pair(FRACTAL, FRACTAL), _pair(3 * FRACTAL, 3 * FRACTAL)]
    assert _attrs(run) is None


def test_independent_source_and_target_strides():
    run = [_pair(index * FRACTAL, index * 2 * FRACTAL) for index in range(3)]
    assert _attrs(run) == {"count": 3, "src_stride": FRACTAL, "dst_stride": 2 * FRACTAL, "m_step": 1}


@pytest.mark.parametrize("dtype,cols", [
    (ir.DataType.FP16, 16),
    (ir.DataType.BF16, 16),
    (ir.DataType.INT8, 32),
    (ir.DataType.FP8E4M3FN, 32),
    (ir.DataType.FP8E5M2, 32),
    (ir.DataType.HF8, 32),
    (ir.DataType.FP32, 8),
])
def test_supported_dtype_fractal_block_is_eligible(dtype, cols):
    # One 512B fractal: 16 rows x (32B / sizeof(dtype)) columns.
    assert memory_ops._is_move_many_pair(*_pair(0, 0, dtype=dtype, cols=cols)) is True


@pytest.mark.parametrize("dtype,cols", [
    (ir.DataType.INT16, 16),     # no L1->L0 overload
    (ir.DataType.UINT16, 16),    # no L1->L0 overload
    (ir.DataType.INT64, 16),     # 64-bit not supported
    (ir.DataType.FP64, 16),
    (ir.DataType.FP4E2M1, 64),   # packed 4-bit needs the _s4 instruction
    (ir.DataType.FP4E1M2, 64),
    (ir.DataType.FP16, 8),       # wrong k0 for the dtype
    (ir.DataType.FP32, 16),      # 16x16 fp32 spans two K fractals
    (ir.DataType.INT8, 16),      # half a 32B c0 block
    (ir.DataType.INT32, 8),      # the single-Tile move table has no int32 combination
    (ir.DataType.UINT32, 8),     # likewise for uint32
    (ir.DataType.UINT8, 32),     # Mat->L0 has no uint8 combination (Vec->Vec only)
    (ir.DataType.FP8E8M0, 32),   # MX scale dtype, Mat->Scale* only
])
def test_unsupported_dtype_or_block_shape_is_not_eligible(dtype, cols):
    assert memory_ops._is_move_many_pair(*_pair(0, 0, dtype=dtype, cols=cols)) is False


@pytest.mark.parametrize("rows,cols", [(16, 32), (32, 32), (24, 16)])
def test_non_fractal_blocks_are_not_eligible(rows, cols):
    assert memory_ops._is_move_many_pair(*_pair(0, 0, rows=rows, cols=cols)) is False


def test_other_dtype_is_not_eligible():
    assert memory_ops._is_move_many_pair(*_pair(0, 0, dtype=ir.DataType.FP32)) is False


def test_other_path_is_not_eligible():
    vec = ir.MemorySpace.Vec
    assert memory_ops._is_move_many_pair(*_pair(0, 0, src_space=vec, dst_space=vec)) is False
    bias = ir.MemorySpace.Bias
    assert memory_ops._is_move_many_pair(*_pair(0, 0, dst_space=bias)) is False


_LAYOUT_NZ = (ir.TileLayout.col_major, ir.TileLayout.row_major)
_LAYOUT_ZN = (ir.TileLayout.row_major, ir.TileLayout.col_major)


def _set_layout(tile, blayout, slayout):
    tile_type = tile.type
    tile.type = ir.TileType(
        list(tile_type.shape), tile_type.dtype, tile_type.memref, tile_type.tile_view,
        ir.HardwareInfo(blayout, slayout, 512),
    )
    return tile


def test_layout_mismatch_is_not_eligible():
    dst, src = _pair(0, 0, dst_space=ir.MemorySpace.Right)
    _set_layout(src, *_LAYOUT_NZ)
    _set_layout(dst, *_LAYOUT_ZN)
    assert memory_ops._is_move_many_pair(dst, src) is False
    _set_layout(src, *_LAYOUT_ZN)
    assert memory_ops._is_move_many_pair(dst, src) is True


def test_layout_change_breaks_the_run():
    first = _pair(0, 0, dst_space=ir.MemorySpace.Right)
    _set_layout(first[0], *_LAYOUT_ZN)
    _set_layout(first[1], *_LAYOUT_ZN)
    second = _pair(FRACTAL, FRACTAL, dst_space=ir.MemorySpace.Right)
    _set_layout(second[0], *_LAYOUT_ZN)
    _set_layout(second[1], *_LAYOUT_NZ)
    assert len(memory_ops._split_move_runs([first, second])) == 2


def test_mixed_path_breaks_the_run():
    mergeable = _equidistant(2)
    vec = _pair(2 * FRACTAL, 2 * FRACTAL, src_space=ir.MemorySpace.Vec, dst_space=ir.MemorySpace.Vec)
    runs = memory_ops._split_move_runs(mergeable + [vec] + _equidistant(2, base=3 * FRACTAL))
    assert [len(run) for run in runs] == [2, 1, 2]


def test_dtype_change_breaks_the_run():
    fp16 = _equidistant(2)
    bf16 = _pair(2 * FRACTAL, 2 * FRACTAL, dtype=ir.DataType.BF16)
    bf16_next = _pair(3 * FRACTAL, 3 * FRACTAL, dtype=ir.DataType.BF16)
    runs = memory_ops._split_move_runs(fp16 + [bf16, bf16_next])
    assert [len(run) for run in runs] == [2, 2]


def test_multifractal_block_merges_with_actual_m_step():
    # 32x16 blocks (m_step=2, 1024B), spaced by the block height -> no overlap.
    pairs = [_pair(i * 1024, i * 1024, rows=32, cols=16) for i in range(3)]
    assert _attrs(pairs) == {"count": 3, "src_stride": 1024, "dst_stride": 1024, "m_step": 2}


def test_multifractal_block_overlap_still_merges():
    # Block is 1024B tall but the target steps only 512B: the blocks overlap, which
    # is still merged as written (hardware iterates k in order, later write wins).
    pairs = [_pair(0, 0, rows=32, cols=16), _pair(512, 512, rows=32, cols=16)]
    assert _attrs(pairs) == {"count": 2, "src_stride": 512, "dst_stride": 512, "m_step": 2}


def test_mixed_block_heights_do_not_merge():
    assert _attrs([_pair(0, 0, rows=16, cols=16), _pair(1024, 1024, rows=32, cols=16)]) is None


def test_256_pairs_split_into_255_plus_1():
    runs = memory_ops._split_move_runs(_equidistant(256))
    assert [len(run) for run in runs] == [255, 1]
    assert _attrs(runs[0])["count"] == 255
    assert _attrs(runs[1]) is None  # a single pair lowers to block.move


def test_mixed_order_is_preserved():
    # merge, single, merge -> runs keep written order
    first = _equidistant(2)
    lone = _pair(5 * FRACTAL, 5 * FRACTAL, rows=32, cols=16)
    third = _equidistant(2, base=8 * FRACTAL)
    runs = memory_ops._split_move_runs(first + [lone] + third)
    assert [len(run) for run in runs] == [2, 1, 2]


# ---------------------------------------------------------------------------
# End-to-end: emitted IR op order
# ---------------------------------------------------------------------------

@pl.jit(auto_mutex=False)
def _kernel_merge4(_e: pl.DT_INT64):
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
    pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))


@pl.jit(auto_mutex=False)
def _kernel_lone_pair(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0),), (pl.make_tile(mt, addr=0),))


@pl.jit(auto_mutex=False)
def _kernel_length_mismatch(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0),), (pl.make_tile(mt, addr=0), pl.make_tile(mt, addr=FRACTAL)))


@pl.jit(auto_mutex=False)
def _kernel_non_tile_element(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0), 1), (pl.make_tile(mt, addr=0), 2))


@pl.jit(auto_mutex=False)
def _kernel_with_offset(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0),), (pl.make_tile(mt, addr=0),), offset=[0, 0])


@pl.jit(auto_mutex=False)
def _k_subview_static(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s = pl.make_tile(mt, addr=0)
    d = pl.make_tile(lt, addr=0)
    pl.move(
        (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
        (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
    )


@pl.jit(auto_mutex=True)
def _k_subview_dynamic(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x2000], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x2000], depth=2, mutex_ids=[2, 3])
    s = sg.current()
    d = dg.current()
    pl.move(
        (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
        (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
    )


@pl.jit(auto_mutex=True)
def _k_subview_two_bases(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x2000], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x2000], depth=2, mutex_ids=[2, 3])
    s = sg.current()
    d1 = dg.current()
    d2 = dg.current()
    pl.move((d1[0:16, 0:16], d2[16:32, 16:32]), (s[0:16, 0:16], s[16:32, 16:32]))


@pl.jit(auto_mutex=False)
def _k_static_valid_shape(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.NZ, valid_shape=[32, 16])
    lt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                     layout=pl.NZ, valid_shape=[32, 16])
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=0x800)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=0x800)
    pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=False)
def _k_runtime_valid_shape(n: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=0x800)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=0x800)
    pl.set_validshape(s0, [n, 16])
    pl.set_validshape(d0, [n, 16])
    pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=True)
def _k_runtime_slot_aliases_merge(n: pl.DT_INT64):
    # Two spellings of one runtime slot are one base.
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x200], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x200], depth=2, mutex_ids=[2, 3])
    s = sg.current()
    v = s
    w = s
    pl.move((dg[0], dg[1]), (v, w))


@pl.jit(auto_mutex=True)
def _k_two_runtime_slots_do_not_merge(n: pl.DT_INT64):
    # Two current() calls may select different slots at runtime.
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x200], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x200], depth=2, mutex_ids=[2, 3])
    s1 = sg.current()
    s2 = sg.current()
    pl.move((dg[0], dg[1]), (s1, s2))


@pl.jit(auto_mutex=False)
def _k_parent_valid_shape_slices_merge(n: pl.DT_INT64):
    # A slice is a tile of its own: a valid shape set on the parent does not
    # restrict it.
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s = pl.make_tile(mt, addr=0)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=FRACTAL)
    pl.set_validshape(s, [n, 64])
    pl.move((d0, d1), (s[0:16, 0:16], s[16:32, 16:32]))


@pl.jit(auto_mutex=True)
def _k_side_mixed_bases(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=512)
    sg = pl.make_tile_group(type=mt, addrs=[0x1000, 0x1200], depth=2, mutex_ids=[4, 5])
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=512)
    d2 = pl.make_tile(lt, addr=1024)
    d3 = pl.make_tile(lt, addr=1536)
    s = sg.current()
    pl.move((d0, d1, d2, d3), (s0, s1, s, s))


@pl.jit(auto_mutex=True)
def _k_cross_side_mixed(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x2000], depth=2, mutex_ids=[0, 1])
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=512)
    s = sg.current()
    pl.move((d0, d1), (s[0:16, 0:16], s[16:32, 16:32]))


@pl.jit(auto_mutex=True)
def _k_group_const_index(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x2000], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x2000], depth=2, mutex_ids=[2, 3])
    pl.move((dg[0], dg[1]), (sg[0], sg[1]))


@pl.jit(auto_mutex=True)
def _k_view_valid_shape(n: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=0x2000)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=512)
    with pl.section_cube():
        v0 = s0[0:16, 0:16]
        v1 = s1[0:16, 0:16]
        pl.set_validshape(v0, [n, 16])
        pl.move((d0, d1), (v0, v1))


@pl.jit(auto_mutex=True)
def _k_group_valid_shape(n: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x2000], depth=2, mutex_ids=[0, 1])
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=0x2000)
    pl.set_validshape(sg, [n, 64])
    pl.move((d0, d1), (sg[0], sg[1]))


@pl.jit(auto_mutex=True)
def _k_group_slot_valid_shape(n: pl.DT_INT64):
    # Every spelling of g[0] is a fresh expression; the slot must still be recognised.
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x200], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x200], depth=2, mutex_ids=[2, 3])
    pl.set_validshape(sg[0], [n, 16])
    pl.move((dg[0], dg[1]), (sg[0], sg[0]))


@pl.jit(auto_mutex=True)
def _k_group_alias_valid_shape(n: pl.DT_INT64):
    # The group is reached through an alias of its handle.
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x200], depth=2, mutex_ids=[0, 1])
    alias = sg
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x200], depth=2, mutex_ids=[2, 3])
    pl.set_validshape(alias, [n, 16])
    pl.move((dg[0], dg[1]), (sg[0], sg[0]))


@pl.jit(auto_mutex=True)
def _k_group_other_slots_still_merge(n: pl.DT_INT64):
    # Only slot 0 was changed; slots 1 and 2 keep merging.
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0, 0x200, 0x400], depth=3, mutex_ids=[0, 1, 2])
    dg = pl.make_tile_group(type=lt, addrs=[0, 0x200, 0x400], depth=3, mutex_ids=[3, 4, 5])
    pl.set_validshape(sg[0], [n, 16])
    pl.move((dg[1], dg[2]), (sg[1], sg[2]))


@pl.jit(auto_mutex=False)
def _k_partial_valid_shape(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.NZ, valid_shape=[16, -1])
    lt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                     layout=pl.NZ, valid_shape=[16, -1])
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=512)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=512)
    pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=False)
def _k_invalid_valid_shape(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.NZ, valid_shape=[24, 16])
    lt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                     layout=pl.NZ, valid_shape=[24, 16])
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=512)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=512)
    pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=False)
def _k_view_view_fallback(_e: pl.DT_INT64):
    mt_f = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    mt_b = pl.TileType(shape=[64, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt_f = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    lt_b = pl.TileType(shape=[64, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt_f, addr=0)
    s1 = pl.make_tile(mt_b, addr=0x2000)
    d0 = pl.make_tile(lt_f, addr=0)
    d1 = pl.make_tile(lt_b, addr=0x2000)
    with pl.section_cube():
        pl.move((d0[0:16, 0:16], d1[0:16, 0:16]), (s0[0:16, 0:16], s1[0:16, 0:16]))


@pl.jit(auto_mutex=False)
def _k_view_and_whole(_e: pl.DT_INT64):
    mt16 = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    mt64 = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt16 = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    lt64 = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt16, addr=0)
    s1 = pl.make_tile(mt64, addr=512)
    d0 = pl.make_tile(lt16, addr=0)
    d1 = pl.make_tile(lt64, addr=512)
    with pl.section_cube():
        pl.move((d0, d1[0:16, 0:16]), (s0, s1[0:16, 0:16]))


@pl.jit(auto_mutex=False)
def _k_subview_rows32(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s = pl.make_tile(mt, addr=0)
    d = pl.make_tile(lt, addr=0)
    pl.move((d[0:32, 0:16], d[32:64, 0:16]), (s[0:32, 0:16], s[32:64, 0:16]))


@pl.jit(auto_mutex=False)
def _k_subview_via_var(_e: pl.DT_INT64):
    # A view bound to a name keeps its parent/offset metadata.
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=FRACTAL)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=FRACTAL)
    with pl.section_cube():
        v0 = s0[0:16, 0:16]
        v1 = s1[0:16, 0:16]
        pl.move((d0, d1), (v0, v1))


@pl.jit(auto_mutex=False)
def _k_subview_nested(_e: pl.DT_INT64):
    # A view of a view is not merged: only one level of offset is proven.
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=FRACTAL)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=FRACTAL)
    with pl.section_cube():
        outer = s0[0:32, 0:32]
        pl.move((d0, d1), (outer[0:16, 0:16], s1[0:16, 0:16]))


@pl.jit(auto_mutex=False)
def _k_subview_dynamic_offset(row: pl.DT_INT64):
    # A runtime slice start cannot prove a compile-time stride: it must fall
    # back to one offset move, not fail.
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    d0 = pl.make_tile(lt, addr=0)
    with pl.section_cube():
        pl.move((d0,), (s0[row:row + 16, 0:16],))


def test_subview_with_runtime_offset_falls_back_to_one_offset_move():
    ops = _move_ops(_k_subview_dynamic_offset)
    assert len(ops) == 1
    assert "block.move(" in ops[0] and "block.move_many" not in ops[0]


def test_subview_bound_to_variable_merges():
    ops = _move_ops(_k_subview_via_var)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def test_nested_subview_is_not_merged():
    # The nested pair falls back to one offset move on its own container.
    ops = _move_ops(_k_subview_nested)
    assert all("block.move_many" not in op for op in ops)
    assert len(ops) == 2


def test_side_mixed_bases_split_into_two_runs():
    # static half and dynamic half cannot share one side's stride proof.
    ops = _move_ops(_k_side_mixed_bases)
    assert len(ops) == 2
    assert all("block.move_many" in op and "count=2" in op for op in ops)


def test_cross_side_static_dynamic_merges():
    # Each side is judged on its own: dynamic dst over a static run is fine.
    ops = _move_ops(_k_cross_side_mixed)
    assert len(ops) == 1 and "block.move_many" in ops[0]
    assert "count=2" in ops[0] and "src_stride=2560" in ops[0] and "dst_stride=512" in ops[0]


def test_group_constant_index_is_static_and_merges():
    ops = _move_ops(_k_group_const_index)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def test_runtime_slot_aliases_merge():
    ops = _move_ops(_k_runtime_slot_aliases_merge)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def test_two_runtime_slots_do_not_merge():
    ops = _move_ops(_k_two_runtime_slots_do_not_merge)
    assert all("block.move_many" not in op for op in ops)


def test_parent_valid_shape_does_not_restrict_slices():
    ops = _move_ops(_k_parent_valid_shape_slices_merge)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def test_view_runtime_valid_shape_prevents_merge():
    ops = _move_ops(_k_view_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_group_runtime_valid_shape_prevents_merge():
    ops = _move_ops(_k_group_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_group_slot_runtime_valid_shape_prevents_merge():
    ops = _move_ops(_k_group_slot_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_group_alias_runtime_valid_shape_prevents_merge():
    ops = _move_ops(_k_group_alias_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_group_other_slots_still_merge_after_set_validshape():
    ops = _move_ops(_k_group_other_slots_still_merge)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def test_partially_dynamic_valid_shape_prevents_merge():
    ops = _move_ops(_k_partial_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_non_fractal_valid_shape_prevents_merge():
    ops = _move_ops(_k_invalid_valid_shape)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_view_view_fallback_uses_plain_moves():
    # No offset move here: both operands are views, so shape compat passes.
    ops = _move_ops(_k_view_view_fallback)
    assert len(ops) == 2 and all("block.move_many" not in op for op in ops)


def test_view_and_whole_tile_share_one_run():
    ops = _move_ops(_k_view_and_whole)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=2" in ops[0]


def _move_ops(kernel):
    program = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Cube)[0]
    text = str(program.get_function(kernel.__name__))
    return [line.strip() for line in text.splitlines() if "block.move" in line]


def test_ir_merges_four_pairs_into_one_op():
    ops = _move_ops(_kernel_merge4)
    assert len(ops) == 1
    assert "block.move_many" in ops[0]
    assert "count=4" in ops[0] and "src_stride=2560" in ops[0] and "dst_stride=2560" in ops[0]


def test_ir_single_pair_stays_a_block_move():
    ops = _move_ops(_kernel_lone_pair)
    assert len(ops) == 1
    assert "block.move(" in ops[0]
    assert "block.move_many" not in ops[0]


@pl.vector_function(mode="simd")
def _vf_struct_with_move(dst, src):
    pl.move(dst, src)


@pl.jit(auto_mutex=False)
def _k_move_in_vector_function(_t: pl.Tensor[[16, 16], pl.DT_FP16]):
    tt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    a = pl.make_tile(tt, addr=0)
    b = pl.make_tile(tt, addr=0x1000)
    with pl.section_vector():
        _vf_struct_with_move(a, b)


@pl.vector_function(mode="simd")
def _vf_tile_plus_offset(dst, src, row):
    src + row        # a new tile built on src: not another name for it


@pl.jit(auto_mutex=False)
def _k_tile_plus_offset_in_vector_function(count: pl.DT_INT32):
    with pl.section_vector():
        tt = pl.TileType(shape=[2, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt, addr=0)
        dst = pl.make_tile(tt, addr=0x1000)
        _vf_tile_plus_offset(dst, src, count)


@pl.jit(auto_mutex=False)
def _k_empty_sequence(_e: pl.DT_INT64):
    pl.move((), ())


@pl.jit(auto_mutex=False)
def _k_reinterpret_int8(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s16 = pl.make_tile(mt, addr=0)
    s8 = pl.reinterpret(s16, dtype=pl.DT_INT8, shape=[64, 32], layout=pl.NZ)
    d8 = pl.make_tile(lt, addr=0)
    with pl.section_cube():
        pl.move(
            (d8[0:16, 0:32], d8[16:32, 0:32], d8[32:48, 0:32], d8[48:64, 0:32]),
            (s8[0:16, 0:32], s8[16:32, 0:32], s8[32:48, 0:32], s8[48:64, 0:32]),
        )


@pl.jit(auto_mutex=False)
def _k_branch_merged_view(n: pl.DT_INT64):
    mt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=0x2000)
    d0 = pl.make_tile(lt, addr=0)
    with pl.section_cube():
        if n > 0:
            v = s0[0:16, 0:16]
        else:
            v = s1[0:16, 0:16]
        pl.move((d0,), (v,))


def _direct_move_many(attrs, count=2, empty=False, scalar_element=False):
    span = ir.Span.unknown()
    left = ir.TileType(
        [16, 16], ir.DataType.FP16,
        ir.MemRef(ir.MemorySpace.Left, ir.ConstInt(0, ir.DataType.INT64, span), 512, span),
    )
    mat = ir.TileType(
        [16, 16], ir.DataType.FP16,
        ir.MemRef(ir.MemorySpace.Mat, ir.ConstInt(0, ir.DataType.INT64, span), 512, span),
    )
    size = 0 if empty else count
    make = (lambda i, name: ir.Var(f"{name}{i}", ir.ScalarType(ir.DataType.INT64), span)) \
        if scalar_element else (lambda i, name: ir.Var(f"{name}{i}", left if name == "d" else mat, span))
    dst = ir.MakeTuple([make(i, "d") for i in range(size)], span)
    src = ir.MakeTuple([make(i, "s") for i in range(size)], span)
    return ir.create_op_call("block.move_many", [dst, src], attrs, span)


@pytest.mark.parametrize("attrs,count,empty,message", [
    ({"count": 1, "src_stride": 512, "dst_stride": 512, "m_step": 1}, 2, True, "must not be empty"),
    ({"count": 1, "src_stride": 512, "dst_stride": 512, "m_step": 1}, 2, False, "count must equal the tuple length"),
    ({"count": 2, "src_stride": 511, "dst_stride": 512, "m_step": 1}, 2, False, "multiples of 512"),
    ({"count": 2, "src_stride": 0x10000 * 512, "dst_stride": 512, "m_step": 1}, 2, False, "multiples of 512"),
    ({"count": 2, "src_stride": 512, "dst_stride": 512, "m_step": 0}, 2, False, "m_step must be in"),
    ({"count": 2, "src_stride": 512, "dst_stride": 512, "m_step": 256}, 2, False, "m_step must be in"),
])
def test_block_move_many_rejects_bad_attrs(attrs, count, empty, message):
    with pytest.raises(RuntimeError, match=message):
        _direct_move_many(attrs, count=count, empty=empty)


def test_block_move_many_rejects_non_tile_elements():
    with pytest.raises(RuntimeError, match="every dst element must be TileType"):
        _direct_move_many(
            {"count": 2, "src_stride": 512, "dst_stride": 512, "m_step": 1}, scalar_element=True
        )


def test_tile_plus_offset_in_vector_function_is_not_an_alias(monkeypatch):
    # Like a slice, ``tile + offset`` builds a new tile. The transfer must be told
    # so, otherwise a valid shape set on the source would restrict the new tile.
    from pypto_pro.language.parser import _ast_parser

    seen = []
    original = _ast_parser.ASTParser._transfer_group_metadata

    def recording(self, target, *sources, alias=True):
        if getattr(target, "name", None) == "block.subview":
            seen.append(alias)
        return original(self, target, *sources, alias=alias)

    monkeypatch.setattr(_ast_parser.ASTParser, "_transfer_group_metadata", recording)
    _k_tile_plus_offset_in_vector_function.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    assert seen == [False]


def test_move_inside_vector_function_is_rejected():
    with pytest.raises(NotSupported, match="not supported inside @pl.vector_function"):
        _k_move_in_vector_function.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_empty_sequence_is_rejected():
    with pytest.raises(InvalidArgument, match="must not be empty"):
        _k_empty_sequence.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


def test_reinterpret_view_merges():
    ops = _move_ops(_k_reinterpret_int8)
    assert len(ops) == 1 and "block.move_many" in ops[0] and "count=4" in ops[0]


def test_branch_merged_view_is_not_silently_merged():
    # A window selected in either branch has no single parent, so the address proof
    # cannot resolve it. It must fail instead of emitting a whole-parent move.
    with pytest.raises(InvalidShape, match="dst tile shape"):
        _move_ops(_k_branch_merged_view)


@pl.jit(auto_mutex=False)
def _k_branch_merged_views_wide(n: pl.DT_INT64):
    # The parent is 64x16, so its whole shape also passes the block-shape check.
    # Merged views must not be mistaken for that whole tile.
    mt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=0x800)
    if n > 0:
        v = s0[0:16, 0:16]
    else:
        v = s0[16:32, 0:16]
    if n > 0:
        u = s0[32:48, 0:16]
    else:
        u = s0[48:64, 0:16]
    pl.move((d0, d1), (v, u))


def test_branch_merged_views_are_not_merged():
    # Which window v and u denote is decided at runtime, so no stride can be proven.
    ops = _move_ops(_k_branch_merged_views_wide)
    assert all("block.move_many" not in op for op in ops)
    assert len(ops) == 2


@pl.jit(auto_mutex=False)
def _k_branch_merged_view_matmul(n: pl.DT_INT64):
    lt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                     layout=pl.NZ, fractal=1024)
    lhs = pl.make_tile(lt, addr=0)
    rhs = pl.make_tile(rt, addr=0)
    acc = pl.make_tile(ct, addr=0)
    if n > 0:
        v = lhs[0:16, 0:16]
    else:
        v = lhs[16:32, 16:32]
    pl.matmul(acc, v, rhs)


def test_branch_merged_view_is_rejected_by_matmul():
    # Still a window whatever the branch takes; matmul has no stride for it.
    with pytest.raises(InvalidOperation, match="sub-view of an L0A/L0B tile"):
        _k_branch_merged_view_matmul.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


def test_ir_length_mismatch_is_rejected():
    with pytest.raises(InvalidArgument, match="lengths differ"):
        _move_ops(_kernel_length_mismatch)


def test_ir_non_tile_element_is_rejected():
    with pytest.raises(InvalidType, match="must be a Tile"):
        _move_ops(_kernel_non_tile_element)


def test_ir_op_level_parameters_are_rejected():
    with pytest.raises(NotSupported, match="does not support offset"):
        _move_ops(_kernel_with_offset)


@pl.jit(auto_mutex=False)
def _kernel_with_transpose(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0),), (pl.make_tile(mt, addr=0),), transpose=True)


def test_ir_tuple_form_rejects_transpose():
    with pytest.raises(NotSupported, match="does not support .*transpose"):
        _move_ops(_kernel_with_transpose)


@pl.jit(auto_mutex=False)
def _kernel_mixed_form_dst_tuple(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move((pl.make_tile(lt, addr=0),), pl.make_tile(mt, addr=0))


@pl.jit(auto_mutex=False)
def _kernel_mixed_form_src_tuple(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move(pl.make_tile(lt, addr=0), (pl.make_tile(mt, addr=0),))


@pytest.mark.parametrize("kernel,side", [
    (_kernel_mixed_form_dst_tuple, "src_tile"),
    (_kernel_mixed_form_src_tuple, "dst_tile"),
])
def test_ir_mixed_form_is_rejected(kernel, side):
    with pytest.raises(InvalidArgument, match=rf"must both be sequences.*single Tile for {side}"):
        _move_ops(kernel)


@pl.jit(auto_mutex=False)
def _kernel_cross_dtype(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=FRACTAL)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=False)
def _kernel_mixed_dst_dtype(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt_bf = pl.TileType(shape=[16, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    lt_fp = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=FRACTAL)
    d0 = pl.make_tile(lt_bf, addr=0)
    d1 = pl.make_tile(lt_fp, addr=FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1), (s0, s1))


@pl.jit(auto_mutex=False)
def _kernel_int32_single(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    pl.move(pl.make_tile(lt, addr=0), pl.make_tile(mt, addr=0))


@pl.jit(auto_mutex=False)
def _kernel_int32_tuple(_e: pl.DT_INT64):
    mt = pl.TileType(shape=[16, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=FRACTAL)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1), (s0, s1))


@pytest.mark.parametrize("kernel", [_kernel_cross_dtype, _kernel_mixed_dst_dtype])
def test_ir_batch_rejects_cross_dtype_like_a_single_move(kernel):
    # The block shape only pins the c0 width, so same-width dtypes (fp16/bf16)
    # used to merge; the single-Tile move gate rejects them and so must the tuple form.
    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
        _move_ops(kernel)


def test_ir_int32_batch_matches_the_single_move():
    # int32/uint32 have no entry in the single-Tile move table, so neither form may accept them.
    for kernel in (_kernel_int32_single, _kernel_int32_tuple):
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _move_ops(kernel)


@pl.jit(auto_mutex=False)
def _cg_merge4_l0a(t: pl.Tensor[[64, 64], pl.DT_FP16]):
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


@pl.jit(auto_mutex=False)
def _cg_merge4_l0b(t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN)
    rt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    d0 = pl.make_tile(rt, addr=0 * FRACTAL)
    d1 = pl.make_tile(rt, addr=1 * FRACTAL)
    d2 = pl.make_tile(rt, addr=2 * FRACTAL)
    d3 = pl.make_tile(rt, addr=3 * FRACTAL)
    s0 = pl.make_tile(mt, addr=0 * FRACTAL)
    s1 = pl.make_tile(mt, addr=1 * FRACTAL)
    s2 = pl.make_tile(mt, addr=2 * FRACTAL)
    s3 = pl.make_tile(mt, addr=3 * FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))


@pl.jit(auto_mutex=False)
def _cg_l0b_transpose_fallback(t: pl.Tensor[[64, 64], pl.DT_FP16]):
    """Mat NZ -> Right ZN needs the transposed load, so the tuple form must not merge."""
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    rt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    d0 = pl.make_tile(rt, addr=0 * FRACTAL)
    d1 = pl.make_tile(rt, addr=1 * FRACTAL)
    d2 = pl.make_tile(rt, addr=2 * FRACTAL)
    d3 = pl.make_tile(rt, addr=3 * FRACTAL)
    s0 = pl.make_tile(mt, addr=0 * FRACTAL)
    s1 = pl.make_tile(mt, addr=1 * FRACTAL)
    s2 = pl.make_tile(mt, addr=2 * FRACTAL)
    s3 = pl.make_tile(mt, addr=3 * FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))


@pl.jit(auto_mutex=False)
def _cg_merge4_int8(t: pl.Tensor[[64, 64], pl.DT_INT8]):
    mt = pl.TileType(shape=[16, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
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


@pl.jit(auto_mutex=False)
def _cg_merge4_fp32(t: pl.Tensor[[64, 64], pl.DT_FP32]):
    mt = pl.TileType(shape=[16, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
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


@pl.jit(auto_mutex=False)
def _cg_merge2_rows32(t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[32, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[32, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=1024)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=1024)
    with pl.section_cube():
        pl.move((d0, d1), (s0, s1))


def _codegen_source(kernel):
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch
    from test_common import capture_codegen_targets

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def test_codegen_emits_l0a_strided_call():
    src = _codegen_source(_cg_merge4_l0a)
    assert "__pypto_strided_l1l0a<decltype(" in src
    assert "__pypto_strided_l1l0b<decltype(" not in src
    assert "#include <pypto_datamove.h>" in src


def test_codegen_emits_l0b_strided_call():
    src = _codegen_source(_cg_merge4_l0b)
    assert "__pypto_strided_l1l0b<decltype(" in src
    assert "__pypto_strided_l1l0a<decltype(" not in src
    assert "#include <pypto_datamove.h>" in src


def test_codegen_l0b_transpose_fallback():
    src = _codegen_source(_cg_l0b_transpose_fallback)
    assert "__pypto_strided_l1l0b<decltype(" not in src
    assert "__pypto_strided_l1l0a<decltype(" not in src
    assert src.count("TMOV<") == 4


@pl.jit(auto_mutex=False)
def _cg_single_move(t: pl.Tensor[[16, 16], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    s = pl.make_tile(mt, addr=0)
    d = pl.make_tile(lt, addr=0)
    with pl.section_cube():
        pl.move(d, s)


def test_codegen_includes_datamove_header_for_plain_cube_kernels():
    # Cube kernels include the shared header unconditionally; templates only
    # instantiate on use, so a kernel without a tuple move stays free of helpers.
    src = _codegen_source(_cg_single_move)
    assert src.count("#include <pypto_datamove.h>") == 1
    assert "__pypto_strided_l1l0a<decltype(" not in src


def test_codegen_helper_is_emitted_once_per_kernel():
    assert _codegen_source(_cg_merge4_l0a).count("#include <pypto_datamove.h>") == 1


@pl.jit(auto_mutex=False)
def _kernel_fallback(_e: pl.DT_INT64):
    vt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    d0 = pl.make_tile(vt, addr=0x0)
    d1 = pl.make_tile(vt, addr=0x400)
    s0 = pl.make_tile(vt, addr=0x1000)
    s1 = pl.make_tile(vt, addr=0x1400)
    pl.move((d0, d1), (s0, s1))


def _golden(name):
    return Path(__file__).with_name(name)


def _function(kernel):
    return kernel.to_kernel_def().parse_target_program(ir.SectionKind.Cube)[0].get_function(kernel.__name__)


def test_move_many_ir_matches_dump():
    assert_ir_matches_dump(_function(_kernel_merge4), _golden("test_move_many_merge.pypto"))


def test_move_many_fallback_ir_matches_dump():
    assert_ir_matches_dump(_function(_kernel_fallback), _golden("test_move_many_fallback.pypto"))


@pytest.mark.parametrize("kernel", [_cg_merge4_int8, _cg_merge4_fp32])
def test_codegen_emits_strided_call_for_other_dtypes(kernel):
    src = _codegen_source(kernel)
    assert "__pypto_strided_l1l0a<decltype(" in src
    assert "#include <pypto_datamove.h>" in src


@pl.jit(auto_mutex=False)
def _cg_merge4_fp8(t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 32], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 32], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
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


@pl.jit(auto_mutex=False)
def _cg_merge4_hf8(t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 32], dtype=pl.DT_HF8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 32], dtype=pl.DT_HF8, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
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


@pytest.mark.parametrize("kernel", [_cg_merge4_fp8, _cg_merge4_hf8])
def test_codegen_emits_strided_call_for_8bit_float(kernel):
    src = _codegen_source(kernel)
    assert "__pypto_strided_l1l0a<decltype(" in src
    assert "data(), 1, 4, 5, 5);" in src


def test_move_many_strided_call_golden(assert_golden):
    """Full CCE golden: one strided call, its exact stride/count, no extra moves."""
    assert_golden(_codegen_source(_cg_merge4_l0a), "cce")


def test_codegen_uses_actual_m_step():
    src = _codegen_source(_cg_merge2_rows32)
    assert "data(), 2, 2, " in src   # m_step=2, count=2
    assert "#include <pypto_datamove.h>" in src


def test_static_parent_subviews_merge():
    ops = _move_ops(_k_subview_static)
    assert len(ops) == 1
    assert "block.move_many" in ops[0]
    assert "count=4" in ops[0] and "src_stride=2560" in ops[0] and "m_step=1" in ops[0]


def test_static_valid_shape_uses_valid_extent():
    # A statically declared tail block moves its valid rows, not the physical ones.
    ops = _move_ops(_k_static_valid_shape)
    assert len(ops) == 1
    assert "block.move_many" in ops[0]
    assert "count=2" in ops[0] and "m_step=2" in ops[0]


def test_runtime_valid_shape_prevents_merge():
    # set_validshape changes how far a single move reaches; a merged run would
    # use the static shape instead, so the pair must stay a plain move.
    ops = _move_ops(_k_runtime_valid_shape)
    assert len(ops) == 2
    assert all("block.move(" in op and "block.move_many" not in op for op in ops)


def test_dynamic_slot_subviews_merge():
    ops = _move_ops(_k_subview_dynamic)
    assert len(ops) == 1
    assert "block.move_many" in ops[0] and "count=4" in ops[0]


def test_two_runtime_bases_do_not_merge():
    ops = _move_ops(_k_subview_two_bases)
    assert len(ops) == 2
    assert all("block.move(" in op for op in ops)


def test_subview_block_height_gives_m_step():
    ops = _move_ops(_k_subview_rows32)
    assert len(ops) == 1
    assert "m_step=2" in ops[0] and "dst_stride=1024" in ops[0]
