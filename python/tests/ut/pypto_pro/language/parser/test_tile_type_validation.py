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
"""Unit tests for invalid-parameter validation of pl.TileType and pl.make_tile_group.

Invalid values must be intercepted at parse time with actionable errors instead
of surfacing as opaque device/runtime failures (bad addresses, zero/negative
tile sizes, misaligned base-address expansion, ...).
"""

import os
from pathlib import Path
import re

from pypto_pro._errors import (
    InvalidArgument,
    InvalidFormat,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
)
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest

from pypto.pypto_impl import ir


def _parse(kernel) -> ir.Program:
    return parse_target_program(kernel, ir.SectionKind.Vector).program


_GOLDEN_DIR = Path(__file__).parent / "test_tile_type_validation_ir"


def _ir_golden(kernel, golden_name: str) -> str:
    """Whole-program IR text (memref ids normalized), compared against the .pypto golden.

    Set PYPTO_RENDER_IR=1 to (re)generate the golden files.
    """
    printed = re.sub(r"memref_id=\d+", "memref_id=<id>", str(_parse(kernel)))
    golden_path = _GOLDEN_DIR / f"{golden_name}.pypto"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(printed.rstrip("\n") + "\n", encoding="utf-8")
        return printed
    golden = golden_path.read_text(encoding="utf-8")
    assert printed.rstrip("\n") == golden.rstrip("\n")
    return printed


# ---------------------------------------------------------------------------
# pl.TileType invalid parameters
# ---------------------------------------------------------------------------


def test_tile_type_shape_zero_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidArgument, match="shape dimensions must be positive"):
        _parse(k)


def test_tile_type_shape_negative_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[-64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidArgument, match="shape dimensions must be positive"):
        _parse(k)


def test_tile_type_shape_empty_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidShape, match="shape must not be empty"):
        _parse(k)


def test_tile_type_bias_multi_row_rejected():
    # Bias (L0B) tiles must have exactly 1 row: [128, 128] is a hardware-invalid
    # bias shape and previously surfaced only as a F0FFFF compile error.
    @pl.jit
    def k(x: pl.Tensor[[128, 128], pl.DT_FP16]):
        tt = pl.TileType(shape=[128, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Bias)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    with pytest.raises(InvalidShape, match="Bias tiles must have exactly 1 row"):
        _parse(k)


def test_tile_type_bias_single_row_allowed():
    @pl.jit
    def k(x: pl.Tensor[[128, 128], pl.DT_FP16]):
        tt = pl.TileType(shape=[1, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Bias)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str


def test_tile_type_bias_non_nd_layout_rejected():
    @pl.jit(arch="3510")
    def k(x: pl.Tensor[[1, 128], pl.DT_FP32]):
        tt = pl.TileType(
            shape=[1, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Bias, layout=pl.DN
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    with pytest.raises(InvalidVal, match="Bias tiles require layout in \\{ND\\}"):
        _parse(k)


def test_move_mat_fp16_to_bias_allowed():
    # FP16 Mat -> FP32 Bias is the standard bias-feed path (TMovToBt half->float).
    @pl.jit
    def k(x: pl.Tensor[[1, 128], pl.DT_FP16]):
        bias_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[1, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
            addrs=0x30000, mutex_ids=[10])
        bias_l0b = pl.make_tile_group(
            type=pl.TileType(shape=[1, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Bias),
            addrs=0x0000, mutex_ids=[12])
        cur = bias_l1.next()
        pl.load(cur, x, [0, 0])
        pl.move(bias_l0b.current(), cur)

    ir_str = str(_parse(k))
    assert "block.move" in ir_str


def test_tile_type_shape_non_int_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64.0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match="must be a compile-time integer"):
        _parse(k)


def test_tile_type_shape_bool_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[True], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match="must be a compile-time integer"):
        _parse(k)


def test_tile_type_bad_dtype_direct_construction_rejected():
    # dtype=0 in kernel source resolves to DataType.BOOL (a valid enum value), so
    # the direct-construction path is the right place to probe a non-DataType dtype.
    with pytest.raises(TypeError, match=r"TileType dtype must be a pl\.DT_\* / DataType value"):
        _ = pl.TileType(shape=[64], dtype="fp16", target_memory=pl.MemorySpace.Vec)


def test_tile_type_bad_target_memory_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory="Vec")
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match="target_memory expects MemorySpace"):
        _parse(k)


def test_tile_type_ddr_target_memory_rejected():
    # Tiles are compile-time on-chip buffers; DDR (off-chip GM) is accessed via
    # pl.Tensor, so a DDR TileType is rejected instead of failing at codegen.
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.DDR)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(NotSupported, match="does not support MemorySpace.DDR"):
        _parse(k)


def test_tile_type_valid_shape_exceeds_shape_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, valid_shape=[65]
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidShape, match="exceeds tile shape dimension"):
        _parse(k)


def test_tile_type_valid_shape_rank_mismatch_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, valid_shape=[64, 1]
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidShape, match="must match shape rank"):
        _parse(k)


def test_tile_type_valid_shape_bad_value_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, valid_shape=[-2]
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidShape, match="positive or -1 \\(dynamic\\)"):
        _parse(k)


def test_tile_type_bad_fractal_rejected():
    # Reject non-integer fractal values before memory-specific validation.
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, fractal=True
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match="fractal must be a compile-time integer"):
        _parse(k)


@pytest.mark.parametrize("fractal", [None, 32, 512, 1024])
def test_tile_type_accepts_supported_fractal(fractal):
    tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, fractal=fractal)
    assert tile_type.fractal == fractal


def test_tile_type_rejects_unsupported_fractal():
    with pytest.raises(InvalidFormat, match=r"TileType fractal must be 32, 512 or 1024, got 256"):
        pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.ND, fractal=256)


def test_tile_type_compact_out_of_range_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, compact=-1
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidArgument, match="compact must be one of \\[0, 1, 2, 3\\]"):
        _parse(k)


# ---------------------------------------------------------------------------
# pl.make_tile_group invalid addrs / mutex_ids
# ---------------------------------------------------------------------------


def test_make_tile_group_negative_addrs_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=-0x100, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidVal, match="addrs must be at least 0"):
        _parse(k)


def test_make_tile_group_float_addrs_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0.5, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"pl\.make_tile_group: addrs expects int \| list, got a fp32 scalar"):
        _parse(k)


def test_make_tile_group_float_in_addrs_list_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=[0, 0.5], mutex_ids=[0, 1])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"addrs\[1\] must be a compile-time integer"):
        _parse(k)


def test_make_tile_group_bool_addrs_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=True, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"addrs must be a compile-time integer"):
        _parse(k)


def test_make_tile_group_none_addrs_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=None, mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"pl\.make_tile_group: addrs expects int \| list, got NoneType"):
        _parse(k)


def test_make_tile_group_str_in_addrs_list_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=["x"], mutex_ids=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match="Cannot convert .*str.* to IR expression"):
        _parse(k)


def test_make_tile_group_bool_mutex_id_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[True])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"mutex_ids\[0\] must be a compile-time integer"):
        _parse(k)


def test_make_tile_group_scalar_mutex_id_int_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=5)
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"pl\.make_tile_group: mutex_ids expects .*got a int64 scalar"):
        _parse(k)


def test_make_tile_group_scalar_mutex_id_float_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=0.0)
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidType, match=r"pl\.make_tile_group: mutex_ids expects .*got a fp32 scalar"):
        _parse(k)


def test_make_tile_group_unknown_kwarg_rejected():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0], foo=1)
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidArgument, match="unexpected keyword argument 'foo'"):
        _parse(k)


def test_make_tile_group_typo_kwarg_rejected():
    # mutex_ids -> mutex_id typo must point at the unknown keyword, not just
    # report a missing 'mutex_ids'.
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_id=[0])
        pl.load(g.next(), x, [0])

    with pytest.raises(InvalidArgument, match="unexpected keyword argument 'mutex_id'") as excinfo:
        _parse(k)
    # a near miss is named, so the fix does not have to be looked up
    assert "did you mean 'mutex_ids'?" in str(excinfo.value)


def test_make_tile_group_bwd_fwd_ids_ignored_for_compat():
    # bwd_ids/fwd_ids were silently ignored by the legacy parser and are kept
    # accepted for backward compatibility with existing operator repositories.
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0], bwd_ids=[0], fwd_ids=[0])
        _ = g.next()

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str


# ---------------------------------------------------------------------------
# Valid inputs must keep parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("valid_shape", [None, [-1, -1]])
def test_valid_dynamic_valid_shape_allowed(valid_shape):
    @pl.jit
    def k(x: pl.Tensor[[64, 64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, valid_shape=valid_shape
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        pl.load(g.next(), x, [0, 0])

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str
    assert "tile_view<-1 x -1>" in ir_str


def test_valid_contiguous_addrs_expansion():
    @pl.jit
    def k(x: pl.Tensor[[128, 128], pl.DT_FP16]):
        tt = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        db = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0, 1])
        pl.load(db.next(), x, [0, 0])
        pl.load(db.next(), x, [0, 0])

    ir_str = str(_parse(k))
    assert "32768" in ir_str  # second slot at base + 128*128*2


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_INT32])
@pytest.mark.parametrize("fractal", [32, 512])
def test_acc_rejects_non_1024_fractal(monkeypatch, arch, dtype, fractal):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(InvalidFormat, match=r"Acc tiles .*require fractal=1024"):
        pl.TileType(shape=[32, 32], dtype=dtype, target_memory=pl.MemorySpace.Acc, fractal=fractal)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_INT32])
@pytest.mark.parametrize("fractal", [None, 1024])
def test_acc_uses_fractal_1024(monkeypatch, arch, dtype, fractal):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    tile_type = pl.TileType(shape=[32, 32], dtype=dtype, target_memory=pl.MemorySpace.Acc, fractal=fractal)
    assert tile_type.fractal == 1024


def test_valid_acc_default_fractal():
    @pl.jit
    def k(x: pl.Tensor[[64, 64], pl.DT_FP32]):
        tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str


def test_valid_fractal_512_on_left_allowed():
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, fractal=512
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str


def test_valid_compact_row_plus_one_allowed():
    # CompactMode::RowPlusOne(=2) is a valid compact mode, must not be rejected.
    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, compact=2
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    ir_str = str(_parse(k))
    assert "block.make_mutex_tile" in ir_str


# ---------------------------------------------------------------------------
# pl.TileType conv layouts: multi-dim => pto::ConvTile (L1-only, layout-shaped)
# ---------------------------------------------------------------------------


def _conv_tt(**kwargs):
    return pl.TileType(**kwargs)


def test_conv_nc1hwc0_declared_and_grouped():
    """A multi-dim NC1HWC0 TileType parses and can be allocated in L1."""

    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
        )
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    ir_str = _ir_golden(k, "test_conv_nc1hwc0_declared_and_grouped")
    assert "block.make_mutex_tile" in ir_str


def test_conv_layered_groups_allocated():
    """L1 ConvTile + L0A/L0B/L0C 2-D tiles allocate as separate multi-buffer groups."""

    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        fmap = pl.TileType(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                           target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)
        l0a = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left)
        l0b = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
        l0c = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc)
        g1 = pl.make_tile_group(type=fmap, addrs=0x00000, depth=2, mutex_ids="auto")
        g2 = pl.make_tile_group(type=l0a, addrs=0x0000, depth=2, mutex_ids="auto")
        g3 = pl.make_tile_group(type=l0b, addrs=0x0000, depth=2, mutex_ids="auto")
        g4 = pl.make_tile_group(type=l0c, addrs=0x0000, depth=2, mutex_ids="auto")
        _ = (g1.next(), g2.next(), g3.next(), g4.next())

    ir_str = _ir_golden(k, "test_conv_layered_groups_allocated")
    # depth=2 slots per group, 4 groups.
    assert ir_str.count("block.make_mutex_tile") >= 8


@pytest.mark.parametrize(
    "shape,dtype,layout",
    [
        ([1, 4, 8, 8, 16], pl.DT_FP16, pl.Layout.NC1HWC0),
        ([2, 4, 8, 8, 32], pl.DT_INT8, pl.Layout.NC1HWC0),
        ([64, 4, 16, 16], pl.DT_FP16, pl.Layout.FRACTAL_Z),
        ([4, 8, 8, 64, 16], pl.DT_FP16, pl.Layout.FRACTAL_Z),
        ([1, 2, 4, 8, 8, 16], pl.DT_FP16, pl.Layout.NDC1HWC0),
        ([64, 4, 16, 16], pl.DT_FP16, pl.Layout.FRACTAL_Z_3D),
    ],
)
def test_conv_layout_shapes_accepted(shape, dtype, layout):
    tt = _conv_tt(shape=shape, dtype=dtype, target_memory=pl.MemorySpace.Mat, layout=layout)
    assert tt.layout == layout


def test_conv_layout_requires_l1():
    with pytest.raises(InvalidVal, match="must live in L1"):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Vec, layout=pl.Layout.NC1HWC0)


def test_conv_layout_rank_mismatch_rejected():
    with pytest.raises(InvalidShape, match="requires shape rank 5"):
        _conv_tt(shape=[2, 4, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)


def test_conv_layout_inner_c0_rejected():
    # fp16 C0 is 16; a last axis of 8 is not a whole 32-byte block.
    with pytest.raises(InvalidShape, match="requires its last dimension"):
        _conv_tt(shape=[1, 4, 8, 8, 8], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)


def test_conv_fractal_z_inner_box_rejected():
    # FRACTAL_Z_3D 4D is [C1DHW, N/16, 16, C0]; the 16 is fixed.
    with pytest.raises(InvalidShape, match="requires its second-to-last dimension"):
        _conv_tt(shape=[64, 4, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z_3D)


@pytest.mark.parametrize("n", [1, 15, 20, 63])
def test_conv_fractal_z_5d_rejects_n_not_multiple_of_16(n):
    # FRACTAL_Z 5D is [C1, H, W, N, C0]. The packed layout pads N to the 16-element box, so a
    # non-multiple N would leave BufferSize = Πdims short of the box the layout occupies.
    with pytest.raises(InvalidShape, match=r"requires its N dimension to be a multiple of 16"):
        _conv_tt(shape=[4, 8, 8, n, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z)


@pytest.mark.parametrize("n", [16, 32])
def test_conv_fractal_z_5d_accepts_aligned_n(n):
    tt = _conv_tt(shape=[4, 8, 8, n, 16], dtype=pl.DT_FP16,
                  target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z)
    assert tt.layout == pl.Layout.FRACTAL_Z


def test_multi_dim_without_conv_layout_rejected():
    """A multi-dim tile without a conv layout is rejected by the IR rank-2 gate."""

    @pl.jit
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        # Layout-less Vec tile: passes the 2-D checks, so the IR rank-2 gate rejects it.
        tt = pl.TileType(shape=[1, 64, 1], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        _ = g.next()

    with pytest.raises(NotSupported, match="TileType only supports rank-2 shape"):
        _parse(k)


def test_conv_layout_dtype_not_supported_rejected():
    with pytest.raises(InvalidType, match="only support dtypes"):
        _conv_tt(shape=[1, 4, 8, 8, 8], dtype=pl.DT_INT4,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)


def test_conv_layout_rejects_fractal_argument():
    with pytest.raises(InvalidVal, match="drop the 'fractal' argument"):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0, fractal=512)


def test_conv_valid_shape_forms_accepted():
    # -1 marks a dynamic valid dim (runtime-settable via set_validshape); a static dim
    # may pin any extent within [1, declared]. Rank and bounds are checked generically
    # in TileType.__post_init__ for every tile, conv included.
    tt = _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                  target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
                  valid_shape=[-1, -1, -1, -1, -1])
    assert tt.valid_shape == [-1, -1, -1, -1, -1]
    _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
             target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
             valid_shape=[1, 4, -1, -1, 16])


def test_conv_valid_shape_rank_mismatch_rejected():
    with pytest.raises(InvalidShape, match="must match shape rank 5"):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
                 valid_shape=[-1, -1])


@pytest.mark.parametrize("valid,match", [
    ([1, 4, 8, 8, 17], "exceeds tile shape dimension 16"),
    ([1, 4, 8, 8, 0], "must be positive or -1"),
    ([1, 4, 8, 8, -2], "must be positive or -1"),
])
def test_conv_valid_shape_out_of_range_rejected(valid, match):
    with pytest.raises(InvalidShape, match=match):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
                 valid_shape=valid)


def test_conv_set_validshape_all_dynamic_parses():
    """One runtime value per shape dim; the all-dynamic declaration makes every dim settable."""

    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
            valid_shape=[-1, -1, -1, -1, -1],
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        pl.set_validshape(g.next(), [1, 4, 4, 4, 16])

    ir_str = _ir_golden(k, "test_conv_set_validshape_all_dynamic")
    assert "block.set_validshape" in ir_str


def test_conv_set_validshape_group_broadcast_parses():
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
            valid_shape=[-1, -1, -1, -1, -1],
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=2, mutex_ids=[0, 1])
        pl.set_validshape(g, [1, 4, 4, 4, 16])

    program = _parse(k)
    assert str(program).count("block.set_validshape") == 2


def test_conv_set_validshape_without_declaration_parses():
    # The IR TileType constructor normalizes an omitted valid_shape to all -1 (dynamic), the
    # same as a 2-D tile, so an undeclared conv tile is runtime-settable as-is.
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        pl.set_validshape(g.next(), [1, 4, 4, 4, 16])

    program = _parse(k)
    assert "block.set_validshape" in str(program)


def test_conv_set_validshape_rejects_static_declared_dim():
    # A static valid dim keeps its compile-time value and is not runtime-settable (the 2-D
    # rule, mirrored); a declared static dim therefore blocks the whole runtime set.
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
            valid_shape=[-1, -1, -1, -1, 16],
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        pl.set_validshape(g.next(), [1, 4, 4, 4, 16])

    with pytest.raises(InvalidOperation, match="cannot modify a TileType with static valid_shape"):
        _parse(k)


@pytest.mark.parametrize("values,match", [
    ([1, 4, 4, 4, 0], "must be at least 1"),
    ([1, 4, 4, 4, 17], "must be at most 16"),
    ([1, 4, 4, 4], "requires 5 values"),
])
def test_conv_set_validshape_value_contract_rejected(values, match):
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
            valid_shape=[-1, -1, -1, -1, -1],
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        pl.set_validshape(g.next(), values)

    with pytest.raises((InvalidVal, InvalidShape), match=match):
        _parse(k)


@pytest.mark.parametrize(
    "shape, conv, values, match",
    [
        ([16, 16], False, 1, r"requires exactly 3 arguments, but got 2"),
        ([16, 16], False, 3, r"requires exactly 3 arguments, but got 4"),
        ([1, 4, 8, 8, 16], True, 4, r"requires exactly 6 arguments, but got 5"),
        ([1, 4, 8, 8, 16], True, 6, r"requires exactly 6 arguments, but got 7"),
    ],
)
def test_set_validshape_ir_builder_rejects_inexact_arity(shape, conv, values, match):
    """The op registration itself demands the tile plus exactly rank-many values, so paths
    that bypass the frontend (direct IR construction) fail at build time with the expected
    count instead of at codegen."""
    span = ir.Span.unknown()
    hw = ir.HardwareInfo()
    if conv:
        hw.conv_layout = int(ir.Layout.NC1HWC0)
    dims = [ir.ConstInt(d, ir.DataType.INT64, span) for d in shape]
    tile = ir.Var("tile", ir.TileType(dims, ir.DataType.FP16, None, None, hw), span)
    values = [ir.ConstInt(1, ir.DataType.INT64, span) for _ in range(values)]
    with pytest.raises(RuntimeError, match=match):
        ir.create_op_call("block.set_validshape", [tile, *values], {}, span)


def test_conv_layout_rejects_pad_argument():
    with pytest.raises(InvalidVal, match="drop the 'pad' argument"):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0, pad=1)


def test_conv_layout_rejects_non_normal_compact():
    with pytest.raises(InvalidVal, match="drop the 'compact' argument"):
        _conv_tt(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0, compact=2)


# ---------------------------------------------------------------------------
# strides: H/W dilation strides, conv tiles only
# ---------------------------------------------------------------------------


def test_strides_accepted_for_conv_tile_type():
    tt = pl.TileType(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.Layout.NC1HWC0, strides=[2, 3])
    assert tt.strides == [2, 3]


def test_strides_rejected_for_non_conv_tile_type():
    with pytest.raises(InvalidVal, match="only supported for a conv-layout"):
        pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, strides=[2, 3])


@pytest.mark.parametrize("strides", [[2], [0, 1], [1, 1.5], [256, 1], [1, 257]])
def test_strides_rejects_invalid(strides):
    with pytest.raises(InvalidArgument, match=r"strides must be \[stride_h, stride_w\] of positive integers"):
        pl.TileType(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                    layout=pl.Layout.NC1HWC0, strides=strides)


def test_strides_accepts_upper_bound():
    tt = pl.TileType(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.Layout.NC1HWC0, strides=[255, 255])
    assert tt.strides == [255, 255]


def test_strides_stored_in_make_tile_type():
    from pypto_pro.ir.op.tile_ops import make_mutex_tile_expr

    def strides_of(strides):
        call = make_mutex_tile_expr(shape=[16, 16], dtype=ir.DataType.FP16, target_memory=pl.MemorySpace.Mat,
                                    layout=pl.Layout.NZ, addr=0, strides=strides)
        return call.type.hardware_info.stride_h, call.type.hardware_info.stride_w

    assert strides_of([2, 3]) == (2, 3)
    assert strides_of(None) == (1, 1)
