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
"""Host-side validation tests for the DAV_9201 only matmul / matmul_mx dtype combinations."""

from itertools import count

from pypto_pro import DataType, ir
from pypto_pro._errors import InvalidShape, InvalidType, InvalidVal
from pypto_pro.ir.op.matmul_ops import _ir_matmul, _ir_matmul_acc, _ir_matmul_mx, _ir_matmul_mx_acc
from pypto_pro.ir.op.memory_ops import _check_layout_dtype
from pypto_pro.ir.op.tile_ops import TileType
import pytest

_MEMREF_IDS = count()

_LAYOUT_HARDWARE = {
    ir.Layout.NZ: (ir.TileLayout.col_major, ir.TileLayout.row_major),
    ir.Layout.ZN: (ir.TileLayout.row_major, ir.TileLayout.col_major),
    ir.Layout.ND: (ir.TileLayout.row_major, ir.TileLayout.none_box),
    ir.Layout.ZZ: (ir.TileLayout.row_major, ir.TileLayout.row_major),
    ir.Layout.NN: (ir.TileLayout.col_major, ir.TileLayout.col_major),
}

_ARCH_9201 = "9201"
_ARCH_3510 = "3510"

_9201_ONLY_MATMUL_COMBOS = (
    (DataType.FP16, DataType.INT8, DataType.FP32),
    (DataType.BF16, DataType.INT8, DataType.FP32),
    (DataType.FP16, DataType.FP8E4M3FN, DataType.FP32),
    (DataType.BF16, DataType.FP8E4M3FN, DataType.FP32),
)

_9201_ONLY_MX_INPUT_COMBOS = (
    (DataType.FP16, DataType.FP4E2M1),
    (DataType.BF16, DataType.FP4E2M1),
    (DataType.FP8E4M3FN, DataType.FP4E2M1),
    (DataType.FP8E4M3FN, DataType.HF4),
    (DataType.FP16, DataType.HF4),
    (DataType.BF16, DataType.HF4),
    (DataType.HF4, DataType.HF4),
)

# Representative 3510 combos that stay valid on 9201.
_3510_MATMUL_COMBOS = (
    (DataType.INT8, DataType.INT8, DataType.INT32),
    (DataType.FP16, DataType.FP16, DataType.FP32),
    (DataType.HF8, DataType.HF8, DataType.FP32),
)

_REJECTED_MATMUL_COMBOS_ON_9201 = (
    (DataType.INT8, DataType.INT4, DataType.INT32),
    (DataType.INT8, DataType.UINT4, DataType.INT32),
    (DataType.FP16, DataType.INT4, DataType.FP32),
    (DataType.BF16, DataType.INT4, DataType.FP32),
    (DataType.FP32, DataType.INT8, DataType.FP32),
    (DataType.FP16, DataType.FP8E5M2, DataType.FP32),
    (DataType.FP8E5M2, DataType.FP4E2M1, DataType.FP32),
)

_REJECTED_MX_COMBOS_ON_9201 = (
    (DataType.FP4E2M1, DataType.FP8E4M3FN),
    (DataType.BF16, DataType.FP4E1M2),
    (DataType.FP8E5M2, DataType.FP4E2M1),
    (DataType.FP16, DataType.FP4E1M2),
)


def _tile(name, shape, dtype, memory_space, *, layout=None, fractal=None):
    span = ir.Span.unknown()
    dims = [ir.ConstInt(dim, DataType.INT64, span) for dim in shape]
    memref = ir.MemRef(memory_space, ir.ConstInt(0, DataType.INT64, span), 65536, next(_MEMREF_IDS))
    hardware_info = None
    if layout is not None:
        blayout, slayout = _LAYOUT_HARDWARE[layout]
        hardware_info = ir.HardwareInfo(blayout, slayout, 512 if fractal is None else fractal)
    return ir.Var(name, ir.TileType(dims, dtype, memref, None, hardware_info=hardware_info), span)


def _tensor(name, shape, dtype, layout):
    span = ir.Span.unknown()
    dims = [ir.ConstInt(dim, DataType.INT64, span) for dim in shape]
    strides = [ir.ConstInt(1, DataType.INT64, span) for _ in shape]
    return ir.Var(name, ir.TensorType(dims, dtype, None, ir.TensorView(strides, layout)), span)


def _matmul_tiles(lhs_dtype, rhs_dtype, dst_dtype):
    return {
        "dst": _tile("dst", [64, 64], dst_dtype, ir.MemorySpace.Acc),
        "acc": _tile("acc", [64, 64], dst_dtype, ir.MemorySpace.Acc),
        "lhs": _tile("lhs", [64, 64], lhs_dtype, ir.MemorySpace.Left),
        "rhs": _tile("rhs", [64, 64], rhs_dtype, ir.MemorySpace.Right),
    }


def _scale_groups(dtype, k):
    return k // 64 * 4 if dtype == DataType.HF4 else k // 32


def _mx_tiles(lhs_dtype, rhs_dtype, *, k=64, n=64):
    return {
        "dst": _tile("dst", [64, n], DataType.FP32, ir.MemorySpace.Acc),
        "acc": _tile("acc", [64, n], DataType.FP32, ir.MemorySpace.Acc),
        "lhs": _tile("lhs", [64, k], lhs_dtype, ir.MemorySpace.Left),
        "rhs": _tile("rhs", [k, n], rhs_dtype, ir.MemorySpace.Right),
        "scale_a": _tile(
            "scale_a", [64, _scale_groups(lhs_dtype, k)],
            (DataType.UINT8 if lhs_dtype == DataType.HF4 else DataType.FP8E8M0), ir.MemorySpace.ScaleLeft,
            layout=ir.Layout.ZZ, fractal=32
        ),
        "scale_b": _tile(
            "scale_b", [_scale_groups(rhs_dtype, k), n],
            (DataType.UINT8 if rhs_dtype == DataType.HF4 else DataType.FP8E8M0), ir.MemorySpace.ScaleRight,
            layout=ir.Layout.NN, fractal=32
        ),
    }


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
@pytest.mark.parametrize("lhs_dtype,rhs_dtype,dst_dtype", _9201_ONLY_MATMUL_COMBOS)
def test_matmul_a6_only_dtype_combination(arch, lhs_dtype, rhs_dtype, dst_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    tiles = _matmul_tiles(lhs_dtype, rhs_dtype, dst_dtype)

    if arch == _ARCH_9201:
        assert _ir_matmul(tiles["dst"], tiles["lhs"], tiles["rhs"]).name == "block.matmul"
        call = _ir_matmul_acc(None, tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"])
        assert call.name == "block.matmul_acc"
    else:
        with pytest.raises(InvalidType, match="unsupported dtype combination"):
            _ir_matmul(tiles["dst"], tiles["lhs"], tiles["rhs"])
        with pytest.raises(InvalidType, match="unsupported dtype combination"):
            _ir_matmul_acc(None, tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"])


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
@pytest.mark.parametrize("lhs_dtype,rhs_dtype", _9201_ONLY_MX_INPUT_COMBOS)
def test_matmul_mx_a6_only_dtype_combination(arch, lhs_dtype, rhs_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    tiles = _mx_tiles(lhs_dtype, rhs_dtype)

    if arch == _ARCH_9201:
        call = _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])
        assert call.name == "block.matmul_mx"
        call = _ir_matmul_mx_acc(
            tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"]
        )
        assert call.name == "block.matmul_mx_acc"
    else:
        with pytest.raises(InvalidType, match="must be FP8/FP4 combo and dst FP32"):
            _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])
        with pytest.raises(InvalidType, match="must be FP8/FP4 combo and dst FP32"):
            _ir_matmul_mx_acc(
                tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"]
            )


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
def test_subbyte_weight_load_and_extract_combinations(arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    load = (
        _tensor("src", [128, 128], DataType.HF4, ir.Layout.ND),
        _tile("dst", [64, 64], DataType.HF4, ir.MemorySpace.Mat, layout=ir.Layout.NZ),
    )
    extract = (
        _tile("src", [64, 64], DataType.HF4, ir.MemorySpace.Mat, layout=ir.Layout.NZ),
        _tile("dst", [64, 64], DataType.HF4, ir.MemorySpace.Right, layout=ir.Layout.ZN),
    )

    if arch == _ARCH_9201:
        _check_layout_dtype("load", *load, is_transpose=False)
        _check_layout_dtype("extract", *extract)
    else:
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _check_layout_dtype("load", *load, is_transpose=False)
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _check_layout_dtype("extract", *extract)


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
def test_subbyte_weight_plain_move_is_rejected(arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    src = _tile("src", [64, 64], DataType.HF4, ir.MemorySpace.Mat, layout=ir.Layout.NZ)
    dst = _tile("dst", [64, 64], DataType.HF4, ir.MemorySpace.Left, layout=ir.Layout.NZ)

    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
        _check_layout_dtype("move", src, dst)


@pytest.mark.parametrize("lhs_dtype,rhs_dtype,dst_dtype", _3510_MATMUL_COMBOS)
def test_matmul_keeps_a5_combos_on_9201(lhs_dtype, rhs_dtype, dst_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _matmul_tiles(lhs_dtype, rhs_dtype, dst_dtype)

    assert _ir_matmul(tiles["dst"], tiles["lhs"], tiles["rhs"]).name == "block.matmul"


@pytest.mark.parametrize("lhs_dtype,rhs_dtype,dst_dtype", _REJECTED_MATMUL_COMBOS_ON_9201)
def test_matmul_rejects_unlisted_combos_on_9201(lhs_dtype, rhs_dtype, dst_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _matmul_tiles(lhs_dtype, rhs_dtype, dst_dtype)

    with pytest.raises(InvalidType, match="unsupported dtype combination"):
        _ir_matmul(tiles["dst"], tiles["lhs"], tiles["rhs"])


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", _REJECTED_MX_COMBOS_ON_9201)
def test_matmul_mx_rejects_unlisted_combos_on_9201(lhs_dtype, rhs_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _mx_tiles(lhs_dtype, rhs_dtype)

    with pytest.raises(InvalidType, match="must be FP8/FP4 combo and dst FP32"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])


def test_matmul_mx_keeps_a5_combos_on_9201(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    for lhs_dtype, rhs_dtype in ((DataType.FP8E4M3FN, DataType.FP8E5M2), (DataType.FP4E2M1, DataType.FP4E1M2)):
        tiles = _mx_tiles(lhs_dtype, rhs_dtype)

        call = _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])
        assert call.name == "block.matmul_mx"


def test_matmul_mx_rejects_non_fp32_outputs_for_a6_combos(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _mx_tiles(DataType.FP16, DataType.HF4)

    tiles["dst"] = _tile("dst", [64, 64], DataType.FP16, ir.MemorySpace.Acc)
    with pytest.raises(InvalidType, match="must be FP8/FP4 combo and dst FP32"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])

    tiles["dst"] = _tile("dst", [64, 64], DataType.FP32, ir.MemorySpace.Acc)
    tiles["acc"] = _tile("acc", [64, 64], DataType.INT32, ir.MemorySpace.Acc)
    with pytest.raises(InvalidType, match="acc_tile must use FP32 dtype"):
        _ir_matmul_mx_acc(
            tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"]
        )

    tiles["acc"] = _tile("acc", [64, 64], DataType.FP32, ir.MemorySpace.Acc)
    bias = _tile("bias", [1, 64], DataType.FP16, ir.MemorySpace.Bias)
    with pytest.raises(InvalidType, match="bias_tile must use FP32 dtype"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"], bias)


@pytest.mark.parametrize("dtype", [DataType.INT4, DataType.HF4])
def test_subbyte_weight_unlisted_transfer_layouts_rejected_on_9201(dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)

    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
        _check_layout_dtype(
            "load",
            _tensor("src", [128, 128], dtype, ir.Layout.ND),
            _tile("dst", [64, 64], dtype, ir.MemorySpace.Mat, layout=ir.Layout.ZN),
            is_transpose=False,
        )
    with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
        _check_layout_dtype(
            "extract",
            _tile("src", [64, 64], dtype, ir.MemorySpace.Mat, layout=ir.Layout.NZ),
            _tile("dst", [64, 64], dtype, ir.MemorySpace.Left, layout=ir.Layout.ZN),
        )


@pytest.mark.parametrize("dtype", [DataType.INT4, DataType.HF4])
def test_subbyte_weight_tile_last_dim_must_be_even(dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)

    TileType(shape=[64, 64], dtype=dtype, target_memory=ir.MemorySpace.Right)
    with pytest.raises(InvalidShape, match="last dimension must be a multiple of 2"):
        TileType(shape=[64, 63], dtype=dtype, target_memory=ir.MemorySpace.Right)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (DataType.INT4, "unknown"),
        (DataType.HF4, "hifloat4x2_t"),
        (DataType.UINT4, "unknown"),
        (DataType.HF4_SCALE, "hif4_scale"),
    ],
)
def test_subbyte_dtype_c_type_string(dtype, expected):
    assert dtype.to_c_type_string() == expected


def test_hf4_tile_prints_c_type_string():
    span = ir.Span.unknown()
    dims = [ir.ConstInt(64, DataType.INT64, span), ir.ConstInt(64, DataType.INT64, span)]

    assert "hifloat4x2_t" in str(ir.TileType(dims, DataType.HF4))


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
@pytest.mark.parametrize(
    "src_layout,dst_layout,is_transpose",
    [
        (ir.Layout.ND, ir.Layout.NZ, False),
        (ir.Layout.ND, ir.Layout.ZN, True),
    ],
)
def test_subbyte_weight_load_tile_combinations(src_layout, dst_layout, is_transpose, arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    src = _tensor("src", [128, 128], DataType.HF4, src_layout)
    dst = _tile("dst", [64, 64], DataType.HF4, ir.MemorySpace.Mat, layout=dst_layout)

    if arch == _ARCH_9201:
        _check_layout_dtype("load_tile", src, dst, is_transpose=is_transpose)
    else:
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _check_layout_dtype("load_tile", src, dst, is_transpose=is_transpose)


@pytest.mark.parametrize("lhs_dtype", [DataType.FP8E4M3FN, DataType.FP16, DataType.BF16])
def test_matmul_mx_hif4_rhs_scale_rows_are_four_bytes_per_64_elements(lhs_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)

    for k, rows in ((64, 4), (128, 8)):
        tiles = _mx_tiles(lhs_dtype, DataType.HF4, k=k, n=64)

        assert tiles["scale_a"].type.shape[1].value == k // 32
        assert tiles["scale_b"].type.shape[0].value == rows
        call = _ir_matmul_mx(
            tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"]
        )
        assert call.name == "block.matmul_mx"
        call = _ir_matmul_mx_acc(
            tiles["dst"], tiles["acc"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"]
        )
        assert call.name == "block.matmul_mx_acc"


@pytest.mark.parametrize("rows", [2, 4, 9])
def test_matmul_mx_hif4_rhs_rejects_scale_rows_not_matching_64_element_groups(rows, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _mx_tiles(DataType.FP16, DataType.HF4, k=128, n=64)
    tiles["scale_b"] = _tile(
        "scale_b", [rows, 64], DataType.UINT8, ir.MemorySpace.ScaleRight, layout=ir.Layout.NN, fractal=32
    )

    with pytest.raises(InvalidType, match="scale_b shape must match rhs_tile HiF4 scale groups"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])


@pytest.mark.parametrize("rhs_dtype", [DataType.FP8E5M2, DataType.FP4E2M1])
def test_matmul_mx_non_hif4_rhs_keeps_32_element_scale_groups(rhs_dtype, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _mx_tiles(DataType.FP8E4M3FN, rhs_dtype, k=128, n=64)

    _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])

    tiles["scale_b"] = _tile(
        "scale_b", [8, 64], DataType.FP8E8M0, ir.MemorySpace.ScaleRight, layout=ir.Layout.NN, fractal=32
    )
    with pytest.raises(InvalidType, match="scale_b shape must match rhs_tile MX groups"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])


def test_matmul_mx_scale_dtype_follows_data_dtype(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    tiles = _mx_tiles(DataType.FP16, DataType.HF4)
    tiles["scale_b"] = _tile(
        "scale_b", [4, 64], DataType.FP8E8M0, ir.MemorySpace.ScaleRight, layout=ir.Layout.NN, fractal=32
    )

    with pytest.raises(InvalidType, match="scale_b must use UINT8 dtype"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])

    tiles = _mx_tiles(DataType.FP8E4M3FN, DataType.FP8E5M2)
    tiles["scale_b"] = _tile(
        "scale_b", [2, 64], DataType.UINT8, ir.MemorySpace.ScaleRight, layout=ir.Layout.NN, fractal=32
    )
    with pytest.raises(InvalidType, match="scale_b must use FP8E8M0 dtype"):
        _ir_matmul_mx(tiles["dst"], tiles["lhs"], tiles["rhs"], tiles["scale_a"], tiles["scale_b"])


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
@pytest.mark.parametrize(
    "src_layout, dst_layout",
    [
        (ir.Layout.HIF4_SCALE_ND, ir.Layout.ZZ),
        (ir.Layout.HIF4_SCALE_DN, ir.Layout.NN),
    ],
)
def test_hif4_scale_load_combinations(arch, src_layout, dst_layout, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    src = _tensor("src", [2, 64], DataType.HF4_SCALE, src_layout)
    dst = _tile("dst", [8, 64], DataType.UINT8, ir.MemorySpace.Mat, layout=dst_layout, fractal=32)

    if arch == _ARCH_9201:
        _check_layout_dtype("load", src, dst, is_transpose=False)
    else:
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _check_layout_dtype("load", src, dst, is_transpose=False)


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
@pytest.mark.parametrize(
    "src_layout, dst_layout",
    [
        (ir.Layout.HIF4_A_ZZ, ir.Layout.ZZ),
        (ir.Layout.HIF4_B_NN, ir.Layout.NN),
    ],
)
def test_hif4_fractal_scale_load_combinations(arch, src_layout, dst_layout, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    src = _tensor("src", [64, 8], DataType.UINT8, src_layout)
    dst = _tile("dst", [64, 8], DataType.UINT8, ir.MemorySpace.Mat, layout=dst_layout, fractal=32)

    if arch == _ARCH_9201:
        _check_layout_dtype("load", src, dst, is_transpose=False)
    else:
        with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
            _check_layout_dtype("load", src, dst, is_transpose=False)


@pytest.mark.parametrize("arch", [_ARCH_9201, _ARCH_3510])
def test_uint8_scale_move_combinations(arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    moves = (
        (_tile("src", [64, 8], DataType.UINT8, ir.MemorySpace.Mat, layout=ir.Layout.ZZ, fractal=32),
         _tile("dst", [64, 8], DataType.UINT8, ir.MemorySpace.ScaleLeft, layout=ir.Layout.ZZ, fractal=32)),
        (_tile("src", [8, 64], DataType.UINT8, ir.MemorySpace.Mat, layout=ir.Layout.NN, fractal=32),
         _tile("dst", [8, 64], DataType.UINT8, ir.MemorySpace.ScaleRight, layout=ir.Layout.NN, fractal=32)),
    )

    for src, dst in moves:
        if arch == _ARCH_9201:
            _check_layout_dtype("extract", src, dst)
        else:
            with pytest.raises(InvalidType, match="unsupported layout/dtype combination"):
                _check_layout_dtype("extract", src, dst)


def test_fractal_32_scale_alignment_and_layout(monkeypatch):
    # Rows are exempt for MX/scale fractal (pto skips Rows%InnerRows for fractalMxSize) on ALL
    # arch: an E8M0 ZZ scale tile with 4 rows is accepted on both 9201 and 3510 (baseline).
    for arch in (_ARCH_9201, _ARCH_3510):
        monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
        TileType(shape=[4, 2], dtype=DataType.FP8E8M0, target_memory=ir.MemorySpace.Mat,
                 layout=ir.Layout.ZZ, fractal=32)

    # Cols are always enforced (pto: Cols % InnerCols): NN uint8 [16,34] is rejected.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_9201)
    with pytest.raises(InvalidVal, match=r"requires Cols \(34\) to be a multiple of inner box cols"):
        TileType(shape=[16, 34], dtype=DataType.UINT8, target_memory=ir.MemorySpace.Mat,
                 layout=ir.Layout.NN, fractal=32)
    # uint8 ZZ (HF4) layout allowance is 9201-only; 8 rows is fine (rows exempt).
    TileType(shape=[8, 8], dtype=DataType.UINT8, target_memory=ir.MemorySpace.Mat,
             layout=ir.Layout.ZZ, fractal=32)
    # ...and the uint8 ZZ layout is not allowed on 3510 (baseline).
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", _ARCH_3510)
    with pytest.raises(Exception):
        TileType(shape=[8, 8], dtype=DataType.UINT8, target_memory=ir.MemorySpace.Mat,
                 layout=ir.Layout.ZZ, fractal=32)
