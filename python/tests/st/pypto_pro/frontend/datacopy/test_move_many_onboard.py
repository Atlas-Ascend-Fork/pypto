# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------
"""On-board tests for the tuple form of ``pl.move`` (batch equidistant L1->L0 moves).

Covers the merge decision and its device behaviour:
  - the single strided L1->L0A / L1->L0B instruction and its numerical result,
  - runtime-selected slot rotation inside a loop,
  - valid-shape rules (static tail block participates, runtime ``set_validshape`` falls back),
  - the fallback paths (transposed load, runtime offset, mixed bases),
  - the matmul family rejecting sliced L0 operands.

Each numerical check moves a block matrix into L0 and then multiplies by an identity
operand, so the accumulator result is the moved tile itself.
"""

import os

from pypto_pro import ir
from pypto_pro._errors import InvalidOperation
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

SUB = 16
TILE = 64
FRACTAL = 512


def _require_3510(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if "Ascend950" not in name:
        pytest.skip(f"Current device is {name}, not 3510 (Ascend950). Skip.")


def _diag_blocks(device, rows=TILE, cols=TILE, dtype=torch.float16):
    """Blocks of constant value along the block diagonal (transpose-invariant)."""
    value = torch.zeros((rows, cols), device=device, dtype=dtype)
    for index in range(rows // SUB):
        value[index * SUB:(index + 1) * SUB, index * SUB:(index + 1) * SUB] = float(index + 1)
    return value


def _bands(device, rows=TILE, cols=SUB, dtype=torch.float16):
    """Row bands of constant value; the moved blocks are stacked down the rows."""
    value = torch.zeros((rows, cols), device=device, dtype=dtype)
    for index in range(rows // SUB):
        value[index * SUB:(index + 1) * SUB, :] = float(index + 1)
    return value


def _identity(device, size=SUB, dtype=torch.float16):
    return torch.eye(size, device=device, dtype=dtype)


def _ir_ops(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Cube).program
    text = str(program.get_function(kernel.__name__))
    return [line.strip() for line in text.splitlines() if "block.move" in line]


def _merged(ops):
    return [op for op in ops if "block.move_many" in op]


# =====================================================================================
# P0: L0A static diagonal blocks
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_l0a_diagonal(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                    zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                    ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                    out: pl.Tensor[[TILE, TILE], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=mt, addrs=0x2000, mutex_ids=[1])
    z1 = pl.make_tile_group(type=mt, addrs=0x4000, mutex_ids=[5])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        z = z1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.load(z, zeros, [0, 0])
        pl.move(d, z)
        pl.move(
            (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
            (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
        )
        pl.move(b, i)
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


@pytest.mark.soc("950")
def test_move_many_l0a_static_diagonal():
    _require_3510(ST_DEVICE)
    a = _diag_blocks(ST_DEVICE)
    out = torch.zeros((TILE, TILE), device=ST_DEVICE, dtype=torch.float32)
    _k_l0a_diagonal(a, torch.zeros_like(a), _identity(ST_DEVICE, TILE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    ops = _ir_ops(_k_l0a_diagonal)
    merged = _merged(ops)
    assert len(merged) == 1 and "count=4" in merged[0] and "m_step=1" in merged[0]


# =====================================================================================
# P0: L0B merge with a ZN source (no transpose)
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_l0b_zn(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
              zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
              ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
              out: pl.Tensor[[TILE, TILE], pl.DT_FP32]):
    mtzn = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN)
    mtnz = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1b = pl.make_tile_group(type=mtzn, addrs=0x0, mutex_ids=[0])
    l1i = pl.make_tile_group(type=mtnz, addrs=0x2000, mutex_ids=[1])
    z1 = pl.make_tile_group(type=mtnz, addrs=0x4000, mutex_ids=[5])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1b.current()
        i = l1i.current()
        z = z1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0], order=[1, 0])
        pl.load(i, ident, [0, 0])
        pl.load(z, zeros, [0, 0])
        pl.move(d, i)
        pl.move(b, z)
        pl.move(
            (b[0:16, 0:16], b[16:32, 16:32], b[32:48, 32:48], b[48:64, 48:64]),
            (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
        )
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


@pytest.mark.soc("950")
def test_move_many_l0b_zn_merge():
    _require_3510(ST_DEVICE)
    a = _diag_blocks(ST_DEVICE)
    out = torch.zeros((TILE, TILE), device=ST_DEVICE, dtype=torch.float32)
    _k_l0b_zn(a, torch.zeros_like(a), _identity(ST_DEVICE, TILE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_l0b_zn))
    assert len(merged) == 1 and "count=4" in merged[0]


# =====================================================================================
# P0: dynamic slot rotation inside a loop (auto-mutex pipeline)
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_dynamic_rotation(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                        zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                        ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                        out: pl.Tensor[[TILE, TILE], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[2, 3])
    i1 = pl.make_tile_group(type=mt, addrs=0x4000, mutex_ids=[4])
    z1 = pl.make_tile_group(type=mt, addrs=0x6000, mutex_ids=[7])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[5])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[6])
    with pl.section_cube():
        i = i1.current()
        z = z1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(i, ident, [0, 0])
        pl.load(z, zeros, [0, 0])
        pl.move(b, i)
        for _k in pl.range(0, 2):
            s = sg.next()
            d = dg.next()
            pl.load(s, a, [0, 0])
            pl.move(d, z)
            pl.move(
                (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
                (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
            )
            pl.matmul(c, d, b)
            pl.store(out, c, [0, 0])


@pytest.mark.soc("950")
def test_move_many_dynamic_rotation_loop():
    _require_3510(ST_DEVICE)
    a = _diag_blocks(ST_DEVICE)
    out = torch.zeros((TILE, TILE), device=ST_DEVICE, dtype=torch.float32)
    _k_dynamic_rotation(a, torch.zeros_like(a), _identity(ST_DEVICE, TILE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_dynamic_rotation))
    assert len(merged) == 1 and "count=4" in merged[0]


# =====================================================================================
# P0: runtime set_validshape falls back to per-pair moves
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_runtime_valid_fallback(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                              ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                              out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x200, 0x400, 0x600], depth=4, mutex_ids=[0, 1, 2, 3])
    dg = pl.make_tile_group(type=lt, addrs=[0x0, 0x200, 0x400, 0x600], depth=4, mutex_ids=[4, 5, 6, 7])
    i1 = pl.make_tile_group(type=mt, addrs=0x2000, mutex_ids=[8])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[9])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[10])
    with pl.section_cube():
        s0, s1, s2, s3 = sg[0], sg[1], sg[2], sg[3]
        d0, d1, d2, d3 = dg[0], dg[1], dg[2], dg[3]
        pl.set_validshape(s0, [SUB, SUB])
        pl.set_validshape(d0, [SUB, SUB])
        pl.load(s0, a, [0, 0])
        pl.load(s1, a, [SUB, 0])
        pl.load(s2, a, [2 * SUB, 0])
        pl.load(s3, a, [3 * SUB, 0])
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])
        pl.matmul(c, d1, b)
        pl.store(out, c, [SUB, 0])
        pl.matmul(c, d2, b)
        pl.store(out, c, [2 * SUB, 0])
        pl.matmul(c, d3, b)
        pl.store(out, c, [3 * SUB, 0])


@pytest.mark.soc("950")
def test_move_many_runtime_valid_shape_fallback():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE)
    out = torch.zeros((TILE, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_runtime_valid_fallback(a, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_runtime_valid_fallback))
    # Two touched tiles split the run: pair 0 alone, pairs 1..3 merged.
    assert len(merged) == 1 and "count=3" in merged[0]


# =====================================================================================
# P0: static tail valid_shape drives m_step
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_tail_valid_shape(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                        ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                        out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                     layout=pl.NZ, valid_shape=[32, SUB])
    lt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
                     layout=pl.NZ, valid_shape=[32, SUB])
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                     layout=pl.NZ, valid_shape=[32, SUB])
    sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x800], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0x0, 0x800], depth=2, mutex_ids=[2, 3])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x2000, mutex_ids=[4])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[5])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[6])
    with pl.section_cube():
        s0, s1 = sg[0], sg[1]
        d0, d1 = dg[0], dg[1]
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s0, a, [0, 0])
        pl.load(s1, a, [32, 0])
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0, d1), (s0, s1))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])
        pl.matmul(c, d1, b)
        pl.store(out, c, [32, 0])


@pytest.mark.soc("950")
def test_move_many_static_tail_valid_shape():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE)
    out = torch.zeros((TILE, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_tail_valid_shape(a, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_tail_valid_shape))
    assert len(merged) == 1 and "count=2" in merged[0] and "m_step=2" in merged[0]


# =====================================================================================
# P1: transposed fallback (Mat NZ -> Right ZN)
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_l0b_transpose_fallback(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                              zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                              ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                              out: pl.Tensor[[TILE, TILE], pl.DT_FP32]):
    mtnz = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mtnz, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=mtnz, addrs=0x2000, mutex_ids=[1])
    z1 = pl.make_tile_group(type=mtnz, addrs=0x4000, mutex_ids=[5])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        z = z1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.load(z, zeros, [0, 0])
        pl.move(d, i)
        pl.move(b, z)
        pl.move(
            (b[0:16, 0:16], b[16:32, 16:32], b[32:48, 32:48], b[48:64, 48:64]),
            (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
        )
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


@pytest.mark.soc("950")
def test_move_many_l0b_transpose_fallback():
    _require_3510(ST_DEVICE)
    a = _diag_blocks(ST_DEVICE)
    out = torch.zeros((TILE, TILE), device=ST_DEVICE, dtype=torch.float32)
    _k_l0b_transpose_fallback(a, torch.zeros_like(a), _identity(ST_DEVICE, TILE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    ops = _ir_ops(_k_l0b_transpose_fallback)
    assert not _merged(ops)
    assert sum("block.move(" in op for op in ops) == 6


# =====================================================================================
# P1: same-side mixed bases split into two runs
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_mixed_bases(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                   ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                   out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    sg_static = pl.make_tile_group(type=mt, addrs=[0x0, 0x200], depth=2, mutex_ids=[0, 1])
    sg = pl.make_tile_group(type=mt, addrs=[0x1200, 0x1400], depth=2, mutex_ids=[9, 10])
    dg = pl.make_tile_group(type=lt, addrs=[0x0, 0x200, 0x400, 0x600], depth=4, mutex_ids=[2, 3, 4, 5])
    i1 = pl.make_tile_group(type=mt, addrs=0x2000, mutex_ids=[6])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[7])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[8])
    with pl.section_cube():
        s_static0, s_static1 = sg_static[0], sg_static[1]
        s = sg.current()
        d0, d1, d2, d3 = dg[0], dg[1], dg[2], dg[3]
        pl.load(s_static0, a, [0, 0])
        pl.load(s_static1, a, [SUB, 0])
        pl.load(s, a, [2 * SUB, 0])
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0, d1, d2, d3), (s_static0, s_static1, s, s))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])
        pl.matmul(c, d1, b)
        pl.store(out, c, [SUB, 0])
        pl.matmul(c, d2, b)
        pl.store(out, c, [2 * SUB, 0])
        pl.matmul(c, d3, b)
        pl.store(out, c, [3 * SUB, 0])


@pytest.mark.soc("950")
def test_move_many_mixed_bases_split():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE)
    expected = a.clone()
    expected[3 * SUB:4 * SUB] = a[2 * SUB:3 * SUB]
    out = torch.zeros((TILE, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_mixed_bases(a, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, expected.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_mixed_bases))
    assert len(merged) == 2 and all("count=2" in op for op in merged)


# =====================================================================================
# P1: cross-side mix (dynamic src, static dst)
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_cross_side(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                  ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                  out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[0, 1])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x4000, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    dgrp = pl.make_tile_group(type=lt, addrs=[0x0, 0x200], depth=2, mutex_ids=[5, 6])
    with pl.section_cube():
        d0 = dgrp[0]
        d1 = dgrp[1]
        s = sg.current()
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0, d1), (s[0:16, 0:16], s[16:32, 16:32]))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])
        pl.matmul(c, d1, b)
        pl.store(out, c, [SUB, 0])


@pytest.mark.soc("950")
def test_move_many_cross_side_mixed():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE, cols=TILE)
    out = torch.zeros((TILE, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_cross_side(a, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    # Only the two upper-left blocks are moved: compare those rows.
    torch.testing.assert_close(out[0:2 * SUB, :], a[0:2 * SUB, 0:SUB].float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_cross_side))
    assert len(merged) == 1 and "count=2" in merged[0]


# =====================================================================================
# P1: runtime slice start falls back to an offset move
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_runtime_offset(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                      row: pl.DT_INT64,
                      ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                      out: pl.Tensor[[SUB, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x2000, mutex_ids=[1])
    dgrp = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[4])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[2])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[3])
    with pl.section_cube():
        d0 = dgrp.current()
        s = l1.current()
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0,), (s[row:row + SUB, 0:SUB],))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])


@pytest.mark.soc("950")
def test_move_many_runtime_offset_falls_back():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE)
    out = torch.zeros((SUB, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_runtime_offset(a, SUB, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a[SUB:2 * SUB, :].float(), rtol=1e-2, atol=1e-2)
    ops = _ir_ops(_k_runtime_offset)
    assert not _merged(ops)
    assert sum("tuple(%row_0" in op for op in ops) == 1


# =====================================================================================
# P1: multifractal block (physical 32 rows)
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_multifractal(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                    ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                    out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[32, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[32, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[32, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x400], depth=2, mutex_ids=[0, 1])
    dg = pl.make_tile_group(type=lt, addrs=[0x0, 0x400], depth=2, mutex_ids=[2, 3])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x2000, mutex_ids=[4])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[5])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[6])
    with pl.section_cube():
        s0, s1 = sg[0], sg[1]
        d0, d1 = dg[0], dg[1]
        i = i1.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s0, a, [0, 0])
        pl.load(s1, a, [32, 0])
        pl.load(i, ident, [0, 0])
        pl.move(b, i)
        pl.move((d0, d1), (s0, s1))
        pl.matmul(c, d0, b)
        pl.store(out, c, [0, 0])
        pl.matmul(c, d1, b)
        pl.store(out, c, [32, 0])


@pytest.mark.soc("950")
def test_move_many_multifractal():
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE)
    out = torch.zeros((TILE, SUB), device=ST_DEVICE, dtype=torch.float32)
    _k_multifractal(a, _identity(ST_DEVICE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_multifractal))
    assert len(merged) == 1 and "count=2" in merged[0] and "m_step=2" in merged[0]


# =====================================================================================
# P1: dtype matrix through the L0A path
# =====================================================================================


@pl.jit(auto_mutex=True)
def _k_dtype_fp16(a: pl.Tensor[[TILE, SUB], pl.DT_FP16],
                  ident: pl.Tensor[[SUB, SUB], pl.DT_FP16],
                  out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_FP16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x4000, mutex_ids=[1])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.move(
            (d[0:16, 0:SUB], d[16:32, 0:SUB], d[32:48, 0:SUB], d[48:64, 0:SUB]),
            (s[0:16, 0:SUB], s[16:32, 0:SUB], s[32:48, 0:SUB], s[48:64, 0:SUB]),
        )
        pl.move(b, i)
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


@pl.jit(auto_mutex=True)
def _k_dtype_bf16(a: pl.Tensor[[TILE, SUB], pl.DT_BF16],
                  ident: pl.Tensor[[SUB, SUB], pl.DT_BF16],
                  out: pl.Tensor[[TILE, SUB], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[SUB, SUB], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, SUB], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[SUB, SUB], dtype=pl.DT_BF16,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x4000, mutex_ids=[1])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.move(
            (d[0:16, 0:SUB], d[16:32, 0:SUB], d[32:48, 0:SUB], d[48:64, 0:SUB]),
            (s[0:16, 0:SUB], s[16:32, 0:SUB], s[32:48, 0:SUB], s[48:64, 0:SUB]),
        )
        pl.move(b, i)
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


@pl.jit(auto_mutex=True)
def _k_dtype_fp32(a: pl.Tensor[[TILE, 8], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    with pl.section_cube():
        s = l1.current()
        d = l0a.current()
        pl.load(s, a, [0, 0])
        pl.move(
            (d[0:16, 0:8], d[16:32, 0:8], d[32:48, 0:8], d[48:64, 0:8]),
            (s[0:16, 0:8], s[16:32, 0:8], s[32:48, 0:8], s[48:64, 0:8]),
        )


@pl.jit(auto_mutex=True)
def _k_dtype_int8(a: pl.Tensor[[TILE, 32], pl.DT_INT8],
                  ident: pl.Tensor[[32, 32], pl.DT_INT8],
                  out: pl.Tensor[[TILE, 32], pl.DT_INT32]):
    mt = pl.TileType(shape=[TILE, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[32, 32], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=pl.TileType(shape=[32, 32], dtype=pl.DT_INT8,
                                             target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                            addrs=0x4000, mutex_ids=[1])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.move(
            (d[0:16, 0:32], d[16:32, 0:32], d[32:48, 0:32], d[48:64, 0:32]),
            (s[0:16, 0:32], s[16:32, 0:32], s[32:48, 0:32], s[48:64, 0:32]),
        )
        pl.move(b, i)
        pl.matmul(c, d, b)
        pl.store(out, c, [0, 0])


_DTYPE_CASES = [
    ("fp16", _k_dtype_fp16, SUB, torch.float16, False),
    ("bf16", _k_dtype_bf16, SUB, torch.bfloat16, False),
    ("int8", _k_dtype_int8, 32, torch.int8, True),
]


@pytest.mark.soc("950")
@pytest.mark.parametrize("case", _DTYPE_CASES, ids=[case[0] for case in _DTYPE_CASES])
def test_move_many_dtype_matrix(case):
    _require_3510(ST_DEVICE)
    _name, kernel, cols, torch_dtype, is_int = case
    a = _bands(ST_DEVICE, cols=cols, dtype=torch_dtype)
    ident = torch.eye(cols, device=ST_DEVICE, dtype=torch_dtype)
    out = torch.zeros((TILE, cols), device=ST_DEVICE,
                      dtype=torch.int32 if is_int else torch.float32)
    kernel(a, ident, out)
    torch.npu.synchronize()
    expected = a.int() if is_int else a.float()
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(kernel))
    assert len(merged) == 1 and "count=4" in merged[0]


@pytest.mark.soc("950")
def test_move_many_dtype_fp32():
    # FP32 k0 is 8 columns, but the L0B inner box is 16 columns, so an 8-column
    # identity cannot be expressed; verify the batch instruction is emitted and runs.
    _require_3510(ST_DEVICE)
    a = _bands(ST_DEVICE, cols=8, dtype=torch.float32)
    _k_dtype_fp32(a)
    torch.npu.synchronize()
    merged = _merged(_ir_ops(_k_dtype_fp32))
    assert len(merged) == 1 and "count=4" in merged[0] and "m_step=1" in merged[0]


# =====================================================================================
# P1 (post smoke): auto-pipeline + tuple move
# =====================================================================================

PIPE_ITERS = 2


@pl.pipeline.stage
def _vstage(k, src, out_prod, ub):
    tile = ub.next()
    pl.load(tile, src, [k * TILE, 0])
    pl.muls(tile, tile, 1.0)
    pl.store(out_prod, tile, [k * TILE, 0])


@pl.pipeline.stage
def _cstage(k, src, ident, zeros, out_cons, sg, i1, z1, l0a, l0b, acc):
    s = sg.next()
    i = i1.current()
    z = z1.current()
    d = l0a.next()
    b = l0b.next()
    c = acc.next()
    pl.load(s, src, [k * TILE, 0])
    pl.load(i, ident, [0, 0])
    pl.load(z, zeros, [0, 0])
    pl.move(b, i)
    pl.move(d, z)
    pl.move(
        (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
        (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
    )
    pl.matmul(c, d, b)
    pl.store(out_cons, c, [k * TILE, 0])


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def _k_pipeline(src: pl.Tensor[[PIPE_ITERS * TILE, TILE], pl.DT_FP16],
                ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                out_prod: pl.Tensor[[PIPE_ITERS * TILE, TILE], pl.DT_FP16],
                out_cons: pl.Tensor[[PIPE_ITERS * TILE, TILE], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    with pl.section_cube():
        # Every per-beat buffer rotates: a single slot would be overwritten by the
        # next beat while the previous one still reads it (pipeline overlap).
        sg = pl.make_tile_group(type=mt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[0, 1])
        i1 = pl.make_tile_group(type=mt, addrs=[0x4000, 0x6000], depth=2, mutex_ids=[2, 3])
        z1 = pl.make_tile_group(type=mt, addrs=[0x8000, 0xA000], depth=2, mutex_ids=[4, 5])
        l0a = pl.make_tile_group(type=lt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[6, 7])
        l0b = pl.make_tile_group(type=rt, addrs=[0x0, 0x2000], depth=2, mutex_ids=[8, 9])
        acc = pl.make_tile_group(type=ct, addrs=[0x0, 0x4000], depth=2, mutex_ids=[10, 11])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0, 0x2000], depth=2, mutex_ids=[12, 13])
    for ki in pl.range(0, PIPE_ITERS):
        with pl.section_vector():
            _vstage(ki, src, out_prod, ub)
        with pl.section_cube():
            _cstage(ki, src, ident, zeros, out_cons, sg, i1, z1, l0a, l0b, acc)

@pytest.mark.post_smoke
@pytest.mark.soc("950")
def test_move_many_auto_pipeline():
    _require_3510(ST_DEVICE)
    src = torch.cat([_diag_blocks(ST_DEVICE) for _ in range(PIPE_ITERS)], dim=0)
    ident = _identity(ST_DEVICE, TILE)
    zeros = torch.zeros((TILE, TILE), device=ST_DEVICE, dtype=torch.float16)
    out_prod = torch.zeros_like(src)
    out_cons = torch.zeros((PIPE_ITERS * TILE, TILE), device=ST_DEVICE, dtype=torch.float32)
    _k_pipeline(src, ident, zeros, out_prod, out_cons)
    torch.npu.synchronize()
    torch.testing.assert_close(out_prod, src, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_cons, src.float(), rtol=1e-2, atol=1e-2)
    merged = _merged(_ir_ops(_k_pipeline))
    assert len(merged) == 1 and "count=4" in merged[0]


# =====================================================================================
# P1 (post smoke): unique coordinates + output guard sentinel
# =====================================================================================


def _unique_diag(device, dtype=torch.float16):
    value = torch.zeros((TILE, TILE), device=device, dtype=dtype)
    for r in range(TILE):
        for c in range(TILE):
            if r // SUB == c // SUB:
                value[r, c] = float(r * 1000 + c + 1)
    return value


@pl.jit(auto_mutex=True)
def _k_diagonal_guard(a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                      zeros: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                      ident: pl.Tensor[[TILE, TILE], pl.DT_FP16],
                      out: pl.Tensor[[TILE + 2 * 8, TILE + 2 * 8], pl.DT_FP32]):
    mt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    l1 = pl.make_tile_group(type=mt, addrs=0x0, mutex_ids=[0])
    i1 = pl.make_tile_group(type=mt, addrs=0x2000, mutex_ids=[1])
    z1 = pl.make_tile_group(type=mt, addrs=0x4000, mutex_ids=[5])
    l0a = pl.make_tile_group(type=lt, addrs=0x0, mutex_ids=[2])
    l0b = pl.make_tile_group(type=rt, addrs=0x0, mutex_ids=[3])
    acc = pl.make_tile_group(type=ct, addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        s = l1.current()
        i = i1.current()
        z = z1.current()
        d = l0a.current()
        b = l0b.current()
        c = acc.current()
        pl.load(s, a, [0, 0])
        pl.load(i, ident, [0, 0])
        pl.load(z, zeros, [0, 0])
        pl.move(d, z)
        pl.move(
            (d[0:16, 0:16], d[16:32, 16:32], d[32:48, 32:48], d[48:64, 48:64]),
            (s[0:16, 0:16], s[16:32, 16:32], s[32:48, 32:48], s[48:64, 48:64]),
        )
        pl.move(b, i)
        pl.matmul(c, d, b)
        pl.store(out, c, [8, 8])


@pytest.mark.post_smoke
@pytest.mark.soc("950")
def test_move_many_unique_coordinates_and_guard():
    _require_3510(ST_DEVICE)
    a = _unique_diag(ST_DEVICE)
    guard = 8
    out = torch.full((TILE + 2 * guard, TILE + 2 * guard), -9999.0,
                     device=ST_DEVICE, dtype=torch.float32)
    _k_diagonal_guard(a, torch.zeros_like(a), _identity(ST_DEVICE, TILE), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out[guard:guard + TILE, guard:guard + TILE], a.float(),
                               rtol=1e-2, atol=1e-2)
    halo = torch.ones_like(out, dtype=torch.bool)
    halo[guard:guard + TILE, guard:guard + TILE] = False
    assert torch.equal(out[halo], torch.full_like(out[halo], -9999.0)), "output guard was overwritten"


# =====================================================================================
# P2: matmul family rejects sliced L0 operands
# =====================================================================================


def _sliced_matmul_kernel(api):
    @pl.jit(auto_mutex=False)
    def kernel(_e: pl.DT_INT64):
        lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
        ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                         layout=pl.NZ, fractal=1024)
        dst = pl.make_tile(ct, addr=0)
        lhs = pl.make_tile(lt, addr=0)
        rhs = pl.make_tile(rt, addr=0)
        if api == "matmul":
            pl.matmul(dst, lhs[0:16, 0:16], rhs)
        elif api == "matmul_acc":
            pl.matmul_acc(dst, dst, lhs[0:16, 0:16], rhs)
        else:
            sat = pl.TileType(shape=[TILE, 2], dtype=pl.DT_FP8E8M0,
                              target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ)
            sbt = pl.TileType(shape=[2, TILE], dtype=pl.DT_FP8E8M0,
                              target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN)
            sa = pl.make_tile(sat, addr=0)
            sb = pl.make_tile(sbt, addr=0)
            if api == "matmul_mx":
                pl.matmul_mx(dst, lhs[0:16, 0:16], rhs, scale_a=sa, scale_b=sb)
            else:
                pl.matmul_mx_acc(dst, dst, lhs[0:16, 0:16], rhs, scale_a=sa, scale_b=sb)
    return kernel


@pytest.mark.soc("950")
@pytest.mark.parametrize("api", ["matmul", "matmul_acc", "matmul_mx", "matmul_mx_acc"])
def test_matmul_family_rejects_sliced_l0_operands(api):
    kernel = _sliced_matmul_kernel(api)
    with pytest.raises(InvalidOperation, match="sub-view of an L0A/L0B tile"):
        parse_target_program(kernel, ir.SectionKind.Cube)
