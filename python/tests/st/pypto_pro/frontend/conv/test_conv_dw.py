#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv backward filter (dw) end-to-end golden checks on A5 (NCDHW direct store).

Data path (the per-tap variant):

    de/dy (GM, NCDHW) --pl.load--> L1 NDC1HWC0 [1, Cout1, Ho, Wo, C0]
        --pl.move (transpose fold)--> L0A [Cout, HoWo]
    x (GM, NCDHW, tap-shifted windows) --pl.load--> L1 NDC1HWC0 (valid region)
        --pl.img2col (1x1, stride)--> L0B [HoWo, Cin]
    L0A x L0B --pl.matmul/matmul_acc--> L0C [Cout, Cin] (FP32)
    L0C --pl.store(order=[0, -1])--> GM NCDHW [Cout, Cin, Kd, Kh, Kw]

Every kernel tap runs its own GEMM with a pure-channel N window (the NCDHW
store's requirement), the tap living in the x load offsets; each tap's L0C
window is written by one NZ2NCDHW TSTORE: NCDHW-ordered bytes straight to GM.

Five kernels, one contract level each:

- ``dw_kernel_1x1``: the single-tap degenerate case — one img2col/move/
  matmul/store, the whole GEMM in one shot (1x1: the tap set is empty).
- ``dw_kernel_2x2``: the 2-D per-tap form — Kh*Kw taps, x windows loaded at
  the tap shifts over the (C, H, W)-padded input.
- ``dw_kernel_3d``: the 3-D per-tap form — Kd*Kh*Kw taps with a d-sliced K
  accumulation per tap.
- ``dw_kernel_2x2_nchw``: the 2-D per-tap form written to the rank-4
  [Cout, Cin, Kh, Kw] NCHW output through 4 offsets.
- ``dw_kernel_2x2_taps``: the whole-tap form — the raw x window goes through
  one padded 2x2 img2col and one GEMM per channel block, and the
  [Cout, Kh*Kw*C0] window goes into a rank-2 NZ Tensor by a plain store,
  which lands in the weight fractal layout [Cin1*Kh*Kw, Cout1, 16, 16].
"""

import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu  # noqa: F401 -- registers the npu backend

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

C0 = 16  # 32B / 2B for DT_FP16


def _require_a5(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if "Ascend950" not in name:
        pytest.skip(f"Current device is {name}, not A5 (Ascend950). Skip.")


@pl.jit(auto_mutex=True)
def dw_kernel_1x1(
        dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP16],   # NCHW [N, Cout, Ho, Wo]
        x:    pl.Tensor[[1, 16, 4, 16], pl.DT_FP16],   # NCHW [N, Cin, Hin, Win]
        dw:   pl.Tensor[[16, 16, 1, 1, 1], pl.DT_FP16, pl.NCDHW],
):
    dy_l1_type = pl.TileType(shape=[1, 1, 4, 16, C0], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    x_l1_type = pl.TileType(shape=[1, 1, 4, 16, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    a_l0_type = pl.TileType(shape=[16, 64], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_l0_type = pl.TileType(shape=[64, 16], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_l0_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    dy_l1 = pl.make_tile_group(type=dy_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    x_l1 = pl.make_tile_group(type=x_l1_type, addrs=0x10000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    b_l0 = pl.make_tile_group(type=b_l0_type, addrs=0x02000, depth=2, mutex_ids="auto")
    c_l0 = pl.make_tile_group(type=c_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")

    cfg = pl.Img2ColConfig(kernel=[1, 1], stride=[1, 1], dilation=[1, 1],
                           padding=[0, 0, 0, 0])

    with pl.section_cube():
        dy = dy_l1.next()
        xx = x_l1.next()
        a = a_l0.next()
        b = b_l0.next()
        c = c_l0.next()

        pl.load(dy, dedy, [0, 0, 0, 0])
        pl.load(xx, x, [0, 0, 0, 0])
        pl.move(a, dy, [0, 0], transpose=True)                            # NC1HWC0 -> L0A 转置折叠
        pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)    # img2col 落 L0B
        pl.matmul(c, a, b)                                # 全量 K 单块
        pl.store(dw, c, [0, 0, 0, 0, 0], order=[0, -1])  # NCDHW 直存


@pl.jit(auto_mutex=True)
def dw_kernel_2x2(
        dedy: pl.Tensor[[1, 16, 5, 16], pl.DT_FP16],   # NCHW [N, Cout, Ho, Wo]
        x:    pl.Tensor[[1, 16, 6, 17], pl.DT_FP16],   # NCHW, (C, H, W)-padded [N, Cin, Hin+2pt, Win+2pw]
        dw:   pl.Tensor[[16, 16, 1, 2, 2], pl.DT_FP16, pl.NCDHW],
):
    dy_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    x_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    a_l0_type = pl.TileType(shape=[16, 80], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_l0_type = pl.TileType(shape=[80, 16], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_l0_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    dy_l1 = pl.make_tile_group(type=dy_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    x_l1 = pl.make_tile_group(type=x_l1_type, addrs=0x10000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    b_l0 = pl.make_tile_group(type=b_l0_type, addrs=0x08000, depth=2, mutex_ids="auto")
    c_l0 = pl.make_tile_group(type=c_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")

    # 1x1 img2col over the tap-shifted output-grid window: the tap is external
    cfg = pl.Img2ColConfig(kernel=[1, 1], stride=[1, 1], dilation=[1, 1],
                           padding=[0, 0, 0, 0])

    with pl.section_cube():
        for kh_i in pl.range(2):
            for kw_i in pl.range(2):
                c = c_l0.next()
                dy = dy_l1.next()
                xx = x_l1.next()
                a = a_l0.next()
                b = b_l0.next()
                pl.load(dy, dedy, [0, 0, 0, 0])
                # The tap-shifted window: buffer row r <-> x row r - pt
                pl.load(xx, x, [0, 0, kh_i, kw_i])
                pl.move(a, dy, [0, 0], transpose=True)                         # NC1HWC0 -> L0A 转置折叠
                pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)
                pl.matmul(c, a, b)                             # each tap: full K in one shot
                pl.store(dw, c, [0, 0, 0, kh_i, kw_i], order=[0, -1])


@pl.jit(auto_mutex=True)
def dw_kernel_3d(
        dedy: pl.Tensor[[1, 16, 2, 4, 16], pl.DT_FP16],   # NCDHW [N, Cout, Dout, Ho, Wo]
        x:    pl.Tensor[[1, 16, 3, 5, 17], pl.DT_FP16],   # NCDHW, (C, H, W)-padded
        dw:   pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW],
):
    howo, dout = 64, 2
    dy_t = pl.TileType(shape=[1, 1, 1, 4, 16, C0], dtype=pl.DT_FP16,
                       target_memory=pl.MemorySpace.Mat, layout=pl.NDC1HWC0)
    x_t = pl.TileType(shape=[1, 1, 1, 4, 16, C0], dtype=pl.DT_FP16,
                      target_memory=pl.MemorySpace.Mat, layout=pl.NDC1HWC0)
    a_t = pl.TileType(shape=[16, howo], dtype=pl.DT_FP16,
                      target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_t = pl.TileType(shape=[howo, 16], dtype=pl.DT_FP16,
                      target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_t = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32,
                      target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    dy_g = pl.make_tile_group(type=dy_t, addrs=0x00000, depth=2, mutex_ids="auto")
    x_g = pl.make_tile_group(type=x_t, addrs=0x10000, depth=2, mutex_ids="auto")
    a_g = pl.make_tile_group(type=a_t, addrs=0x00000, depth=2, mutex_ids="auto")
    b_g = pl.make_tile_group(type=b_t, addrs=0x04000, depth=2, mutex_ids="auto")
    c_g = pl.make_tile_group(type=c_t, addrs=0x00000, depth=2, mutex_ids="auto")
    cfg = pl.Img2ColConfig(kernel=[1, 1], stride=[1, 1], dilation=[1, 1],
                           padding=[0, 0, 0, 0])
    with pl.section_cube():
        for kd_i in pl.range(2):
            for kh_i in pl.range(2):
                for kw_i in pl.range(2):
                    c = c_g.next()
                    for d in pl.range(dout):
                        a = a_g.next()
                        dy = dy_g.next()
                        xx = x_g.next()
                        b = b_g.next()
                        pl.load(dy, dedy, [0, 0, d, 0, 0])
                        # The tap-shifted window: D offset d + kd_i (pd=0)
                        pl.load(xx, x, [0, 0, d + kd_i, kh_i, kw_i])
                        pl.move(a, dy, [0, 0], transpose=True)
                        pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)
                        if d == 0:
                            pl.matmul(c, a, b)
                        else:
                            pl.matmul_acc(c, c, a, b)
                    pl.store(dw, c, [0, 0, kd_i, kh_i, kw_i], order=[0, -1])


@pl.jit(auto_mutex=True)
def dw_kernel_2x2_nchw(
        dedy: pl.Tensor[[1, 16, 5, 16], pl.DT_FP16],   # NCHW [N, Cout, Ho, Wo]
        x:    pl.Tensor[[1, 16, 6, 17], pl.DT_FP16],   # NCHW, (C, H, W)-padded [N, Cin, Hin+2pt, Win+2pw]
        dw:   pl.Tensor[[16, 16, 2, 2], pl.DT_FP16, pl.NCHW],
):
    dy_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    x_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    a_l0_type = pl.TileType(shape=[16, 80], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_l0_type = pl.TileType(shape=[80, 16], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_l0_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    dy_l1 = pl.make_tile_group(type=dy_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    x_l1 = pl.make_tile_group(type=x_l1_type, addrs=0x10000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    b_l0 = pl.make_tile_group(type=b_l0_type, addrs=0x08000, depth=2, mutex_ids="auto")
    c_l0 = pl.make_tile_group(type=c_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")

    cfg = pl.Img2ColConfig(kernel=[1, 1], stride=[1, 1], dilation=[1, 1],
                           padding=[0, 0, 0, 0])

    with pl.section_cube():
        for kh_i in pl.range(2):
            for kw_i in pl.range(2):
                c = c_l0.next()
                dy = dy_l1.next()
                xx = x_l1.next()
                a = a_l0.next()
                b = b_l0.next()
                pl.load(dy, dedy, [0, 0, 0, 0])
                pl.load(xx, x, [0, 0, kh_i, kw_i])
                pl.move(a, dy, [0, 0], transpose=True)
                pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)
                pl.matmul(c, a, b)
                # the rank-4 output takes the offsets [Cout, Cin, Kh, Kw]
                pl.store(dw, c, [0, 0, kh_i, kw_i], order=[0, -1])


@pl.jit(auto_mutex=True)
def dw_kernel_2x2_taps(
        dedy: pl.Tensor[[1, 32, 5, 16], pl.DT_FP16],    # NCHW [N, Cout, Ho, Wo]
        x:    pl.Tensor[[1, 32, 4, 15], pl.DT_FP16],    # NCHW [N, Cin, Hin, Win], raw
        dw:   pl.Tensor[[32, 128], pl.DT_FP16, pl.NZ],  # [Cout, Cin1 * Kh * Kw * C0]
):
    # dy window [1, Cout1, Ho, Wo, C0] over every output channel; the x window spans the
    # output rows plus the kernel's reach, its valid part is the in-image rows and columns
    dy_l1_type = pl.TileType(shape=[1, 2, 5, 16, C0], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    x_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0,
                            valid_shape=[-1, -1, -1, -1, -1])
    a_l0_type = pl.TileType(shape=[32, 80], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_l0_type = pl.TileType(shape=[80, 64], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_l0_type = pl.TileType(shape=[32, 64], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    dy_l1 = pl.make_tile_group(type=dy_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    x_l1 = pl.make_tile_group(type=x_l1_type, addrs=0x10000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    b_l0 = pl.make_tile_group(type=b_l0_type, addrs=0x08000, depth=2, mutex_ids="auto")
    c_l0 = pl.make_tile_group(type=c_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")

    # the (C, H, W) padding of the raw x window is left to img2col
    cfg = pl.Img2ColConfig(kernel=[2, 2], stride=[1, 1], dilation=[1, 1],
                           padding=[1, 1, 1, 1])

    with pl.section_cube():
        for cin_i in pl.range(2):
            c = c_l0.next()
            dy = dy_l1.next()
            xx = x_l1.next()
            a = a_l0.next()
            b = b_l0.next()
            pl.load(dy, dedy, [0, 0, 0, 0])
            pl.set_validshape(xx, [1, 1, 4, 15, C0])
            pl.load(xx, x, [0, cin_i * 16, 0, 0])
            pl.move(a, dy, [0, 0], transpose=True)
            pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)
            pl.matmul(c, a, b)  # the Kh*Kw taps of one channel block in one GEMM
            # a plain store of all 32 rows into the rank-2 NZ Tensor: the columns are (Cin1, Kh, Kw, C0)
            pl.store(dw, c, [0, cin_i * 64])


@pytest.mark.soc("950")
def test_conv_dw_1x1_golden():
    """Kh=Kw=1 冒烟：move 转置折叠 + img2col→L0B + matmul + NCDHW 直存全链路对拍。"""
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedy = torch.randn(1, 16, 4, 16, dtype=torch.float16, device=ST_DEVICE)
    x = torch.randn(1, 16, 4, 16, dtype=torch.float16, device=ST_DEVICE)
    dw = torch.zeros(16, 16, 1, 1, 1, dtype=torch.float16, device=ST_DEVICE)

    dw_kernel_1x1[None, 1](dedy, x, dw)
    torch.npu.synchronize()

    _, golden, _ = torch.ops.aten.convolution_backward(
        dedy.cpu(), x.cpu(), torch.zeros(16, 16, 1, 1, dtype=torch.float16),
        bias_sizes=[], stride=[1, 1], padding=[0, 0], dilation=[1, 1],
        transposed=False, output_padding=[0, 0], groups=1,
        output_mask=[False, True, False])
    got = dw.cpu().float()[:, :, 0]
    assert torch.allclose(got, golden.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.soc("950")
def test_conv_dw_2x2_golden():
    """Kh=Kw=2：每个卷积核位置做一次矩阵乘，结果按 NCDHW 直接写回。"""
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedy = torch.randn(1, 16, 5, 16, dtype=torch.float16, device=ST_DEVICE)
    x = torch.randn(1, 16, 4, 15, dtype=torch.float16, device=ST_DEVICE)
    # (C, H, W)-pad: buffer row r <-> x row r - 1
    x_pad = torch.zeros(1, 16, 6, 17, dtype=torch.float16, device=ST_DEVICE)
    x_pad[:, :, 1:5, 1:16] = x
    dw = torch.zeros(16, 16, 1, 2, 2, dtype=torch.float16, device=ST_DEVICE)

    dw_kernel_2x2[None, 1](dedy, x_pad, dw)
    torch.npu.synchronize()

    _, golden, _ = torch.ops.aten.convolution_backward(
        dedy.cpu(), x.cpu(), torch.zeros(16, 16, 2, 2, dtype=torch.float16),
        bias_sizes=[], stride=[1, 1], padding=[1, 1], dilation=[1, 1],
        transposed=False, output_padding=[0, 0], groups=1,
        output_mask=[False, True, False])
    got = dw.cpu().float()[:, :, 0]
    assert torch.allclose(got, golden.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.soc("950")
def test_conv_dw_3d_golden():
    """3D (NCDHW)：per-tap GEMM + d-sliced K 累加 + NCDHW 直存。"""
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedy = torch.randn(1, 16, 2, 4, 16, dtype=torch.float16, device=ST_DEVICE)
    x = torch.randn(1, 16, 3, 3, 15, dtype=torch.float16, device=ST_DEVICE)
    # (C, H, W)-pad (pd=0: D stays raw)
    x_pad = torch.zeros(1, 16, 3, 5, 17, dtype=torch.float16, device=ST_DEVICE)
    x_pad[:, :, :, 1:4, 1:16] = x
    dw = torch.zeros(16, 16, 2, 2, 2, dtype=torch.float16, device=ST_DEVICE)

    dw_kernel_3d[None, 1](dedy, x_pad, dw)
    torch.npu.synchronize()

    _, golden, _ = torch.ops.aten.convolution_backward(
        dedy.cpu(), x.cpu(), torch.zeros(16, 16, 2, 2, 2, dtype=torch.float16),
        bias_sizes=[], stride=[1, 1, 1], padding=[0, 1, 1], dilation=[1, 1, 1],
        transposed=False, output_padding=[0, 0, 0], groups=1,
        output_mask=[False, True, False])
    got = dw.cpu().float()
    assert torch.allclose(got, golden.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.soc("950")
@pytest.mark.post_smoke
def test_conv_dw_2x2_nchw_golden():
    """Kh=Kw=2，输出为 4 维 NCHW [Cout, Cin, Kh, Kw]：按 4 个偏移直接写回。"""
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedy = torch.randn(1, 16, 5, 16, dtype=torch.float16, device=ST_DEVICE)
    x = torch.randn(1, 16, 4, 15, dtype=torch.float16, device=ST_DEVICE)
    x_pad = torch.zeros(1, 16, 6, 17, dtype=torch.float16, device=ST_DEVICE)
    x_pad[:, :, 1:5, 1:16] = x
    dw = torch.zeros(16, 16, 2, 2, dtype=torch.float16, device=ST_DEVICE)

    dw_kernel_2x2_nchw[None, 1](dedy, x_pad, dw)
    torch.npu.synchronize()

    _, golden, _ = torch.ops.aten.convolution_backward(
        dedy.cpu(), x.cpu(), torch.zeros(16, 16, 2, 2, dtype=torch.float16),
        bias_sizes=[], stride=[1, 1], padding=[1, 1], dilation=[1, 1],
        transposed=False, output_padding=[0, 0], groups=1,
        output_mask=[False, True, False])
    assert torch.allclose(dw.cpu().float(), golden.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.soc("950")
@pytest.mark.post_smoke
def test_conv_dw_2x2_taps_golden():
    """Kh=Kw=2：每个通道块一次矩阵乘覆盖全部卷积核位置，整个窗口用普通写回写入 NZ Tensor。"""
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedy = torch.randn(1, 32, 5, 16, dtype=torch.float16, device=ST_DEVICE)
    x = torch.randn(1, 32, 4, 15, dtype=torch.float16, device=ST_DEVICE)
    dw = torch.zeros(32, 128, dtype=torch.float16, device=ST_DEVICE)

    dw_kernel_2x2_taps[None, 1](dedy, x, dw)
    torch.npu.synchronize()

    _, golden, _ = torch.ops.aten.convolution_backward(
        dedy.cpu(), x.cpu(), torch.zeros(32, 32, 2, 2, dtype=torch.float16),
        bias_sizes=[], stride=[1, 1], padding=[1, 1], dilation=[1, 1],
        transposed=False, output_padding=[0, 0], groups=1,
        output_mask=[False, True, False])
    # a rank-2 NZ Tensor [M, N] is stored as [N/16, M/16, 16, 16]: here the weight
    # fractal [Cin1*Kh*Kw, Cout1, Cout0, Cin0] of the golden dw
    expected = golden.view(32, 2, 16, 2, 2).permute(1, 3, 4, 0, 2).reshape(-1).float()
    assert torch.allclose(dw.reshape(-1).cpu().float(), expected, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test_conv_dw_1x1_golden()
    logging.info("test_conv_dw_1x1_golden passed!")
    test_conv_dw_2x2_golden()
    logging.info("test_conv_dw_2x2_golden passed!")
    test_conv_dw_3d_golden()
    logging.info("test_conv_dw_3d_golden passed!")
    test_conv_dw_2x2_nchw_golden()
    logging.info("test_conv_dw_2x2_nchw_golden passed!")
    test_conv_dw_2x2_taps_golden()
    logging.info("test_conv_dw_2x2_taps_golden passed!")
