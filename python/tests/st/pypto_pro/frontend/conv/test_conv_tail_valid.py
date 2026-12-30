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

"""Conv tail windows on A5 whose runtime valid shape is below their physical shape.

The L1 window reserves more than the input offers -- two rows of height, the full row
width, or two C1 blocks -- and ``pl.set_validshape`` keeps only the real input valid.
The GM input holds a sentinel everywhere the window does not need real data: if
``pl.load`` over-reads it, or ``pl.img2col`` expands it instead of padding, the sentinel
joins the multiply-add and each output point is off by ``16 * sentinel`` per extra tap and
C1 block. The height tail is checked with one and with two C1 blocks (the L1 block pitch
only matters from the second block on) and through both the NC1HWC0 and the NDC1HWC0
layout, since the two index their dimensions differently.

Doc: docs/zh/api/pro_api/SIMD-API/memory_data_movement/img2col.md
"""

import functools
import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu  # noqa: F401 -- registers the npu backend

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

COUT = 16
HIN, WIN = 3, 16
KH, KW = 2, 1
PHYS_H, VALID_H = 2, 1


def _require_a5(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if "Ascend950" not in name:
        pytest.skip(f"Current device is {name}, not A5 (Ascend950). Skip.")


def _require_950_or_960(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if not any(soc in name for soc in ("Ascend950", "Ascend960")):
        pytest.skip(f"Current device is {name}, not Ascend950/960. Skip.")


def _tail_fmap(shape, sentinel):
    """An NCHW or NCDHW input holding ``sentinel``, except the last H row of each channel.

    That row holds 1, or 2 from channel 16 on. One more sentinel row follows the input in
    GM, so an over-read past the last row still reads the sentinel.
    """
    cin = shape[1]
    n_view = cin * HIN * WIN
    flat = torch.full((cin * (HIN + 1) * WIN,), sentinel, dtype=torch.float16, device=ST_DEVICE)
    fmap = flat[:n_view].view(*shape)
    row = (slice(None), slice(None), *((slice(None),) * (len(shape) - 4)), HIN - 1)
    fmap[row] = 1.0
    if cin > 16:
        fmap[(row[0], slice(16, None), *row[2:])] = 2.0
    return fmap


@functools.lru_cache(maxsize=None)
def _make_kernel(cin, phys_h, valid_h, valid_c1):
    cin1 = cin // 16
    k_l0 = cin * KH * KW
    k_valid = valid_c1 * 16 * KH * KW

    @pl.jit(auto_mutex=True, name=f"conv_tail_valid_{cin}_{phys_h}_{valid_h}_{valid_c1}")
    def kernel(
        fmap: pl.Tensor[[1, cin, HIN, WIN], pl.DT_FP16, pl.NCHW],
        weight: pl.Tensor[[COUT, cin, KH, KW], pl.DT_FP16, pl.NCHW],
        output: pl.Tensor[[WIN, COUT], pl.DT_FP16],
    ):
        fmap_type = pl.TileType(shape=[1, cin1, phys_h, WIN, 16], dtype=pl.DT_FP16,
                                valid_shape=[-1, -1, -1, -1, -1],
                                target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)
        weight_type = pl.TileType(shape=[cin1 * KH * KW, 1, 16, 16], dtype=pl.DT_FP16,
                                  valid_shape=[-1, -1, -1, -1],
                                  target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z)
        a_type = pl.TileType(shape=[WIN * phys_h, k_l0], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Left, layout=pl.Layout.NZ)
        b_type = pl.TileType(shape=[k_l0, COUT], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Right, layout=pl.Layout.ZN)
        c_type = pl.TileType(shape=[16, COUT], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Acc, layout=pl.Layout.NZ)
        fmap_l1 = pl.make_tile_group(type=fmap_type, addrs=0x00000, depth=2, mutex_ids="auto")
        weight_l1 = pl.make_tile_group(type=weight_type, addrs=0x10000, depth=2, mutex_ids="auto")
        a_l0 = pl.make_tile_group(type=a_type, addrs=0x00000, depth=2, mutex_ids="auto")
        b_l0 = pl.make_tile_group(type=b_type, addrs=0x00000, depth=2, mutex_ids="auto")
        c_l0 = pl.make_tile_group(type=c_type, addrs=0x00000, depth=2, mutex_ids="auto")
        cfg = pl.Img2ColConfig(kernel=[KH, KW], stride=[1, 1], dilation=[1, 1], padding=[0, 1, 0, 0])

        with pl.section_cube():
            window = fmap_l1.next()
            w_l1 = weight_l1.next()
            a = a_l0.next()
            b = b_l0.next()
            c = c_l0.next()
            pl.set_validshape(window, [1, valid_c1, valid_h, WIN, 16])
            pl.set_validshape(w_l1, [valid_c1 * KH * KW, 1, 16, 16])
            pl.set_validshape(a, [WIN, k_valid])
            pl.set_validshape(b, [k_valid, COUT])
            pl.set_validshape(c, [WIN, COUT])
            pl.load(window, fmap, [0, 0, HIN - valid_h, 0])
            pl.load(w_l1, weight, [0, 0, 0, 0])
            pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)
            pl.move(b, w_l1, [0, 0])
            pl.matmul(c, a, b)
            pl.store(output, c, [0, 0])

    return kernel


@functools.lru_cache(maxsize=None)
def _make_kernel_3d(cin, phys_h, valid_h):
    cin1 = cin // 16
    k_l0 = cin * KH * KW

    @pl.jit(auto_mutex=True, name=f"conv_tail_valid_3d_{cin}_{phys_h}_{valid_h}")
    def kernel(
        fmap: pl.Tensor[[1, cin, 1, HIN, WIN], pl.DT_FP16, pl.NCDHW],
        weight: pl.Tensor[[COUT, cin, 1, KH, KW], pl.DT_FP16, pl.NCDHW],
        output: pl.Tensor[[WIN, COUT], pl.DT_FP16],
    ):
        # NDC1HWC0 [N, D, C1, H, W, C0] carries one depth slice per tile (D is fixed to 1),
        # and the FRACTAL_Z_3D weight tile packs that slice's [Cin1, Kh, Kw] blocks.
        fmap_type = pl.TileType(shape=[1, 1, cin1, phys_h, WIN, 16], dtype=pl.DT_FP16,
                                valid_shape=[-1, -1, -1, -1, -1, -1],
                                target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0)
        weight_type = pl.TileType(shape=[cin1 * KH * KW, 1, 16, 16], dtype=pl.DT_FP16,
                                  valid_shape=[-1, -1, -1, -1],
                                  target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z_3D)
        a_type = pl.TileType(shape=[WIN * phys_h, k_l0], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Left, layout=pl.Layout.NZ)
        b_type = pl.TileType(shape=[k_l0, COUT], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Right, layout=pl.Layout.ZN)
        c_type = pl.TileType(shape=[16, COUT], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Acc, layout=pl.Layout.NZ)
        fmap_l1 = pl.make_tile_group(type=fmap_type, addrs=0x00000, depth=2, mutex_ids="auto")
        weight_l1 = pl.make_tile_group(type=weight_type, addrs=0x10000, depth=2, mutex_ids="auto")
        a_l0 = pl.make_tile_group(type=a_type, addrs=0x00000, depth=2, mutex_ids="auto")
        b_l0 = pl.make_tile_group(type=b_type, addrs=0x00000, depth=2, mutex_ids="auto")
        c_l0 = pl.make_tile_group(type=c_type, addrs=0x00000, depth=2, mutex_ids="auto")
        cfg = pl.Img2ColConfig(kernel=[KH, KW], stride=[1, 1], dilation=[1, 1], padding=[0, 1, 0, 0])

        with pl.section_cube():
            window = fmap_l1.next()
            w_l1 = weight_l1.next()
            a = a_l0.next()
            b = b_l0.next()
            c = c_l0.next()
            pl.set_validshape(window, [1, 1, cin1, valid_h, WIN, 16])
            pl.set_validshape(w_l1, [cin1 * KH * KW, 1, 16, 16])
            pl.set_validshape(a, [WIN, k_l0])
            pl.set_validshape(b, [k_l0, COUT])
            pl.set_validshape(c, [WIN, COUT])
            pl.load(window, fmap, [0, 0, 0, HIN - valid_h, 0])
            pl.load(w_l1, weight, [0, 0, 0, 0, 0])
            pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)
            pl.move(b, w_l1, [0, 0])
            pl.matmul(c, a, b)
            pl.store(output, c, [0, 0])

    return kernel


WOUT = 8


@functools.lru_cache(maxsize=None)
def _make_wtail_kernel(valid_w):
    k_l0 = 16 * 2  # C1 * Kw * C0 with a [1, 2] kernel over 16 channels

    @pl.jit(auto_mutex=True, name=f"conv_wtail_valid_{valid_w}")
    def kernel(
        fmap: pl.Tensor[[1, 16, HIN, WIN], pl.DT_FP16, pl.NCHW],
        weight: pl.Tensor[[COUT, 16, 1, 2], pl.DT_FP16, pl.NCHW],
        output: pl.Tensor[[WOUT, COUT], pl.DT_FP16],
    ):
        # The window reserves the full row width; only its last valid_w columns are loaded.
        fmap_type = pl.TileType(shape=[1, 1, 2, WIN, 16], dtype=pl.DT_FP16,
                                valid_shape=[-1, -1, -1, -1, -1],
                                target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)
        weight_type = pl.TileType(shape=[2, 1, 16, 16], dtype=pl.DT_FP16,
                                  valid_shape=[-1, -1, -1, -1],
                                  target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z)
        # Ho * Wo from the physical window is 2 * 16, so the Left matrix has align16(32) rows.
        a_type = pl.TileType(shape=[32, k_l0], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Left, layout=pl.Layout.NZ)
        b_type = pl.TileType(shape=[k_l0, COUT], dtype=pl.DT_FP16, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Right, layout=pl.Layout.ZN)
        c_type = pl.TileType(shape=[16, COUT], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                             target_memory=pl.MemorySpace.Acc, layout=pl.Layout.NZ)
        fmap_l1 = pl.make_tile_group(type=fmap_type, addrs=0x00000, depth=2, mutex_ids="auto")
        weight_l1 = pl.make_tile_group(type=weight_type, addrs=0x10000, depth=2, mutex_ids="auto")
        a_l0 = pl.make_tile_group(type=a_type, addrs=0x00000, depth=2, mutex_ids="auto")
        b_l0 = pl.make_tile_group(type=b_type, addrs=0x00000, depth=2, mutex_ids="auto")
        c_l0 = pl.make_tile_group(type=c_type, addrs=0x00000, depth=2, mutex_ids="auto")
        cfg = pl.Img2ColConfig(kernel=[1, 2], stride=[1, 1], dilation=[1, 1], padding=[0, 0, 0, 1])

        with pl.section_cube():
            window = fmap_l1.next()
            w_l1 = weight_l1.next()
            a = a_l0.next()
            b = b_l0.next()
            c = c_l0.next()
            pl.set_validshape(window, [1, 1, 1, valid_w, 16])
            pl.set_validshape(w_l1, [2, 1, 16, 16])
            pl.set_validshape(a, [WOUT, k_l0])
            pl.set_validshape(b, [k_l0, COUT])
            pl.set_validshape(c, [WOUT, COUT])
            pl.load(window, fmap, [0, 0, HIN - 1, WIN - valid_w])
            pl.load(w_l1, weight, [0, 0, 0, 0])
            pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)
            pl.move(b, w_l1, [0, 0])
            pl.matmul(c, a, b)
            pl.store(output, c, [0, 0])

    return kernel


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("cin", [16, 32])
@pytest.mark.parametrize("sentinel", [4.0, 7.0])
def test_conv_tail_valid_height(cin, sentinel):
    _require_950_or_960(ST_DEVICE)

    fmap = _tail_fmap((1, cin, HIN, WIN), sentinel)
    weight = torch.ones((COUT, cin, KH, KW), dtype=torch.float16, device=ST_DEVICE)
    output = torch.zeros((WIN, COUT), dtype=torch.float16, device=ST_DEVICE)

    _make_kernel(cin, PHYS_H, VALID_H, cin // 16)[None, 1](fmap, weight, output)
    torch.npu.synchronize()

    # torch has no asymmetric padding: pad the bottom by hand, then conv2d without padding
    golden = torch.nn.functional.conv2d(torch.nn.functional.pad(fmap, (0, 0, 0, 1)), weight)
    expected = golden[0, :, HIN - 1, :].T.cpu()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("cin", [16, 32])
def test_conv_tail_valid_height_3d(cin):
    _require_950_or_960(ST_DEVICE)

    fmap = _tail_fmap((1, cin, 1, HIN, WIN), 4.0)
    weight = torch.ones((COUT, cin, 1, KH, KW), dtype=torch.float16, device=ST_DEVICE)
    output = torch.zeros((WIN, COUT), dtype=torch.float16, device=ST_DEVICE)

    _make_kernel_3d(cin, PHYS_H, VALID_H)[None, 1](fmap, weight, output)
    torch.npu.synchronize()

    # pad (W left, W right, H top, H bottom, D front, D back)
    golden = torch.nn.functional.conv3d(torch.nn.functional.pad(fmap, (0, 0, 0, 1, 0, 0)), weight)
    expected = golden[0, :, 0, HIN - 1, :].T.cpu()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.soc("950", "960")
def test_conv_tail_valid_channels():
    _require_950_or_960(ST_DEVICE)

    # The window reserves two C1 blocks but only the first holds real input: channels
    # 16..31 carry 2 in their valid row and must not reach the output.
    cin, valid_c1 = 32, 1
    fmap = _tail_fmap((1, cin, HIN, WIN), 4.0)
    weight = torch.ones((COUT, cin, KH, KW), dtype=torch.float16, device=ST_DEVICE)
    output = torch.zeros((WIN, COUT), dtype=torch.float16, device=ST_DEVICE)

    _make_kernel(cin, PHYS_H, VALID_H, valid_c1)[None, 1](fmap, weight, output)
    torch.npu.synchronize()

    kept = slice(0, valid_c1 * 16)
    golden = torch.nn.functional.conv2d(torch.nn.functional.pad(fmap[:, kept], (0, 0, 0, 1)), weight[:, kept])
    expected = golden[0, :, HIN - 1, :].T.cpu()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("sentinel", [4.0, 7.0])
def test_conv_tail_valid_width(sentinel):
    _require_950_or_960(ST_DEVICE)

    # Columns past the last valid one of the window fall on the next channel's rows.
    fmap = _tail_fmap((1, 16, HIN, WIN), sentinel)
    weight = torch.ones((COUT, 16, 1, 2), dtype=torch.float16, device=ST_DEVICE)
    output = torch.zeros((WOUT, COUT), dtype=torch.float16, device=ST_DEVICE)

    _make_wtail_kernel(WOUT)[None, 1](fmap, weight, output)
    torch.npu.synchronize()

    # The kernel covers output columns 8..14 (both taps valid) and 15 (right padding).
    golden = torch.nn.functional.conv2d(torch.nn.functional.pad(fmap, (0, 1, 0, 0)), weight)
    expected = golden[0, :, HIN - 1, WIN - WOUT:].T.cpu()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test_conv_tail_valid_height(16, 4.0)
    test_conv_tail_valid_height(32, 7.0)
    test_conv_tail_valid_height_3d(32)
    test_conv_tail_valid_channels()
    test_conv_tail_valid_width(7.0)
    logging.info("conv tail valid ST smoke cases passed!")
