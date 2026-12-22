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

"""FP32 2-D and 3-D convolution ST on DAV_3510: end-to-end ConvTile load + img2col + move + matmul + store.

Follows the full device convolution data path in ``test_conv.py`` for ``pl.DT_FP32``
(``C0 = 8``):
  - 4-D ``NCHW`` / 5-D ``NCDHW`` GM tensors -> L1 ``ConvTile``s (``NC1HWC0`` / ``NDC1HWC0``
    feature map and ``FRACTAL_Z`` / ``FRACTAL_Z_3D`` weight) via ``pl.load``;
  - ``pl.img2col`` into L0A (``Left``) and ``pl.move`` (``TEXTRACT``) into L0B (``Right``);
  - ``pl.matmul`` / ``pl.matmul_acc`` in FP32 L0C (``Acc``);
  - ``pl.store`` directly back to ``NCHW`` / ``NCDHW`` FP32 GM tensors, with per-tile
    ``pl.set_validshape`` and multi-core partitioning across cube cores.

Doc: docs/zh/api/pro_api/SIMD-API/memory_data_movement/img2col.md
"""

import os

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch, get_platform_info
import pytest
import torch
import torch_npu  # noqa: F401 -- registers the npu backend

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

DTYPE_TORCH = torch.float32

# 2-D padded 3x3 FP32 convolution geometry (exercises C1/K/N tails, pos_m, pos_k, and spatial padding).
CONV2D_BATCH = 1
CONV2D_CIN = 40
CONV2D_COUT = 48
CONV2D_HIN, CONV2D_WIN = 8, 8
CONV2D_KH, CONV2D_KW = 3, 3
CONV2D_STRIDES = [1, 1]
CONV2D_PADS = [1, 1]
CONV2D_DILATIONS = [1, 1]
CONV2D_HOUT = (CONV2D_HIN + 2 * CONV2D_PADS[0] - CONV2D_DILATIONS[0] * (CONV2D_KH - 1) - 1) // CONV2D_STRIDES[0] + 1
CONV2D_WOUT = (CONV2D_WIN + 2 * CONV2D_PADS[1] - CONV2D_DILATIONS[1] * (CONV2D_KW - 1) - 1) // CONV2D_STRIDES[1] + 1

# 3-D multi-core tiled NCDHW FP32 convolution geometry (exercises D loop, M/N tails, and multi-core split).
CONV3D_BATCH = 1
CONV3D_CIN = 256
CONV3D_COUT = 192
CONV3D_DIN, CONV3D_HIN, CONV3D_WIN = 7, 45, 80
CONV3D_KD, CONV3D_KH, CONV3D_KW = 2, 1, 1
CONV3D_GROUPS = 1
CONV3D_STRIDES = [1, 1, 1]
CONV3D_PADS = [1, 0, 0]
CONV3D_DILATIONS = [1, 1, 1]
CONV3D_DOUT = (
    (CONV3D_DIN + 2 * CONV3D_PADS[0] - CONV3D_DILATIONS[0] * (CONV3D_KD - 1) - 1) // CONV3D_STRIDES[0] + 1
)
CONV3D_HOUT = (
    (CONV3D_HIN + 2 * CONV3D_PADS[1] - CONV3D_DILATIONS[1] * (CONV3D_KH - 1) - 1) // CONV3D_STRIDES[1] + 1
)
CONV3D_WOUT = (
    (CONV3D_WIN + 2 * CONV3D_PADS[2] - CONV3D_DILATIONS[2] * (CONV3D_KW - 1) - 1) // CONV3D_STRIDES[2] + 1
)


def _require_dav_3510(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    info = get_platform_info()
    if info.arch != NpuArch.DAV_3510:
        pytest.skip(f"Current device is {info.soc_version or 'unknown'}, requires DAV_3510. Skip.")


@pl.jit(auto_mutex=True)
def conv2d_fp32_kernel(
        fmap: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCHW],
        weight: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCHW],
        output: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCHW]
):
    dtype = pl.DT_FP32
    batch = output.shape[0]
    cout = output.shape[1]
    hout = output.shape[2]
    wout = output.shape[3]
    cin = fmap.shape[1]
    hin = fmap.shape[2]
    win = fmap.shape[3]
    hk = weight.shape[2]
    wk = weight.shape[3]
    hk_wk = hk * wk
    strides = CONV2D_STRIDES
    pads = CONV2D_PADS
    dilations = CONV2D_DILATIONS

    cin0 = 8
    cin1 = (cin + cin0 - 1) // cin0
    cin1_hk_wk_cin0 = cin1 * hk_wk * cin0
    cout0 = 16

    m_total = hout * wout
    k_l1 = 144  # 2 * hk_wk * cin0 (cin1_l1 = 2, exercises tail cin1_size = 1 for CIN = 40)
    n_l1 = 64   # 4 * cout0
    m_l0, k_l0, n_l0 = 32, 64, 32  # exercises pos_m (0, 32), pos_k (0, 64, 128 -> tail 16), and n_l0 tail 16

    cin1_l1 = k_l1 // (cin0 * hk_wk)
    cout1_l1 = n_l1 // cout0

    fmap_l1_type = pl.TileType(shape=[1, cin1_l1, hin, win, cin0], dtype=dtype,
                               valid_shape=[-1, -1, -1, -1, -1],
                               target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)
    weight_l1_type = pl.TileType(shape=[cin1_l1 * hk_wk, cout1_l1, cout0, cin0], dtype=dtype,
                                 valid_shape=[-1, -1, -1, -1],
                                 target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z)
    fmap_l0_type = pl.TileType(shape=[m_l0, k_l0], dtype=dtype, valid_shape=[-1, -1],
                               target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    weight_l0_type = pl.TileType(shape=[k_l0, n_l0], dtype=dtype, valid_shape=[-1, -1],
                                 target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    output_l0_type = pl.TileType(shape=[m_l0, n_l0], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                                 target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    fmap_l1_buffer = pl.make_tile_group(type=fmap_l1_type, addrs=0x00000, mutex_ids=[0])
    weight_l1_buffer = pl.make_tile_group(type=weight_l1_type, addrs=0x10000, mutex_ids=[1])
    fmap_l0_db = pl.make_tile_group(type=fmap_l0_type, addrs=0x00000, mutex_ids=[2])
    weight_l0_db = pl.make_tile_group(type=weight_l0_type, addrs=0x00000, mutex_ids=[3])
    output_l0_db = pl.make_tile_group(type=output_l0_type, addrs=0x00000, mutex_ids=[4])

    cfg = pl.Img2ColConfig(
        kernel=[hk, wk],
        stride=[strides[0], strides[1]],
        dilation=[dilations[0], dilations[1]],
        padding=[pads[0], pads[0], pads[1], pads[1]],
    )

    with pl.section_cube():
        for batch_offset in pl.range(batch):
            for n_l1_offset in pl.range(0, cout, n_l1):
                n_l1_size = pl.min(n_l1, cout - n_l1_offset)
                cout1_size = (n_l1_size + cout0 - 1) // cout0

                for m_l0_offset in pl.range(0, m_total, m_l0):
                    m_l0_size = pl.min(m_l0, m_total - m_l0_offset)
                    for n_l0_offset in pl.range(0, n_l1_size, n_l0):
                        n_l0_size = pl.min(n_l0, n_l1_size - n_l0_offset)
                        c_l0_tile = output_l0_db.next()
                        pl.set_validshape(c_l0_tile, [m_l0_size, n_l0_size])

                        for k_l1_offset in pl.range(0, cin1_hk_wk_cin0, k_l1):
                            cin_offset = k_l1_offset // hk_wk
                            k_l1_size = pl.min(k_l1, cin1_hk_wk_cin0 - k_l1_offset)
                            cin1_size = k_l1_size // (cin0 * hk_wk)

                            a_l1_tile = fmap_l1_buffer.next()
                            b_l1_tile = weight_l1_buffer.next()
                            pl.set_validshape(a_l1_tile, [1, cin1_size, hin, win, cin0])
                            pl.set_validshape(b_l1_tile, [cin1_size * hk_wk, cout1_size, cout0, cin0])
                            pl.load(a_l1_tile, fmap, [batch_offset, cin_offset, 0, 0])
                            pl.load(b_l1_tile, weight, [n_l1_offset, cin_offset, 0, 0])

                            for k_l0_offset in pl.range(0, k_l1_size, k_l0):
                                k_l0_size = pl.min(k_l0, k_l1_size - k_l0_offset)
                                a_l0_tile = fmap_l0_db.next()
                                b_l0_tile = weight_l0_db.next()
                                pl.set_validshape(a_l0_tile, [m_l0_size, k_l0_size])
                                pl.set_validshape(b_l0_tile, [k_l0_size, n_l0_size])
                                pl.img2col(a_l0_tile, a_l1_tile, config=cfg, pos_m=m_l0_offset, pos_k=k_l0_offset)
                                pl.move(b_l0_tile, b_l1_tile, [k_l0_offset, n_l0_offset])
                                if k_l1_offset == 0 and k_l0_offset == 0:
                                    pl.matmul(c_l0_tile, a_l0_tile, b_l0_tile)
                                else:
                                    pl.matmul_acc(c_l0_tile, c_l0_tile, a_l0_tile, b_l0_tile)

                        pl.store(output, c_l0_tile, [batch_offset, n_l1_offset + n_l0_offset,
                                                     m_l0_offset // wout, m_l0_offset % wout])


@pl.jit(auto_mutex=True)
def conv3d_fp32_kernel(
        fmap: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCDHW],
        weight: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCDHW],
        output: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32, pl.NCDHW]
):
    core_num = pl.get_block_num()
    core_id = pl.get_block_idx()

    dtype = pl.DT_FP32
    batch = output.shape[0]
    cout = output.shape[1]
    dout = output.shape[2]
    hout = output.shape[3]
    wout = output.shape[4]
    cin = fmap.shape[1]
    din = fmap.shape[2]
    hin = fmap.shape[3]
    win = fmap.shape[4]
    dk = weight.shape[2]
    hk = weight.shape[3]
    wk = weight.shape[4]
    hk_wk = weight.shape[3] * weight.shape[4]
    strides = CONV3D_STRIDES
    pads = CONV3D_PADS
    dilations = CONV3D_DILATIONS

    cin0 = 8
    cin1 = (cin + cin0 - 1) // cin0
    cin1_hk_wk_cin0 = cin1 * hk_wk * cin0
    cout0 = 16

    m_l1 = 160  # multiple of wout (80)
    k_l1 = 64   # multiple of hk_wk * cin0 (8)
    n_l1 = 128  # multiple of cout0 (16)
    m_num = (hout * wout + m_l1 - 1) // m_l1
    m_l0, k_l0, n_l0 = 32, 32, 64  # multiples of 16

    cin1_l1 = k_l1 // (cin0 * hk_wk)
    hout_l1 = (m_l1 + wout - 1) // wout
    hin_l1 = (hout_l1 - 1) * strides[1] + (hk - 1) * dilations[1] + 1
    wout_l1 = wout if (m_l1 % wout == 0) else (m_l1 % wout)
    win_l1 = (wout_l1 - 1) * strides[2] + (wk - 1) * dilations[2] + 1
    cout1_l1 = n_l1 // cout0

    fmap_l1_type = pl.TileType(shape=[1, 1, cin1_l1, hin_l1, win_l1, cin0], dtype=dtype,
                               valid_shape=[-1, -1, -1, -1, -1, -1],
                               target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0)
    weight_l1_type = pl.TileType(shape=[cin1_l1 * hk_wk, cout1_l1, cout0, cin0], dtype=dtype,
                                 valid_shape=[-1, -1, -1, -1],
                                 target_memory=pl.MemorySpace.Mat,
                                 layout=pl.Layout.FRACTAL_Z_3D)  # [Cin1HkWk, Cout1, Cout0, Cin0]
    fmap_l0_type = pl.TileType(shape=[m_l0, k_l0], dtype=dtype, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Left,
                               layout=pl.NZ)
    weight_l0_type = pl.TileType(shape=[k_l0, n_l0], dtype=dtype, valid_shape=[-1, -1],
                                 target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    output_l0_type = pl.TileType(shape=[m_l0, n_l0], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                                 target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    fmap_l1_buffer = pl.make_tile_group(type=fmap_l1_type, addrs=0x00000, mutex_ids=[0])
    weight_l1_buffer = pl.make_tile_group(type=weight_l1_type, addrs=0x20000, mutex_ids=[1])
    fmap_l0_db = pl.make_tile_group(type=fmap_l0_type, addrs=0x00000, mutex_ids=[2])
    weight_l0_db = pl.make_tile_group(type=weight_l0_type, addrs=0x00000, mutex_ids=[3])
    output_l0_db = pl.make_tile_group(type=output_l0_type, addrs=0x00000, mutex_ids=[4])

    with pl.section_cube():
        for batch_offset in pl.range(batch):
            for dout_offset in pl.range(dout):
                din_start = dout_offset * strides[0] - pads[0]
                din_offset = din_start
                dk_l1 = dk
                dk_start = 0
                if din_start < 0:
                    tmp_dk = (-din_start + dilations[0] - 1) // dilations[0]
                    din_offset += tmp_dk * dilations[0]
                    dk_start = tmp_dk
                din_end = din_start + (dk - 1) * dilations[0] + 1
                if din_end > din:
                    tmp_dk = (din_end - din + dilations[0] - 1) // dilations[0]
                    dk_l1 -= tmp_dk
                din_base = din_offset

                for m_id in pl.range(core_id, m_num, core_num):
                    m_l1_offset = m_id * m_l1
                    m_l1_size = pl.min(m_l1, hout * wout - m_l1_offset)
                    hout_offset = m_l1_offset // wout
                    hout_size = (m_l1_size + wout - 1) // wout
                    wout_offset = m_l1_offset % wout
                    wout_size = pl.min(wout, m_l1_size)

                    hin_start = hout_offset * strides[1] - pads[1]
                    hin_offset = pl.max(hin_start, 0)
                    hin_end = hin_start + (hout_size - 1) * strides[1] + (hk - 1) * dilations[1] + 1
                    hin_size = hin_end - hin_start
                    if hin_start < 0:
                        hin_size += hin_start
                    if hin_end > hin:
                        hin_size -= (hin_end - hin)

                    win_start = wout_offset * strides[2] - pads[2]
                    win_offset = pl.max(win_start, 0)
                    win_end = win_start + (wout_size - 1) * strides[2] + (wk - 1) * dilations[2] + 1
                    win_size = win_end - win_start
                    if win_start < 0:
                        win_size += win_start
                    if win_end > win:
                        win_size -= (win_end - win)

                    for n_l1_offset in pl.range(0, cout, n_l1):
                        cout_offset = n_l1_offset
                        n_l1_size = pl.min(n_l1, cout - n_l1_offset)
                        cout1_size = (n_l1_size + cout0 - 1) // cout0

                        for m_l0_offset in pl.range(0, m_l1_size, m_l0):
                            m_l0_size = pl.min(m_l0, m_l1_size - m_l0_offset)
                            for n_l0_offset in pl.range(0, n_l1_size, n_l0):
                                n_l0_size = pl.min(n_l0, n_l1_size - n_l0_offset)
                                c_l0_tile = output_l0_db.next()
                                pl.set_validshape(c_l0_tile, [m_l0_size, n_l0_size])
                                din_offset = din_base

                                for dk_offset in pl.range(dk_start, dk_l1, 1):
                                    for k_l1_offset in pl.range(0, cin1_hk_wk_cin0, k_l1):
                                        cin_offset = k_l1_offset // hk_wk
                                        k_l1_size = pl.min(k_l1, cin1_hk_wk_cin0 - k_l1_offset)
                                        cin1_size = k_l1_size // (cin0 * hk_wk)

                                        a_l1_tile = fmap_l1_buffer.next()
                                        b_l1_tile = weight_l1_buffer.next()
                                        pl.set_validshape(a_l1_tile, [1, 1, cin1_size, hin_size, win_size, cin0])
                                        pl.set_validshape(b_l1_tile, [cin1_size * hk_wk, cout1_size, cout0, cin0])
                                        pl.load(a_l1_tile, fmap,
                                                [batch_offset, cin_offset, din_offset, hin_offset, win_offset])
                                        pl.load(b_l1_tile, weight, [cout_offset, cin_offset, dk_offset, 0, 0])

                                        for k_l0_offset in pl.range(0, k_l1_size, k_l0):
                                            k_l0_size = pl.min(k_l0, k_l1_size - k_l0_offset)
                                            a_l0_tile = fmap_l0_db.next()
                                            b_l0_tile = weight_l0_db.next()
                                            pl.set_validshape(a_l0_tile, [m_l0_size, k_l0_size])
                                            pl.set_validshape(b_l0_tile, [k_l0_size, n_l0_size])
                                            cfg = pl.Img2ColConfig(
                                                kernel=[hk, wk],
                                                stride=[strides[1], strides[2]],
                                                dilation=[dilations[1], dilations[2]],
                                                padding=[pads[1], pads[1], pads[2], pads[2]]
                                            )
                                            pl.img2col(a_l0_tile, a_l1_tile, config=cfg, pos_m=m_l0_offset,
                                                       pos_k=k_l0_offset)
                                            pl.move(b_l0_tile, b_l1_tile, [k_l0_offset, n_l0_offset])
                                            if dk_offset == dk_start and k_l1_offset == 0 and k_l0_offset == 0:
                                                pl.matmul(c_l0_tile, a_l0_tile, b_l0_tile)
                                            else:
                                                pl.matmul_acc(c_l0_tile, c_l0_tile, a_l0_tile, b_l0_tile)
                                    din_offset += dilations[0]
                                pl.store(output, c_l0_tile, [batch_offset, cout_offset + n_l0_offset, dout_offset,
                                                             hout_offset + m_l0_offset // wout,
                                                             wout_offset + m_l0_offset % wout])


@pytest.mark.soc("950")
def test_conv2d_fp32_3x3_padded_matches_golden():
    _require_dav_3510(ST_DEVICE)

    generator = torch.Generator().manual_seed(4066)
    fmap_cpu = torch.randint(-8, 9, (CONV2D_BATCH, CONV2D_CIN, CONV2D_HIN, CONV2D_WIN),
                             generator=generator).to(DTYPE_TORCH) / 8
    # Keep arithmetic exact in FP32 while distinguishing an accidental FP16 truncation.
    fmap_cpu += 2**-12
    weight_cpu = torch.randint(-8, 9, (CONV2D_COUT, CONV2D_CIN, CONV2D_KH, CONV2D_KW),
                               generator=generator).to(DTYPE_TORCH) / 8
    weight_cpu[:2].zero_()
    weight_cpu[0, 0, 0, 0] = 1
    weight_cpu[1, 3, 2, 2] = 1

    fmap = fmap_cpu.to(ST_DEVICE)
    weight = weight_cpu.to(ST_DEVICE)
    output = torch.full((CONV2D_BATCH, CONV2D_COUT, CONV2D_HOUT, CONV2D_WOUT), float("nan"),
                        device=ST_DEVICE, dtype=DTYPE_TORCH)

    conv2d_fp32_kernel[None, 1](fmap, weight, output)
    torch.npu.synchronize()

    golden = torch.nn.functional.conv2d(fmap_cpu, weight_cpu, bias=None,
                                        stride=CONV2D_STRIDES, padding=CONV2D_PADS, dilation=CONV2D_DILATIONS)
    torch.testing.assert_close(output.cpu(), golden, rtol=0, atol=0)


@pytest.mark.soc("950")
def test_conv3d_fp32_matches_golden():
    _require_dav_3510(ST_DEVICE)

    torch.manual_seed(4067)
    fmap_shape = (CONV3D_BATCH, CONV3D_CIN, CONV3D_DIN, CONV3D_HIN, CONV3D_WIN)
    weight_shape = (CONV3D_COUT, CONV3D_CIN // CONV3D_GROUPS, CONV3D_KD, CONV3D_KH, CONV3D_KW)
    output_shape = (CONV3D_BATCH, CONV3D_COUT, CONV3D_DOUT, CONV3D_HOUT, CONV3D_WOUT)

    fmap_cpu = torch.randn(fmap_shape, dtype=DTYPE_TORCH)
    weight_cpu = torch.randn(weight_shape, dtype=DTYPE_TORCH)
    fmap = fmap_cpu.to(ST_DEVICE)
    weight = weight_cpu.to(ST_DEVICE)
    output = torch.full(output_shape, float("nan"), device=ST_DEVICE, dtype=DTYPE_TORCH)

    block_dim = get_platform_info().cube_core_num
    conv3d_fp32_kernel[None, block_dim](fmap, weight, output)
    torch.npu.synchronize()

    golden = torch.nn.functional.conv3d(fmap_cpu, weight_cpu, bias=None, padding=CONV3D_PADS,
                                        stride=CONV3D_STRIDES, dilation=CONV3D_DILATIONS, groups=CONV3D_GROUPS)
    torch.testing.assert_close(output.cpu(), golden, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test_conv2d_fp32_3x3_padded_matches_golden()
    logging.info("test_conv2d_fp32_3x3_padded_matches_golden passed!")
    test_conv3d_fp32_matches_golden()
    logging.info("test_conv3d_fp32_matches_golden passed!")
