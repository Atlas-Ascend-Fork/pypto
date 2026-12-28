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

"""3-D convolution input gradient (conv_backward_input) ST on A5: end-to-end img2col + matmul data
path vs torch.ops.aten.convolution_backward.

The kernel consumes 5-D NCDHW tensors (all-STATIC dims) -- de/dy [N, Cout, Dout, Hout, Wout] and
weight [Cout, Cin, Kd, Kh, Kw] -- and writes de/dx [N, Cin, Din, Hin, Win]: each de/dx position
sums, over Cout, Kd, Kh, Kw, the de/dy selected by the conv stride / padding / dilation multiplied
by the H/W-flipped kernel. It walks the full conv data path: GM -> L1 ConvTiles (de/dy window as
``NDC1HWC0`` whose H/W strides are the conv strides, i.e. the de/dy expanded back onto the de/dx
grid; weight as ``FRACTAL_Z_3D``) -> ``pl.img2col`` fold (stride 1, conv dilation) into L0A ->
``pl.move(..., transpose=True)`` of the weight 16x16 fractal by 16x16 fractal into L0B ->
``pl.matmul`` / ``pl.matmul_acc`` accumulation in L0C -> FP16 store back to GM. Batch and D are
walked serially, the C_in L1 tiles are partitioned across the cube cores via
``pl.range(core_id, n_num, core_num)``, and the m tiles (de/dx H*W positions) and K tiles
(Cout1 * Kh * Kw * Cout0, in K_L1 then K_L0 chunks) are walked inside the core; only the Kd values
whose de/dy lands on the output take part, and tiles depending on no de/dy are skipped (de/dx is
pre-initialised to 0). Every L1/L0 tile is resized to its per-tile valid region with
``pl.set_validshape``.

With a stride greater than 1 the first de/dy of a window need not sit at the window origin: the
window is then loaded through a skip tile whose base address is shifted by (skip_h * valid_w +
skip_w) 32B blocks, where valid_w is the valid W length of the window. The shift table is computed
on the host by ``dedy_l1_valid_w`` from the L1 tile split, and every de/dy window tile is zeroed
with ``pl.expands(tile, 0)`` before its ``pl.load_extent``.

The result is checked against ``torch.ops.aten.convolution_backward`` on CPU FP32 with all-ones
de/dy / weight, a 3x3x3 kernel, stride 2, padding 1, dilation 2, C_in=63, C_out=33, D/H/W = 32:
each de/dx element is an exact FP16-representable integer (C_out times the number of kernel taps
whose forward position lands on a de/dy, at most 33 * 27 = 891), so a 1e-2 tolerance catches any
mis-load / mis-fold / mis-store without FP16 accumulation noise.

Doc: docs/zh/api/pro_api/SIMD-API/memory_data_movement/{img2col, load_extent}
"""

import os

import pypto_pro.language as pl
from pypto_pro.runtime.platform import get_platform_info
import pytest
import torch
import torch_npu  # noqa: F401 -- registers the npu backend

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

# ---------------------------------------------------------------------------
# 问题规模：dedx = conv_backward_input(dedy, weight)，均为 NCDHW
# ---------------------------------------------------------------------------
BATCH, CIN, COUT = 2, 63, 33
DIN = HIN = WIN = 32
KD = KH = KW = 3
GROUPS = 1
STRIDES = [2, 2, 2]
PADS = [1, 1, 1]
DILATIONS = [2, 2, 2]

DOUT = (DIN + 2 * PADS[0] - DILATIONS[0] * (KD - 1) - 1) // STRIDES[0] + 1
HOUT = (HIN + 2 * PADS[1] - DILATIONS[1] * (KH - 1) - 1) // STRIDES[1] + 1
WOUT = (WIN + 2 * PADS[2] - DILATIONS[2] * (KW - 1) - 1) // STRIDES[2] + 1

DEDX_SHAPE = (BATCH, CIN, DIN, HIN, WIN)
WEIGHT_SHAPE = (COUT, CIN // GROUPS, KD, KH, KW)
DEDY_SHAPE = (BATCH, COUT, DOUT, HOUT, WOUT)

DTYPE_TORCH = torch.float16
DTYPE_BYTES = 2  # float16
RTOL = ATOL = 1e-2

# ---------------------------------------------------------------------------
# Tiling：m 为 dedx 沿 H*W 展开的位置，k 为 Cout*Kh*Kw，n 为 Cin
# ---------------------------------------------------------------------------
C0 = 32 // DTYPE_BYTES  # fp16 分形通道数，Cin0 = Cout0 = C0
M_L1 = 160  # win 的倍数或小于 win
K_L1 = 144  # hk_wk * C0 的倍数
N_L1 = 32  # C0 的倍数
M_L0, K_L0, N_L0 = 16, 64, 16  # 16 的倍数

# ---------------------------------------------------------------------------
# dedy skip tile 的 L1 地址
# L1 中的 dedy tile 按 valid shape 紧凑排布，把 dedy 向下、向右偏移 (skip_h, skip_w) 个 expand 位置，
# 等价于把 tile 首地址偏移 (skip_h * valid_w + skip_w) 个 32B 块。valid_w 是 tile 裁剪后的 valid W
# （expand_window 返回的 l1_size），由 dedy_l1_valid_w 算出。M_L1 < win 时每行 dedx 被切成两块 tile：
# 起点 0、宽 M_L1 的整块 tile 和起点 M_L1、宽 win - M_L1 的尾块 tile；M_L1 为 win 的倍数时 tile 起点总在
# 行首，只有宽 win 的一种。
# ---------------------------------------------------------------------------
def dedy_l1_valid_w(win_offset, win_size):
    """计算 valid_w，与 expand_window 返回的 l1_size 相同。expand_window 依赖 kernel 内的 pl.min / pl.max，
    不能在 host 侧调用，这里用 Python 的 min / max 做同样的窗口裁剪。"""
    expand_wout = (WOUT - 1) * STRIDES[2] + 1
    bp_pad_left = (KW - 1) * DILATIONS[2] - PADS[2]
    l1_start = win_offset - bp_pad_left
    l1_end = l1_start + win_size + (KW - 1) * DILATIONS[2]
    if l1_start >= expand_wout or l1_end <= 0:
        return 0
    return min(l1_end, expand_wout) - max(l1_start, 0)


if M_L1 < WIN:
    DEDY_L1_VALID_W_FULL = dedy_l1_valid_w(0, M_L1)
    DEDY_L1_VALID_W_TAIL = dedy_l1_valid_w(M_L1, WIN - M_L1)
else:
    DEDY_L1_VALID_W_FULL = DEDY_L1_VALID_W_TAIL = dedy_l1_valid_w(0, WIN)
DEDY_L1_SKIP_NUM = STRIDES[1] * STRIDES[2]  # 每种 valid_w 下 (skip_h, skip_w) 的组合数
DEDY_L1_SKIP_ADDRS = ([(skip_h * DEDY_L1_VALID_W_FULL + skip_w) * C0 * DTYPE_BYTES
                       for skip_h in range(STRIDES[1]) for skip_w in range(STRIDES[2])]
                      + [(skip_h * DEDY_L1_VALID_W_TAIL + skip_w) * C0 * DTYPE_BYTES
                         for skip_h in range(STRIDES[1]) for skip_w in range(STRIDES[2])])
DEDY_L1_SKIP_MUTEX_IDS = [0] * len(DEDY_L1_SKIP_ADDRS)


def expand_window(tile_start, tile_size, kernel, dilation, stride, bp_pad, expand_out):
    """计算一段 dedx 位置所依赖的 dedy 窗口。expand 坐标系下第 i 个 dedy 位于 i * stride。

    dedx[tile_start : tile_start + tile_size] 依赖的 expand 范围为
    [tile_start - bp_pad, tile_start - bp_pad + tile_size + (kernel - 1) * dilation)，可能超出 [0, expand_out)。

    返回 (l1_size, pad_before, pad_after, out_offset, l1_skip, out_size)：
    l1_size、pad_before、pad_after：窗口裁剪到 [0, expand_out) 后的长度（即 L1 tile 该轴的 valid 长度）
    及两侧的 padding；
    out_offset、l1_skip、out_size：参与计算的第一个 dedy 的下标、它相对窗口起点的偏移（expand 位置数）、
    dedy 的个数。
    """
    l1_start = tile_start - bp_pad
    l1_end = l1_start + tile_size + (kernel - 1) * dilation
    expand_offset = pl.min(pl.max(l1_start, 0), expand_out - 1)
    out_offset = (expand_offset + stride - 1) // stride
    l1_size = 0
    if (l1_start < expand_out) and (l1_end > 0):
        l1_size = pl.min(l1_end, expand_out) - pl.max(l1_start, 0)
    l1_skip = 0
    if stride > 1 and expand_offset % stride > 0:
        l1_skip = out_offset * stride - expand_offset
    out_size = ((l1_size - l1_skip) + stride - 1) // stride
    pad_before = 0 if l1_start >= 0 else (0 - l1_start)
    pad_after = (l1_end - expand_out) if l1_end > expand_out else 0
    return l1_size, pad_before, pad_after, out_offset, l1_skip, out_size


@pl.jit(auto_mutex=True)
def conv_backprop_input_kernel(
        dedy: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP16, pl.NCDHW],
        weight: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP16, pl.NCDHW],
        dedx: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP16, pl.NCDHW]
):
    core_num = pl.get_block_num()
    core_id = pl.get_block_idx()
    dtype = pl.DT_FP16
    strides = STRIDES
    pads = PADS
    dilations = DILATIONS

    batch = dedx.shape[0]
    cin = dedx.shape[1]
    din = dedx.shape[2]
    hin = dedx.shape[3]
    win = dedx.shape[4]
    cout = dedy.shape[1]
    dout = dedy.shape[2]
    hout = dedy.shape[3]
    wout = dedy.shape[4]
    dk = weight.shape[2]
    hk = weight.shape[3]
    wk = weight.shape[4]
    hk_wk = hk * wk

    # expand：把 dedy 按步长放回 dedx 的坐标网格（不含 padding），第 i 个 dedy 位于 i * stride
    expand_dout = (dout - 1) * strides[0] + 1
    expand_hout = (hout - 1) * strides[1] + 1
    expand_wout = (wout - 1) * strides[2] + 1
    # 反向卷积时 dedx 在 H/W 方向两侧需要补齐的长度
    bp_pad_up = (hk - 1) * dilations[1] - pads[1]
    bp_pad_left = (wk - 1) * dilations[2] - pads[2]

    cin0 = C0
    cout0 = C0
    cout1 = (cout + cout0 - 1) // cout0
    k_total = cout1 * hk_wk * cout0  # K 方向总长
    n_num = (cin + N_L1 - 1) // N_L1  # Cin 方向的 L1 tile 个数

    # L1 tile 的形状：M_L1 小于 win 时 tile 不跨行，H/W 方向各多容纳 (k - 1) * dilation 个 expand 位置
    cout1_l1 = K_L1 // (cout0 * hk_wk)
    cin1_l1 = N_L1 // cin0
    hin_l1 = (M_L1 + win - 1) // win
    win_l1 = win if (M_L1 % win == 0) else (M_L1 % win)
    hout_l1 = hin_l1 + (hk - 1) * dilations[1]
    wout_l1 = win_l1 + (wk - 1) * dilations[2]

    dedy_l1_type = pl.TileType(shape=[1, 1, cout1_l1, hout_l1, wout_l1, cout0], dtype=dtype,
                               valid_shape=[-1, -1, -1, -1, -1, -1],
                               target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0,
                               strides=[strides[1], strides[2]])
    weight_l1_type = pl.TileType(shape=[cin1_l1 * hk_wk, cout1_l1, cout0, cin0], dtype=dtype,
                                 valid_shape=[-1, -1, -1, -1],
                                 target_memory=pl.MemorySpace.Mat,
                                 layout=pl.Layout.FRACTAL_Z_3D)  # [Cin1HkWk, Cout1, Cout0, Cin0]
    dedy_l0_type = pl.TileType(shape=[M_L0, K_L0], dtype=dtype, valid_shape=[-1, -1],
                               target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    weight_l0_type = pl.TileType(shape=[K_L0, N_L0], dtype=dtype, valid_shape=[-1, -1],
                                 target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    weight_l0_fractal_type = pl.TileType(shape=[cout0, cin0], dtype=dtype, valid_shape=[cout0, cin0],
                                         target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    dedx_l0_type = pl.TileType(shape=[M_L0, N_L0], dtype=pl.DT_FP32, valid_shape=[-1, -1],
                               target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

    # L1：dedy 窗口（另有一组按 skip 偏移了首地址的 tile）和 weight
    dedy_l1_group = pl.make_tile_group(type=dedy_l1_type, addrs=0x00000, mutex_ids=[0])
    dedy_l1_skip_group = pl.make_tile_group(type=dedy_l1_type, addrs=DEDY_L1_SKIP_ADDRS,
                                            mutex_ids=DEDY_L1_SKIP_MUTEX_IDS)
    weight_l1_group = pl.make_tile_group(type=weight_l1_type, addrs=0x20000, mutex_ids=[1])
    # L0：A、B、C 矩阵；weight_l0_fractal 与 weight_l0_group 共用同一块 L0B，按 16x16 分形逐块写入
    dedy_l0_group = pl.make_tile_group(type=dedy_l0_type, addrs=0x00000, mutex_ids=[2])
    weight_l0_group = pl.make_tile_group(type=weight_l0_type, addrs=0x00000, mutex_ids="auto", depth=1)
    weight_l0_fractal = pl.make_tile_group(
        type=weight_l0_fractal_type, addrs=0x00000, mutex_ids="auto",
        depth=(K_L0 // cout0) * (N_L0 // cin0))
    dedx_l0_group = pl.make_tile_group(type=dedx_l0_type, addrs=0x00000, mutex_ids=[4])

    with pl.section_cube():
        # batch 与 D 方向串行；每个 L1 tile 计算 dedx 上连续的 M_L1 个 H*W 位置
        for batch_offset in pl.range(batch):
            for din_offset in pl.range(din):
                for n_id in pl.range(core_id, n_num, core_num):
                    cin_offset = n_id * N_L1
                    n_l1_size = pl.min(N_L1, cin - cin_offset)
                    cin1_l1_size = (n_l1_size + cin0 - 1) // cin0
                    m_l1_offset = 0
                    while m_l1_offset < hin * win:
                        if M_L1 < win:
                            m_l1_size = pl.min(win - m_l1_offset % win, M_L1)
                        else:
                            m_l1_size = pl.min(M_L1, hin * win - m_l1_offset)
                        # 当前 L1 tile 覆盖 dedx 的第 [hin_offset, hin_offset + hin_size) 行，每行从第 win_offset 列起
                        hin_offset = m_l1_offset // win
                        hin_size = (m_l1_size + win - 1) // win
                        win_offset = m_l1_offset % win
                        win_size = pl.min(m_l1_size, win)

                        # 这些位置依赖的 dedy 窗口，H、W 方向各算一次
                        h_valid, pad_up, pad_down, hout_offset, h_skip, hout_num = expand_window(
                            hin_offset, hin_size, hk, dilations[1], strides[1], bp_pad_up, expand_hout)
                        w_valid, pad_left, pad_right, wout_offset, w_skip, wout_num = expand_window(
                            win_offset, win_size, wk, dilations[2], strides[2], bp_pad_left, expand_wout)
                        if h_valid == 0 or w_valid == 0:
                            # 不依赖任何 dedy，结果应为 0（dedx 需在外部初始化为 0）
                            m_l1_offset += m_l1_size
                            continue
                        img2col_config = pl.Img2ColConfig(
                            kernel=[hk, wk], stride=[1, 1], dilation=[dilations[1], dilations[2]],
                            padding=[pad_up, pad_down, pad_left, pad_right])

                        for n_l0_offset in pl.range(0, n_l1_size, N_L0):
                            n_l0_size = pl.min(N_L0, n_l1_size - n_l0_offset)
                            m_l0_offset = 0
                            while m_l0_offset < m_l1_size:
                                if M_L0 < win:
                                    cur_win_offset = (m_l1_offset + m_l0_offset) % win
                                    m_l0_size = pl.min(pl.min(M_L0, win - cur_win_offset), m_l1_size - m_l0_offset)
                                else:
                                    m_l0_size = pl.min(M_L0, m_l1_size - m_l0_offset)
                                dedx_l0_tile = dedx_l0_group.next()
                                pl.set_validshape(dedx_l0_tile, [m_l0_size, n_l0_size])
                                # K 方向分多次矩阵乘：第一次覆盖写，之后累加
                                is_first_k = True

                                for dk_offset in pl.range(0, dk, 1):
                                    # 正向卷积 din = dout * stride_d - pad_d + dk * dilation_d，
                                    # 因此只有落在 dedy 上的 dk 参与计算
                                    expand_dout_offset = din_offset + pads[0] - dk_offset * dilations[0]
                                    if (expand_dout_offset < 0) or (
                                            strides[0] > 1 and expand_dout_offset % strides[0] > 0) or (
                                            expand_dout_offset >= expand_dout):
                                        continue
                                    dout_offset = (expand_dout_offset // strides[0]
                                                   if strides[0] > 1 else expand_dout_offset)

                                    # K 方向按 K_L1 分批，每批覆盖 cout1_l1_size 个 Cout0 通道块
                                    for k_l1_offset in pl.range(0, k_total, K_L1):
                                        k_l1_size = pl.min(K_L1, k_total - k_l1_offset)
                                        cout_offset = k_l1_offset // hk_wk
                                        cout1_l1_size = k_l1_size // (cout0 * hk_wk)
                                        cout_l1_size = pl.min(cout1_l1_size * cout0, cout - cout_offset)

                                        dedy_l1_tile = dedy_l1_group.next()
                                        weight_l1_tile = weight_l1_group.next()
                                        pl.set_validshape(dedy_l1_tile,
                                                          [1, 1, cout1_l1_size, h_valid, w_valid, cout0])
                                        pl.set_validshape(weight_l1_tile,
                                                          [cin1_l1_size * hk_wk, cout1_l1_size, cout0, cin0])
                                        # expands走vector流水，auto_mutex按MTE2加锁管不住它，前后各加一次全流水屏障
                                        pl.system.bar_all()
                                        # 每次搬运前先把整个Tile清零
                                        pl.expands(dedy_l1_tile, 0)
                                        pl.system.bar_all()
                                        # 第一个 dedy 不在窗口起点时（h_skip 或 w_skip 非零），改用首地址偏移过的
                                        # skip tile 搬运；行间距随 tile 的 valid W 变化，valid W 为 10 的尾块 tile
                                        # 使用 DEDY_L1_SKIP_ADDRS 的后半段地址
                                        if h_skip > 0 or w_skip > 0:
                                            skip_idx = h_skip * strides[2] + w_skip
                                            if w_valid == DEDY_L1_VALID_W_TAIL:
                                                skip_idx += DEDY_L1_SKIP_NUM
                                            dedy_l1_skip_tile = dedy_l1_skip_group[skip_idx]
                                            pl.set_validshape(dedy_l1_skip_tile,
                                                              [1, 1, cout1_l1_size, h_valid, w_valid, cout0])
                                            pl.load_extent(dedy_l1_skip_tile, dedy,
                                                           [batch_offset, cout_offset, dout_offset, hout_offset,
                                                            wout_offset],
                                                           extent=[1, cout_l1_size, 1, hout_num, wout_num])
                                        else:
                                            pl.load_extent(dedy_l1_tile, dedy,
                                                           [batch_offset, cout_offset, dout_offset, hout_offset,
                                                            wout_offset],
                                                           extent=[1, cout_l1_size, 1, hout_num, wout_num])
                                        pl.load(weight_l1_tile, weight, [cout_offset, cin_offset, dk_offset, 0, 0])

                                        for k_l0_offset in pl.range(0, k_l1_size, K_L0):
                                            k_l0_size = pl.min(K_L0, k_l1_size - k_l0_offset)
                                            dedy_l0_tile = dedy_l0_group.next()
                                            weight_l0_tile = weight_l0_group.next()
                                            pl.set_validshape(dedy_l0_tile, [m_l0_size, k_l0_size])
                                            pl.set_validshape(weight_l0_tile, [k_l0_size, n_l0_size])
                                            # dedy 窗口展开为 A 矩阵 [m_l0_size, k_l0_size]
                                            pl.img2col(dedy_l0_tile, dedy_l1_tile, config=img2col_config,
                                                       pos_m=m_l0_offset, pos_k=k_l0_offset)

                                            # 按 16x16 分形把对应的 weight 转置搬入 L0B，
                                            # 作为 B 矩阵 [k_l0_size, n_l0_size]。
                                            # kb、cb 为 K、N 方向的分形序号；反向卷积需要把卷积核沿 H/W 翻转，
                                            # 因此取第 hk_wk - 1 - kb % hk_wk 行
                                            for i in pl.range((k_l0_size + cout0 - 1) // cout0):
                                                for j in pl.range((n_l0_size + cin0 - 1) // cin0):
                                                    kb = k_l0_offset // cout0 + i
                                                    cb = n_l0_offset // cin0 + j
                                                    pl.move(weight_l0_fractal[i * (N_L0 // cin0) + j], weight_l1_tile,
                                                            [(cb * hk_wk + hk_wk - 1 - kb % hk_wk) * cin0,
                                                             (kb // hk_wk) * cout0],
                                                            transpose=True)

                                            if is_first_k:
                                                pl.matmul(dedx_l0_tile, dedy_l0_tile, weight_l0_tile)
                                                is_first_k = False
                                            else:
                                                pl.matmul_acc(dedx_l0_tile, dedx_l0_tile, dedy_l0_tile, weight_l0_tile)
                                if is_first_k:
                                    # 所有 dk 都被跳过，没有发生计算，不写回；结果为 0，依赖 dedx 已初始化为 0
                                    m_l0_offset += m_l0_size
                                    continue
                                # L0C 的第 m 行对应 dedx 上 m_l1_offset + m_l0_offset + m 处的位置
                                pl.store(dedx, dedx_l0_tile,
                                         [batch_offset, cin_offset + n_l0_offset, din_offset,
                                          hin_offset + m_l0_offset // win, win_offset + m_l0_offset % win])
                                m_l0_offset += m_l0_size
                        m_l1_offset += m_l1_size


def _require_a5(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if "Ascend950" not in name:
        pytest.skip(f"Current device is {name}, not A5 (Ascend950). Skip.")


def _golden(dedy, weight):
    """用 aten 的卷积反向算出 dedx 的期望结果（CPU，float32）。"""
    golden, _, _ = torch.ops.aten.convolution_backward(
        dedy.cpu().float(), torch.zeros(DEDX_SHAPE, dtype=torch.float32), weight.cpu().float(), None,
        STRIDES, PADS, DILATIONS, False, [0, 0, 0], GROUPS, [True, False, False],
    )
    return golden


def main():
    _require_a5(ST_DEVICE)

    torch.manual_seed(0)
    dedx = torch.zeros(DEDX_SHAPE, device=ST_DEVICE, dtype=DTYPE_TORCH)
    weight = torch.ones(WEIGHT_SHAPE, device=ST_DEVICE, dtype=DTYPE_TORCH)
    dedy = torch.ones(DEDY_SHAPE, device=ST_DEVICE, dtype=DTYPE_TORCH)

    block_dim = get_platform_info().cube_core_num
    conv_backprop_input_kernel[None, block_dim](dedy, weight, dedx)
    torch.npu.synchronize()

    golden = _golden(dedy, weight)
    if torch.allclose(dedx.cpu().float(), golden, rtol=RTOL, atol=ATOL):
        print("PASS: conv3d matches golden")
    else:
        print("ERROR: result mismatch!")


if __name__ == "__main__":
    main()
