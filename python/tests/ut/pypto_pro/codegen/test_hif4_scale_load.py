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
"""An HIF4_SCALE_ND/DN Tensor loads through the pto-isa HIF4 scale path.

``pl.load`` of a ``DT_HF4_SCALE`` Tensor with the ``HIF4_SCALE_DN`` layout into a UINT8
``NN``/fractal-32 L1 Tile emits a ``pto::GlobalTensor<hif4_scale, ..., Layout::HIF4_SCALE_DN>``
and issues the HiF4 scale ``TLOAD``. The complete IR and CCE sources are compared with the
checked-in goldens, so this needs no device and no bisheng.
"""

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch


@pl.jit(auto_mutex=True)
def _hif4_scale_kernel(scale_b: pl.Tensor[[2, 64], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN]):
    scale_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[8, 64], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat, layout=pl.NN,
                         fractal=32),
        addrs=0x0, mutex_ids=[0])
    with pl.section_cube():
        pl.load(scale_l1.current(), scale_b, [0, 0])


def test_hif4_scale_load_codegen(codegen_9201):
    codegen_9201(_hif4_scale_kernel.to_kernel_def(), NpuArch.DAV_9201)
