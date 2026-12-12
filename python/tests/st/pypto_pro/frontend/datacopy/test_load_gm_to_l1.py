# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 regression for ND and DN panels loaded from GM to L1."""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
PANELS = 16
ROWS = 384
COLS = 128
PANEL_BYTES = ROWS * COLS
NZ_BLOCK_COLS = 32


def _make_kernel(use_tile_offsets, is_dn, dtype_name, src_shape, panel_shape, panel_col):
    operation = "load_tile" if use_tile_offsets else "load"
    layout_name = "dn" if is_dn else "nd"
    name = f"{operation}_{dtype_name}_{layout_name}_to_l1"
    dtype = getattr(pl, f"DT_{dtype_name.upper().replace('FLOAT', 'FP')}")
    # Each contiguous GM row becomes a contiguous L1 column for the DN copy.
    tile_shape = panel_shape[::-1] if is_dn else panel_shape
    layout = pl.DN if is_dn else pl.ND
    order = [1, 0] if is_dn else [0, 1]
    panel_rows, panel_cols = panel_shape
    col_offset = panel_col * panel_cols

    @pl.jit(arch="3510", auto_mutex=False, name=name)
    def kernel(
        src: pl.Tensor[src_shape, dtype],
        identity: pl.Tensor[[COLS, COLS], pl.DT_INT8],
        out: pl.Tensor[[ROWS, COLS], pl.DT_INT32, pl.Output],
        panel: pl.DT_INT64,
    ):
        with pl.section_cube():
            panel_l1 = pl.make_tile(
                pl.TileType(
                    shape=tile_shape, dtype=dtype, target_memory=pl.MemorySpace.Mat, layout=layout,
                ),
                addr=0,
            )
            identity_l1 = pl.make_tile(
                pl.TileType(shape=[COLS, COLS], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                addr=PANEL_BYTES,
            )
            left = pl.make_tile(
                pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Left), addr=0,
            )
            right = pl.make_tile(
                pl.TileType(shape=[COLS, COLS], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Right), addr=0,
            )
            acc = pl.make_tile(
                pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Acc), addr=0,
            )

            if use_tile_offsets:
                pl.load_tile(
                    panel_l1, src, [panel, panel_col],
                    order=order, l2_cache_mode=pl.TLoadL2Hint.NormalPersistent,
                )
            else:
                pl.load(
                    panel_l1, src, [panel * panel_rows, col_offset],
                    order=order, l2_cache_mode=pl.TLoadL2Hint.NormalPersistent,
                )
            pl.load(identity_l1, identity, [0, 0])
            pl.system.bar_all()

            # Use an NZ view of the same bytes and multiply by INT8 identity to read the L1 panel back.
            panel_nz = pl.reinterpret(panel_l1, shape=[ROWS, COLS], dtype=pl.DT_INT8, layout=pl.NZ)
            pl.move(left, panel_nz)
            pl.move(right, identity_l1)
            pl.system.bar_all()
            pl.matmul(acc, left, right)
            pl.system.bar_all()
            pl.store(out, acc, [0, 0])

    return kernel


@pytest.mark.soc("950")
@pytest.mark.parametrize("is_dn", [False, True], ids=["nd", "dn"])
@pytest.mark.parametrize("use_tile_offsets", [False, True], ids=["load", "load_tile"])
@pytest.mark.parametrize("dtype_name", ["uint8", "int8", "float16", "float32", "int64"])
def test_load_gm_to_l1(use_tile_offsets, is_dn, dtype_name):
    torch.npu.set_device(ST_DEVICE)
    torch_dtype = getattr(torch, dtype_name)
    element_size = torch.empty((), dtype=torch_dtype).element_size()
    # Keep the panel's byte size fixed so the same INT8 NZ readback works for every dtype.
    if is_dn:
        panel_shape = [COLS, ROWS // element_size]
    elif element_size == 1:
        panel_shape = [1, PANEL_BYTES]
    else:
        panel_shape = [ROWS, COLS // element_size]

    panel_rows, panel_cols = panel_shape
    # Wider dtypes copy the second column block, so the GM row stride exceeds the burst length.
    panel_col = int(element_size > 1)
    src_shape = [PANELS * panel_rows, (panel_col + 1) * panel_cols]
    generator = torch.Generator().manual_seed(4137)
    if torch_dtype.is_floating_point:
        src = torch.rand(src_shape, generator=generator).to(torch_dtype)
    else:
        src = torch.randint(
            0, 256, (src_shape[0], src_shape[1] * element_size), dtype=torch.uint8, generator=generator,
        ).view(torch_dtype)

    identity = torch.eye(COLS, dtype=torch.int8).to(ST_DEVICE)
    out = torch.full((ROWS, COLS), -129, dtype=torch.int32, device=ST_DEVICE)
    panel = 3

    kernel = _make_kernel(use_tile_offsets, is_dn, dtype_name, src_shape, panel_shape, panel_col)
    kernel[None, 1](src.to(ST_DEVICE), identity, out, panel)
    torch.npu.synchronize()

    src_panel = src[panel * panel_rows:(panel + 1) * panel_rows, panel_col * panel_cols:(panel_col + 1) * panel_cols]
    # An INT8 NZ panel stores 32 contiguous columns of each row before the next column block.
    expected = src_panel.contiguous().view(torch.int8).reshape(COLS // NZ_BLOCK_COLS, ROWS, NZ_BLOCK_COLS)
    expected = expected.permute(1, 0, 2).reshape(ROWS, COLS).to(torch.int32)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
