# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime validation for UB and L1 fillpad on CCE.

Load the full physical tile before narrowing valid_shape so that padding starts
with nonzero data and the tests verify fillpad rather than load padding.
"""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


def _make_fillpad_inputs(device: str, output_shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.full((8, 8), -99, device=device, dtype=torch.int32)
    x[:5, :7] = torch.arange(35, device=device, dtype=torch.int32).reshape(5, 7)
    z = torch.empty(output_shape, device=device, dtype=torch.int32)
    z_ref = torch.zeros(output_shape, device=device, dtype=torch.int32)
    z_ref[:5, :7] = x[:5, :7]
    return x, z, z_ref


@pl.jit(auto_mutex=True)
def fillpad_normal_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    dst_type = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        pad=pl.TilePad.zero,
    )
    src_group = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst_group = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])

    with pl.section_vector():
        src = src_group.current()
        dst = dst_group.current()
        pl.load(src, x, [0, 0])
        pl.set_validshape(src, [5, 7])
        pl.fillpad(dst, src)
        pl.store(z, dst, [0, 0])


@pl.jit(auto_mutex=True)
def fillpad_l1_kernel(
    identity: pl.Tensor[[32, 32], pl.DT_FP16],
    x: pl.Tensor[[32, 32], pl.DT_FP16],
    z: pl.Tensor[[32, 32], pl.DT_FP32],
    valid_cols: pl.DT_INT32,
):
    l1_type = pl.TileType(
        shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
        layout=pl.NZ, pad=pl.TilePad.zero,
    )
    identity_group = pl.make_tile_group(type=l1_type, addrs=0x0000, mutex_ids=[0])
    data_group = pl.make_tile_group(type=l1_type, addrs=0x1000, mutex_ids=[1])
    left_group = pl.make_tile_group(
        type=pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
        addrs=0x0000, mutex_ids=[2],
    )
    right_group = pl.make_tile_group(
        type=pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right),
        addrs=0x0000, mutex_ids=[3],
    )
    acc_group = pl.make_tile_group(
        type=pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0x0000, mutex_ids=[4],
    )
    with pl.section_cube():
        identity_l1 = identity_group.current()
        data_l1 = data_group.current()
        left = left_group.current()
        right = right_group.current()
        acc = acc_group.current()
        pl.load(identity_l1, identity, [0, 0])
        pl.load(data_l1, x, [0, 0])
        pl.set_validshape(data_l1, [18, valid_cols])
        # Finish loading L1 before fillpad overwrites its padding on the same pipe.
        pl.system.bar_mte2()
        pl.fillpad(data_l1, data_l1)
        pl.set_validshape(data_l1, [32, 32])
        pl.move(left, identity_l1)
        pl.move(right, data_l1)
        pl.matmul(acc, left, right)
        pl.store(z, acc, [0, 0])


@pl.jit(auto_mutex=True)
def fillpad_inplace_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        pad=pl.TilePad.zero,
        valid_shape=[-1, -1],
    )
    dst_type = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        pad=pl.TilePad.zero,
    )
    src_group = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst_group = pl.make_tile_group(type=dst_type, addrs=0x0000, mutex_ids=[1])

    with pl.section_vector():
        src = src_group.current()
        dst = dst_group.current()
        pl.load(src, x, [0, 0])
        pl.set_validshape(src, [5, 7])
        pl.fillpad(dst, src, mode=pl.FillPadMode.INPLACE)
        pl.store(z, dst, [0, 0])


@pl.jit(auto_mutex=True)
def fillpad_expand_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 16], pl.DT_INT32],
):
    src_type = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    dst_type = pl.TileType(
        shape=[8, 16],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        pad=pl.TilePad.zero,
    )
    src_group = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst_group = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])

    with pl.section_vector():
        src = src_group.current()
        dst = dst_group.current()
        pl.load(src, x, [0, 0])
        pl.set_validshape(src, [5, 7])
        pl.fillpad(dst, src, mode=pl.FillPadMode.EXPAND)
        pl.store(z, dst, [0, 0])


_UB_CASES = (
    (fillpad_normal_kernel, (8, 8)),
    (fillpad_inplace_kernel, (8, 8)),
    (fillpad_expand_kernel, (8, 16)),
)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("kernel,output_shape", _UB_CASES, ids=["normal", "inplace", "expand"])
def test_fillpad_ub(kernel, output_shape):
    torch.npu.set_device(ST_DEVICE)
    x, z, z_ref = _make_fillpad_inputs(ST_DEVICE, output_shape)

    kernel[None, 1](x, z)
    torch.npu.synchronize()

    torch.testing.assert_close(z, z_ref)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("valid_cols", [10, 16])
def test_fillpad_l1(valid_cols):
    torch.npu.set_device(ST_DEVICE)
    identity = torch.eye(32, device=ST_DEVICE, dtype=torch.float16)
    x = torch.full((32, 32), -99, device=ST_DEVICE, dtype=torch.float16)
    x[:18, :valid_cols] = torch.arange(
        1, 18 * valid_cols + 1, device=ST_DEVICE, dtype=torch.float16,
    ).reshape(18, valid_cols)
    z = torch.empty((32, 32), device=ST_DEVICE, dtype=torch.float32)

    fillpad_l1_kernel[None, 1](identity, x, z, valid_cols)
    torch.npu.synchronize()

    expected = torch.zeros((32, 32), dtype=torch.float32)
    expected[:18, :valid_cols] = x.cpu()[:18, :valid_cols].float()
    checked = torch.ones((32, 32), dtype=torch.bool)
    aligned_cols = ((valid_cols + 15) // 16) * 16
    # The padding inside the final partial C0 block of valid rows is not guaranteed to be cleared.
    checked[:18, valid_cols:aligned_cols] = False
    torch.testing.assert_close(z.cpu()[checked], expected[checked], rtol=0, atol=0)


if __name__ == "__main__":
    for kernel, output_shape in _UB_CASES:
        test_fillpad_ub(kernel, output_shape)
    for valid_cols in (10, 16):
        test_fillpad_l1(valid_cols)
