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
"""PyPTO Pro hello world example: elementwise ``out = x + y``.

Tiles dynamic ``[rows, cols]`` with fixed ``[TILE_ROWS, TILE_COLS]`` Vec tiles
and narrows each tile with ``set_validshape`` for partial tails.
"""

import argparse
import os
import sys

# Older interpreters or CANN packages without pypto_pro should skip cleanly.
if sys.version_info < (3, 10):
    print(
        f"SKIP: {os.path.basename(__file__)} requires Python 3.10+ (pypto_pro); "
        f"current interpreter is {sys.version.split()[0]}"
    )
    raise SystemExit(0)

try:
    import pypto_pro.language as pl
except ImportError as exc:
    print(f"SKIP: pypto_pro is not available in this environment ({exc})")
    raise SystemExit(0)

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)


# --- Constants -----------------------------
SHAPE = (64, 64)
# One compiled kernel serves all shapes.
TEST_SHAPES = (
    SHAPE,  # 64 x 64 baseline
    (65, 100),  # partial row/col tiles
    (7, 15),  # smaller than one tile on both axes
)

TILE_ROWS = 16
TILE_COLS = 64
SLOT_BYTES = TILE_ROWS * TILE_COLS * 4
VA_X = 0x0000
VA_Y = VA_X + SLOT_BYTES
VA_OUT = VA_Y + SLOT_BYTES
BLOCK_DIM = 1

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")


@pl.jit(auto_mutex=True)
def add_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Elementwise add on dynamic [rows, cols].

    Fixed [TILE_ROWS, TILE_COLS] tiles are narrowed with set_validshape for tails.
    """
    tile_type = pl.TileType(
        shape=[TILE_ROWS, TILE_COLS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    x_group = pl.make_tile_group(type=tile_type, addrs=VA_X, mutex_ids=[0])
    y_group = pl.make_tile_group(type=tile_type, addrs=VA_Y, mutex_ids=[1])
    out_group = pl.make_tile_group(type=tile_type, addrs=VA_OUT, mutex_ids=[2])

    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            for col in pl.range(0, cols, TILE_COLS):
                valid_cols = pl.min(TILE_COLS, cols - col)
                tile_x = x_group.next()
                tile_y = y_group.next()
                tile_out = out_group.next()

                pl.set_validshape(tile_x, [valid_rows, valid_cols])
                pl.set_validshape(tile_y, [valid_rows, valid_cols])
                pl.set_validshape(tile_out, [valid_rows, valid_cols])
                pl.load(tile_x, x, [row, col])
                pl.load(tile_y, y, [row, col])
                pl.add(tile_out, tile_x, tile_y)
                pl.store(out, tile_out, [row, col])


def get_device_id() -> int:
    """Read and validate TILE_FWK_DEVICE_ID (defaults to 0)."""
    raw = os.environ.get("TILE_FWK_DEVICE_ID", "0")
    try:
        return int(raw)
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {raw}")
        raise SystemExit(1)


def unsupported_device_reason(device_id: int) -> str | None:
    """Return why PyPTO Pro cannot run on this device, or None when supported."""
    device_count = torch_npu.npu.device_count()
    if device_count == 0:
        return "no NPU device available"
    if not 0 <= device_id < device_count:
        raise SystemExit(
            f"ERROR: TILE_FWK_DEVICE_ID={device_id} is out of range (device_count={device_count})"
        )
    name = torch_npu.npu.get_device_name(device_id)
    if not any(soc in name for soc in SUPPORTED_DEVICES):
        return f"PyPTO Pro requires an {'/'.join(SUPPORTED_DEVICES)} series device, got {name!r}"
    return None


def test_add(device_id: int | None = None) -> None:
    """Test add_kernel on TEST_SHAPES against eager x + y."""
    if device_id is None:
        device_id = torch_npu.npu.current_device()
    else:
        torch_npu.npu.set_device(device_id)

    torch.manual_seed(0)
    device = f"npu:{device_id}"
    for shape in TEST_SHAPES:
        x = torch.randn(shape, dtype=torch.float, device=device)
        y = torch.randn(shape, dtype=torch.float, device=device)
        # NaN sentinel catches unwritten tail elements in the compare below.
        out = torch.full(shape, float("nan"), dtype=torch.float, device=device)

        add_kernel[None, BLOCK_DIM](x, y, out)
        torch_npu.npu.synchronize()

        golden = x.cpu() + y.cpu()
        torch.testing.assert_close(out.cpu(), golden, atol=1e-3, rtol=1e-3)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output shape: {tuple(out.shape)}")

    print("PASS: PyPTO Pro hello world add_kernel completed successfully")


def main():
    parser = argparse.ArgumentParser(description="PyPTO Pro add kernel")
    parser.add_argument(
        "-m",
        "--run_mode",
        choices=["npu", "sim"],
        default="npu",
        help="Execution mode (default: npu; PyPTO Pro kernels only run on NPU)",
    )
    args = parser.parse_args()

    if args.run_mode == "sim":
        print("SKIP: PyPTO Pro kernels do not support simulation mode; run with --run_mode npu on an NPU")
        return

    device_id = get_device_id()
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return

    test_add(device_id)


if __name__ == "__main__":
    main()
