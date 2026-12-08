# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Native CANN binary dumps selected through ASCEND_DUMP_PATH."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import pypto_pro.language as pl
import pytest
import torch

pytestmark = pytest.mark.skip_jit_discovery(reason="Runs native CANN dump in a subprocess")


@pl.jit(auto_mutex=True)
def dump_file_kernel(
    inp: pl.Tensor[[1, 8], pl.DT_INT32], other: pl.Tensor[[1, 8], pl.DT_INT32],
    out: pl.Tensor[[1, 8], pl.DT_INT32],
):
    tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    tiles = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
    with pl.section_vector():
        tile = tiles.current()
        pl.load(tile, other, [0, 0])
        if pl.get_subblock_idx() == 0:
            pl.printf("PYPTO_FILE_PRINTF_MARKER value=%d\n", 42)
            pl.dump_data(inp, flag="file_tensor")
            pl.dump_data(tile, flag="file_tile")
            pl.store(out, tile, [0, 0])


@pl.jit()
def printf_file_kernel(out: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        if pl.get_subblock_idx() == 0:
            pl.printf("PYPTO_FILE_PRINTF_MARKER value=%d\n", 42)
            out[0, 0] = 42


def _run_dump_kernel(printf_only=False):
    importlib.import_module("torch_npu")
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    try:
        inp = torch.arange(314150, 314158, dtype=torch.int32, device="npu").reshape(1, 8)
        other = torch.arange(271820, 271828, dtype=torch.int32, device="npu").reshape(1, 8)
        out = torch.zeros_like(inp)
        if printf_only:
            printf_file_kernel[1](out)
        else:
            dump_file_kernel[1](inp, other, out)
    finally:
        torch.npu.synchronize()
    if printf_only:
        assert out[0, 0].item() == 42
    else:
        torch.testing.assert_close(out, other)


@pytest.mark.soc("950")
@pytest.mark.parametrize("with_work_path", [False, True])
def test_jit_dump_records_reach_requested_file(monkeypatch, tmp_path, with_work_path):
    monkeypatch.delenv("ASCEND_DUMP_PATH", raising=False)
    monkeypatch.delenv("ASCEND_WORK_PATH", raising=False)
    if with_work_path:
        monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path / "work"))
    _run_and_check_dump(tmp_path / "dump")


def _run_and_check_dump(directory, printf_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    previous = {path: (path.stat().st_size, path.stat().st_mtime_ns)
                for path in directory.rglob("asc_kernel_data_*.bin")}
    environment = dict(os.environ, ASCEND_DUMP_PATH=str(directory))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--printf-worker" if printf_only else "--worker"],
        capture_output=True, text=True, timeout=900, env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = [path for path in directory.rglob("asc_kernel_data_*.bin")
             if path.stat().st_size > 0
             and previous.get(path) != (path.stat().st_size, path.stat().st_mtime_ns)]
    assert files, (
        f"No new CANN dump data was generated in {directory}.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.soc("950")
def test_jit_printf_without_tensor_dump_is_saved(tmp_path):
    _run_and_check_dump(tmp_path / "printf", printf_only=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--worker", "--printf-worker"):
        _run_dump_kernel(printf_only=sys.argv[1] == "--printf-worker")
    else:
        path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ASCEND_DUMP_PATH")
        if not path:
            raise SystemExit("Set ASCEND_DUMP_PATH before running this script")
        directory = Path(path).resolve()
        _run_and_check_dump(directory)
        print(f"CANN binary dump validation passed: {directory}")
