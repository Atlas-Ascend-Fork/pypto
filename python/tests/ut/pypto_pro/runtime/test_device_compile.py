#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Round-trip a Pro factory through the same compile snippet that GE imports."""

import importlib.util
import json
import os
from pathlib import Path

from pypto_pro._errors import InvalidArgument, InvalidType, NotSupported
import pypto_pro.language as pl
import pypto_pro.runtime.device_compile as device_compile
import pytest
import torch

from pypto.extensions.torch_custom_op_litenpu.common.kernel_snippet import build_kernel_compile_snippet


def make_double(shapes, dtypes, soc_version):
    @pl.jit(arch="3510")
    def double_value(
        x: pl.Tensor[[pl.DYNAMIC, 16], pl.DT_FP16], y: pl.Tensor[[pl.DYNAMIC, 16], pl.DT_FP16, pl.Output],
    ):
        with pl.section_vector():
            tile = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
            a = pl.make_tile_group(type=tile, addrs=0, mutex_ids=[0], depth=1)
            b = pl.make_tile_group(type=tile, addrs=512, mutex_ids=[1], depth=1)
            for row in pl.range(0, x.shape[0], 16):
                pl.load(a[0], x, [row, 0])
                pl.add(b[0], a[0], a[0])
                pl.store(y, b[0], [row, 0])
    return device_compile.DeviceKernel(double_value, soc_version, len(shapes), block_dim=1)


def infer_shape(x: torch.Size) -> torch.Size:
    return x


def infer_dtype(x: torch.dtype) -> torch.dtype:
    return x


def load_snippet(tmp_path):
    snippet = build_kernel_compile_snippet(create_kernel_func=make_double, infer_shape_func=infer_shape,
                                          infer_dtype_func=infer_dtype, n_inputs=1, factory_signature="lists")
    path = tmp_path / "custom_op.py"
    path.write_text(snippet)
    spec = importlib.util.spec_from_file_location("pro_double", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compile_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    module = load_snippet(tmp_path)
    with pytest.raises(NotSupported, match="target"):
        module.__pypto_compile([[16, 16]], ["float16"], {}, "unavailable")
    with pytest.raises(InvalidArgument, match="shape and dtype"):
        module.__pypto_compile([[16, 16]], ["float32"], {}, "Ascend950PR_9579")
    with pytest.raises(InvalidType, match="axis 1 mismatch"):
        module.__pypto_compile([[16, 8]], ["float16"], {}, "Ascend950PR_9579")


@pytest.mark.skipif(not os.getenv("PYPTO_TEST_DEVICE_COMPILE"), reason="requires a CANN device compiler")
def test_compiled_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    module = load_snippet(tmp_path)
    path = Path(module.__pypto_compile([[16, 16]], ["float16"], {}, "Ascend950PR_9579"))
    assert path.read_bytes()[:4] == b"\x7fELF"
    assert json.loads(path.with_suffix(".json").read_text()) == {
        "kernelBin": path.name, "kernelName": "double_value", "blockDim": 1,
    }
