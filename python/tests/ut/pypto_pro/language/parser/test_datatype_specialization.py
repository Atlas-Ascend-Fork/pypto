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
import json
from pathlib import Path

from pypto_pro._errors import InvalidType
import pypto_pro.language as pl
from pypto_pro.runtime.jit import _codegen, _parse_ir, _validate_datatype_key
from pypto_pro.runtime.kernel import parse_target_program
from pypto_pro.runtime.tilingkey import TilingKeyField
import pytest

from pypto.pypto_impl import NpuArch, ir


def _parse_launch_key(kernel, key):
    return getattr(kernel, "_parse_launch_key")(key)


def test_datatype_launch_without_tilingkey_uses_third_bracket_item():
    @pl.jit(datatype={"x": "x_dtype"})
    def kernel(x: pl.Ptr[pl.DT_UINT8]):
        if x_dtype == pl.DT_FP16:  # noqa: F821
            tmp: pl.DT_INT64 = 1  # noqa: F841
        else:
            tmp: pl.DT_INT64 = 2  # noqa: F841
        return

    stream, block_dim, tiling_key, dtype_key = _parse_launch_key(kernel, (None, 1, {"x": pl.DT_FP16}))

    assert stream is None
    assert block_dim == 1
    assert tiling_key is None
    assert dtype_key == {"x": pl.DT_FP16}
    parse_target_program(kernel, ir.SectionKind.Vector, datatype_consts={"x_dtype": pl.DT_FP16})


def test_datatype_launch_with_tilingkey_requires_fourth_bracket_item():
    class TK:
        Mode = TilingKeyField(bits=1, values=[0, 1])

    @pl.jit(tiling_key=TK, datatype={"x": "x_dtype"})
    def kernel(x: pl.Ptr[pl.DT_UINT8]):
        if x_dtype == pl.DT_FP16:  # noqa: F821
            tmp: pl.DT_INT64 = Mode  # noqa: F821, F841
        else:
            tmp: pl.DT_INT64 = 0  # noqa: F841
        return

    with pytest.raises(ValueError, match="tilingkey, datatype"):
        _parse_launch_key(kernel, (None, 1, {"Mode": 0}))

    _, _, tiling_key, dtype_key = _parse_launch_key(
        kernel,
        (None, 1, {"Mode": 0}, {"x": pl.DT_BF16})
    )
    assert tiling_key == {"Mode": 0}
    assert dtype_key == {"x": pl.DT_BF16}


def test_datatype_shared_variable_requires_matching_dtypes():
    @pl.jit(datatype={"x": "io_dtype", "y": "io_dtype"})
    def kernel(x: pl.Ptr[pl.DT_UINT8], y: pl.Ptr[pl.DT_UINT8]):
        if io_dtype == pl.DT_FP16:  # noqa: F821
            tmp: pl.DT_INT64 = 1  # noqa: F841
        else:
            tmp: pl.DT_INT64 = 2  # noqa: F841
        return

    with pytest.raises(InvalidType, match="disagree"):
        _validate_datatype_key(
            kernel.datatype_schema,
            {"x": pl.DT_FP16, "y": pl.DT_BF16},
        )


def test_parse_ir_prepares_specialized_build_dir(tmp_path, monkeypatch):
    class TK:
        Mode = TilingKeyField(bits=1, values=[2, 4])

    @pl.jit(tiling_key=TK, datatype={"x": "x_dtype"})
    def kernel(x: pl.Ptr[pl.DT_UINT8]):
        with pl.section_vector():
            if x_dtype == pl.DT_FP16:  # noqa: F821
                tmp: pl.DT_INT64 = Mode  # noqa: F821, F841

    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    key = {"Mode": 4}
    spec = kernel._resolve_spec_identity(key, {"x": pl.DT_FP16})
    assert spec.concrete_key == {"Mode": 4}
    assert spec.tilingkey_packed == 1
    prepared = _parse_ir(kernel, NpuArch.DAV_3510, spec.concrete_key, datatype_consts=spec.dtype_consts)

    assert set(prepared.programs) == {ir.SectionKind.Vector}
    build_dir = Path(prepared.build_dir)
    assert build_dir.is_dir() and tmp_path in build_dir.parents
    assert build_dir.name == "tk_1"
    assert build_dir.parent.name == f"dt_{spec.dtype_hash}"
    fp16 = {"name": str(pl.DT_FP16)}
    assert json.loads((build_dir.parent / "datatype.json").read_text(encoding="utf-8")) == {
        "params": {"x": {"variable": "x_dtype", "dtype": fp16}},
        "constants": {"x_dtype": fp16},
    }
    assert not (build_dir / "kernel.cpp").exists()

    result = _codegen(prepared)
    assert result.build_dir == prepared.build_dir
    assert (build_dir / "kernel.cpp").is_file()
