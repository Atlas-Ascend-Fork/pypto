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
"""OPC (offline/AOT) codegen must emit the same strided L1->L0 helper as JIT.

The offline path shares _parse_ir/_codegen with JIT, so a tuple move has to
produce one __pypto_strided_l1l0a call there too, and a kernel that never uses
the tuple form must stay free of the helper.
"""

from pathlib import Path
import textwrap

from pypto_pro.runtime.opc.pypto_compile import _codegen_variants, _load_kernel
from pypto_pro.runtime.platform import NpuArch

_HEADER = """\
from dataclasses import dataclass
import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField


class Keys:
    operation = TilingKeyField(bits=1, values=[0])


@dataclass
class Tiling:
    count: int

"""

_TUPLE_MOVE = _HEADER + """\
@pl.jit(auto_mutex=False, tiling_key=Keys)
def probe(x: pl.Tensor[[64, 64], pl.DT_FP16], tiling: Tiling):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    d0 = pl.make_tile(lt, addr=0)
    d1 = pl.make_tile(lt, addr=2560)
    d2 = pl.make_tile(lt, addr=5120)
    d3 = pl.make_tile(lt, addr=7680)
    s0 = pl.make_tile(mt, addr=0)
    s1 = pl.make_tile(mt, addr=2560)
    s2 = pl.make_tile(mt, addr=5120)
    s3 = pl.make_tile(mt, addr=7680)
    with pl.section_cube():
        pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))
"""

_SINGLE_MOVE = _HEADER + """\
@pl.jit(auto_mutex=False, tiling_key=Keys)
def probe(x: pl.Tensor[[64, 64], pl.DT_FP16], tiling: Tiling):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    d0 = pl.make_tile(lt, addr=0)
    s0 = pl.make_tile(mt, addr=0)
    with pl.section_cube():
        pl.move(d0, s0)
"""


def _opc_kernel_cpp(tmp_path: Path, source_text: str) -> str:
    source = tmp_path / "probe.py"
    source.write_text(textwrap.dedent(source_text), encoding="utf-8")
    kernel = _load_kernel(str(source))
    output = tmp_path / "out"
    output.mkdir()
    results = _codegen_variants(kernel, str(source), NpuArch.DAV_3510, None, ["0"], str(output), "probe")
    assert len(results) == 1
    return Path(results[0].build_dir, "kernel.cpp").read_text(encoding="utf-8")


def test_opc_codegen_emits_strided_call_for_tuple_move(tmp_path):
    cpp = _opc_kernel_cpp(tmp_path, _TUPLE_MOVE)
    assert cpp.count("__pypto_strided_l1l0a<decltype(") == 1  # one call; helper definition uses no decltype
    assert ", 1, 4, 5, 5);" in cpp  # m_step=1, count=4, src/dst stride=5 x 512B
    assert "#include <pypto_datamove.h>" in cpp  # helper body lives in the shared header
    assert "__pypto_strided_l1l0b<decltype(" not in cpp
    assert "TEXTRACT<" not in cpp


def test_opc_codegen_stays_free_of_the_helper_for_single_moves(tmp_path):
    cpp = _opc_kernel_cpp(tmp_path, _SINGLE_MOVE)
    assert "__pypto_strided_l1l0" not in cpp
    assert "TEXTRACT<" not in cpp
