# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""9201 native INT16-to-INT4 Cast and unchanged A5 lowering; no device launch."""

from pypto_pro._errors import PyptoProError
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import NpuArch


@pl.vector_function
def _zeroing_casts(out):
    p = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_INT16)
    all_p = vf.create_mask(dtype=pl.DT_UINT8)
    src = vf.load_align(out, dtype=pl.DT_INT16)
    a = vf.astype(src, p, dtype=pl.DT_INT4)
    raw = vf.bit_cast(a, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    b = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.ON)
    raw = vf.bit_cast(b, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    c = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.TWO, saturate=pl.SaturateMode.OFF,
                  round_mode=pl.VFRoundMode.CAST_RINT)
    raw = vf.bit_cast(c, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    d = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.THREE, saturate=pl.SaturateMode.ON)
    raw = vf.bit_cast(d, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)


@pl.vector_function
def _merging_casts(out):
    p = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_INT16)
    all_p = vf.create_mask(dtype=pl.DT_UINT8)
    src = vf.load_align(out, dtype=pl.DT_INT16)
    old_raw = vf.load_align(out, dtype=pl.DT_UINT8)
    old = vf.bit_cast(old_raw, dtype=pl.DT_INT4)
    a = vf.astype(src, p, dtype=pl.DT_INT4, dst=old, mode=pl.MergeMode.MERGING)
    raw = vf.bit_cast(a, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    b = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.ONE,
                  saturate=pl.SaturateMode.ON, mode=pl.MergeMode.MERGING, dst=old)
    raw = vf.bit_cast(b, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    c = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.TWO,
                  mode=pl.MergeMode.ZEROING)
    raw = vf.bit_cast(c, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)
    d = vf.astype(src, p, dtype=pl.DT_INT4, layout=pl.CastLayout.THREE,
                  saturate=pl.SaturateMode.ON, dst=old, mode=pl.MergeMode.MERGING)
    raw = vf.bit_cast(d, dtype=pl.DT_UINT8)
    vf.store_align(out, raw, all_p)


def _compile(body, arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[pl.DT_INT16]):
        tt = pl.TileType(shape=[1, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tt, addr=0)
        with pl.section_vector():
            body(dst)

    return capture_codegen_targets(kernel.to_kernel_def(), arch, "")[1].content


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["a5", "a6"])
def test_s16_to_s4_zeroing(arch, monkeypatch):
    cpp = _compile(_zeroing_casts, arch, monkeypatch)
    calls = [line.strip() for line in cpp.splitlines() if line.strip().startswith("vcvt(")]
    assert len(calls) == 4
    for part, call in enumerate(calls):
        assert f"PART_P{part}" in call and "MODE_ZEROING" in call
    assert "vcvt_f162s4(" not in cpp
    assert "vcvt_s162s4(" not in cpp
    assert all("ROUND_" not in call for call in calls)


def test_a6_s16_to_s4_merging(monkeypatch):
    cpp = _compile(_merging_casts, NpuArch.DAV_9201, monkeypatch)
    calls = [line.strip() for line in cpp.splitlines() if line.strip().startswith("vcvt(")]
    assert len(calls) == 4
    for call, part, mode in zip(calls, ("P0", "P1", "P2", "P3"),
                                ("MERGING", "MERGING", "ZEROING", "MERGING")):
        assert f"PART_{part}" in call and f"MODE_{mode}" in call
        assert "ROUND_" not in call
    assert "vcvt_f162s4(" not in cpp


def test_a5_s16_to_s4_merging_rejected(monkeypatch):
    with pytest.raises((RuntimeError, PyptoProError), match="A6|9201"):
        _compile(_merging_casts, NpuArch.DAV_3510, monkeypatch)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["a5", "a6"])
def test_s16_to_s4_non_default_rounding_rejected(arch, monkeypatch):
    @pl.vector_function
    def body(out):
        p = vf.create_mask(dtype=pl.DT_INT16)
        src = vf.load_align(out, dtype=pl.DT_INT16)
        result = vf.astype(src, p, dtype=pl.DT_INT4, round_mode=pl.VFRoundMode.CAST_TRUNC)
        vf.store_align(out, result, p)

    with pytest.raises((RuntimeError, PyptoProError), match="round_mode|CAST_RINT"):
        _compile(body, arch, monkeypatch)
