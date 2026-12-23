# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""9201 low-precision VF contracts and IR/CCE snapshots; no device launch."""

from pathlib import Path

from pypto_pro._errors import PyptoProError
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump, capture_codegen_targets

from pypto.pypto_impl import NpuArch, ir


def _compile(body, arch, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[pl.DT_FP32]):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tt, addr=0)
        with pl.section_vector():
            body(dst)

    return capture_codegen_targets(kernel, arch, "")[1].content


@pl.vector_function
def _e6m2_control_flow(out, n):
    p = vf.create_mask(dtype=pl.DT_BF16)
    src = vf.load_align(out, dtype=pl.DT_BF16)
    x = vf.astype(src, p, dtype=pl.DT_FP8E6M2)
    for i in pl.range(n):
        b = vf.astype_reciprocal(x, p, dtype=pl.DT_BF16)
        x = vf.astype(b, p, dtype=pl.DT_FP8E6M2)
    if n > 0:
        raw = vf.bit_cast(x, dtype=pl.DT_UINT8)
        x = vf.bit_cast(raw, dtype=pl.DT_FP8E6M2)
    else:
        x = vf.astype(src, p, dtype=pl.DT_FP8E6M2)
    result = vf.astype(x, p, dtype=pl.DT_BF16)
    vf.store_align(out, result, p)


def test_e6m2_control_flow_carriers(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(NpuArch.DAV_9201))

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[pl.DT_BF16], n: pl.DT_INT32):
        tt = pl.TileType(shape=[1, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tt, addr=0)
        with pl.section_vector():
            _e6m2_control_flow(dst, n)

    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched

    cpp = capture_codegen_targets(kernel, NpuArch.DAV_9201, "")[1].content
    golden = Path(__file__).with_suffix("") / "e6m2_control_flow.pypto"
    assert_ir_matches_dump(program, golden)
    assert_ir_matches_dump(cpp, golden.with_suffix(".pypto.cce"))
    assert "vector_f8e6m2" in cpp
    for instruction in ("vcvt_bf162e6m2(", "vcvt_rcpe6m22bf16(", "vcvt_e6m22bf16("):
        assert instruction in cpp


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["zero", "one"])
def test_a6_low_precision_casts(layout, monkeypatch):
    @pl.vector_function
    def casts(out):
        m = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_BF16)
        h = vf.full(2.0, dtype=pl.DT_FP16)
        b = vf.astype(h, m, dtype=pl.DT_BF16)
        e4h = vf.astype(h, m, dtype=pl.DT_FP8E4M3FN, layout=layout)
        e5h = vf.astype(h, m, dtype=pl.DT_FP8E5M2, layout=layout)
        e4b = vf.astype(b, m, dtype=pl.DT_FP8E4M3FN, layout=layout)
        e5b = vf.astype(b, m, dtype=pl.DT_FP8E5M2, layout=layout)
        vf.store_align(out, e4h, m)
        vf.store_align(out, e5h, m)
        vf.store_align(out, e4b, m)
        vf.store_align(out, e5b, m)
        e4h = vf.astype(h, m, dtype=pl.DT_FP8E4M3FN, layout=layout, dst=e4h, mode=pl.MergeMode.MERGING)
        e5h = vf.astype(h, m, dtype=pl.DT_FP8E5M2, layout=layout, dst=e5h, mode=pl.MergeMode.MERGING)
        e4b = vf.astype(b, m, dtype=pl.DT_FP8E4M3FN, layout=layout, dst=e4b, mode=pl.MergeMode.MERGING)
        e5b = vf.astype(b, m, dtype=pl.DT_FP8E5M2, layout=layout, dst=e5b, mode=pl.MergeMode.MERGING)
        vf.store_align(out, e4h, m)
        vf.store_align(out, e5h, m)
        vf.store_align(out, e4b, m)
        vf.store_align(out, e5b, m)
        e8 = vf.astype(b, m, dtype=pl.DT_FP8E8M0, layout=layout, round_mode=pl.VFRoundMode.CAST_CEIL)
        e8z = vf.astype(b, m, dtype=pl.DT_FP8E8M0, layout=layout, round_mode=pl.VFRoundMode.CAST_TRUNC,
                        saturate=pl.SaturateMode.ON)
        b8 = vf.astype(e8, m, dtype=pl.DT_BF16, layout=layout)
        vf.store_align(out, e8z, m)
        vf.store_align(out, b8, m)
        e6 = vf.astype(b, m, dtype=pl.DT_FP8E6M2, layout=layout)
        vf.store_align(out, e6, m)
        raw = vf.bit_cast(e6, dtype=pl.DT_UINT8)
        vf.store_align(out, raw, m)
        raw = vf.load_align(out, dtype=pl.DT_UINT8)
        e6 = vf.bit_cast(raw, dtype=pl.DT_FP8E6M2)
        b6 = vf.astype(e6, m, dtype=pl.DT_BF16, layout=layout)
        r6 = vf.astype_reciprocal(e6, m, dtype=pl.DT_BF16, layout=layout)
        vf.store_align(out, b6, m)
        vf.store_align(out, r6, m)

    cpp = _compile(casts, NpuArch.DAV_9201, monkeypatch)
    part = "PART_EVEN" if layout == pl.CastLayout.ZERO else "PART_ODD"
    for name in ("vcvt_bf162e8m0", "vcvt_e8m02bf16", "vcvt_bf162e6m2", "vcvt_e6m22bf16", "vcvt_rcpe6m22bf16"):
        assert any(line.strip().startswith(name + "(") and part in line for line in cpp.splitlines())
    assert cpp.count("MODE_MERGING") == 4
    assert "ROUND_C" in cpp and "ROUND_Z" in cpp


@pl.vector_function
def _round_odd(out):
    m = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_FP32)
    f = vf.full(1.0, dtype=pl.DT_FP32)
    b = vf.astype(f, m, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_ODD)
    b = vf.astype(f, m, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_ODD, dst=b, mode=pl.MergeMode.MERGING)
    vf.store_align(out, b, m)


@pl.vector_function
def _half_exp(out):
    m = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_FP16)
    a = vf.full(2.0, dtype=pl.DT_FP16)
    b = vf.full(1.0, dtype=pl.DT_FP16)
    r = vf.exp_sub(a, b, m)
    vf.store_align(out, r, m)
    r = vf.exp_sub(a, b, m, dtype=pl.DT_FP16, layout=pl.CastLayout.ONE)
    vf.store_align(out, r, m)
    f = vf.exp_sub(a, b, m, dtype=pl.DT_FP32)
    vf.store_align(out, f, m)


@pytest.mark.parametrize("body", [_round_odd, _half_exp])
def test_a6_round_and_exp(body, monkeypatch):
    cpp = _compile(body, NpuArch.DAV_9201, monkeypatch)
    if body is _round_odd:
        assert cpp.count("ROUND_O") == 2
        assert "MODE_MERGING" in cpp
    else:
        assert cpp.count("vexpdif(") == 3


@pytest.mark.parametrize("body", [_round_odd, _half_exp])
def test_a5_rejects_new_round_and_exp(body, monkeypatch):
    with pytest.raises((RuntimeError, PyptoProError), match="CAST_ODD|A6"):
        _compile(body, NpuArch.DAV_3510, monkeypatch)


@pytest.mark.parametrize("dtype", [pl.DT_FP8E8M0, pl.DT_FP8E6M2], ids=["e8m0", "e6m2"])
@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["a5", "a6"])
@pytest.mark.parametrize("failure", ["controls", "layout", "merge", "pair"], ids=str)
def test_special_cast_contracts(dtype, arch, failure, monkeypatch):
    round_mode = pl.VFRoundMode.CAST_RINT if failure == "controls" else pl.VFRoundMode.CAST_CEIL
    layout = pl.CastLayout.TWO if failure == "layout" else pl.CastLayout.ZERO
    target = pl.DT_FP16 if failure == "pair" else dtype

    @pl.vector_function
    def bad_cast(out):
        m = vf.create_mask(dtype=pl.DT_BF16)
        b = vf.load_align(out, dtype=pl.DT_BF16)
        if failure == "pair":
            raw = vf.load_align(out, dtype=pl.DT_UINT8)
            e = vf.bit_cast(raw, dtype=dtype)
            result = vf.astype(e, m, dtype=target)
        elif failure == "merge":
            old = vf.load_align(out, dtype=dtype)
            result = vf.astype(b, m, dtype=dtype, round_mode=round_mode, layout=layout,
                               mode=pl.MergeMode.MERGING, dst=old)
        elif failure == "controls":
            if dtype == pl.DT_FP8E6M2:
                result = vf.astype(b, m, dtype=dtype, saturate=pl.SaturateMode.ON)
            else:
                result = vf.astype(b, m, dtype=dtype, round_mode=round_mode)
        else:
            result = vf.astype(b, m, dtype=dtype, round_mode=round_mode, layout=layout)
        vf.store_align(out, result, m)

    if arch == NpuArch.DAV_3510 and dtype == pl.DT_FP8E8M0 and failure == "controls":
        cpp = _compile(bad_cast, arch, monkeypatch)
        assert "vcvt(" in cpp and "vcvt_bf162e8m0(" not in cpp
        return

    with pytest.raises((RuntimeError, PyptoProError), match="A6|E8M0|E6M2|layout|ZEROING|unsupported"):
        _compile(bad_cast, arch, monkeypatch)


@pytest.mark.parametrize("source,target,layout", [
    (pl.DT_FP8E8M0, pl.DT_BF16, pl.CastLayout.ZERO),
    (pl.DT_FP8E6M2, pl.DT_FP32, pl.CastLayout.ZERO),
    (pl.DT_FP8E6M2, pl.DT_BF16, pl.CastLayout.TWO),
], ids=["source", "target", "layout"])
def test_astype_reciprocal_rejects_invalid_contract(source, target, layout, monkeypatch):
    @pl.vector_function
    def bad_reciprocal(out):
        m = vf.create_mask(dtype=pl.DT_BF16)
        raw = vf.load_align(out, dtype=pl.DT_UINT8)
        e = vf.bit_cast(raw, dtype=source)
        b = vf.astype_reciprocal(e, m, dtype=target, layout=layout)
        vf.store_align(out, b, m)

    with pytest.raises((RuntimeError, PyptoProError), match="FP8E6M2|ZERO/ONE"):
        _compile(bad_reciprocal, NpuArch.DAV_9201, monkeypatch)


def test_a6_atomic_store_compatibility(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1, 256], pl.DT_FP32]):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tt, addr=0)
        with pl.section_vector():
            pl.store(out, dst, [0, 0], atomic=pl.AtomicType.AtomicAdd)

    cpp = capture_codegen_targets(kernel, NpuArch.DAV_9201, "")[1].content
    assert cpp.index("set_atomic_add();") < cpp.index("TSTORE(") < cpp.index("set_atomic_none();")
    for retired in ("st_atomic(", "get_st_atomic_cfg(", "set_st_atomic_cfg(", "hset_flag(", "hwait_flag("):
        assert retired not in cpp


@pytest.mark.parametrize("dtype", [pl.DT_FP8E8M0, pl.DT_FP8E6M2], ids=["e8m0", "e6m2"])
@pytest.mark.parametrize("control", ["round", "saturation"])
def test_widening_special_cast_rejects_controls(dtype, control, monkeypatch):
    round_mode = pl.VFRoundMode.CAST_CEIL if control == "round" else pl.VFRoundMode.CAST_RINT
    saturation = pl.SaturateMode.ON if control == "saturation" else pl.SaturateMode.OFF

    @pl.vector_function
    def bad_control(out):
        m = vf.create_mask(dtype=pl.DT_BF16)
        raw = vf.load_align(out, dtype=pl.DT_UINT8)
        source = vf.bit_cast(raw, dtype=dtype)
        result = vf.astype(source, m, dtype=pl.DT_BF16, round_mode=round_mode, saturate=saturation)
        vf.store_align(out, result, m)

    with pytest.raises((RuntimeError, PyptoProError), match="has no round or saturation controls"):
        _compile(bad_control, NpuArch.DAV_9201, monkeypatch)


@pytest.mark.parametrize("round_mode", [pl.VFRoundMode.CAST_ROUND, pl.VFRoundMode.CAST_FLOOR,
                                       pl.VFRoundMode.CAST_CEIL, pl.VFRoundMode.CAST_TRUNC,
                                       pl.VFRoundMode.CAST_ODD, pl.VFRoundMode.CAST_HYBRID])
def test_e6m2_narrowing_rejects_non_rint(round_mode, monkeypatch):
    @pl.vector_function
    def bad_round(out):
        p = vf.create_mask(dtype=pl.DT_BF16)
        src = vf.load_align(out, dtype=pl.DT_BF16)
        result = vf.astype(src, p, dtype=pl.DT_FP8E6M2, round_mode=round_mode)
        vf.store_align(out, result, p)

    with pytest.raises((RuntimeError, PyptoProError), match="E6M2 only supports CAST_RINT"):
        _compile(bad_round, NpuArch.DAV_9201, monkeypatch)
