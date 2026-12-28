# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""9201 VF API, state and architecture regression tests; no device launch."""

from pathlib import Path

from pypto_pro._errors import PyptoProError
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump, capture_codegen_targets

from pypto.pypto_impl import NpuArch, ir
from pypto.pypto_impl.codegen import CCECodegen


@pl.vector_function
def _ternary(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(2.0, m, dtype=pl.DT_FP32)
    b = vf.full(3.0, m, dtype=pl.DT_FP32)
    old = vf.full(7.0, m, dtype=pl.DT_FP32)
    x = vf.mul_add_dst_acc(old, a, b, m)
    vf.store_align(out, x, m)
    first = vf.fused_mul_sub_dst(old, a, b, m)
    vf.store_align(out, first, m)
    x = vf.fused_neg_mul_add_dst(old, a, b, m)
    vf.store_align(out, x, m)
    x = vf.fused_neg_mul_sub_dst(old, a, b, m)
    vf.store_align(out, x, m)
    x = vf.mul_dst_sub(old, a, b, m)
    vf.store_align(out, x, m)
    x = vf.neg_mul_dst_add(old, a, b, m)
    vf.store_align(out, x, m)
    x = vf.neg_mul_dst_sub(old, a, b, m)
    vf.store_align(out, x, m)


@pl.vector_function
def _permutations(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(2.0, m, dtype=pl.DT_FP32)
    b = vf.full(3.0, m, dtype=pl.DT_FP32)
    x = vf.interleave(a, b, part=pl.PackPart.LOWER)
    vf.store_align(out, x, m)
    y = vf.de_interleave(a, b, part=pl.PackPart.UPPER)
    vf.store_align(out, y, m)
    q = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_FP32)
    pm = vf.interleave(m, q, part=pl.PackPart.UPPER, dtype=pl.DT_INT32)
    pn = vf.de_interleave(m, q, part=pl.PackPart.LOWER, dtype=pl.DT_INT32)
    r = vf.select(a, b, pm)
    vf.store_align(out, r, pn)


@pl.vector_function
def _merging(out):
    m = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_FP32)
    a = vf.full(2.0, dtype=pl.DT_FP32)
    b = vf.full(3.0, dtype=pl.DT_FP32)
    old = vf.full(7.0, dtype=pl.DT_FP32)
    x = vf.add(a, b, m, dst=old, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)
    x = vf.max(a, b, m, dst=old, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)
    x = vf.min(a, b, m, mode=pl.MergeMode.MERGING, dst=old)
    vf.store_align(out, x, m)
    old_half = vf.astype(old, m, dtype=pl.DT_FP16)
    h = vf.astype(a, m, dtype=pl.DT_FP16, dst=old_half, mode=pl.MergeMode.MERGING)
    f = vf.astype(h, m, dtype=pl.DT_FP32)
    vf.store_align(out, f, m)


@pl.vector_function
def _gather_pack(out):
    m = vf.create_mask(dtype=pl.DT_INT16)
    a = vf.full(2, m, dtype=pl.DT_INT16)
    half = vf.full(1.0, m, dtype=pl.DT_FP16)
    index = vf.astype(half, m, dtype=pl.DT_INT4)
    gathered = vf.gather(a, index)
    packed = vf.pack_datablock(gathered)
    result = vf.astype(packed, m, dtype=pl.DT_FP32)
    vf.store_align(out, result, m)


@pl.vector_function
def _scalar_shift(out):
    m = vf.create_mask(dtype=pl.DT_INT32)
    a = vf.full(12, m, dtype=pl.DT_INT32)
    x = vf.shift_left(a, 2, m)
    y = vf.shift_right(x, 1, m)
    result = vf.astype(y, m, dtype=pl.DT_FP32)
    vf.store_align(out, result, m)


@pl.vector_function
def _bad_pack(out):
    m = vf.create_mask(dtype=pl.DT_BF16)
    a = vf.full(1.0, m, dtype=pl.DT_BF16)
    x = vf.pack_datablock(a)
    vf.store_align(out, x, m)


@pl.vector_function
def _bad_part(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x = vf.interleave(a, a, part=7)
    vf.store_align(out, x, m)


@pl.vector_function
def _missing_mask_dtype(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    p = vf.interleave(m, m, part=pl.PackPart.LOWER)
    a = vf.full(1.0, p, dtype=pl.DT_FP32)
    vf.store_align(out, a, p)


@pl.vector_function
def _missing_dst(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x = vf.neg_mul_dst_add(a, a, m)
    vf.store_align(out, x, m)


@pl.vector_function
def _explicit_dst_in_nested_call(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    old = vf.full(2.0, m, dtype=pl.DT_FP32)
    result = vf.add(a, vf.neg_mul_dst_sub(old, a, a, m), m)
    vf.store_align(out, result, m)


@pl.vector_function
def _bad_old_type(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    old = vf.full(1, m, dtype=pl.DT_INT32)
    x = vf.astype(a, m, dtype=pl.DT_FP16, dst=old, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)


@pl.vector_function
def _missing_merge_dst(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x = vf.add(a, a, m, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)



@pl.vector_function
def _unexpected_zeroing_dst(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    result = vf.add(a, a, m, mode=pl.MergeMode.ZEROING, dst=a)
    vf.store_align(out, result, m)


@pl.vector_function
def _bad_merge_dtype(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    old = vf.full(7, m, dtype=pl.DT_INT32)
    x = vf.add(a, a, m, dst=old, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)



@pl.vector_function
def _non_native_cast_merge(out):
    m = vf.create_mask(dtype=pl.DT_INT16)
    a = vf.full(1, m, dtype=pl.DT_INT16)
    old = vf.full(7, dtype=pl.DT_INT32)
    x = vf.astype(a, m, dtype=pl.DT_INT32, dst=old, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)


def _make_kernel(body, dtype):
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[dtype]):
        tt = pl.TileType(shape=[1, 256], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tt, addr=0)
        with pl.section_vector():
            body(dst)

    return kernel


def _compile(body, arch, monkeypatch, dtype=pl.DT_FP32):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    return capture_codegen_targets(_make_kernel(body, dtype), arch, "")[1].content


@pytest.mark.parametrize("body", [_ternary, _permutations, _merging, _gather_pack, _scalar_shift])
def test_a6_vf_full_source(body, monkeypatch):
    arch = NpuArch.DAV_9201
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    kernel = _make_kernel(body, pl.DT_FP32)
    cpp = capture_codegen_targets(kernel, arch, "")[1].content
    expected = {
        _ternary: ("vfma(", "vfms(", "vfnma(", "vfnms(", "vmsub(", "vnmadd(", "vnmsub("),
        _permutations: ("vintlvv2(", "vdintlvv2(", "pintlvv2_b32(", "pdintlvv2_b32("),
        _merging: ("vadd(", "vmax(", "vmin(", "vcvt("),
        _gather_pack: ("vcvt_f162s4(", "vselrv2(", "vpackv2("),
        _scalar_shift: ("vshls(", "vshrs("),
    }
    for instruction in expected[body]:
        assert instruction in cpp
    if body in (_merging, _ternary):
        parsed = parse_target_program(kernel, ir.SectionKind.Vector)
        program, matched = parsed.program, parsed.matched
        assert matched
        golden = Path(__file__).with_suffix("") / f"{body.__name__}.pypto"
        assert_ir_matches_dump(program, golden)
        assert_ir_matches_dump(cpp, golden.with_suffix(".pypto.cce"))
    if body is _merging:
        for instruction in ("vadd(", "vmax(", "vmin("):
            call = next(line for line in cpp.splitlines() if line.strip().startswith(instruction))
            assert "MODE_MERGING" in call
        assert cpp.count("MODE_MERGING") == 4


def test_packed_vf_ir_and_cce(monkeypatch, assert_golden):
    arch = NpuArch.DAV_9201
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    span = ir.Span.unknown()
    pairs = ir.Var("pairs", ir.RegType(ir.RegKind.VecReg, pl.DT_INT16), span)
    raw = ir.Var("raw", ir.RegType(ir.RegKind.VecReg, pl.DT_UINT8), span)
    mask = ir.Var("mask", ir.RegType(ir.RegKind.PredReg, pl.DT_UINT16), span)
    stmts = []

    def assign(name, op, args, attrs):
        call = ir.create_op_call(op, args, attrs, span)
        result = ir.Var(name, call.type, span)
        stmts.append(ir.AssignStmt([result], call, span))
        return result

    index = assign("index", "vf.astype", [pairs, mask], {
        "dtype": pl.DT_INT4, "layout": pl.CastLayout.TWO, "saturate": pl.SaturateMode.ON,
    })
    packed = assign("packed", "vf.bit_cast", [raw], {"dtype": pl.DT_UINT4})
    data = assign("data", "vf.bit_cast", [packed], {"dtype": pl.DT_UINT8})
    assign("gathered", "vf.gather", [data, index], {})

    ret = ir.ReturnStmt([], span)
    packed_vf = ir.Function("packed_vf", [pairs, raw, mask], [], ir.SeqStmts([*stmts, ret], span),
                            span, ir.FunctionType.SimdVF)
    kernel = ir.Function("kernel", [], [], ir.SeqStmts([ret], span), span)
    program = ir.Program([packed_vf, kernel], "packed_vf_codegen", span, ir.IRDebugInfo())
    assert_golden(program, "vector-ir")
    cpp = CCECodegen(ir.SectionKind.Vector).generate_single(program, arch)
    assert_golden(cpp, "vector-cce")


def test_pack_datablock_arch_gate(monkeypatch, assert_golden):
    @pl.vector_function
    def pack_data(out):
        src = vf.full(9, dtype=pl.DT_INT16)
        packed = vf.pack_datablock(src)
        vf.store_align(out, packed, vf.create_mask(dtype=pl.DT_INT16))

    @pl.vector_function
    def pack_narrow(out):
        src = vf.full(9, dtype=pl.DT_INT16)
        packed = vf.pack(src, dtype=pl.DT_UINT8)
        vf.store_align(out, packed, vf.create_mask(dtype=pl.DT_UINT8))

    with pytest.raises((RuntimeError, PyptoProError), match=r"vf\.pack_datablock requires A6"):
        _compile(pack_data, NpuArch.DAV_3510, monkeypatch, pl.DT_INT16)

    for arch, body, dtype, instruction in (
        (NpuArch.DAV_9201, pack_data, pl.DT_INT16, "vpackv2("),
        (NpuArch.DAV_3510, pack_narrow, pl.DT_UINT8, "vpack("),
    ):
        monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
        kernel = _make_kernel(body, dtype)
        parsed = parse_target_program(kernel, ir.SectionKind.Vector)
        program, matched = parsed.program, parsed.matched
        assert matched
        assert_golden(program, f"{arch}-vector-ir")
        cpp = capture_codegen_targets(kernel, arch, "")[1].content
        assert_golden(cpp, f"{arch}-vector-cce")
        assert instruction in cpp


@pytest.mark.parametrize("arch,with_mask,diagnostic", [
    (NpuArch.DAV_9201, False, None),
    (NpuArch.DAV_9201, True, r"vf\.gather .*mask is not supported in reg→reg form"),
    (NpuArch.DAV_3510, False, r"vf\.gather packed INT4 indices require A6"),
], ids=["packed-9201", "packed-with-mask", "packed-3510"])
def test_packed_gather_contract(arch, with_mask, diagnostic, monkeypatch):
    @pl.vector_function
    def gather(out):
        data = vf.full(7, dtype=pl.DT_UINT8)
        raw = vf.full(0x21, dtype=pl.DT_UINT8)
        indices = vf.bit_cast(raw, dtype=pl.DT_INT4)
        preg = vf.create_mask(dtype=pl.DT_UINT8)
        if with_mask:
            result = vf.gather(data, indices, preg)
        else:
            result = vf.gather(data, indices)
        vf.store_align(out, result, preg)

    if diagnostic is None:
        assert "vselrv2(" in _compile(gather, arch, monkeypatch, pl.DT_UINT8)
    else:
        with pytest.raises((RuntimeError, PyptoProError), match=diagnostic):
            _compile(gather, arch, monkeypatch, pl.DT_UINT8)


def test_explicit_dst_in_nested_call(monkeypatch):
    cpp = _compile(_explicit_dst_in_nested_call, NpuArch.DAV_9201, monkeypatch)
    instructions = [line.strip() for line in cpp.splitlines()
                    if line.strip().startswith(("vnmsub(", "vadd("))]
    assert [line.split("(")[0] for line in instructions] == ["vnmsub", "vadd"]
    sub_result = instructions[0][len("vnmsub("):].split(",")[0]
    assert instructions[1].split(",")[2].strip() == sub_result


@pytest.mark.parametrize("op", ["add", "max", "min", "astype"])
def test_a5_merge_mode_gate(op, monkeypatch):
    def compile_mode(mode):
        @pl.vector_function
        def body(out):
            m = vf.create_mask(dtype=pl.DT_FP32)
            a = vf.full(1.0, m, dtype=pl.DT_FP32)
            old_half = vf.full(2.0, dtype=pl.DT_FP16)
            if mode == pl.MergeMode.MERGING:
                if op == "add":
                    result = vf.add(a, a, m, dst=a, mode=mode)
                elif op == "max":
                    result = vf.max(a, a, m, dst=a, mode=mode)
                elif op == "min":
                    result = vf.min(a, a, m, dst=a, mode=mode)
                else:
                    result = vf.astype(a, m, dst=old_half, dtype=pl.DT_FP16, mode=mode)
            elif op == "add":
                result = vf.add(a, a, m, mode=mode, dst=None)
            elif op == "max":
                result = vf.max(a, a, m, mode=mode)
            elif op == "min":
                result = vf.min(a, a, m, mode=mode)
            else:
                result = vf.astype(a, m, dtype=pl.DT_FP16, mode=mode, dst=None)
            vf.store_align(out, result, m)

        return _compile(body, NpuArch.DAV_3510, monkeypatch)

    assert "MODE_ZEROING" in compile_mode(pl.MergeMode.ZEROING)
    with pytest.raises((RuntimeError, PyptoProError), match=rf"vf\.{op} MERGING requires 9201"):
        compile_mode(pl.MergeMode.MERGING)


def test_a5_scalar_shift_unchanged(monkeypatch):
    cpp = _compile(_scalar_shift, NpuArch.DAV_3510, monkeypatch)
    assert "vshls(" in cpp and "vshrs(" in cpp


def _check_exp_codegen(body, arch, dtype, name, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    kernel = _make_kernel(body, dtype)
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    assert parsed.matched
    cpp = capture_codegen_targets(kernel, arch, "")[1].content
    golden = Path(__file__).with_suffix("") / f"{name}.pypto"
    assert_ir_matches_dump(parsed.program, golden)
    assert_ir_matches_dump(cpp, golden.with_suffix(".pypto.cce"))
    return cpp


@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_FP32], ids=["fp16", "fp32"])
def test_exp_high_precision(dtype, monkeypatch):
    @pl.vector_function
    def exp_high(out):
        m = vf.create_mask(dtype=dtype)
        x = vf.full(0.0008, dtype=dtype)
        y = vf.exp(x, m, precision_mode=pl.ExpPrecision.HIGH)
        vf.store_align(out, y, m)

    with pytest.raises((RuntimeError, PyptoProError), match="ExpPrecision.HIGH requires 9201"):
        _compile(exp_high, NpuArch.DAV_3510, monkeypatch, dtype)
    name = "exp_high_fp16" if dtype == pl.DT_FP16 else "exp_high_fp32"
    cpp = _check_exp_codegen(exp_high, NpuArch.DAV_9201, dtype, name, monkeypatch)
    assert cpp.count("#if !defined(__ASC_FTZ__)") == (2 if dtype == pl.DT_FP16 else 1)
    assert cpp.count("ROUND_R, RS_ENABLE, PART_EVEN") == (2 if dtype == pl.DT_FP16 else 0)
    assert "0x03FF" not in cpp


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_exp_normal_precision_compatibility(arch, monkeypatch):
    @pl.vector_function
    def exp_normal(out):
        m = vf.create_mask(dtype=pl.DT_FP16)
        x = vf.full(1.0, dtype=pl.DT_FP16)
        y = vf.exp(x, m)
        same = vf.exp(y, m, mode=None, precision_mode=None)
        z = vf.exp(same, m, precision=False, precision_mode=pl.ExpPrecision.NORMAL)
        result = vf.exp(z, m, precision=True)
        vf.store_align(out, result, m)

    cpp = _check_exp_codegen(exp_normal, arch, pl.DT_FP16, "exp_normal", monkeypatch)
    assert "vunpack(" not in cpp and "vcvt(" not in cpp
    assert cpp.count("0x03FF") == 1


@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_FP32], ids=["fp16", "fp32"])
def test_exp_high_preserves_subnormal_compensation(dtype, monkeypatch):
    @pl.vector_function
    def compensated(out):
        m = vf.create_mask(dtype=dtype)
        x = vf.full(-90.0, dtype=dtype)
        y = vf.exp(x, m, precision=True, precision_mode=pl.ExpPrecision.HIGH)
        vf.store_align(out, y, m)

    name = "exp_compensated_fp16" if dtype == pl.DT_FP16 else "exp_compensated_fp32"
    cpp = _check_exp_codegen(compensated, NpuArch.DAV_9201, dtype, name, monkeypatch)
    assert "__ASC_FTZ__" not in cpp
    assert cpp.count("0x007FFFFF") == (2 if dtype == pl.DT_FP16 else 1)
    assert ("vunpack(" in cpp) == (dtype == pl.DT_FP16)


@pytest.mark.parametrize("mode,precision_mode,message", [
    (pl.MergeMode.MERGING, pl.ExpPrecision.HIGH, "only supports ZEROING"),
    (pl.MergeMode.ZEROING, 7, "precision_mode"),
])
def test_exp_precision_invalid(mode, precision_mode, message, monkeypatch):
    @pl.vector_function
    def invalid(out):
        m = vf.create_mask(dtype=pl.DT_FP16)
        x = vf.full(1.0, dtype=pl.DT_FP16)
        y = vf.exp(x, m, mode=mode, precision_mode=precision_mode)
        vf.store_align(out, y, m)

    with pytest.raises((RuntimeError, PyptoProError), match=message):
        _compile(invalid, NpuArch.DAV_9201, monkeypatch, pl.DT_FP16)


@pytest.mark.parametrize("case,message", [
    ("mask_as_src", "must be a reg_tensor"),
    ("tile_as_src", "must be a reg_tensor"),
    ("data_as_mask", "must be a mask_reg"),
])
def test_exp_high_invalid_registers(case, message, monkeypatch):
    @pl.vector_function
    def invalid(out):
        m = vf.create_mask(dtype=pl.DT_FP16)
        x = vf.full(1.0, dtype=pl.DT_FP16)
        if case == "mask_as_src":
            y = vf.exp(vf.gt(x, 0.0, m), m, precision_mode=pl.ExpPrecision.HIGH)
        elif case == "tile_as_src":
            y = vf.exp(out, m, precision_mode=pl.ExpPrecision.HIGH)
        else:
            y = vf.exp(x, x, precision_mode=pl.ExpPrecision.HIGH)
        vf.store_align(out, y, m)

    with pytest.raises((RuntimeError, PyptoProError), match=message):
        _compile(invalid, NpuArch.DAV_9201, monkeypatch, pl.DT_FP16)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["a5", "a6"])
@pytest.mark.parametrize("dtype", [pl.DT_INT4, pl.DT_UINT4], ids=["int4", "uint4"])
def test_packed_bit_cast_raw_roundtrip(arch, dtype, monkeypatch):
    @pl.vector_function
    def body(out):
        p = vf.create_mask(dtype=pl.DT_UINT8)
        raw = vf.full(0xE1, p, dtype=pl.DT_UINT8)
        packed = vf.bit_cast(raw, dtype=dtype)
        result = vf.bit_cast(packed, dtype=pl.DT_UINT8)
        vf.store_align(out, result, p)

    cpp = _compile(body, arch, monkeypatch)
    assert "vector_s4x2" in cpp
    assert "vcvt" not in cpp
    assert "vsts(" in cpp


@pytest.mark.parametrize("direction", ["to_uint4", "from_uint4"])
def test_uint4_numeric_cast_rejected(direction, monkeypatch):
    @pl.vector_function
    def body(out):
        p = vf.create_mask(dtype=pl.DT_FP16)
        if direction == "to_uint4":
            raw = vf.load_align(out, dtype=pl.DT_FP16)
            result = vf.astype(raw, p, dtype=pl.DT_UINT4)
        else:
            raw = vf.load_align(out, dtype=pl.DT_UINT8)
            packed = vf.bit_cast(raw, dtype=pl.DT_UINT4)
            result = vf.astype(packed, p, dtype=pl.DT_FP16)
        vf.store_align(out, result, p)

    with pytest.raises((RuntimeError, PyptoProError), match="UINT4 numerical conversion"):
        _compile(body, NpuArch.DAV_9201, monkeypatch)


def test_astype_requires_dtype_with_merging(monkeypatch):
    @pl.vector_function
    def body(out):
        p = vf.create_mask(dtype=pl.DT_FP16)
        old = vf.load_align(out, dtype=pl.DT_FP16)
        src = vf.astype(old, p, dtype=pl.DT_FP32)
        result = vf.astype(src, p, dst=old, mode=pl.MergeMode.MERGING)
        vf.store_align(out, result, p)

    with pytest.raises((RuntimeError, PyptoProError), match="dtype"):
        _compile(body, NpuArch.DAV_9201, monkeypatch)


@pytest.mark.parametrize("body", [_ternary, _permutations, _merging, _gather_pack])
def test_new_capabilities_reject_a5(body, monkeypatch):
    with pytest.raises((RuntimeError, PyptoProError), match="A6|9201"):
        _compile(body, NpuArch.DAV_3510, monkeypatch)


@pytest.mark.parametrize("body,message", [
    (_bad_pack, "supports UINT16"),
    (_bad_part, "PackPart"),
    (_missing_mask_dtype, "explicit dtype"),
    (_missing_dst, "preg"),
    (_bad_old_type, "dst must be a data register of the result dtype"),
    (_bad_merge_dtype, "dst must be a data register of the result dtype"),
    (_non_native_cast_merge, "native 9201 merging"),
    (_missing_merge_dst, "explicit dst"),
    (_unexpected_zeroing_dst, "dst is only supported with MERGING"),
])
def test_invalid_a6_vf_contracts(body, message, monkeypatch):
    with pytest.raises((RuntimeError, PyptoProError), match=message):
        _compile(body, NpuArch.DAV_9201, monkeypatch)


@pytest.mark.parametrize("case", ["single", "wrong_result_count", "missing_merge_dst", "e6m2_on_a5",
                                  "exp_precision_overflow"])
def test_direct_vf_ir_uses_codegen_constraints(case):
    span = ir.Span.unknown()
    data_type = ir.RegType(ir.RegKind.VecReg, pl.DT_BF16)
    src = ir.Var("src", data_type, span)
    mask = ir.Var("mask", ir.RegType(ir.RegKind.PredReg, pl.DT_UINT16), span)
    arch = NpuArch.DAV_9201
    if case == "missing_merge_dst":
        call = ir.create_op_call("vf.min", [src, src, mask], {"mode": pl.MergeMode.MERGING}, span)
        message = "MERGING requires an explicit dst"
    elif case == "exp_precision_overflow":
        # Truncating this IR attribute to 32 bits would silently select HIGH.
        src = ir.Var("src", ir.RegType(ir.RegKind.VecReg, pl.DT_FP16), span)
        call = ir.create_op_call("vf.exp", [src, mask], {"precision_mode": (1 << 32) + 1}, span)
        message = "vf.exp precision_mode must be"
    elif case == "e6m2_on_a5":
        # A raw Call can specify a result type different from its dtype attribute.
        call = ir.Call("vf.astype", [src, mask], {"dtype": pl.DT_FP8E6M2}, data_type, span)
        arch = NpuArch.DAV_3510
        message = "E6M2 conversions require A6"
    else:
        part = pl.PackPart.LOWER if case == "single" else pl.PackPart.UPPER_AND_LOWER
        call = ir.Call("vf.interleave", [src, src], {"part": part}, data_type, span)
        message = "result count matching part"
    result = ir.Var("result", call.type, span)
    body = ir.SeqStmts([ir.AssignStmt([result], call, span), ir.ReturnStmt([], span)], span)
    vf_func = ir.Function("vf_body", [src, mask], [], body, span, ir.FunctionType.SimdVF)
    kernel = ir.Function("kernel", [], [], ir.SeqStmts([ir.ReturnStmt([], span)], span), span)
    program = ir.Program([vf_func, kernel], "direct_vf", span, ir.IRDebugInfo())
    codegen = CCECodegen(ir.SectionKind.Vector)
    if case == "single":
        assert "vintlvv2(" in codegen.generate_single(program, arch)
    else:
        with pytest.raises((RuntimeError, PyptoProError), match=message):
            codegen.generate_single(program, arch)


@pytest.mark.parametrize(
    "dtype", [pl.DT_FP16, pl.DT_BF16, pl.DT_INT32, pl.DT_INT64], ids=["fp16", "bf16", "int32", "int64"]
)
def test_fma_dtype_paths(dtype, monkeypatch):
    @pl.vector_function
    def typed_fma(out):
        m = vf.create_mask(dtype=dtype)
        a = vf.full(2, m, dtype=dtype)
        b = vf.full(3, m, dtype=dtype)
        old = vf.full(7, m, dtype=dtype)
        r = vf.mul_add_dst_acc(old, a, b, m)
        vf.store_align(out, r, m)

    if dtype == pl.DT_INT64:
        with pytest.raises((RuntimeError, PyptoProError), match="src0 only supports"):
            _compile(typed_fma, NpuArch.DAV_9201, monkeypatch)
        return
    cpp = _compile(typed_fma, NpuArch.DAV_9201, monkeypatch)
    if dtype == pl.DT_INT32:
        assert "vmula(" in cpp
    else:
        assert "vfma(" in cpp


@pytest.mark.parametrize("dtype", [pl.DT_INT8, pl.DT_INT16, pl.DT_INT32], ids=["b8", "b16", "b32"])
def test_permutation_widths(dtype, monkeypatch):
    @pl.vector_function
    def typed_permutation(out):
        m = vf.create_mask(dtype=dtype)
        a = vf.full(2, m, dtype=dtype)
        b = vf.full(3, m, dtype=dtype)
        r = vf.interleave(a, b, part=pl.PackPart.UPPER)
        p = vf.interleave(m, m, part=pl.PackPart.LOWER, dtype=dtype)
        q = vf.de_interleave(m, p, part=pl.PackPart.UPPER, dtype=dtype)
        result = vf.de_interleave(a, r, part=pl.PackPart.LOWER)
        vf.store_align(out, result, q)

    cpp = _compile(typed_permutation, NpuArch.DAV_9201, monkeypatch)
    width = dtype.get_bit()
    assert "vintlvv2(" in cpp and "vdintlvv2(" in cpp
    assert f"pintlvv2_b{width}(" in cpp and f"pdintlvv2_b{width}(" in cpp


@pl.vector_function
def _bad_single_unpack(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x, y = vf.interleave(a, a, part=pl.PackPart.LOWER)
    vf.store_align(out, x, m)


@pl.vector_function
def _bad_pair_unpack(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x, y, z = vf.de_interleave(a, a)
    vf.store_align(out, x, m)


@pl.vector_function
def _bad_ternary_merging(out):
    m = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.full(1.0, m, dtype=pl.DT_FP32)
    x = vf.mul_dst_sub(a, a, a, m, mode=pl.MergeMode.MERGING)
    vf.store_align(out, x, m)


@pl.vector_function
def _bad_pack_both(out):
    m = vf.create_mask(dtype=pl.DT_INT32)
    a = vf.full(1, m, dtype=pl.DT_INT32)
    x = vf.pack(a, dtype=pl.DT_INT16, part=pl.PackPart.UPPER_AND_LOWER)
    vf.store_align(out, x, m)


@pytest.mark.parametrize("body,message", [
    (_bad_single_unpack, "non-tuple"),
    (_bad_pair_unpack, "3 targets"),
    (_bad_ternary_merging, "only supports ZEROING"),
    (_bad_pack_both, "PackPart"),
])
def test_overload_contracts(body, message, monkeypatch):
    with pytest.raises((RuntimeError, PyptoProError), match=message):
        _compile(body, NpuArch.DAV_9201, monkeypatch)


@pytest.mark.parametrize("op", ["interleave", "de_interleave"])
def test_single_output_permutation_rejects_mixed_register_kinds(op, monkeypatch):
    @pl.vector_function
    def permute(out):
        preg = vf.create_mask(dtype=pl.DT_FP32)
        data = vf.full(1.0, dtype=pl.DT_FP32)
        if op == "interleave":
            result = vf.interleave(data, preg, part=pl.PackPart.LOWER)
        else:
            result = vf.de_interleave(data, preg, part=pl.PackPart.LOWER)
        vf.store_align(out, result, preg)

    with pytest.raises((RuntimeError, PyptoProError), match=rf"vf\.{op} requires two registers of the same kind"):
        _compile(permute, NpuArch.DAV_9201, monkeypatch)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["a5", "a6"])
@pytest.mark.parametrize("dtype", [pl.DT_FP32, pl.DT_INT64, pl.DT_UINT64], ids=["fp32", "int64", "uint64"])
def test_dual_output_compatibility(arch, dtype, monkeypatch):
    @pl.vector_function
    def dual_output(out):
        m = vf.create_mask(dtype=dtype)
        a = vf.full(2, m, dtype=dtype)
        b = vf.full(3, m, dtype=dtype)
        lo, hi = vf.interleave(a, b)
        x, y = vf.de_interleave(lo, hi, part=pl.PackPart.UPPER_AND_LOWER)
        vf.store_align(out, x, m)
        vf.store_align(out, y, m)
        lo, hi = vf.interleave(a, b, part=pl.PackPart.UPPER_AND_LOWER)
        x, y = vf.de_interleave(lo, hi)
        vf.store_align(out, x, m)
        vf.store_align(out, y, m)
        pm0, pm1 = vf.interleave(m, m)
        p0, p1 = vf.de_interleave(pm0, pm1, dtype=pl.DT_INT16,
                                  part=pl.PackPart.UPPER_AND_LOWER)
        pm0, pm1 = vf.interleave(p0, p1, dtype=pl.DT_INT8,
                                 part=pl.PackPart.UPPER_AND_LOWER)
        p0, p1 = vf.de_interleave(pm0, pm1)
        vf.store_align(out, a, p0)
        vf.store_align(out, b, p1)

    cpp = _compile(dual_output, arch, monkeypatch)
    assert "vintlv(" in cpp and "vdintlv(" in cpp
    assert "pintlv_b32(" in cpp and "pdintlv_b16(" in cpp
    assert "vintlvv2(" not in cpp and "vdintlvv2(" not in cpp
    if dtype in (pl.DT_INT64, pl.DT_UINT64):
        assert ("_b64_perm_" in cpp) == (arch == NpuArch.DAV_9201)
