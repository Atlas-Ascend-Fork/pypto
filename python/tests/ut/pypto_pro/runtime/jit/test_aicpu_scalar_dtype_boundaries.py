# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AICPU kernel scalar dtype-conversion boundaries (codegen-only, no device).

The full conversion surface of scalar access (``getval``/``setval``) and
internal arithmetic on an AICPU bare body, pinned by generated-source
assertions, one test per boundary; Host-checkable dtypes (integer family,
FP32) also pass a ``g++ -fsyntax-only`` compile of the kernel TU. Boundaries
this file documents:

* INT/FP32 -- first-class: every implicit store conversion lowers to a plain
  C cast (widen, narrow, uint reinterpretation, float truncation), all
  host-checkable.
* Arithmetic promotions follow Python semantics: mixed INT+FLOAT promotes to
  FP32, integer true-division promotes to FP32, floor-div/mod on floats emit
  self-contained bit-level FP32 implementations (no libm).
* DT_BF16/DT_FP16 -- not supported on AICPU at all: the surface admits DT_FP32
  only among the float dtypes. The IR target validator rejects every parameter
  and every half-precision node of the body (``pl.astype``, ``pl.const``,
  ``pl.make_ptr``/``pl.make_tensor``) right after parsing; the runtime layer
  carries no dtype policy of its own. The same kernels parse fine on AI Core.
* FP8/FP4 storage-only dtypes reject scalar access up front (getval/setval
  raise NotSupported at parse time, on every target).
* FP64 is not exposed by the language at all (no ``DT_FP64``).
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from pypto_pro import ir
from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.aicpu_compile import (
    _TENSOR_WRAPPER_HEADER,
    generate_aicpu_bare_body,
    generate_aicpu_sources,
    reject_unsupported_aicpu_params,
    validate_aicpu_dtypes_or_raise,
)
from pypto_pro.runtime.jit import _extract_param_specs, _get_kernel_ir_function
from pypto_pro.runtime.kernel import parse_target_program, validate_target_ops_or_raise
import pytest

D = pl.DYNAMIC


def _generate(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Aicpu).program
    # Same order as _parse_aicpu_program: the IR target validator (the AICPU dtype
    # rule) runs right after parsing, then parameters, then the body.
    validate_target_ops_or_raise(ir.SectionKind.Aicpu, program)
    validate_aicpu_dtypes_or_raise(program)
    specs = _extract_param_specs(program)
    name = _get_kernel_ir_function(program).name
    reject_unsupported_aicpu_params(specs, "fast-launch")
    body = generate_aicpu_bare_body(program, __import__("pypto_pro").runtime.platform.NpuArch.DAV_3510, name)
    return generate_aicpu_sources(body, specs, name)


def _impl_body(sources):
    src = sources["kernel_source"]
    return src[src.index("inline uint32_t"):src.index('extern "C" __global__')]


def _assert_gpp(sources):
    """The kernel TU of an INT/FP32 kernel must stay plain-g++ compilable."""
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp, "k_aicpu.cpp")
        cpp.write_text(sources["kernel_source"])
        subprocess.run(
            ["g++", "-std=c++17", "-fsyntax-only", f"-I{_TENSOR_WRAPPER_HEADER.parent}", str(cpp)],
            check=True,
            capture_output=True,
            text=True,
        )


# ---------------------------------------------------------------------------
# INT / FP32: implicit cross-dtype stores lower to plain C casts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group", [False, True])
def test_aicpu_local_tensor_uses_pointer_and_declared_metadata(group):
    @pl.jit(mode="aicpu_kernel")
    def kernel(p: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[4], pl.DT_INT32, pl.Output], n: pl.DT_INT32):
        if group:
            views = pl.make_tensor_group(p, [n], depth=1)
            v = views[0]
        else:
            v = pl.make_tensor(p, [n], [1])
        pl.setval(out, 0, pl.getval(v, 0))
        pl.setval(out, 1, v.shape[0])
        pl.setval(out, 2, v.stride[0])
        pl.setval(out, 3, pl.numel(v))

    _run_kernel(kernel, """
int main() {
    int32_t p[7] = {42}, out[4] = {};
    kernel_impl_aicpu(p, out, 7);
    return out[0] != 42 || out[1] != 7 || out[2] != 1 || out[3] != 7;
}
""")


def test_aicpu_selected_tensor_carries_pointer_shape_and_stride():
    @pl.jit(mode="aicpu_kernel")
    def kernel(x: pl.Tensor[[D, D], pl.DT_INT32], y: pl.Tensor[[D, D], pl.DT_INT32],
               out: pl.Tensor[[4], pl.DT_INT32, pl.Output], pick: pl.DT_INT32):
        if pick:
            selected = x
        else:
            selected = y
        if selected is not None:
            pl.setval(out, 0, selected.shape[0])
            pl.setval(out, 1, selected.stride[0])
            pl.setval(out, 2, pl.numel(selected))
            pl.setval(out, 3, selected[1, 1])

    _run_kernel(kernel, """
int main() {
    int32_t x[6] = {0, 0, 0, 0, 42}, y[12] = {0, 0, 0, 0, 0, 17}, out[4] = {};
    kernel_impl_aicpu(x, y, out, 1, 2, 3, 3, 4);
    if (out[0] != 2 || out[1] != 3 || out[2] != 6 || out[3] != 42) return 1;
    kernel_impl_aicpu(nullptr, y, out, 0, 0, 0, 3, 4);
    return out[0] != 3 || out[1] != 4 || out[2] != 12 || out[3] != 17;
}
""")


def _run_kernel(kernel, main):
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    sources = _generate(kernel)
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp, "view.cpp")
        exe = Path(tmp, "view")
        cpp.write_text(sources["kernel_source"] + main)
        subprocess.run(
            ["g++", "-std=c++17", f"-I{_TENSOR_WRAPPER_HEADER.parent}", str(cpp), "-o", str(exe)], check=True
        )
        subprocess.run([str(exe)], check=True)


def test_implicit_store_conversions_are_plain_casts():
    for src_dtype, dst_dtype, read_ptr, write_ptr, store_cast in (
        (pl.DT_INT32, pl.DT_INT64, "int32_t*", "int64_t*", "((int64_t)"),
        (pl.DT_INT64, pl.DT_INT32, "int64_t*", "int32_t*", "((int32_t)"),
        (pl.DT_UINT64, pl.DT_INT32, "uint64_t*", "int32_t*", "((int32_t)"),  # reinterpret, not value-convert
        (pl.DT_FP32, pl.DT_INT64, "float*", "int64_t*", "((int64_t)"),  # C trunc toward zero
        (pl.DT_INT32, pl.DT_FP32, "int32_t*", "float*", "((float)"),
    ):
        @pl.jit(mode="aicpu_kernel")
        def roundtrip(t: pl.Tensor[[D], src_dtype, pl.Input],
                      out: pl.Tensor[[D], dst_dtype, pl.Output],
                      n: pl.DT_INT32 = 0):
            for i in pl.range(n):
                pl.setval(out, i, pl.getval(t, i))

        sources = _generate(roundtrip)
        body = _impl_body(sources)
        assert f"(({read_ptr})t_0.data()" in body
        assert f"*(({write_ptr})out_0.data()" in body
        assert store_cast in body
        _assert_gpp(sources)

    @pl.jit(mode="aicpu_kernel")
    def lit_int_to_f32(out: pl.Tensor[[D], pl.DT_FP32, pl.Output], n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, 2)

    @pl.jit(mode="aicpu_kernel")
    def lit_float_to_i32(out: pl.Tensor[[D], pl.DT_INT32, pl.Output], n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, 1.5)

    # A Python int literal floats on store; a float literal carries as an FP32 constant, then
    # C-casts to int32.
    assert "= ((float)2);" in _impl_body(_generate(lit_int_to_f32))
    assert "= ((int32_t)1.5f);" in _impl_body(_generate(lit_float_to_i32))

    @pl.jit(mode="aicpu_kernel")
    def bool_count(t: pl.Tensor[[D], pl.DT_BOOL, pl.Input],
                   out: pl.Tensor[[D], pl.DT_INT32, pl.Output],
                   n: pl.DT_INT32 = 0):
        total = 0
        for i in pl.range(n):
            if pl.getval(t, i):
                total = total + 1
        pl.setval(out, 0, total)

    sources = _generate(bool_count)
    body = _impl_body(sources)
    # BOOL reads keep the bool pointer type; the counter runs in the int64 scalar domain.
    assert "*((bool*)t_0.data()" in body
    assert "*((int32_t*)out_0.data()" in body
    _assert_gpp(sources)


# ---------------------------------------------------------------------------
# Internal arithmetic: promotion and Python-semantics lowering
# ---------------------------------------------------------------------------


def test_arithmetic_promotion_and_python_semantics():
    @pl.jit(mode="aicpu_kernel")
    def promote(t: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
                out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(t, i) * pl.getval(f, i))

    sources = _generate(promote)
    body = _impl_body(sources)
    # INT*FLOAT promotes the int operand to FP32 (mixed category -> FP32).
    assert "(((float)_expr_tmp_0_0) * _expr_tmp_1_0)" in body
    _assert_gpp(sources)

    @pl.jit(mode="aicpu_kernel")
    def truediv(t: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            a = pl.getval(t, i)
            pl.setval(out, i, a / (n + 1))

    sources = _generate(truediv)
    # Integer true-division promotes both operands to FP32.
    assert "((float)a_0) / ((float)" in _impl_body(sources)
    _assert_gpp(sources)

    @pl.jit(mode="aicpu_kernel")
    def floordiv(t: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                 out: pl.Tensor[[D], pl.DT_INT64, pl.Output],
                 n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(t, i) // 128)

    sources = _generate(floordiv)
    body = _impl_body(sources)
    # Python floor semantics: quotient adjusted when signs differ and remainder is nonzero.
    assert "__pypto_quot" in body
    assert "__pypto_lhs % __pypto_rhs != 0" in body
    _assert_gpp(sources)

    # FP32 // and % keep Python semantics without libm: bit-level fmod + floor.
    for op in ("//", "%"):
        @pl.jit(mode="aicpu_kernel")
        def float_divmod(f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
                         out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                         n: pl.DT_INT32 = 0):
            for i in pl.range(n):
                a = pl.getval(f, i)
                pl.setval(out, i, a // 2.5 if op == "//" else a % 2.5)

        sources = _generate(float_divmod)
        body = _impl_body(sources)
        assert "float __pypto_lhs" in body
        assert "__pypto_mod" in body
        # Self-contained FP32 bit manipulation (NaN guards, exponent loops) -- no libm call.
        assert "reinterpret_cast<uint32_t&>" in body
        _assert_gpp(sources)

    @pl.jit(mode="aicpu_kernel")
    def minmax(t: pl.Tensor[[D], pl.DT_INT32, pl.Input],
               f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
               out: pl.Tensor[[D], pl.DT_INT32, pl.Output],
               n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            a = pl.getval(t, i)
            b = pl.getval(f, i)
            pl.setval(out, i, pl.max(a, 0) - pl.min(b, 1.0))

    @pl.jit(mode="aicpu_kernel")
    def u8_scale(t: pl.Tensor[[D], pl.DT_UINT8, pl.Input],
                 out: pl.Tensor[[D], pl.DT_INT16, pl.Output],
                 n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(t, i) * 2)

    sources = _generate(minmax)
    body = _impl_body(sources)
    assert "max((int64_t)(a_0), (int64_t)(0))" in body
    assert "min((float)(b_0), (float)(1.0f))" in body
    # max runs in the int64 scalar domain, min in FP32; the store narrows to int32.
    assert "= ((int32_t)" in body
    _assert_gpp(sources)

    body = _impl_body(_generate(u8_scale))
    # uint8 loads widen to the int64 scalar domain, the store narrows to int16.
    assert "((int64_t)*((uint8_t*)t_0.data()" in body
    assert "= ((int16_t)_expr_tmp_1_0);" in body

    @pl.jit(mode="aicpu_kernel")
    def neg(f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
            out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
            n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, -pl.getval(f, i))

    sources = _generate(neg)
    assert "(-_expr_tmp_0_0)" in _impl_body(sources)
    _assert_gpp(sources)


# ---------------------------------------------------------------------------
# DT_BF16 / DT_FP16: not supported on AICPU (DT_FP32 is the only admitted float
# dtype). The rejection itself is the IR target validator's and is pinned in
# language/parser/test_aicpu_half_precision_rejection.py (user-facing diagnostics)
# and runtime/jit/test_aicpu_target_validation.py (the pass on hand-built IR).
# Here: admitted kernels generate a clean body, and the getval/setval dtype
# surface lines up with AI Core minus the half-precision dtypes.
# ---------------------------------------------------------------------------

_HALF_DTYPES = (pl.DT_BF16, pl.DT_FP16)
_FRONTEND = "AI CPU kernels do not support DT_BF16/DT_FP16"
# Whole-word spellings of the half-precision C types, to assert a generated body is clean.
_HALF_WORD_TYPES = tuple(re.compile(r"(?<!\w)" + t + r"(?!\w)") for t in ("bfloat16_t", "half"))


def test_admitted_kernels_generate_clean_bodies():
    @pl.jit(mode="aicpu_kernel")
    def mixed(t: pl.Tensor[[D], pl.DT_INT32, pl.Input],
              f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
              out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
              n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(t, i) + pl.getval(f, i))

    sources = _generate(mixed)
    for token in ("bfloat16_t", "pypto_scalar", "#include <pypto_scalar.h>"):
        assert token not in sources["kernel_source"]
    assert not any(token.search(sources["kernel_source"]) for token in _HALF_WORD_TYPES)
    _assert_gpp(sources)

    # A loop variable or struct field called ``half`` is an ordinary identifier: the rule is
    # on IR dtypes, not on the spelling of the generated C++.
    @pl.jit(mode="aicpu_kernel")
    def loop_named_half(x: pl.Tensor[[D], pl.DT_INT32, pl.Input], out: pl.Tensor[[2], pl.DT_INT32, pl.Output],
                        n: pl.DT_INT32 = 0):
        total = 0
        for half in pl.range(0, n):
            total = total + pl.getval(x, half)
        pl.setval(out, 0, total)
        plan = pl.struct("Plan", half=0)
        plan.half = plan.half + total
        pl.setval(out, 1, plan.half)

    body = _impl_body(_generate(loop_named_half))
    # The names survive verbatim in the C++ (including the struct field declaration
    # `int64_t half;`): a whole-word scan of the body is not a valid dtype check.
    assert "half__iterator_0" in body and "_struct_0_0_storage.half" in body
    assert any(token.search(body) for token in _HALF_WORD_TYPES)


def test_getval_setval_dtype_surface_matches_aicore_minus_half_precision():
    """getval/setval accept the same dtypes on AICPU as on AI Core, minus BF16/FP16.

    The scalar-container dtype surface is shared by the parser: every non
    storage-only dtype parses on both targets, and the storage-only family
    rejects identically (same shared-parser message). DT_BF16/DT_FP16 are the
    dtypes the aicpu annotation rule then rejects at parse time (AI Core forms
    those objects natively; the aicpu surface admits DT_FP32 only among the
    float dtypes). FP64 is unreachable from the language (no ``DT_FP64``).
    """
    for dtype in (pl.DT_INT8, pl.DT_UINT64, pl.DT_BOOL, pl.DT_FP16, pl.DT_BF16, pl.DT_FP32):
        @pl.jit(mode="aicpu_kernel")
        def aicpu_kernel(t: pl.Tensor[[4], dtype, pl.Input], out: pl.Tensor[[4], dtype, pl.Output]):
            pl.setval(out, 0, pl.getval(t, 0))

        @pl.jit(arch="3510")
        def aicore_kernel(t: pl.Tensor[[4], dtype, pl.Input], out: pl.Tensor[[4], dtype, pl.Output]):
            pl.setval(out, 0, pl.getval(t, 0))

        # AI Core accepts every one of them.
        parse_target_program(aicore_kernel, ir.SectionKind.Vector)

        if dtype in _HALF_DTYPES:
            with pytest.raises(NotSupported, match=_FRONTEND):
                _generate(aicpu_kernel)
        else:
            kernel_source = _generate(aicpu_kernel)["kernel_source"]
            assert not any(token.search(kernel_source) for token in _HALF_WORD_TYPES)

    # Storage-only (FP8) containers reject access at parse time on both targets, for
    # getval (as the source) and setval (as the destination) alike.
    for call in ("getval", "setval"):
        if call == "getval":
            @pl.jit(mode="aicpu_kernel")
            def aicpu_fp8(t: pl.Tensor[[D], pl.DT_FP8E5M2, pl.Input],
                          out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                          n: pl.DT_INT32 = 0):
                for i in pl.range(n):
                    pl.setval(out, i, pl.getval(t, i) + 1.0)

            @pl.jit(arch="3510")
            def aicore_fp8(t: pl.Tensor[[4], pl.DT_FP8E5M2, pl.Input], out: pl.Tensor[[4], pl.DT_FP32, pl.Output]):
                pl.setval(out, 0, pl.getval(t, 0) + 1.0)
        else:
            @pl.jit(mode="aicpu_kernel")
            def aicpu_fp8(t: pl.Tensor[[D], pl.DT_FP32, pl.Input],
                          out: pl.Tensor[[D], pl.DT_FP8E5M2, pl.Output],
                          n: pl.DT_INT32 = 0):
                for i in pl.range(n):
                    pl.setval(out, i, pl.getval(t, i))

            @pl.jit(arch="3510")
            def aicore_fp8(t: pl.Tensor[[4], pl.DT_FP32, pl.Input], out: pl.Tensor[[4], pl.DT_FP8E5M2, pl.Output]):
                pl.setval(out, 0, pl.getval(t, 0))

        for kernel, section in ((aicpu_fp8, ir.SectionKind.Aicpu), (aicore_fp8, ir.SectionKind.Vector)):
            with pytest.raises(NotSupported) as caught:
                parse_target_program(kernel, section)
            assert f"{call} does not support container dtype fp8e5m2" in caught.value.message
            assert "low-precision" in caught.value.message

    assert not hasattr(pl, "DT_FP64")
