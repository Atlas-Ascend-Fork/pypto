# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AI CPU kernels reject DT_BF16/DT_FP16 at parse time, from one IR-level rule.

The AI CPU kernel surface admits DT_FP32 only among the float dtypes:
``bisheng -x aicpu`` defines ``bfloat16_t`` as a proxy whose constructors are
all deleted, and neither ``bfloat16_t`` nor ``half`` has a scalar-value lane on
the fast-launch or the offline delivery. The rule is enforced by the IR target
validator (``ir.Pass.validate_target_ops(Aicpu)``, run right after the program is
parsed on both deliveries) from a single hook: every expression node of the body
is checked once in post-order, so every position -- parameter annotations, getval
and setval in call and subscript form, pl.astype, pl.const,
pl.make_ptr/pl.make_tensor, and any node kind added later -- is covered without a
hook per frontend position, and the diagnostic carries the offending source span.
AI Core forms those objects natively and keeps accepting them.
"""

import inspect
import re

from pypto_pro import ir
from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program, validate_target_ops_or_raise
import pytest

D = pl.DYNAMIC
_HALF = (pl.DT_BF16, pl.DT_FP16)
_DT_NAMES = (("DT_BF16", pl.DT_BF16), ("DT_FP16", pl.DT_FP16))
_REJECT = re.escape("AI CPU kernels do not support DT_BF16/DT_FP16")


def _dt_name(dtype):
    # The pybind DataType is unhashable: look the DT_ spelling up by equality.
    return next(name for name, candidate in _DT_NAMES if candidate == dtype)


def _parse_aicpu(kernel):
    """The production front-end steps of both deliveries (_parse_aicpu_program)."""
    program = parse_target_program(kernel, ir.SectionKind.Aicpu).program
    validate_target_ops_or_raise(ir.SectionKind.Aicpu, program)
    return program


def _parse_aicore(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    validate_target_ops_or_raise(ir.SectionKind.Vector, program)
    return program


def _assert_rejected(kernel, *, expected, token):
    """The validator names ``expected`` and its span starts at ``token``.

    ``token`` is the offending source expression (a parameter name, an
    annotation, ``pl.astype(``, ...); the diagnostic's span must start at its
    first occurrence on the reported line, so the user is sent to the right column.
    """
    with pytest.raises(NotSupported, match=_REJECT) as caught:
        _parse_aicpu(kernel)
    error = caught.value
    assert expected in error.message, error.message
    assert "[validate_target_ops.cpp" in str(error)
    source_lines, first_line = inspect.getsourcelines(kernel._func)
    span = error.span
    offset = span["line"] - first_line
    assert 0 <= offset < len(source_lines), (span, first_line)
    text = source_lines[offset]
    assert token in text, (token, text)
    assert span["column"] == text.index(token) + 1, (span, text)
    return error


def _tensor_param_kernel(dtype):
    @pl.jit(mode="aicpu_kernel")
    def kernel(src: pl.Tensor[[D], dtype, pl.Input],
               out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
               n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(src, i))

    return kernel


def _ptr_param_kernel(dtype):
    @pl.jit(mode="aicpu_kernel")
    def kernel(out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
               extra: pl.Ptr[dtype] = None,
               n: pl.DT_INT32 = 0):
        if extra is not None:
            pl.setval(out, 0, n)

    return kernel


@pl.jit(mode="aicpu_kernel")
def _bf16_scalar_param_kernel(out: pl.Tensor[[D], pl.DT_FP32, pl.Output], v: pl.DT_BF16 = 0.5):
    pl.setval(out, 0, 1.0)


@pl.jit(mode="aicpu_kernel")
def _fp16_scalar_param_kernel(out: pl.Tensor[[D], pl.DT_FP32, pl.Output], v: pl.DT_FP16 = 0.5):
    pl.setval(out, 0, 1.0)


def test_half_precision_parameters_are_rejected_at_the_parameter():
    """Tensor, Ptr and Scalar parameters alike, for both dtypes, named and span-precise."""
    scalar_kernels = (_bf16_scalar_param_kernel, _fp16_scalar_param_kernel)  # the dtype must be spelled literally
    for index, dtype in enumerate(_HALF):
        name = _dt_name(dtype)
        for kernel, param, token in (
            (_tensor_param_kernel(dtype), "src_0", "src: pl.Tensor"),
            (_ptr_param_kernel(dtype), "extra_0", "extra: pl.Ptr"),
            (scalar_kernels[index], "v_0", "v: pl.DT_"),
        ):
            _assert_rejected(kernel, expected=f"parameter '{param}' has dtype {name}", token=token)


def test_half_precision_values_are_rejected_where_they_are_formed():
    """Every way to form a half-precision value in the body is reported at that node.

    The validator walks in program order, so a getval/setval on a half-precision
    view (call or subscript form) is never reached: the make_ptr/make_tensor that
    forms the view is reported first.
    """

    def make_ptr_view(dtype):
        @pl.jit(mode="aicpu_kernel")
        def kernel(src: pl.Tensor[[D], pl.DT_UINT16, pl.Input],
                   out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                   n: pl.DT_INT32 = 0):
            p = pl.make_ptr(src, dtype)
            view = pl.make_tensor(p, [n], [1])
            for i in pl.range(n):
                pl.setval(out, i, pl.getval(view, i))

        return kernel

    def make_tensor_view(dtype):
        @pl.jit(mode="aicpu_kernel")
        def kernel(src: pl.Tensor[[D], pl.DT_UINT16, pl.Input],
                   out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                   n: pl.DT_INT32 = 0):
            view = pl.make_tensor(src, [n], [1], dtype=dtype)
            for i in pl.range(n):
                pl.setval(out, i, pl.getval(view, i))

        return kernel

    def astype_kernel(dtype):
        @pl.jit(mode="aicpu_kernel")
        def kernel(src: pl.Tensor[[D], pl.DT_FP32, pl.Input],
                   out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                   n: pl.DT_INT32 = 0):
            for i in pl.range(n):
                pl.setval(out, i, pl.astype(pl.getval(src, i), dtype))

        return kernel

    def const_kernel(dtype):
        @pl.jit(mode="aicpu_kernel")
        def kernel(out: pl.Tensor[[1], pl.DT_FP32, pl.Output]):
            pl.setval(out, 0, pl.const(1.5, dtype))

        return kernel

    for dtype in _HALF:
        name = _dt_name(dtype)
        for kernel, expected, token in (
            (make_ptr_view(dtype), f"operation 'ptr.make_ptr' has dtype {name}", "pl.make_ptr("),
            (make_tensor_view(dtype), f"operation 'ptr.make_tensor' has dtype {name}", "pl.make_tensor("),
            (astype_kernel(dtype), f"a cast has dtype {name}", "pl.astype("),
            (const_kernel(dtype), f"a constant has dtype {name}", "pl.const("),
        ):
            _assert_rejected(kernel, expected=expected, token=token)

    @pl.jit(mode="aicpu_kernel")
    def unused_const_kernel(out: pl.Tensor[[1], pl.DT_FP32, pl.Output]):
        h = pl.const(1.5, pl.DT_FP16)  # noqa: F841 -- assigned and never used
        pl.setval(out, 0, 1.0)

    with pytest.raises(NotSupported, match=_REJECT) as caught:
        _parse_aicpu(unused_const_kernel)
    assert "a constant has dtype DT_FP16" in caught.value.message


def test_validator_reports_parameters_first_and_placement_before_dtype():
    @pl.jit(mode="aicpu_kernel")
    def params_before_body(a: pl.Tensor[[D], pl.DT_BF16, pl.Input],
                           b: pl.Tensor[[D], pl.DT_FP16, pl.Input],
                           out: pl.Tensor[[D], pl.DT_FP32, pl.Output]):
        pl.setval(out, 0, pl.getval(b, 0))  # a half-precision access too: the parameter wins

    _assert_rejected(params_before_body, expected="parameter 'a_0' has dtype DT_BF16", token="a: pl.Tensor")

    @pl.jit(mode="aicpu_kernel")
    def placement_first(x: pl.Tensor[[D], pl.DT_INT32, pl.Input]):
        pl.printf("%f", pl.const(1.5, pl.DT_FP16))  # CV-only op with a half-precision operand

    with pytest.raises(Exception, match="cannot execute on AICPU"):
        _parse_aicpu(placement_first)


def test_admitted_dtypes_and_aicore_are_unaffected():
    @pl.jit(mode="aicpu_kernel")
    def fp32_surface(src: pl.Tensor[[D], pl.DT_FP32, pl.Input],
                     out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
                     scale: pl.DT_FP32 = 1.5,
                     n: pl.DT_INT32 = 0):
        c = pl.const(2.5, pl.DT_FP32)
        for i in pl.range(n):
            v = pl.getval(src, i) * scale + c
            pl.setval(out, i, pl.astype(pl.astype(v, pl.DT_INT32), pl.DT_FP32))
        out[0] = out[1]

    _parse_aicpu(fp32_surface)  # FP32 is the admitted float dtype: every float position parses

    for dtype in _HALF:
        @pl.jit(arch="3510")
        def aicore_half(x: pl.Tensor[[64, 128], dtype], y: pl.Tensor[[64, 128], dtype]):
            tile_x_group = pl.make_tile_group(
                type=pl.TileType(shape=[64, 128], dtype=dtype, target_memory=pl.MemorySpace.Vec),
                addrs=0x0000, mutex_ids=[0])
            with pl.section_vector():
                tile_x = tile_x_group.current()
                pl.load(tile_x, x, [0, 0])
                value = pl.getval(tile_x, 0)
                pl.setval(tile_x, 1, pl.astype(value, dtype))
                pl.store(x, tile_x, [0, 0])

        program = _parse_aicore(aicore_half)  # the Vector target validation accepts every dtype
        # The very same program is rejected by the Aicpu validation: the rule is the target's.
        with pytest.raises(ValueError, match=_REJECT):
            ir.Pass.validate_target_ops(ir.SectionKind.Aicpu)(program)
