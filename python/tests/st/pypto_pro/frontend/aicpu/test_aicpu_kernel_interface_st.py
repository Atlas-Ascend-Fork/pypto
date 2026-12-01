# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ST for the AI CPU Kernel interface surface (``@pl.jit(mode="aicpu_kernel")``) on the card.

Every interface the AI CPU Kernel admits is driven with inputs it is documented
to accept, and the device result is compared against a CPU-computed golden:
exact equality for integers/bool and for the lossless float cases, a tight
tolerance only where the operator itself is approximate (fp32 ``/``, ``//``,
``%``). One test per interface kind; the operations of one kind share a kernel
and are told apart by the name in each ``_check``. Coverage:

* getval/setval for every admitted element dtype (int8..int64, uint8..uint64,
  bool, fp32) in call form, and the ``t[i]`` / ``t[i] = v`` subscript form;
* ``pl.numel`` (dynamic 2D, static shape, and as a loop bound);
* Scalar parameters of every admitted dtype, stored at native width and
  widened, required and defaulted;
* Scalar operators with Python semantics: ``+ - * / // %``, ``<< >> & | ^``,
  unary ``-``, ``pl.scalar_abs``, ``pl.min``/``pl.max``, comparisons,
  ``and``/``or``/``not``, int/float promotion, ``pl.astype``, ``pl.const``;
* Control flow: ``if/elif/else``, ``while``, ``pl.range`` with a step,
  ``break``, ``continue``, nesting;
* Optional Tensor and ``pl.Ptr`` parameters with ``is None`` / ``is not None``,
  ``pl.struct`` and ``pl.make_tuple`` fields, an inline Python helper, and
  identifiers spelled ``half`` (ordinary names);
* ``pl.make_ptr`` / ``pl.make_tensor`` dtype reinterpretation;
* Dynamic dims (1D, 2D shared across parameters), fixed shapes, several
  outputs per kernel, launch as ``kernel(args)`` and ``kernel[stream](args)``;
* Status ABI: a bare ``return`` is KERNEL_STATUS_OK; ``return 1`` fails the
  task, sensed as a stream error in a subprocess (a failed task poisons the
  launching process's device context);
* DT_BF16/DT_FP16 are intercepted at parse time before any device work (the AI
  CPU Kernel admits DT_FP32 only among the float dtypes).
"""

from __future__ import annotations

import os
import subprocess
import sys

from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
import pytest
import torch

pytestmark = pytest.mark.soc("950")

D = pl.DYNAMIC

_INT_DTYPES = (
    (pl.DT_INT8, torch.int8),
    (pl.DT_INT16, torch.int16),
    (pl.DT_INT32, torch.int32),
    (pl.DT_INT64, torch.int64),
    (pl.DT_UINT8, torch.uint8),
    (pl.DT_UINT16, torch.uint16),
    (pl.DT_UINT32, torch.uint32),
    (pl.DT_UINT64, torch.uint64),
)
_ALL_DTYPES = (*_INT_DTYPES, (pl.DT_BOOL, torch.bool), (pl.DT_FP32, torch.float32))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _np(values, dtype):
    return torch.tensor(values, dtype=dtype, device="npu")


def _zeros(shape, dtype):
    # Built on CPU and copied: the torch_npu zeros op has no uint32/uint64 kernel.
    return torch.zeros(shape, dtype=dtype).to("npu")


def _check(name, got, want, *, rtol=0.0, atol=0.0):
    """Compare a device tensor against the golden (exact unless a tolerance is given)."""
    got = got.cpu()
    want = want.cpu() if isinstance(want, torch.Tensor) else torch.tensor(want, dtype=got.dtype)
    if rtol or atol:
        torch.testing.assert_close(got, want.to(got.dtype), rtol=rtol, atol=atol)
        return
    if not torch.equal(got, want.to(got.dtype)):
        bad = (got != want.to(got.dtype)).nonzero().flatten()[:6].tolist()
        raise AssertionError(f"{name}: got {got.tolist()} at {bad}, want {want.tolist()}")


def _launch(kernel, *args):
    kernel(*args)
    torch.npu.synchronize()


def _int64s(values):
    return _np(values, torch.int64)


# ---------------------------------------------------------------------------
# Kernels: one per interface kind, compiled once and reused by every case
# ---------------------------------------------------------------------------


def _make_roundtrip(dtype):
    @pl.jit(mode="aicpu_kernel")
    def roundtrip(src: pl.Tensor[[D], dtype, pl.Input], out: pl.Tensor[[D], dtype, pl.Output], n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(src, i))

    return roundtrip


_ROUNDTRIP = {str(pl_dtype): _make_roundtrip(pl_dtype) for pl_dtype, _ in _ALL_DTYPES}


@pl.jit(mode="aicpu_kernel")
def subscript_kernel(src: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                     out: pl.Tensor[[D], pl.DT_INT32, pl.Output],
                     n: pl.DT_INT32 = 0):
    for i in pl.range(n):
        out[i] = src[i] * 2 + 1


@pl.jit(mode="aicpu_kernel")
def numel2d_kernel(x: pl.Tensor[[D, D], pl.DT_INT32, pl.Input], out: pl.Tensor[[1], pl.DT_INT64, pl.Output]):
    pl.setval(out, 0, pl.numel(x))


@pl.jit(mode="aicpu_kernel")
def numel_static_kernel(x: pl.Tensor[[3, 5], pl.DT_INT32, pl.Input], out: pl.Tensor[[1], pl.DT_INT64, pl.Output]):
    pl.setval(out, 0, pl.numel(x))


@pl.jit(mode="aicpu_kernel")
def numel_loop_kernel(x: pl.Tensor[[D, D], pl.DT_FP32, pl.Input], out: pl.Tensor[[D], pl.DT_FP32, pl.Output]):
    for i in pl.range(pl.numel(x)):
        pl.setval(out, i, pl.getval(x, i) * 2.0)


@pl.jit(mode="aicpu_kernel")
def scalar_params_kernel(
    i8: pl.DT_INT8,
    i16: pl.DT_INT16,
    i32: pl.DT_INT32,
    i64: pl.DT_INT64,
    u8: pl.DT_UINT8,
    u16: pl.DT_UINT16,
    u32: pl.DT_UINT32,
    u64: pl.DT_UINT64,
    flag: pl.DT_BOOL,
    f32: pl.DT_FP32,
    o_i8: pl.Tensor[[1], pl.DT_INT8, pl.Output],
    o_i16: pl.Tensor[[1], pl.DT_INT16, pl.Output],
    o_i32: pl.Tensor[[1], pl.DT_INT32, pl.Output],
    o_i64: pl.Tensor[[1], pl.DT_INT64, pl.Output],
    o_u8: pl.Tensor[[1], pl.DT_UINT8, pl.Output],
    o_u16: pl.Tensor[[1], pl.DT_UINT16, pl.Output],
    o_u32: pl.Tensor[[1], pl.DT_UINT32, pl.Output],
    o_u64: pl.Tensor[[1], pl.DT_UINT64, pl.Output],
    o_b: pl.Tensor[[1], pl.DT_BOOL, pl.Output],
    o_f32: pl.Tensor[[1], pl.DT_FP32, pl.Output],
    wide_i: pl.Tensor[[4], pl.DT_INT64, pl.Output],
    wide_u: pl.Tensor[[4], pl.DT_UINT64, pl.Output],
    wide_b: pl.Tensor[[1], pl.DT_BOOL, pl.Output],
    wide_f: pl.Tensor[[1], pl.DT_FP32, pl.Output],
):
    pl.setval(o_i8, 0, i8)
    pl.setval(o_i16, 0, i16)
    pl.setval(o_i32, 0, i32)
    pl.setval(o_i64, 0, i64)
    pl.setval(o_u8, 0, u8)
    pl.setval(o_u16, 0, u16)
    pl.setval(o_u32, 0, u32)
    pl.setval(o_u64, 0, u64)
    pl.setval(o_b, 0, flag)
    pl.setval(o_f32, 0, f32)
    pl.setval(wide_i, 0, i8)
    pl.setval(wide_i, 1, i16)
    pl.setval(wide_i, 2, i32)
    pl.setval(wide_i, 3, i64)
    pl.setval(wide_u, 0, u8)
    pl.setval(wide_u, 1, u16)
    pl.setval(wide_u, 2, u32)
    pl.setval(wide_u, 3, u64)
    pl.setval(wide_b, 0, flag)
    pl.setval(wide_f, 0, f32)


@pl.jit(mode="aicpu_kernel")
def defaulted_params_kernel(
    x: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    out: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    n: pl.DT_INT32 = 0,
    shift: pl.DT_INT32 = 3,
    scale: pl.DT_FP32 = 2.5,
    flag: pl.DT_BOOL = True,
):
    for i in pl.range(n):
        v = pl.getval(x, i)
        if flag:
            v = v + shift
        pl.setval(out, i, pl.astype(v * scale, pl.DT_INT32))


@pl.jit(mode="aicpu_kernel")
def int_ops_kernel(
    a: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    b: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    add: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    sub: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    mul: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    floordiv: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    mod: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    neg: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    abs_: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    shl: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    shr: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    and_: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    or_: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    xor: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    mn: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    mx: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    ci: pl.Tensor[[1], pl.DT_INT32, pl.Output],
    n: pl.DT_INT32 = 0,
):
    for i in pl.range(n):
        x = pl.getval(a, i)
        y = pl.getval(b, i)
        pl.setval(add, i, x + y)
        pl.setval(sub, i, x - y)
        pl.setval(mul, i, x * y)
        pl.setval(floordiv, i, x // y)
        pl.setval(mod, i, x % y)
        pl.setval(neg, i, -x)
        pl.setval(abs_, i, pl.scalar_abs(x))
        pl.setval(mn, i, pl.min(x, y))
        pl.setval(mx, i, pl.max(x, y))
        pl.setval(shl, i, x << 3)
        pl.setval(shr, i, x >> 2)
        pl.setval(and_, i, x & 0x7F)
        pl.setval(or_, i, x | 0x100)
        pl.setval(xor, i, x ^ 0xFF)
    pl.setval(ci, 0, pl.const(7, pl.DT_INT32) * 6)


@pl.jit(mode="aicpu_kernel")
def fp32_ops_kernel(
    a: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
    g: pl.Tensor[[D], pl.DT_FP32, pl.Input],
    add: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    sub: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    mul: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    div: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    floordiv: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    mod: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    neg: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    abs_: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    mn: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    mx: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    promo: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    truediv: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    lt: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    le: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    gt: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    ge: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    eq: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    ne: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    land: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    lor: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    lnot: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    cf: pl.Tensor[[1], pl.DT_FP32, pl.Output],
    n: pl.DT_INT32 = 0,
):
    for i in pl.range(n):
        x = pl.getval(a, i)
        y = pl.getval(f, i)
        z = pl.getval(g, i)
        pl.setval(add, i, y + z)
        pl.setval(sub, i, y - z)
        pl.setval(mul, i, y * z)
        pl.setval(div, i, y / z)
        pl.setval(floordiv, i, y // z)
        pl.setval(mod, i, y % z)
        pl.setval(neg, i, -y)
        pl.setval(abs_, i, pl.scalar_abs(y))
        pl.setval(mn, i, pl.min(y, z))
        pl.setval(mx, i, pl.max(y, z))
        pl.setval(promo, i, x + z)
        pl.setval(truediv, i, x / (i + 1))
        pl.setval(lt, i, x < 3)
        pl.setval(le, i, x <= 3)
        pl.setval(gt, i, x > 3)
        pl.setval(ge, i, x >= 3)
        pl.setval(eq, i, x == 3)
        pl.setval(ne, i, x != 3)
        pl.setval(land, i, (x > 0) and (z > 0.5))
        pl.setval(lor, i, (x > 0) or (z > 0.5))
        pl.setval(lnot, i, not (z > 0.5))
    pl.setval(cf, 0, pl.const(1.5, pl.DT_FP32) + 0.25)


@pl.jit(mode="aicpu_kernel")
def astype_kernel(
    a: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    f: pl.Tensor[[D], pl.DT_FP32, pl.Input],
    i2f: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    f2i: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    i2i64: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    i2u8: pl.Tensor[[D], pl.DT_UINT8, pl.Output],
    i2b: pl.Tensor[[D], pl.DT_BOOL, pl.Output],
    f2i64: pl.Tensor[[D], pl.DT_INT64, pl.Output],
    n: pl.DT_INT32 = 0,
):
    for i in pl.range(n):
        x = pl.getval(a, i)
        y = pl.getval(f, i)
        pl.setval(i2f, i, pl.astype(x, pl.DT_FP32))
        pl.setval(f2i, i, pl.astype(y, pl.DT_INT32))
        pl.setval(i2i64, i, pl.astype(x, pl.DT_INT64))
        pl.setval(i2u8, i, pl.astype(x, pl.DT_UINT8))
        pl.setval(i2b, i, pl.astype(x, pl.DT_BOOL))
        pl.setval(f2i64, i, pl.astype(y, pl.DT_INT64))


@pl.jit(mode="aicpu_kernel")
def control_flow_kernel(x: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                        out: pl.Tensor[[6], pl.DT_INT32, pl.Output],
                        n: pl.DT_INT32 = 0):
    negatives = 0
    zeros = 0
    positives = 0
    for i in pl.range(n):
        v = pl.getval(x, i)
        if v < 0:
            negatives = negatives + 1
        elif v == 0:
            zeros = zeros + 1
        else:
            positives = positives + 1
    total = 0
    i = 0
    while i < n:
        v = pl.getval(x, i)
        if v < 0:
            i = i + 1
            continue
        if v > 100:
            break
        total = total + v
        i = i + 1
    stepped = 0
    for j in pl.range(1, n, 2):
        stepped = stepped + pl.getval(x, j)
    nested = 0
    for r in pl.range(2):
        for c in pl.range(n):
            nested = nested + pl.getval(x, c)
    pl.setval(out, 0, negatives)
    pl.setval(out, 1, zeros)
    pl.setval(out, 2, positives)
    pl.setval(out, 3, total)
    pl.setval(out, 4, stepped)
    pl.setval(out, 5, nested)


def _scale_and_shift(v, s, t):
    return v * s + t


@pl.jit(mode="aicpu_kernel")
def surface_kernel(
    a: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    out: pl.Tensor[[4], pl.DT_INT32, pl.Output],
    b: pl.Tensor[[D], pl.DT_INT32, pl.Input] = None,
    p: pl.Ptr[pl.DT_INT32] = None,
    n: pl.DT_INT32 = 0,
    s: pl.DT_INT32 = 3,
    t: pl.DT_INT32 = -2,
):
    total = pl.getval(a, 0)
    if b is not None:
        total = total + pl.getval(b, 0)
    if p is not None:
        view = pl.make_tensor(p, [n], [1])
        total = total + pl.getval(view, 0)
    if b is None:
        total = total + 1000
    plan = pl.struct("Plan", half=0, count=0)
    fields = pl.make_tuple(a=3, b=5)
    acc = 0
    for half in pl.range(0, n):
        v = pl.getval(a, half)
        plan.half = plan.half + v
        if v > 0:
            plan.count = plan.count + 1
        acc = acc + _scale_and_shift(v, s, t)
    pl.setval(out, 0, total)
    pl.setval(out, 1, plan.half)
    pl.setval(out, 2, plan.count * 100 + fields.a * 10 + fields.b)
    pl.setval(out, 3, acc)


@pl.jit(mode="aicpu_kernel")
def reinterpret_kernel(
    x: pl.Tensor[[D], pl.DT_INT32, pl.Input],
    as_u32: pl.Tensor[[D], pl.DT_UINT32, pl.Output],
    as_f32: pl.Tensor[[D], pl.DT_FP32, pl.Output],
    back: pl.Tensor[[D], pl.DT_INT32, pl.Output],
    n: pl.DT_INT32 = 0,
):
    pu = pl.make_ptr(x, pl.DT_UINT32)
    vu = pl.make_tensor(pu, [n], [1])
    pf = pl.make_ptr(x, pl.DT_FP32)
    vf = pl.make_tensor(pf, [n], [1])
    for i in pl.range(n):
        u = pl.getval(vu, i)
        pl.setval(as_u32, i, u)
        pl.setval(as_f32, i, pl.getval(vf, i))
        pl.setval(back, i, pl.getval(vu, i))


@pl.jit(mode="aicpu_kernel")
def two_d_kernel(a: pl.Tensor[[D, D], pl.DT_FP32, pl.Input], b: pl.Tensor[[D, D], pl.DT_FP32, pl.Input],
                 rowsum: pl.Tensor[[D], pl.DT_FP32, pl.Output], scaled: pl.Tensor[[D, D], pl.DT_FP32, pl.Output]):
    m = pl.numel(rowsum)
    cols = pl.numel(a) // m
    for r in pl.range(m):
        s = 0.0
        for c in pl.range(cols):
            idx = r * cols + c
            s = s + pl.getval(a, idx) * pl.getval(b, idx)
            pl.setval(scaled, idx, pl.getval(a, idx) - pl.getval(b, idx))
        pl.setval(rowsum, r, s)


@pl.jit(mode="aicpu_kernel")
def static_kernel(a: pl.Tensor[[4, 8], pl.DT_INT16, pl.Input], t: pl.Tensor[[8], pl.DT_INT32, pl.Output],
                  o1: pl.Tensor[[4, 8], pl.DT_INT32, pl.Output], o2: pl.Tensor[[8], pl.DT_INT32, pl.Output]):
    for c in pl.range(8):
        acc = 0
        for r in pl.range(4):
            v = pl.getval(a, r * 8 + c)
            pl.setval(o1, r * 8 + c, v * 3)
            acc = acc + v
        pl.setval(o2, c, acc + pl.getval(t, c))


@pl.jit(mode="aicpu_kernel")
def status_ok_kernel(x: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                     out: pl.Tensor[[1], pl.DT_INT32, pl.Output],
                     n: pl.DT_INT32 = 0):
    if n <= 0:
        return
    pl.setval(out, 0, pl.getval(x, 0))
    return


@pl.jit(mode="aicpu_kernel")
def status_invalid_kernel(x: pl.Tensor[[D], pl.DT_INT32, pl.Input],
                          out: pl.Tensor[[1], pl.DT_INT32, pl.Output],
                          n: pl.DT_INT32 = 0):
    if n > 8:
        return 1
    pl.setval(out, 0, pl.getval(x, 0))
    return


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_ROUNDTRIP_VALUES = {
    "bool": [True, False, True, True],
    "fp32": [0.5, -2.25, 3.0, 1e30, -1e-30, 0.1],
    "int8": [-128, 127, -1, 0],
    "uint8": [0, 255, 128, 1],
    "int16": [-32768, 32767, -1, 256],
    "uint16": [0, 65535, 40000, 1],
    "int32": [-2147483648, 2147483647, -1, 65536],
    "uint32": [0, 4294967295, 3000000000, 1],
    "int64": [-9223372036854775808, 9223372036854775807, -1, 4294967296],
    "uint64": [0, 18446744073709551615, 9000000000000000000, 1],
}


def test_getval_setval_every_dtype_and_subscript_form():
    torch.npu.set_device(0)
    for pl_dtype, torch_dtype in _ALL_DTYPES:
        kernel = _ROUNDTRIP[str(pl_dtype)]
        values = _ROUNDTRIP_VALUES[str(pl_dtype)]
        src = _np(values, torch_dtype)
        out = _zeros(src.shape, torch_dtype)
        _launch(kernel, src, out, len(values))
        _check(f"roundtrip {pl_dtype}", out, src)
        # A second length exercises the dynamic-dim tail of the launch ABI.
        short = _np(values[:2], torch_dtype)
        out = _zeros(short.shape, torch_dtype)
        _launch(kernel, short, out, 2)
        _check(f"roundtrip {pl_dtype} (short)", out, short)

    src = _np([1, 2, 3, -4], torch.int32)
    out = _zeros(src.shape, torch.int32)
    _launch(subscript_kernel, src, out, 4)
    _check("subscript form", out, src.cpu() * 2 + 1)


def test_numel_dynamic_static_and_as_loop_bound():
    torch.npu.set_device(0)
    for m, n in ((1, 1), (3, 5), (7, 1), (1, 9)):
        out = _zeros((1,), torch.int64)
        _launch(numel2d_kernel, _np(list(range(m * n)), torch.int32).reshape(m, n), out)
        _check(f"numel {m}x{n}", out, [m * n])
    out = _zeros((1,), torch.int64)
    _launch(numel_static_kernel, _np(list(range(15)), torch.int32).reshape(3, 5), out)
    _check("numel static", out, [15])

    x = _np([0.5, -1.25, 2.0, 4.0], torch.float32).reshape(2, 2)
    out = _zeros((4,), torch.float32)
    _launch(numel_loop_kernel, x, out)
    _check("numel as loop bound", out, [1.0, -2.5, 4.0, 8.0])


# (torch dtype, extremes) per scalar parameter, in the order of scalar_params_kernel.
_SCALAR_TYPES = (
    ("i8", torch.int8, [-128, 127, 0, -1]),
    ("i16", torch.int16, [-32768, 32767, 0, -1]),
    ("i32", torch.int32, [-2147483648, 2147483647, 0, -1]),
    ("i64", torch.int64, [-9223372036854775808, 9223372036854775807, 0, -1]),
    ("u8", torch.uint8, [0, 255, 128, 1]),
    ("u16", torch.uint16, [0, 65535, 40000, 1]),
    ("u32", torch.uint32, [0, 4294967295, 3000000000, 1]),
    ("u64", torch.uint64, [0, 18446744073709551615, 9000000000000000000, 1]),
    ("b", torch.bool, [True, False]),
    ("f32", torch.float32, [1.5, -2.25, 0.0, 3.140625]),
)


def test_scalar_params_native_width_widened_and_defaulted():
    torch.npu.set_device(0)
    for case in range(4):
        values = [extremes[case % len(extremes)] for _, _, extremes in _SCALAR_TYPES]
        native = [_zeros((1,), torch_dtype) for _, torch_dtype, _ in _SCALAR_TYPES]
        wide_i, wide_u = _zeros((4,), torch.int64), _zeros((4,), torch.uint64)
        wide_b, wide_f = _zeros((1,), torch.bool), _zeros((1,), torch.float32)
        _launch(scalar_params_kernel, *values, *native, wide_i, wide_u, wide_b, wide_f)
        for (name, _, extremes), got, value in zip(_SCALAR_TYPES, native, values):
            _check(f"native {name} <- {value}", got, [value])
        _check("widened signed", wide_i, values[:4])
        _check("widened unsigned", wide_u, values[4:8])
        _check("widened bool", wide_b, [values[8]])
        _check("widened fp32", wide_f, [values[9]])

    x = _np([1, 2, 3], torch.int32)
    out = _zeros(x.shape, torch.int32)
    _launch(defaulted_params_kernel, x, out, 3)  # defaults: shift=3, scale=2.5, flag=True
    _check("defaulted params (defaults)", out, [(v + 3) * 2.5 for v in [1, 2, 3]])
    _launch(defaulted_params_kernel, x, out, 3, 1, 4.0, False)  # v * 4.0
    _check("defaulted params (override)", out, [4, 8, 12])


def test_scalar_operators_astype_and_const():
    torch.npu.set_device(0)
    n = 8
    xs, ys = [7, -7, 7, -7, 0, 100, 13, -13], [3, 3, -3, -3, 5, 7, -4, -4]
    fs, gs = [7.5, -7.5, 0.5, 2.0, -3.25, 0.75, 12345.75, 1.0], [2.5, 2.5, 0.25, -0.5, 1.5, -4.0, 0.125, 4.0]
    a, b = _np(xs, torch.int32), _np(ys, torch.int32)
    f, g = _np(fs, torch.float32), _np(gs, torch.float32)

    outs = [_int64s([0] * n) for _ in range(12)] + [_np([0] * n, torch.int32) for _ in range(2)]
    ci = _np([0], torch.int32)
    _launch(int_ops_kernel, a, b, *outs, ci, n)
    (add, sub, mul, floordiv, mod, neg, abs_, shl, shr, and_, or_, xor, mn, mx) = outs
    _check("int add", add, [x + y for x, y in zip(xs, ys)])
    _check("int sub", sub, [x - y for x, y in zip(xs, ys)])
    _check("int mul", mul, [x * y for x, y in zip(xs, ys)])
    _check("int floordiv", floordiv, [x // y for x, y in zip(xs, ys)])
    _check("int mod", mod, [x % y for x, y in zip(xs, ys)])
    _check("int neg", neg, [-x for x in xs])
    _check("int abs", abs_, [abs(x) for x in xs])
    _check("int shl", shl, [x << 3 for x in xs])
    _check("int shr", shr, [x >> 2 for x in xs])
    _check("int and", and_, [x & 0x7F for x in xs])
    _check("int or", or_, [x | 0x100 for x in xs])
    _check("int xor", xor, [x ^ 0xFF for x in xs])
    _check("int min", mn, [min(x, y) for x, y in zip(xs, ys)])
    _check("int max", mx, [max(x, y) for x, y in zip(xs, ys)])
    _check("const int", ci, [42])

    fouts = [_np([0.0] * n, torch.float32) for _ in range(12)] + [_np([False] * n, torch.bool) for _ in range(6)]
    fouts += [_np([0] * n, torch.int32) for _ in range(3)]
    cf = _np([0.0], torch.float32)
    _launch(fp32_ops_kernel, a, f, g, *fouts, cf, n)
    (add, sub, mul, div, floordiv, mod, neg, abs_, mn, mx, promo, truediv,
     lt, le, gt, ge, eq, ne, land, lor, lnot) = fouts
    fc, gc = f.cpu(), g.cpu()
    _check("fp32 add", add, fc + gc)
    _check("fp32 sub", sub, fc - gc)
    _check("fp32 mul", mul, fc * gc)
    _check("fp32 div", div, fc / gc, rtol=1e-6, atol=1e-6)
    _check("fp32 floordiv", floordiv, torch.div(fc, gc, rounding_mode="floor"), rtol=1e-6, atol=1e-6)
    _check("fp32 mod", mod, torch.remainder(fc, gc), rtol=1e-6, atol=1e-6)
    _check("fp32 neg", neg, -fc)
    _check("fp32 abs", abs_, fc.abs())
    _check("fp32 min", mn, torch.minimum(fc, gc))
    _check("fp32 max", mx, torch.maximum(fc, gc))
    _check("int+float promotion", promo, torch.tensor(xs, dtype=torch.float32) + gc)
    _check("int truediv", truediv, torch.tensor(xs, dtype=torch.float32) / torch.arange(1, n + 1, dtype=torch.float32))
    _check("lt", lt, [x < 3 for x in xs])
    _check("le", le, [x <= 3 for x in xs])
    _check("gt", gt, [x > 3 for x in xs])
    _check("ge", ge, [x >= 3 for x in xs])
    _check("eq", eq, [x == 3 for x in xs])
    _check("ne", ne, [x != 3 for x in xs])
    _check("and", land, [int((x > 0) and (z > 0.5)) for x, z in zip(xs, gs)])
    _check("or", lor, [int((x > 0) or (z > 0.5)) for x, z in zip(xs, gs)])
    _check("not", lnot, [int(not (z > 0.5)) for z in gs])
    _check("const fp32", cf, [1.75])

    m = 9
    ai = [0, 1, -1, 7, 300, -300, 2047, -2048, 100]
    fi = [0.0, 1.9, -1.9, 0.5, -0.5, 2.5, 65504.0, 1e-8, -7.25]
    i2f, f2i, i2i64, i2u8, i2b, f2i64 = (
        _np([0.0] * m, torch.float32), _np([0] * m, torch.int32), _np([0] * m, torch.int64),
        _np([0] * m, torch.uint8), _np([False] * m, torch.bool), _np([0] * m, torch.int64))
    _launch(astype_kernel, _np(ai, torch.int32), _np(fi, torch.float32), i2f, f2i, i2i64, i2u8, i2b, f2i64, m)
    ac, fc = torch.tensor(ai, dtype=torch.int32), torch.tensor(fi, dtype=torch.float32)
    _check("int->fp32", i2f, ac.float())
    _check("fp32->int (trunc)", f2i, fc.trunc().int())
    _check("int32->int64", i2i64, ac.long())
    # uint8: 300 -> 44 and -300 -> 212 by C static_cast<uint8_t> (modulo 256).
    _check("int32->uint8", i2u8, torch.tensor([x & 0xFF for x in ai], dtype=torch.uint8))
    _check("int->bool", i2b, ac != 0)
    _check("fp32->int64 (trunc)", f2i64, fc.trunc().long())


def test_control_flow():
    torch.npu.set_device(0)
    xs = [1, -2, 0, 500, 4, -3, 9, 6, 7, 8]
    out = _zeros((6,), torch.int32)
    _launch(control_flow_kernel, _np(xs, torch.int32), out, len(xs))
    total, i = 0, 0
    while i < len(xs):  # the while loop skips negatives and stops at the first value > 100
        if xs[i] < 0:
            i += 1
            continue
        if xs[i] > 100:
            break
        total += xs[i]
        i += 1
    _check("if/elif/else counts", out[0:3], [sum(v < 0 for v in xs), sum(v == 0 for v in xs), sum(v > 0 for v in xs)])
    _check("while+continue+break", out[3:4], [total])
    _check("range(start, stop, step)", out[4:5], [sum(xs[1::2])])
    _check("nested range", out[5:6], [2 * sum(xs)])


def test_optional_params_struct_tuple_helper_and_half_identifiers():
    torch.npu.set_device(0)
    xs = [1, -2, 3, 4, -5]
    a = _np(xs, torch.int32)
    b = _np([20, 21], torch.int32)
    p = _np([5, 6], torch.int32)
    out = _zeros((4,), torch.int32)
    # n drives the loop over a for every case; out[0] depends on which optional
    # parameters are present (the ptr view is read at index 0 only), out[1..3] never do.
    for name, args, first in (
        ("both absent", (a, out, None, None, 5), 1000 + xs[0]),
        ("tensor present", (a, out, b, None, 5), xs[0] + 20),
        ("ptr present", (a, out, None, p, 5), 1000 + xs[0] + 5),
        ("both present", (a, out, b, p, 5), xs[0] + 20 + 5),
    ):
        _launch(surface_kernel, *args, 3, -2)
        _check(f"optional params: {name}", out[0:1], [first])
        _check("struct.half (loop var named half)", out[1:2], [sum(xs)])
        _check("struct.count + make_tuple", out[2:3], [sum(v > 0 for v in xs) * 100 + 35])
        _check("inline helper", out[3:4], [sum(3 * v - 2 for v in xs)])


def test_make_ptr_make_tensor_reinterpret_dtype():
    torch.npu.set_device(0)
    x = _np([0, 1, -1, 2147483647, -2147483648, 1065353216, -1082130432], torch.int32)
    as_u32 = _np([0] * 7, torch.uint32)
    as_f32 = _np([0.0] * 7, torch.float32)
    back = _zeros(x.shape, torch.int32)
    _launch(reinterpret_kernel, x, as_u32, as_f32, back, 7)
    xc = x.cpu()
    _check("int32 bits as uint32", as_u32, xc.view(torch.uint32))
    # INT32_MAX/INT32_MIN read as fp32 are NaNs, so compare the raw bits, not values.
    _check("int32 bits as fp32", as_f32.cpu().view(torch.int32), xc)
    _check("uint32 view back to int32", back, xc)


def test_shapes_and_launch_forms():
    torch.npu.set_device(0)
    for m, n in ((2, 3), (1, 1), (4, 6)):
        a = _np([float(i + 1) for i in range(m * n)], torch.float32).reshape(m, n)
        b = _np([0.5] * (m * n), torch.float32).reshape(m, n)
        rowsum = _zeros((m,), torch.float32)
        scaled = _zeros((m, n), torch.float32)
        _launch(two_d_kernel, a, b, rowsum, scaled)
        _check(f"dynamic 2D rowsum {m}x{n}", rowsum, (a.cpu() * b.cpu()).sum(dim=1))
        _check(f"dynamic 2D scaled {m}x{n}", scaled, a.cpu() - b.cpu())

    a = _np(list(range(-16, 16)), torch.int16).reshape(4, 8)
    t = _np(list(range(10, 18)), torch.int32)
    o1 = _zeros((4, 8), torch.int32)
    o2 = _zeros((8,), torch.int32)
    _launch(static_kernel, a, t, o1, o2)
    _check("static o1", o1, a.cpu().int() * 3)
    _check("static o2", o2, a.cpu().int().sum(dim=0) + t.cpu())

    src = _np([1, 2, 3], torch.int32)
    out = _zeros(src.shape, torch.int32)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        subscript_kernel[stream](src, out, 3)
    stream.synchronize()
    _check("kernel[stream]", out, [3, 5, 7])


def test_bare_return_is_kernel_status_ok():
    torch.npu.set_device(0)
    x = _np([11, 12], torch.int32)
    out = _zeros((1,), torch.int32)
    _launch(status_ok_kernel, x, out, 2)
    _check("status ok wrote", out, [11])
    out.zero_()
    _launch(status_ok_kernel, x, out, 0)  # early bare return: no write
    _check("status ok early return", out, [0])


_CHILD_ENV_VAR = "PYPTO_AICPU_ST_INTERFACE_CHILD"


def test_return_1_fails_the_task():
    torch.npu.set_device(0)
    result = subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, _CHILD_ENV_VAR: "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"child exit={result.returncode} (expected the stream error to be sensed)\n"
        f"stdout tail:\n{result.stdout[-1500:]}\nstderr tail:\n{result.stderr[-1500:]}"
    )


def _child_main() -> int:
    torch.npu.set_device(0)
    x = _np([1] * 9, torch.int32)
    out = _zeros((1,), torch.int32)
    try:
        status_invalid_kernel(x, out, 9)  # n > 8: return 1 (KERNEL_STATUS_PARAM_INVALID)
        torch.npu.synchronize()
    except RuntimeError as exc:
        print(f"child: sensed stream error: {str(exc).splitlines()[0][:120]}")
        return 0
    print("child: invalid-status launch completed without the expected stream error")
    return 1


if os.environ.get(_CHILD_ENV_VAR):
    raise SystemExit(_child_main())


# ---------------------------------------------------------------------------
# DT_BF16 / DT_FP16 are intercepted at parse time before any device work
# ---------------------------------------------------------------------------


_HALF_DTYPES = ((pl.DT_BF16, torch.bfloat16), (pl.DT_FP16, torch.float16))


@pl.jit(mode="aicpu_kernel")
def bf16_scalar_kernel(out: pl.Tensor[[1], pl.DT_FP32, pl.Output], v: pl.DT_BF16 = 0.5):
    pl.setval(out, 0, 1.0)


@pl.jit(mode="aicpu_kernel")
def fp16_scalar_kernel(out: pl.Tensor[[1], pl.DT_FP32, pl.Output], v: pl.DT_FP16 = 0.5):
    pl.setval(out, 0, 1.0)


def _half_tensor_kernel(dtype):
    @pl.jit(mode="aicpu_kernel")
    def kernel(src: pl.Tensor[[D], dtype, pl.Input], out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
               n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(src, i))

    return kernel


def _half_astype_kernel(dtype):
    @pl.jit(mode="aicpu_kernel")
    def kernel(src: pl.Tensor[[D], pl.DT_FP32, pl.Input], out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
               n: pl.DT_INT32 = 0):
        for i in pl.range(n):
            pl.setval(out, i, pl.astype(pl.getval(src, i), dtype))

    return kernel


def _half_make_tensor_kernel(dtype):
    @pl.jit(mode="aicpu_kernel")
    def kernel(src: pl.Tensor[[D], pl.DT_UINT16, pl.Input], out: pl.Tensor[[D], pl.DT_FP32, pl.Output],
               n: pl.DT_INT32 = 0):
        view = pl.make_tensor(src, [n], [1], dtype=dtype)
        for i in pl.range(n):
            pl.setval(out, i, pl.getval(view, i))

    return kernel


_HALF_SCALAR_KERNELS = {str(pl.DT_BF16): bf16_scalar_kernel, str(pl.DT_FP16): fp16_scalar_kernel}


def _dt_name(dtype):
    # The pybind DataType is unhashable: pick the DT_ spelling by equality.
    return "DT_BF16" if dtype == pl.DT_BF16 else "DT_FP16"


@pytest.mark.parametrize("dtype,torch_dtype", _HALF_DTYPES, ids=["bf16", "fp16"])
def test_half_precision_is_rejected_before_any_device_work(dtype, torch_dtype):
    """The AI CPU Kernel admits DT_FP32 only among the float dtypes.

    A half-precision Tensor parameter, Scalar parameter, ``pl.astype`` target
    and ``pl.make_tensor`` dtype are all intercepted at parse time by the IR
    target validator (``NotSupported`` naming the position, with the source
    span), so no device work happens and the device context is intact.
    """
    torch.npu.set_device(0)
    f32 = _zeros((1,), torch.float32)
    frontend = "AI CPU kernels do not support DT_BF16/DT_FP16"
    with pytest.raises(NotSupported, match=frontend) as caught:
        _half_tensor_kernel(dtype)(_np([0.5], torch_dtype), f32, 1)
    assert f"parameter 'src_0' has dtype {_dt_name(dtype)}" in caught.value.message
    with pytest.raises(NotSupported, match=frontend) as caught:
        _HALF_SCALAR_KERNELS[str(dtype)](f32, 0.5)
    assert f"parameter 'v_0' has dtype {_dt_name(dtype)}" in caught.value.message
    with pytest.raises(NotSupported, match=frontend) as caught:
        _half_astype_kernel(dtype)(_np([0.5], torch.float32), f32, 1)
    assert f"a cast has dtype {_dt_name(dtype)}" in caught.value.message
    with pytest.raises(NotSupported, match=frontend) as caught:
        _half_make_tensor_kernel(dtype)(_np([15360], torch.uint16), f32, 1)
    assert f"operation 'ptr.make_tensor' has dtype {_dt_name(dtype)}" in caught.value.message
    # The device context is intact: an ordinary kernel still runs afterwards.
    src = _np([1, 2, 3], torch.int32)
    out = _zeros(src.shape, torch.int32)
    _launch(subscript_kernel, src, out, 3)
    _check("context intact after rejections", out, [3, 5, 7])
