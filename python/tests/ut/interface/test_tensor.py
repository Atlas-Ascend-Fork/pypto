#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
""" """

import pytest
import torch

import pypto


def test_init_tensor():
    dtype = pypto.DT_FP16
    shape = [32, 1]

    a = pypto.tensor(shape, dtype, "a")
    assert a.name == "a"
    assert a.dtype == dtype
    assert a.shape == shape
    assert a.dim == len(shape)
    assert a.format == pypto.TileOpFormat.TILEOP_ND

    b = pypto.tensor([-1, 32], dtype, "b", pypto.TileOpFormat.TILEOP_NZ)
    assert b.dtype == dtype
    assert b.name == "b"
    assert b.format == pypto.TileOpFormat.TILEOP_NZ
    with pytest.raises(ValueError):
        # dynamic shape could not be compared
        assert b.shape == [-1, 32]


def test_init_tensor_no_name():
    expected_dtype = pypto.DT_FP16
    shape = [32, 1]
    tensor = pypto.tensor(shape, expected_dtype)

    assert tensor.dtype == expected_dtype
    assert tensor.shape == shape


def test_tensor_add_plus_op():
    dtype = pypto.DT_FP16
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")
    b = pypto.tensor(shape, dtype, "tensor_b")

    with pypto.function("ADD", a, b):
        pypto.set_vec_tile_shapes(8, 8)
        c = a + b

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_add_tensor_element():
    dtype = pypto.DT_FP16
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")

    with pypto.function("ADD", a):
        pypto.set_vec_tile_shapes(8, 8)
        c = a + 3.14

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_add_element_tensor():
    dtype = pypto.DT_FP16
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")

    with pypto.function("ADD", a):
        pypto.set_vec_tile_shapes(8, 8)
        c = 3.14 + a

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_sub_op():
    dtype = pypto.DT_FP16
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")
    b = pypto.tensor(shape, dtype, "tensor_b")

    with pypto.function("SUB", a, b):
        pypto.set_vec_tile_shapes(8, 8)
        c = a - b

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_subs_tensor_element():
    dtype = pypto.DT_FP16
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")

    with pypto.function("SUBS", a):
        pypto.set_vec_tile_shapes(8, 8)
        c = a - 3.14
        assert [x.concrete() for x in c.valid_shape] == shape

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_floordiv_tensor_keeps_integer_dtype():
    dtype = pypto.DT_INT32
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")
    b = pypto.tensor(shape, dtype, "tensor_b")

    with pypto.function("FLOORDIV", a, b):
        pypto.set_vec_tile_shapes(8, 8)
        c = a // b

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_floordiv_scalar_keeps_integer_dtype():
    dtype = pypto.DT_INT32
    shape = [8, 8]
    a = pypto.tensor(shape, dtype, "tensor_a")

    with pypto.function("FLOORDIVS", a):
        pypto.set_vec_tile_shapes(8, 8)
        c = a // 3

    assert c.shape == shape
    assert c.dtype == dtype


def test_tensor_nz_format():
    a = pypto.from_torch(torch.randn((64, 64)), "a", tensor_format=pypto.TileOpFormat.TILEOP_NZ)
    assert a.format == pypto.TileOpFormat.TILEOP_NZ

    b = pypto.from_torch(torch.randn((64, 64)), "b")
    assert b.format == pypto.TileOpFormat.TILEOP_ND

    c = pypto.from_torch(torch.randn((64, 64)), "c", tensor_format=pypto.TileOpFormat.TILEOP_ND)
    assert c.format == pypto.TileOpFormat.TILEOP_ND


def test_tensor_starred():
    dtype = pypto.DT_INT32
    shape = [64, 64]
    a = pypto.tensor(shape, dtype, "a")
    c1 = pypto.tensor(shape, dtype, "c1")
    c2 = pypto.tensor(shape, dtype, "c2")

    with pytest.raises(pypto.error.FeError):
        with pypto.function("SUBS", a, c1, c2):
            pypto.set_vec_tile_shapes(32, 32)
            c = a - 3
            c1, *c2 = c


@pytest.mark.skip(reason="atomic rmw not supported")
def test_tensor_atomic():
    dtype = pypto.DT_FP32
    shape = [64, 64]
    a = pypto.tensor(shape, dtype, "a")
    b = pypto.tensor(shape, dtype, "c1")

    with pypto.function("AtomicRMW", a, b):
        pypto.set_vec_tile_shapes(32, 32)
        pypto.atomic_add(a, [0, 0], b)


def test_tensor_move():
    dtype = pypto.DT_INT32
    shape = [64, 64]
    a = pypto.tensor(shape, dtype, "a")
    b = pypto.tensor(shape, dtype, "b")

    with pypto.function("main", a, b):
        pypto.set_vec_tile_shapes(32, 32)
        a[:] = b - 1


def test_token_depends():
    shape = [64, 64]
    a = pypto.tensor(shape, pypto.DT_FP32, "a")
    out = pypto.tensor(shape, pypto.DT_FP32, "out")

    with pypto.function("main", a, out):

        def inner():
            pypto.set_vec_tile_shapes(32, 32)
            t = pypto.full([64, 64], 1.0, pypto.DT_FP32)
            t[0:32, 0:32] = a[0:32, 0:32]
            t[32:64, 0:32] = a[32:64, 0:32]
            t[0:32, 32:64] = a[0:32, 32:64]
            t[32:64, 32:64] = a[32:64, 32:64]
            out[:] = t + 1

        inner()


def test_atomic_add_rejects_invalid_types():
    """pypto.atomic_add must validate src / offsets / dst like assemble does.

    atomic_add previously called src.base() / dst.base() directly with no check_type,
    so an invalid argument raised Python's internal AttributeError with no argument
    name, and the missing @source_location left C++ errors at location ':-1:-1'.

    Type validation happens before the C++ call, so no atomic rmw support is needed.
    """
    shape = [64, 64]
    a = pypto.tensor(shape, pypto.DT_FP32, "a")
    b = pypto.tensor(shape, pypto.DT_FP32, "b")

    # src / dst must be Tensor, reported with the argument name.
    for bad in (42, None, "x", [1, 2]):
        with pytest.raises(TypeError, match=r"atomic_add\(\): src must be Tensor"):
            pypto.atomic_add(bad, [0, 0], b)
        with pytest.raises(TypeError, match=r"atomic_add\(\): dst must be Tensor"):
            pypto.atomic_add(a, [0, 0], bad)

    # offsets must be a sequence of int / SymbolicScalar.
    for bad in (42, None, "ab"):
        with pytest.raises(TypeError, match=r"atomic_add\(\): offsets must be"):
            pypto.atomic_add(a, bad, b)

    # A wrong element type is reported at the offending index.
    for bad in ([0.5, 0.5], ["a", "b"]):
        with pytest.raises(TypeError, match=r"atomic_add\(\): offsets\[0\] must be"):
            pypto.atomic_add(a, bad, b)

    # No valid call is made here on purpose: atomic rmw is not supported in every
    # build (see test_tensor_atomic, which is skipped for that reason), so actually
    # invoking atomic_add would raise from the C++ side. This test only covers the
    # Python-level validation, which runs before any C++ call.
