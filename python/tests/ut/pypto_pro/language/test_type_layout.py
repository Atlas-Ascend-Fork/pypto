# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""UT for IR type layout queries: ir.sizeof/alignof/offsetof and the pl wrappers."""

from pypto_pro import ir
from pypto_pro._errors import InvalidType
import pypto_pro.language as pl
import pytest


@pl.struct
class LayoutInner:
    x: pl.DT_UINT32
    y: pl.DT_UINT64


@pl.struct
class LayoutOuter:
    flag: pl.DT_UINT32
    inner: LayoutInner
    flags: pl.Array[(2, 2), pl.DT_UINT16]
    items: pl.Array[2, LayoutInner]


@pl.struct
class LayoutWithPtr:
    value: pl.DT_INT64
    ptr: pl.Ptr[pl.DT_UINT32]


def test_scalar_layout():
    for dtype, size in [
        (pl.DT_UINT8, 1),
        (pl.DT_INT16, 2),
        (pl.DT_FP32, 4),
        (pl.DT_FP16, 2),
        (pl.DT_UINT64, 8),
    ]:
        scalar_type = ir.ScalarType(dtype)
        assert pl.sizeof(dtype) == size
        assert ir.alignof(scalar_type) == size
        assert pl.sizeof(scalar_type) == size
        assert pl.alignof(scalar_type) == size


def test_struct_layout():
    # x offset 0, y offset 8; size 16, align 8.
    assert (pl.sizeof(LayoutInner), pl.alignof(LayoutInner)) == (16, 8)
    assert [pl.offsetof(LayoutInner, field) for field in ("x", "y")] == [0, 8]

    # flag 0, inner 8, flags 24, items 32; size 64, align 8.
    assert (pl.sizeof(LayoutOuter), pl.alignof(LayoutOuter)) == (64, 8)
    assert [pl.offsetof(LayoutOuter, field) for field in ("flag", "inner", "flags", "items")] == [0, 8, 24, 32]
    assert pl.offsetof(LayoutOuter(), "inner") == 8
    assert pl.offsetof(LayoutOuter.__pypto_struct_type__, "items") == 32
    assert (pl.sizeof(LayoutWithPtr), pl.alignof(LayoutWithPtr)) == (16, 8)
    assert [pl.offsetof(LayoutWithPtr, field) for field in ("value", "ptr")] == [0, 8]
    assert (pl.sizeof(ir.PtrType(ir.UINT32)), pl.alignof(ir.PtrType(ir.UINT32))) == (8, 8)


def test_invalid_layout():
    with pytest.raises(ValueError, match="is not supported"):
        pl.sizeof(pl.DT_INT4)
    with pytest.raises(ValueError, match="is not supported"):
        pl.alignof(ir.TensorType([4], ir.UINT32))
    with pytest.raises(ValueError, match="has no field"):
        pl.offsetof(LayoutOuter, "inner.x")


def test_input_resolution():
    empty = ir.StructType("LayoutEmpty", [])
    assert (pl.sizeof(empty), pl.alignof(empty)) == (0, 1)
    with pytest.raises(InvalidType):
        pl.sizeof(int)
    with pytest.raises(InvalidType):
        pl.offsetof(pl.DT_UINT32, "x")

    class LayoutDerived(LayoutInner):
        pass

    with pytest.raises(InvalidType):
        pl.sizeof(LayoutDerived)

    struct_type = LayoutWithPtr.__pypto_struct_type__
    assert ir.structural_equal(struct_type, struct_type, enable_auto_mapping=False)
    assert ir.text_dump_type(struct_type) == "struct<LayoutWithPtr>"
