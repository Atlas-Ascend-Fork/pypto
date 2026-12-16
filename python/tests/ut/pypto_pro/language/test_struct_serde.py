# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""UT for host-side struct serialization with torch byte tensors."""

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidType, InvalidVal, NotSupported
import pypto_pro.language as pl
import pytest
import torch


@pl.struct
class SerdeFoo:
    x: pl.DT_UINT32
    y: pl.DT_UINT64


@pl.struct
class SerdePoint:
    x: pl.DT_INT32
    y: pl.DT_INT32


@pl.struct
class SerdeState:
    count: pl.DT_INT32
    points: pl.Array[2, SerdePoint]
    step: pl.DT_INT64


@pl.struct
class SerdeScalars:
    b: pl.DT_BOOL
    i8: pl.DT_INT8
    u16: pl.DT_UINT16
    f32: pl.DT_FP32
    f64: ir.DataType.FP64


@pl.struct
class SerdeFP16:
    value: pl.DT_FP16


@pl.struct
class SerdeBF16:
    value: pl.DT_BF16


@pl.struct
class SerdeWithPtr:
    value: pl.DT_INT64
    ptr: pl.Ptr[pl.DT_UINT32]


def test_foo_roundtrip_cpu():
    foo = SerdeFoo(x=37, y=2)
    assert (foo.x, foo.y) == (37, 2)
    assert not hasattr(foo, "to_torch")
    assert not hasattr(foo, "from_torch")

    buf = pl.to_torch(foo)
    assert isinstance(buf, torch.Tensor)
    assert (buf.dtype, buf.device.type, buf.shape) == (torch.uint8, "cpu", (pl.sizeof(SerdeFoo),))
    assert bytes(buf.tolist()) == bytes([37, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0])

    result = pl.from_torch(SerdeFoo, buf)
    assert isinstance(result, SerdeFoo) and result is not foo
    assert (result.x, result.y) == (37, 2)

    other = pl.to_torch(SerdeFoo(x=0, y=0))
    assert bytes(other.tolist()) == bytes(pl.sizeof(SerdeFoo))
    assert other.data_ptr() != buf.data_ptr()


def test_omitted_fields_uninitialized():
    empty = SerdeFoo()
    assert not hasattr(empty, "x") and not hasattr(empty, "y")
    with pytest.raises(InvalidVal, match=r"SerdeFoo\.x' is missing"):
        pl.to_torch(empty)

    state = SerdeState(count=2, step=1)
    assert not hasattr(state, "points")
    state.points = [SerdePoint(x=1, y=2), SerdePoint(x=3)]
    with pytest.raises(InvalidVal, match=r"SerdeState\.points\[1\]\.y"):
        pl.to_torch(state)
    state.points[1].y = 4
    assert pl.from_torch(SerdeState, pl.to_torch(state)).points[1].y == 4


def test_nested_arrays_cpu():
    state = SerdeState(
        count=3,
        points=[SerdePoint(x=1, y=2), SerdePoint(x=-3, y=4)],
        step=99,
    )
    assert (pl.sizeof(SerdeState), pl.alignof(SerdeState)) == (32, 8)
    buf = pl.to_torch(state)
    assert bytes(buf.tolist()) == bytes(
        [3, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0xFD, 0xFF, 0xFF, 0xFF, 4, 0, 0, 0]
        + [0, 0, 0, 0, 99, 0, 0, 0, 0, 0, 0, 0]
    )

    # Padding bytes are ignored on readback.
    padded = buf.clone()
    padded[20:24] = 0xFF
    result = pl.from_torch(SerdeState, padded)
    assert result.count == 3 and result.step == 99
    assert [(point.x, point.y) for point in result.points] == [(1, 2), (-3, 4)]
    assert isinstance(result.points[0], SerdePoint)
    assert pl.to_torch(state, device="cpu").tolist() == buf.tolist()


def test_scalar_types_cpu():
    value = SerdeScalars(b=True, i8=-5, u16=60000, f32=2.5, f64=-3.25)
    buf = pl.to_torch(value)
    assert buf.numel() == pl.sizeof(SerdeScalars)
    result = pl.from_torch(SerdeScalars, buf)
    assert result.b is True
    assert (result.i8, result.u16, result.f32, result.f64) == (-5, 60000, 2.5, -3.25)


def test_field_validation_deferred():
    invalid_values = [
        (SerdeFoo(x=True), InvalidType),
        (SerdeFoo(x=1 << 32), InvalidType),
        (SerdeState(count=2, points=[SerdeFoo(), SerdeFoo()], step=0), InvalidType),
        (SerdeState(count=1, points=[SerdePoint()], step=0), InvalidVal),
        (SerdeFP16(value=1.5), NotSupported),
        (SerdeBF16(value=1.0), NotSupported),
    ]
    for obj, error in invalid_values:
        with pytest.raises(error):
            pl.to_torch(obj)


def test_pointer_fields_cpu():
    obj = SerdeWithPtr(value=7, ptr=0x1234)
    buf = pl.to_torch(obj)
    assert bytes(buf.tolist()) == (7).to_bytes(8, "little") + (0x1234).to_bytes(8, "little")
    result = pl.from_torch(SerdeWithPtr, buf)
    assert (result.value, result.ptr) == (7, 0x1234)
    assert pl.from_torch(SerdeWithPtr, pl.to_torch(SerdeWithPtr(value=1, ptr=None))).ptr is None


def test_validation_errors():
    foo = SerdeFoo(x=1, y=2)
    with pytest.raises(InvalidArgument, match="has no field"):
        SerdeFoo(unknown=1)
    with pytest.raises(InvalidType):
        pl.to_torch(object())
    with pytest.raises(InvalidType):
        pl.to_torch(SerdeFoo)
    with pytest.raises(InvalidType):
        pl.from_torch(SerdeFoo(), pl.to_torch(foo))
    with pytest.raises(InvalidType):
        pl.from_torch(SerdeFoo, [0] * 16)
    raw_i32 = torch.zeros(4, dtype=torch.int32)
    assert (pl.from_torch(SerdeFoo, raw_i32).x, pl.from_torch(SerdeFoo, raw_i32).y) == (0, 0)
    with pytest.raises(InvalidArgument, match="contiguous"):
        pl.from_torch(SerdeFoo, torch.zeros(32, dtype=torch.uint8)[::2])
    with pytest.raises(InvalidArgument, match="too small"):
        pl.from_torch(SerdeFoo, torch.zeros(8, dtype=torch.uint8))
    misaligned = torch.zeros(17, dtype=torch.uint8)[1:]
    assert (pl.from_torch(SerdeFoo, misaligned).x, pl.from_torch(SerdeFoo, misaligned).y) == (0, 0)
    with pytest.raises(NotSupported, match="scalar dtype"):
        pl.from_torch(SerdeBF16, torch.zeros(16, dtype=torch.uint8))

    with pytest.raises(InvalidType):
        pl.to_torch(SerdeWithPtr(value=1, ptr=True))
