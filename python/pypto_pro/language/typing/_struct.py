# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side struct metadata and value serialization for ``@pl.struct`` classes."""

from __future__ import annotations

import struct as _struct
from typing import TYPE_CHECKING, Any, TypeVar

from pypto.pypto_impl import ir

from ..._errors import InvalidArgument, InvalidType, InvalidVal, NotSupported
from .struct import _struct_type_of

if TYPE_CHECKING:
    import torch

_T = TypeVar("_T")


_FORMATS = {
    ir.DataType.BOOL: "?",
    ir.DataType.INT8: "b",
    ir.DataType.UINT8: "B",
    ir.DataType.INT16: "h",
    ir.DataType.UINT16: "H",
    ir.DataType.INT32: "i",
    ir.DataType.UINT32: "I",
    ir.DataType.INT64: "q",
    ir.DataType.UINT64: "Q",
    ir.DataType.FP32: "f",
    ir.DataType.FP64: "d",
}


def _write_scalar(ty: ir.ScalarType, value: Any, path: str, buf: bytearray, offset: int) -> None:
    fmt = _FORMATS.get(ty.dtype)
    if fmt is None:
        raise NotSupported(f"Unsupported scalar dtype {ty.dtype}")

    if ty.dtype == ir.DataType.BOOL:
        if not isinstance(value, bool):
            raise InvalidType(f"Field '{path}' expects a bool, got {value!r}")
    elif ty.dtype.is_float():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidType(f"Field '{path}' expects a float, got {value!r}")
    elif isinstance(value, bool) or not isinstance(value, int):
        raise InvalidType(f"Field '{path}' expects an integer, got {value!r}")

    try:
        _struct.pack_into(f"<{fmt}", buf, offset, value)
    except (OverflowError, _struct.error) as error:
        raise InvalidType(f"Field '{path}' value {value!r} does not fit {ty.dtype}: {error}") from None


def _write(ty: ir.Type, cls: type, value: Any, path: str, buf: bytearray, offset: int = 0) -> None:
    """Validate and serialize each field in one pass."""
    if isinstance(ty, ir.ScalarType):
        _write_scalar(ty, value, path, buf, offset)
    elif isinstance(ty, ir.ArrayType):
        if not isinstance(value, (list, tuple)):
            raise InvalidType(f"Field '{path}' expects a list or tuple, got {value!r}")
        if len(value) != ty.length:
            raise InvalidVal(f"Field '{path}' expects {ty.length} element(s), got {len(value)}")
        element = ty.type
        stride = ir.sizeof(element)
        for index, item in enumerate(value):
            _write(element, cls, item, f"{path}[{index}]", buf, offset + index * stride)
    elif isinstance(ty, ir.StructType):
        if not isinstance(value, cls):
            raise InvalidType(f"Field '{path}' expects an instance of '{ty.name}', got {type(value).__name__}")
        for name, (field_type, child) in cls.__pypto_host_fields__.items():
            field_path = f"{path}.{name}"
            try:
                item = getattr(value, name)
            except AttributeError:
                raise InvalidVal(f"Field '{field_path}' is missing") from None
            start = offset + ir.offsetof(ty, name)
            _write(field_type, child, item, field_path, buf, start)
    elif isinstance(ty, ir.PtrType):
        pointer = 0 if value is None else value
        if isinstance(pointer, bool) or not isinstance(pointer, int):
            raise InvalidType(f"Field '{path}' expects a pointer address or None, got {value!r}")
        try:
            _struct.pack_into("<Q", buf, offset, pointer)
        except (OverflowError, _struct.error) as error:
            raise InvalidType(f"Field '{path}' value {value!r} does not fit a pointer: {error}") from None
    else:
        raise NotSupported(f"Field '{path}' has unsupported type {ty}")


def _read(ty: ir.Type, cls: type, buf: bytes, offset: int = 0) -> Any:
    """Decode a field from the serialized struct layout."""
    if isinstance(ty, ir.ScalarType):
        fmt = _FORMATS.get(ty.dtype)
        if fmt is None:
            raise NotSupported(f"Unsupported scalar dtype {ty.dtype}")
        return _struct.unpack_from(f"<{fmt}", buf, offset)[0]
    if isinstance(ty, ir.ArrayType):
        element = ty.type
        stride = ir.sizeof(element)
        return [_read(element, cls, buf, offset + index * stride) for index in range(ty.length)]
    if isinstance(ty, ir.StructType):
        obj = cls.__new__(cls)
        for name, (field_type, child) in cls.__pypto_host_fields__.items():
            start = offset + ir.offsetof(ty, name)
            setattr(obj, name, _read(field_type, child, buf, start))
        return obj
    if isinstance(ty, ir.PtrType):
        pointer = _struct.unpack_from("<Q", buf, offset)[0]
        return None if pointer == 0 else pointer
    raise NotSupported(f"Unsupported field type: {ty}")


def to_torch(obj: Any, device: Any = None) -> torch.Tensor:
    """Serialize a declared struct into a fresh CPU or NPU byte tensor."""
    import torch

    ty = _struct_type_of(type(obj))
    if ty is None:
        raise InvalidType(f"{obj!r} is not a declared @pl.struct instance")
    buf = bytearray(ir.sizeof(ty))
    _write(ty, type(obj), obj, ty.name, buf)
    tensor = torch.frombuffer(buf, dtype=torch.uint8)
    if device is None:
        return tensor
    return tensor.to(device=device)


def from_torch(struct_type: type[_T], tensor: torch.Tensor) -> _T:
    """Decode the first sizeof(struct_type) bytes into a new host instance."""
    import torch

    ty = _struct_type_of(struct_type)
    if ty is None:
        raise InvalidType(f"{struct_type!r} is not a declared @pl.struct class")
    if not isinstance(tensor, torch.Tensor):
        raise InvalidType(f"Expected a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_contiguous():
        raise InvalidArgument("Struct tensor must be contiguous")
    size = ir.sizeof(ty)
    if tensor.nbytes < size:
        raise InvalidArgument(f"Struct tensor is too small: need at least {size} byte(s), got {tensor.nbytes}")
    buf = bytes(tensor.view(-1).view(torch.uint8)[:size].cpu().tolist())
    return _read(ty, struct_type, buf)
