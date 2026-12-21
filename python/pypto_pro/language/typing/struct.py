# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Struct declaration and fixed-size array annotations for the PyPTO DSL.

``@pl.struct`` turns a plain class into a nominal, registered ``ir.StructType``;
see :func:`struct` for the decorator and kernel forms.

Every field annotation must resolve to a storable IR type: an explicit
``pl.DT_*`` dtype, ``pl.Array``, a pointer type, or another ``@pl.struct``
class. A field that names another struct requires that struct to be declared
(and therefore registered) before the class that uses it, so registration order
is a valid C++ definition order.
"""

from __future__ import annotations

__all__ = ["Array", "alignof", "declare_struct", "offsetof", "sizeof", "struct", "struct_array"]


import inspect
import re
import sys
from types import SimpleNamespace
from typing import Any

from pypto.pypto_impl import ir
from pypto.pypto_impl.ir import DataType

from ..._errors import InvalidArgument, InvalidOperation, InvalidType, InvalidVal, NotSupported
from ...ir._utils import require_scalar_dtype
from .._cpp_keywords import CPP_KEYWORDS
from .ptr import Ptr

_STRUCT_TYPE_ATTR = "__pypto_struct_type__"
_CPP_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Canonical struct declarations, matching the frontend lifetime.
_struct_types: dict[str, ir.StructType] = {}


def _register_struct(struct_type: ir.StructType) -> ir.StructType:
    """Return the canonical declaration, registering *struct_type* if it is new."""
    existing = _struct_types.get(struct_type.name)
    if existing is None:
        _struct_types[struct_type.name] = struct_type
        return struct_type
    if not ir.structural_equal(existing, struct_type, enable_auto_mapping=False):
        raise InvalidVal(
            f"Conflicting schema for struct '{struct_type.name}': previously declared at "
            f"{existing.span}, redeclared at {struct_type.span}",
        )
    return existing


def _declaration_span(cls: type) -> ir.Span:
    """Best-effort source span of the class declaration."""
    try:
        source_lines, start = inspect.getsourcelines(cls)
        filename = inspect.getfile(cls)
    except (OSError, TypeError):
        return ir.Span.unknown()
    if not source_lines:
        return ir.Span.unknown()
    first_line = source_lines[0]
    begin_column = len(first_line) - len(first_line.lstrip()) + 1
    return ir.Span(filename, start, begin_column, start + len(source_lines) - 1, -1)


def _check_cpp_identifier(name: str, what: str) -> None:
    if not isinstance(name, str) or _CPP_IDENTIFIER.fullmatch(name) is None:
        raise InvalidArgument(f"{what} '{name}' must be a valid C++ identifier")
    if name in CPP_KEYWORDS:
        raise InvalidOperation(
            f"{what} '{name}' is a C++ keyword and cannot be used as a struct "
            f"type name or field name",
            hint=f"Rename it, e.g. '{name}_'",
        )


def _struct_type_of(value: Any) -> ir.StructType | None:
    """Return the registered struct type attached to a ``@pl.struct`` class."""
    if not isinstance(value, type):
        return None
    struct_type = vars(value).get(_STRUCT_TYPE_ATTR)
    if not isinstance(struct_type, ir.StructType):
        return None
    registered = _struct_types.get(struct_type.name)
    if registered is None or not ir.structural_equal(registered, struct_type, enable_auto_mapping=False):
        return None
    return struct_type


def _is_storable(type_: ir.Type) -> bool:
    if isinstance(type_, (ir.ScalarType, ir.StructType)):
        return True
    if isinstance(type_, ir.ArrayType):
        return _is_storable(type_.type)
    if isinstance(type_, ir.PtrType):
        return _is_storable(type_.type)
    return False


def _to_ir_type(value: Any, context: str) -> ir.Type:
    """Resolve one field annotation to its IR type."""
    if isinstance(value, ir.Type):
        return value
    if isinstance(value, DataType):
        return ir.ScalarType(value)
    struct_type = _struct_type_of(value)
    if struct_type is not None:
        return struct_type
    if isinstance(value, Ptr):
        if value.dtype is None or not getattr(value, "_annotation_only", False):
            raise InvalidType(f"{context} must be an annotation-only pointer type")
        return ir.PtrType(_to_ir_type(value.dtype, context))
    raise InvalidType(
        f"{context} must be an IR type: a dtype (e.g. pl.DT_UINT32), "
        f"pl.Array[..., dtype], a pointer type, or another @pl.struct class; "
        f"got {value!r}",
    )


class _StructArrayType(ir.ArrayType):
    """Keep the Python leaf class on the annotation for host deserialization."""

    def __init__(self, element: ir.Type, length: int, struct_class: type):
        super().__init__(element, length)
        self.struct_class = struct_class


def _host_class(annotation: Any) -> type | None:
    if isinstance(annotation, _StructArrayType):
        return annotation.struct_class
    return annotation if isinstance(annotation, type) else None


def _array_type(size: Any, element: Any) -> ir.ArrayType:
    element_type = _to_ir_type(element, "pl.Array element type")
    if not _is_storable(element_type):
        raise InvalidType(
            f"pl.Array element type must be a scalar, struct, array or pointer type; "
            f"got {element_type}",
        )
    if isinstance(size, bool):
        raise InvalidArgument("pl.Array size must be an integer, got bool")
    dims = list(size) if isinstance(size, (tuple, list)) else [size]
    if not dims:
        raise InvalidArgument("pl.Array requires at least one dimension")
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise InvalidArgument(f"pl.Array dimensions must be integers, got {dim!r}")
        if dim <= 0:
            raise InvalidArgument(f"pl.Array dimension must be positive, got {dim}")
    result = element_type
    for dim in reversed(dims[1:]):
        result = ir.ArrayType(result, dim)
    child = _host_class(element)
    if child is not None:
        return _StructArrayType(result, dims[0], child)
    return ir.ArrayType(result, dims[0])


class Array:
    """Fixed-size array annotation: ``pl.Array[N, T]`` or ``pl.Array[(M, N), T]``."""

    def __class_getitem__(cls, item: Any) -> ir.ArrayType:
        if not isinstance(item, tuple) or len(item) != 2:
            raise InvalidType(
                "pl.Array requires [size, type], e.g. pl.Array[8, pl.DT_UINT32] "
                "or pl.Array[(4, 8), pl.DT_UINT32]",
            )
        size, element = item
        return _array_type(size, element)


def _annotations_of(cls: type) -> dict[str, Any]:
    try:
        if hasattr(inspect, "get_annotations"):
            return inspect.get_annotations(cls, eval_str=True)
        annotations = dict(getattr(cls, "__annotations__", {}))
        module = sys.modules.get(cls.__module__)
        namespace = getattr(module, "__dict__", {})
        return {
            name: eval(annotation, namespace, dict(vars(cls)))  # noqa: S307 - evaluates the user's own annotation
            if isinstance(annotation, str)
            else annotation
            for name, annotation in annotations.items()
        }
    except NameError as error:
        raise InvalidType(f"Cannot resolve the annotations of struct '{cls.__name__}': {error}") from error


def _check_registered(struct_type: ir.StructType, owner: str, field: str) -> None:
    registered = _struct_types.get(struct_type.name)
    if registered is None:
        raise InvalidType(
            f"Struct '{owner}' field '{field}' uses struct type '{struct_type.name}', "
            f"which must be declared with @pl.struct before it is used",
            hint=f"Declare '{struct_type.name}' with @pl.struct before '{owner}'",
        )
    if not ir.structural_equal(registered, struct_type, enable_auto_mapping=False):
        raise InvalidVal(
            f"Struct '{owner}' field '{field}' uses a schema for '{struct_type.name}' "
            f"that differs from the registered declaration",
        )


def _check_scalar_dtypes(type_: ir.Type, context: str) -> None:
    """Reject storage-only scalar formats that have no C type in struct storage."""
    if isinstance(type_, ir.ScalarType):
        require_scalar_dtype(type_.dtype, subject=context)
    elif isinstance(type_, ir.ArrayType):
        _check_scalar_dtypes(type_.type, context)
    elif isinstance(type_, ir.PtrType):
        _check_scalar_dtypes(type_.type, context)


def _check_dependencies(type_: ir.Type, owner: str, field: str) -> None:
    if isinstance(type_, ir.StructType):
        _check_registered(type_, owner, field)
    elif isinstance(type_, ir.ArrayType):
        _check_dependencies(type_.type, owner, field)
    elif isinstance(type_, ir.PtrType):
        _check_dependencies(type_.type, owner, field)


def _host_init(__self: Any, **kwargs: Any) -> None:
    """Set only explicitly supplied fields. Omitted fields remain uninitialized."""
    fields = type(__self).__pypto_host_fields__
    unknown = kwargs.keys() - fields.keys()
    if unknown:
        raise InvalidArgument(f"Struct '{type(__self).__name__}' has no field(s): {', '.join(sorted(unknown))}")
    for name, value in kwargs.items():
        setattr(__self, name, value)


def declare_struct(cls: type, *, external: bool = False) -> type:
    """Register *cls* as a nominal struct type and return the class itself."""
    if not isinstance(cls, type):
        raise InvalidType(f"@pl.struct requires a class, got {cls!r}")
    _check_cpp_identifier(cls.__name__, "struct type name")

    host_fields = {}
    fields: list[ir.StructField] = []
    annotations = _annotations_of(cls)
    if external:
        if annotations:
            raise InvalidType(f"External struct '{cls.__name__}' must not declare fields")
    else:
        for field_name, annotation in annotations.items():
            _check_cpp_identifier(field_name, "struct field name")
            field_type = _to_ir_type(annotation, f"Struct '{cls.__name__}' field '{field_name}'")
            if not _is_storable(field_type):
                raise InvalidType(
                    f"Struct '{cls.__name__}' field '{field_name}' must be a scalar, struct, "
                    f"array or pointer type; got {field_type}",
                )
            _check_scalar_dtypes(field_type, f"Struct '{cls.__name__}' field '{field_name}'")
            _check_dependencies(field_type, cls.__name__, field_name)
            fields.append(ir.StructField(field_name, field_type))
            host_fields[field_name] = (field_type, _host_class(annotation))

    struct_type = _register_struct(
        ir.StructType(cls.__name__, fields, _declaration_span(cls), is_external=external)
    )
    setattr(cls, _STRUCT_TYPE_ATTR, struct_type)
    cls.__pypto_host_fields__ = host_fields
    if not external and cls.__init__ is object.__init__:
        cls.__init__ = _host_init
    return cls


def _resolve_layout_type(value: Any) -> ir.Type:
    """Resolve a Python value to the IR type used by native layout queries."""
    struct_type = _struct_type_of(value if isinstance(value, type) else type(value))
    if struct_type is not None:
        return struct_type
    return _to_ir_type(value, "layout type")


def sizeof(type: Any) -> int:
    """Return the padded storage byte size of an IR type or declared struct.

    Supported types are byte-aligned scalar types, fixed-size arrays and declared
    struct types. Decorated ``@pl.struct`` classes and their instances, ``pl.DT_*``
    values, and existing IR types are accepted.
    """
    return ir.sizeof(_resolve_layout_type(type))


def alignof(type: Any) -> int:
    """Return the natural alignment in bytes of an IR type or declared struct."""
    return ir.alignof(_resolve_layout_type(type))


def offsetof(type: Any, field: str) -> int:
    """Return the byte offset of a simple field name in a declared struct."""
    resolved = _resolve_layout_type(type)
    if not isinstance(resolved, ir.StructType):
        raise InvalidType(
            f"pl.offsetof() requires a declared @pl.struct class, instance, or ir.StructType; got {resolved!r}",
        )
    if not isinstance(field, str):
        raise InvalidType(f"pl.offsetof() field must be a string, got {field!r}")
    return ir.offsetof(resolved, field)


def struct(*args: Any, external: bool = False, **kwargs: Any) -> Any:
    """Declare a nominal struct type.

    Decorator form: ``@pl.struct`` registers the class as an ``ir.StructType`` in
    the internal declaration registry and returns the class unchanged::

        @pl.struct
        class Segment:
            src: pl.DT_UINT64
            retry: pl.DT_INT64
            ratio: pl.DT_FP32
            flags: pl.Array[8, pl.DT_UINT32]

    ``@pl.struct(external=True)`` declares an external struct whose complete C++
    definition comes from runtime headers; it must not declare fields.

    Every field annotation must be an explicit storable IR type: a ``pl.DT_*``
    dtype, ``pl.Array``, a pointer type, or another ``@pl.struct`` class. A field
    that names another struct requires that struct to be declared with
    ``@pl.struct`` first.

    Inside a kernel, ``pl.struct("StructName", field=val, ...)`` requires exactly
    one string-literal name. The parser lowers it to kernel-local struct storage
    and field stores. This runtime helper also accepts fields without a name, but
    that form cannot be parsed as a kernel struct.
    """
    if not args and not kwargs and external:
        return lambda cls: declare_struct(cls, external=True)
    if len(args) == 1 and isinstance(args[0], type) and not kwargs and not external:
        return declare_struct(args[0])
    if not args and not kwargs:
        raise NotSupported(
            "pl.struct() is not supported; use '@pl.struct' on a class or "
            "pl.struct(\"Name\", field=value, ...) with a struct type name",
        )
    if args:
        # Discard the leading name positionally at runtime; the parser uses the AST
        # to extract it during IR generation.
        _name = args[0]  # kept for clarity; not used at runtime
        return SimpleNamespace(**kwargs)
    return SimpleNamespace(**kwargs)


def struct_array(size: int, *args: Any, **kwargs: Any) -> Any:
    """Create a struct array.

    Two forms are accepted:
      - Legacy: ``pl.struct_array(N, field=val, ...)``
      - With name: ``pl.struct_array(N, "StructName", field=val, ...)``
    """
    return [SimpleNamespace(**kwargs) for _ in range(size)]
