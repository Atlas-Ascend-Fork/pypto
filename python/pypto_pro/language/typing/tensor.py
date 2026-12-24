# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tensor wrapper type for PyPTO Language DSL."""

from __future__ import annotations

__all__ = ["Tensor"]


from collections.abc import Sequence

from pypto.pypto_impl.ir import DataType, Expr, Layout
from pypto_pro.language.typing.direction import Local, TensorDirection
from pypto_pro.language.typing.shape import _ShapePolicy

from ..._errors import InvalidOperation, InvalidType

EllipsisType = type(Ellipsis)


class Tensor:
    """Tensor type for PyPTO Language DSL.

    This class serves dual purposes:
    1. Type annotation helper for function signatures
    2. Runtime wrapper around IR Expr/Call objects

    Annotation mode (used in type hints):
        x: pl.Tensor[[64, 128], pl.DT_FP16]
        y: pl.Tensor[[64, 128], pl.DT_FP16, pl.NZ]

    Runtime mode (wraps IR expressions):
        tensor = pl.make_tensor(src, [64, 128], [128, 1], dtype=pl.DT_FP32)
        # Returns Tensor wrapping the Call expression

    Examples:
        >>> import pypto_pro.language as pl
        >>>
        >>> @pl.jit
        ... def my_func(
        ...     x: pl.Tensor[[64, 128], pl.DT_FP16, pl.NZ],
        ...     out: pl.Tensor[[64, 128], pl.DT_FP32],
        ... ):
        ...     # Build the kernel body with explicit tile operations.
        ...     ...
    """

    def __init__(
        self,
        shape: Sequence[int | _ShapePolicy | EllipsisType] | None = None,
        dtype: DataType | None = None,
        expr: Expr | TensorDirection | None = None,
        layout: Layout | None = None,
        _annotation_only: bool = False,
    ):
        """Initialize Tensor.

        Args:
            shape: Shape (for annotation mode)
            dtype: Data type (for annotation mode)
            expr: IR expression to wrap, or Input/Output in a call-style annotation
            layout: Optional tensor layout (ND, NZ, NCHW or NCDHW). ``pl.DN`` cannot be
            declared explicitly; DN access is
                inferred from a descending ``load``/``load_tile`` order or a single-column Tile transfer.
            _annotation_only: Whether this is annotation-only mode
        """
        if isinstance(expr, TensorDirection):
            if expr is Local:
                raise InvalidType("Local can only annotate simd_tile Tile parameters, not Tensor annotations")
            if shape is None or dtype is None:
                raise ValueError("Tensor direction is only valid for annotation arguments")
            expr = None
            _annotation_only = True

        if expr is not None:
            if _annotation_only or shape is not None or dtype is not None:
                raise InvalidOperation("Runtime Tensor wrapping cannot include annotation arguments")
            self.expr = expr
            self.shape = None
            self.dtype = None
            self.layout = None
        elif shape is not None and dtype is not None:
            self.shape = shape
            self.dtype = dtype
            self.layout = layout
            self.expr = None
        else:
            raise InvalidType(
                "Tensor must be initialized with either (shape, dtype) for annotations or expr for runtime wrapping"
            )

    @classmethod
    def __class_getitem__(cls, item: tuple) -> "Tensor":
        """Enable Tensor[[shape], dtype] and extended subscript syntax."""
        if not isinstance(item, tuple) or len(item) not in (2, 3, 4):
            raise InvalidType("Tensor requires shape, dtype, optional layout and pl.Input/pl.Output")

        # TypeResolver validates the layout and records direction from the annotation AST.
        shape, dtype, *options = item
        if any(option is Local for option in options):
            raise InvalidType("Local can only annotate simd_tile Tile parameters, not Tensor annotations")
        layouts = [option for option in options if not isinstance(option, TensorDirection)]
        if len(layouts) > 1:
            raise InvalidType("Tensor layout can be specified only once")
        return cls(shape, dtype, layout=layouts[0] if layouts else None, _annotation_only=True)

    def __repr__(self) -> str:
        """String representation."""
        if self.expr is not None:
            return f"Tensor(expr={self.expr})"
        if self.layout is not None:
            return f"Tensor[[{self.shape}], {self.dtype}, {self.layout}]"
        return f"Tensor[[{self.shape}], {self.dtype}]"

    def unwrap(self) -> Expr:
        """Get underlying IR expression.

        Returns:
            The wrapped Expr/Call object

        Raises:
            ValueError: If called on an annotation-only Tensor
        """
        if self.expr is None:
            raise InvalidOperation("Cannot unwrap annotation-only Tensor (used in type hints)")
        return self.expr
