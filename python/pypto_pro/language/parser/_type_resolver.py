# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type annotation resolution for IR parsing."""

from __future__ import annotations

__all__ = ["TypeResolver"]


import ast
from collections.abc import Callable
import logging
import typing
from typing import TYPE_CHECKING, Any

from pypto.pypto_impl import ir
from pypto.pypto_impl.ir import DataType
from pypto_pro.language.typing.direction import Local, TensorDirection

from ..._errors import (
    InvalidArgument,
    InvalidFormat,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
    PyptoProError,
    message_of,
)
from ._expr_evaluator import ExprEvaluator

if TYPE_CHECKING:
    from pypto_pro.runtime.shape_policy import BoundKernelSignature, TensorShapeSpec

    from ._span_tracker import SpanTracker


logger = logging.getLogger(__name__)


class TypeResolver:
    """Resolves Python type annotations to IR types."""

    _DTYPE_MAP: dict[str, DataType] = {
        "DT_FP4": DataType.FP4,
        "DT_FP8E4M3FN": DataType.FP8E4M3FN,
        "DT_FP8E5M2": DataType.FP8E5M2,
        "DT_FP8E8M0": DataType.FP8E8M0,
        "DT_FP8E6M2": DataType.FP8E6M2,
        "DT_FP4E2M1": DataType.FP4E2M1,
        "DT_FP4E1M2": DataType.FP4E1M2,
        "DT_FP16": DataType.FP16,
        "DT_FP32": DataType.FP32,
        "DT_BF16": DataType.BF16,
        "DT_HF4": DataType.HF4,
        "DT_HF8": DataType.HF8,
        "DT_HF4_SCALE": DataType.HF4_SCALE,
        "DT_INT4": DataType.INT4,
        "DT_INT8": DataType.INT8,
        "DT_INT16": DataType.INT16,
        "DT_INT32": DataType.INT32,
        "DT_INT64": DataType.INT64,
        "DT_UINT4": DataType.UINT4,
        "DT_UINT8": DataType.UINT8,
        "DT_UINT16": DataType.UINT16,
        "DT_UINT32": DataType.UINT32,
        "DT_UINT64": DataType.UINT64,
        "DT_BOOL": DataType.BOOL,
    }

    _SCALAR_UNSUPPORTED_DTYPE_NAMES: frozenset[str] = frozenset(
        {
            "DT_FP4",
            "DT_FP8E4M3FN",
            "DT_FP8E5M2",
            "DT_FP8E8M0",
            "DT_FP8E6M2",
            "DT_FP4E2M1",
            "DT_FP4E1M2",
            "DT_INT4",
            "DT_UINT4",
            "DT_HF4",
            "DT_HF8",
        }
    )

    _LAYOUT_MAP: dict[str, "ir.Layout"] = {
        "ND": ir.Layout.ND,
        "NZ": ir.Layout.NZ,
        "NCHW": ir.Layout.NCHW,
        "NCDHW": ir.Layout.NCDHW,
        "HIF4_A_ZZ": ir.Layout.HIF4_A_ZZ,
        "HIF4_B_NN": ir.Layout.HIF4_B_NN,
        "HIF4_SCALE_ND": ir.Layout.HIF4_SCALE_ND,
        "HIF4_SCALE_DN": ir.Layout.HIF4_SCALE_DN,
    }

    def __init__(
        self,
        expr_evaluator: ExprEvaluator,
        scope_lookup: Callable[[str], Any | None] | None = None,
        span_tracker: "SpanTracker | None" = None,
        bound_signature: "BoundKernelSignature | None" = None,
    ):
        """Initialize type resolver.

        Args:
            expr_evaluator: Evaluator for resolving expressions from closure variables
            scope_lookup: Callback to look up variables in the parser scope
                (for Scalar IR vars used in inline annotations)
            span_tracker: Optional span tracker for accurate source locations
        """
        self.expr_evaluator = expr_evaluator
        self.scope_lookup = scope_lookup
        self.span_tracker = span_tracker
        self.bound_signature = bound_signature
        self._parameter_name: str | None = None
        self._parameter_index: int | None = None
        self._callsite_type: ir.Type | None = None
        self.param_directions: dict[int, TensorDirection] = {}

    @staticmethod
    def _resolve_shape_spec_and_rank(
        name: str,
        index: int,
        shape_annotation,
        actual: ir.TensorType,
        span,
    ) -> tuple["TensorShapeSpec", bool]:
        """Create TensorShapeSpec from annotation and check rank against actual shape."""
        from pypto_pro.runtime.shape_policy import TensorShapeSpec

        try:
            shape_spec = TensorShapeSpec.from_annotation(name, index, shape_annotation)
        except (TypeError, ValueError) as exc:
            raise InvalidShape(
                message_of(exc),
                span=span,
                parser_retry=True,
            ) from exc

        explicit_rank = len(shape_spec.dimensions) - (1 if shape_spec.has_ellipsis else 0)
        rank_matches = (
            len(actual.shape) >= explicit_rank if shape_spec.has_ellipsis else len(actual.shape) == explicit_rank
        )
        return shape_spec, rank_matches, explicit_rank

    @classmethod
    def to_ir_shape(cls, shape: list[int | ir.Expr]) -> list[int] | list[ir.Expr]:
        """Convert shape to format accepted by IR constructors.

        TensorType accepts either list[int] or list[Expr], not mixed.
        When the shape contains any Expr elements, all int elements are
        converted to ConstInt.

        Args:
            shape: Mixed list of int and ir.Expr dimensions

        Returns:
            Pure int list or pure Expr list
        """
        if all(isinstance(d, int) for d in shape):
            return shape

        # Convert all to Expr
        return [ir.ConstInt(d, DataType.INT64, ir.Span.unknown()) if isinstance(d, int) else d for d in shape]

    @classmethod
    def dtype_from_value(cls, value: int) -> DataType | None:
        """Resolve a DataType enum from its integer value."""
        for dtype in cls._DTYPE_MAP.values():
            if int(dtype) == value:
                return dtype
        return None

    @classmethod
    def _get_type_name(cls, node: ast.expr) -> str | None:
        """Extract the type name from an AST node referencing Tensor or Ptr.

        Handles both ``pl.Tensor`` (ast.Attribute) and bare ``Tensor`` (ast.Name).

        Args:
            node: AST expression to check

        Returns:
            Type name string if recognized, None otherwise
        """
        if isinstance(node, ast.Attribute) and node.attr in ("Tensor", "Ptr"):
            return node.attr
        if isinstance(node, ast.Name) and node.id in ("Tensor", "Ptr"):
            return node.id
        return None

    @classmethod
    def _validate_shape_value(cls, value: Any, source_name: str, span: ir.Span) -> list[int | ir.Expr]:
        """Validate a Python value as a shape (list/tuple of positive integers).

        Args:
            value: Python value to validate
            source_name: Description of value source for error messages
            span: Source span for error messages

        Returns:
            List of shape dimensions
        """
        if not isinstance(value, (list, tuple)):
            raise InvalidType(
                f"Shape '{source_name}' must be a list or tuple, got {type(value).__name__}",
                span=span,
                hint="Use a list like [64, 128] or a variable holding a list",
                parser_retry=True,
            )

        dims: list[int | ir.Expr] = []
        for i, elem in enumerate(value):
            if type(elem) is not int or elem <= 0:
                raise InvalidType(
                    f"Shape '{source_name}' element {i} must be a positive integer, got {elem!r}",
                    span=span,
                    parser_retry=True,
                )
            dims.append(elem)
        return dims

    @classmethod
    def _validate_dim_value(cls, value: Any, source_name: str, span: ir.Span) -> int | ir.Expr:
        """Validate a Python value as a single shape dimension.

        Args:
            value: Python value to validate
            source_name: Description of value source for error messages
            span: Source span for error messages

        Returns:
            int for static dimension, ir.Expr for dynamic
        """
        if type(value) is int and value > 0:
            return value
        raise InvalidType(
            f"Shape variable '{source_name}' must be a positive integer, got {value!r}",
            span=span,
            parser_retry=True,
        )

    def resolve_param_type(
        self,
        type_node: ast.expr,
        parameter_name: str | None = None,
        parameter_index: int | None = None,
        callsite_type: ir.Type | None = None,
    ) -> "ir.Type":
        """Resolve AST type annotation to ir.Type for function parameters.

        Args:
            type_node: AST expression representing the type annotation
            parameter_name: Source parameter name used by shape policies
            parameter_index: Stable parameter position used by direction metadata
            callsite_type: Actual argument type used to bind VF parameter shapes

        Returns:
            Resolved IR type

        Raises:
            NotSupported: If the annotation is a tuple, which a parameter cannot be
        """
        if parameter_index is not None:
            self.param_directions.pop(parameter_index, None)

        previous_parameter = self._parameter_name
        previous_index = self._parameter_index
        previous_callsite = self._callsite_type
        self._parameter_name = parameter_name
        self._parameter_index = parameter_index
        self._callsite_type = callsite_type
        try:
            resolved = self.resolve_type(type_node)
        finally:
            self._parameter_name = previous_parameter
            self._parameter_index = previous_index
            self._callsite_type = previous_callsite
        if isinstance(resolved, ir.TupleType):
            raise NotSupported(
                "Parameter type cannot be a tuple",
                span=self._get_span(type_node),
                hint="Tuple types are only supported as return types",
                parser_retry=True,
            )

        return resolved

    def annotation_has_shape_policy(self, type_node: ast.expr | None) -> bool:
        """Return whether an annotation contains DYNAMIC, STATIC, or ellipsis."""
        if type_node is None:
            return False
        for node in ast.walk(type_node):
            if isinstance(node, ast.Attribute) and node.attr in {"DYNAMIC", "STATIC"}:
                return True
            if isinstance(node, ast.Name) and node.id in {"DYNAMIC", "STATIC"}:
                return True
            if isinstance(node, ast.Constant) and node.value is Ellipsis:
                return True
        success, annotation = self.expr_evaluator.try_eval_expr(type_node)
        if success:
            from pypto_pro.language.typing.shape import _ShapePolicy
            from pypto_pro.language.typing.tensor import Tensor

            def contains_policy(value: Any) -> bool:
                if isinstance(value, Tensor):
                    return any(isinstance(dim, _ShapePolicy) or dim is Ellipsis for dim in value.shape)
                return any(contains_policy(item) for item in typing.get_args(value))

            return contains_policy(annotation)
        return False

    def validate_policy_parameter_type(
        self,
        type_node: ast.expr,
        parameter_name: str,
        actual: ir.Type,
    ) -> None:
        """Validate a policy-bearing helper annotation against its call-site type."""
        success, annotation = self.expr_evaluator.try_eval_expr(type_node)
        if not success:
            raise InvalidVal(
                f"Cannot evaluate annotation for helper parameter '{parameter_name}'",
                span=self._get_span(type_node),
                parser_retry=True,
            )
        from pypto_pro.language.typing.tensor import Tensor
        from pypto_pro.runtime.shape_policy import FixedDim, StaticDim, StaticTail

        if not isinstance(annotation, Tensor) or not isinstance(actual, ir.TensorType):
            raise InvalidArgument(
                f"Helper parameter '{parameter_name}' policy annotation requires a Tensor argument",
                span=self._get_span(type_node),
                parser_retry=True,
            )
        if annotation.layout is not None:
            self._validate_tensor_layout(actual.shape, annotation.layout, type_node)
        if annotation.dtype != actual.dtype:
            raise InvalidType(
                f"Helper parameter '{parameter_name}' dtype mismatch: expected {annotation.dtype}, got {actual.dtype}",
                span=self._get_span(type_node),
                parser_retry=True,
            )
        shape_spec, rank_matches, explicit_rank = self._resolve_shape_spec_and_rank(
            parameter_name,
            0,
            annotation.shape,
            actual,
            self._get_span(type_node),
        )
        if not rank_matches:
            raise InvalidShape(
                f"Helper parameter '{parameter_name}' rank does not match {annotation.shape}",
                span=self._get_span(type_node),
                parser_retry=True,
            )
        explicit_rank = len(shape_spec.dimensions) - (1 if shape_spec.has_ellipsis else 0)
        for axis, dimension in enumerate(shape_spec.dimensions[:explicit_rank]):
            actual_dim = actual.shape[axis]
            if isinstance(dimension, FixedDim):
                if actual_dim.value != dimension.value:
                    raise InvalidShape(
                        f"Helper parameter '{parameter_name}' axis {axis} must equal {dimension.value}",
                        span=self._get_span(type_node),
                        parser_retry=True,
                    )
            elif isinstance(dimension, StaticDim) and actual_dim.value == -1:
                raise InvalidShape(
                    f"Helper parameter '{parameter_name}' STATIC axis {axis} requires a constant caller dimension",
                    span=self._get_span(type_node),
                    parser_retry=True,
                )
        if shape_spec.has_ellipsis:
            tail = shape_spec.dimensions[-1]
            if isinstance(tail, StaticTail):
                for axis in range(tail.start_axis, len(actual.shape)):
                    actual_dim = actual.shape[axis]
                    if actual_dim.value == -1:
                        raise InvalidShape(
                            f"Helper parameter '{parameter_name}' ellipsis axis {axis} "
                            "requires a constant caller dimension",
                            span=self._get_span(type_node),
                            parser_retry=True,
                        )

    def parse_shape(self, shape_node: ast.expr) -> list[int | ir.Expr]:
        """Parse shape from AST node.

        Supports integer literals, variable names that resolve to int values
        from the enclosing scope and Scalar IR
        variables from the parser scope, and arbitrary expressions that
        evaluate to lists/tuples via ExprEvaluator.

        Args:
            shape_node: AST node representing shape (tuple or list)

        Returns:
            List of shape dimensions (int for static, ir.Expr for dynamic)

        Raises:
            InvalidType: If the shape node is not a list, tuple, or variable
            InvalidArgument: If a shape variable does not resolve
        """
        if isinstance(shape_node, (ast.Tuple, ast.List)):
            return self._parse_dim_elements(shape_node.elts)

        # Handle variable name or arbitrary expression that resolves to a list/tuple
        if isinstance(shape_node, ast.Name):
            # Try eval first -> handles both simple names and expressions
            success, value = self.expr_evaluator.try_eval_expr(shape_node)
            if success:
                return self._validate_shape_value(value, shape_node.id, self._get_span(shape_node))
            raise InvalidArgument(
                f"Unknown shape variable: {shape_node.id}",
                span=self._get_span(shape_node),
                hint="Use a list like [64, 128] or a variable holding a list",
                parser_retry=True,
            )

        # Try evaluating arbitrary expressions (e.g., get_shape(), dims[0:2])
        success, value = self.expr_evaluator.try_eval_expr(shape_node)
        if success:
            return self._validate_shape_value(value, ast.unparse(shape_node), self._get_span(shape_node))

        raise InvalidType(
            f"Shape must be a list, tuple, or variable: {ast.unparse(shape_node)}",
            span=self._get_span(shape_node),
            hint="Use a list like [64, 128] or a variable holding a list",
            parser_retry=True,
        )

    def resolve_type(self, type_node: ast.expr) -> "ir.Type":
        """Resolve AST type annotation to an ir.Type.

        A ``tuple[T1, T2, ...]`` annotation resolves to a single ``ir.TupleType``.

        Args:
            type_node: AST expression representing the type annotation

        Returns:
            Corresponding IR type

        Raises:
            ValueError: If type annotation cannot be resolved
        """
        # Handle subscript notation: pl.Tensor[...], pl.Ptr[...], tuple[...]
        if isinstance(type_node, ast.Subscript):
            # Check for tuple[T1, T2, ...] return type annotation
            value = type_node.value
            if isinstance(value, ast.Name) and value.id == "tuple":
                return self._resolve_tuple_type(type_node)
            return self._resolve_subscript_type(type_node)

        # Handle pl.Tensor((64, 128), pl.DT_FP16) call notation
        if isinstance(type_node, ast.Call):
            return self._resolve_call_type(type_node)

        # A DT_* dtype is the scalar type annotation, e.g. pl.DT_INT64.
        if isinstance(type_node, ast.Attribute):
            dtype_name = type_node.attr
            if dtype_name.startswith("DT_") and dtype_name in self._DTYPE_MAP:
                dtype = self._DTYPE_MAP[dtype_name]
                if dtype_name in self._SCALAR_UNSUPPORTED_DTYPE_NAMES:
                    raise NotSupported(
                        f"Scalar type does not support dtype {dtype_name}; "
                        "low-precision types (FP4/FP4E2M1/FP4E1M2/FP8/FP8E4M3FN/FP8E5M2/"
                        "FP8E8M0/INT4/UINT4/HF4/HF8) are storage-only "
                        "and cannot be used in scalar expressions",
                        span=self._get_span(type_node),
                        hint="Use a supported scalar dtype: DT_BOOL, DT_INT8, DT_INT16, DT_INT32, "
                        "DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FP16, DT_BF16, DT_FP32",
                        parser_retry=True,
                    )
                return ir.ScalarType(dtype)
            raise InvalidType(
                f"Incomplete type annotation: {ast.unparse(type_node)}",
                span=self._get_span(type_node),
                hint="Use pl.Tensor[[shape], dtype], pl.Ptr[dtype], or a dtype like pl.DT_INT64 for scalars",
                parser_retry=True,
            )

        raise InvalidType(
            f"Unsupported type annotation: {ast.unparse(type_node)}",
            span=self._get_span(type_node),
            hint="Use pl.Tensor[[shape], dtype], pl.Ptr[dtype], or a dtype like pl.DT_INT64 for scalars",
            parser_retry=True,
        )

    def resolve_dtype(self, dtype_node: ast.expr) -> DataType:
        """Resolve dtype annotation.

        Args:
            dtype_node: AST node representing dtype

        Returns:
            DataType enum value

        Raises:
            ValueError: If dtype cannot be resolved
        """
        span = self._get_span(dtype_node)

        # Handle pl.DT_FP16, pl.DT_FP32, etc.
        if isinstance(dtype_node, ast.Attribute):
            dtype_name = dtype_node.attr
            if dtype_name in self._DTYPE_MAP:
                return self._DTYPE_MAP[dtype_name]

            # Distinguish DataType.UNKNOWN from pl.UNKNOWN for error message quality
            if isinstance(dtype_node.value, ast.Name) and dtype_node.value.id == "DataType":
                raise InvalidType(
                    f"Unknown DataType: {dtype_name}",
                    span=span,
                    hint="Use a valid dtype like pl.DT_FP32, pl.DT_INT32, etc. Available: "
                    f"{', '.join(self._DTYPE_MAP.keys())}",
                    parser_retry=True,
                )

            raise InvalidType(
                f"Unknown dtype: {dtype_name}",
                span=span,
                hint="Use a valid dtype like pl.DT_FP32, pl.DT_INT32, etc. Available: "
                f"{', '.join(self._DTYPE_MAP.keys())}",
                parser_retry=True,
            )

        # Handle simple name like FP16 (if imported directly) or variable from closure
        if isinstance(dtype_node, ast.Name):
            dtype_name = dtype_node.id
            if dtype_name in self._DTYPE_MAP:
                return self._DTYPE_MAP[dtype_name]

            # Try evaluating via ExprEvaluator for DataType values from closure
            success, value = self.expr_evaluator.try_eval_expr(dtype_node)
            if success:
                if isinstance(value, DataType):
                    return value
                raise InvalidType(
                    f"Dtype variable '{dtype_name}' must be a DataType, got {type(value).__name__}",
                    span=span,
                    hint="Use a valid dtype like pl.DT_FP32, pl.DT_INT32, etc.",
                    parser_retry=True,
                )

            raise InvalidType(
                f"Unknown dtype: {dtype_name}",
                span=span,
                hint="Use a valid dtype like pl.DT_FP32, pl.DT_INT32, etc. Available: "
                f"{', '.join(self._DTYPE_MAP.keys())}",
                parser_retry=True,
            )

        raise InvalidType(
            f"Cannot resolve dtype: {ast.unparse(dtype_node)}",
            span=span,
            hint="Use pl.DT_FP32, pl.DT_INT32, or other supported dtype constants",
            parser_retry=True,
        )

    @staticmethod
    def _bind_callsite_tensor_shape(spec: TensorShapeSpec, actual: ir.TensorType, span: ir.Span) -> list[ir.Expr]:
        """Bind STATIC and ellipsis axes while preserving fixed and dynamic dimensions."""
        from pypto_pro.runtime.shape_policy import DynamicDim, FixedDim, StaticDim, StaticTail

        shape = actual.shape
        explicit_rank = len(spec.dimensions) - (1 if spec.has_ellipsis else 0)
        if len(shape) < explicit_rank:
            raise InvalidShape(
                f"Tensor parameter '{spec.parameter_name}' requires at least "
                f"{explicit_rank} dimensions, got rank {len(shape)}",
                span=span,
                parser_retry=True,
            )

        def static_dim(axis: int, policy: str) -> ir.Expr:
            if shape[axis].value == -1:
                raise InvalidShape(
                    f"Tensor parameter '{spec.parameter_name}' {policy} axis {axis} "
                    "requires a constant caller dimension",
                    span=span,
                    parser_retry=True,
                )
            return shape[axis]

        result: list[ir.Expr] = []
        for axis, dim in enumerate(spec.dimensions):
            if isinstance(dim, FixedDim):
                result.append(ir.ConstInt(dim.value, DataType.INT64, span))
            elif isinstance(dim, DynamicDim):
                result.append(ir.ConstInt(-1, DataType.INT64, span))
            elif isinstance(dim, StaticDim):
                result.append(static_dim(axis, "STATIC"))
            elif isinstance(dim, StaticTail):
                result.extend(static_dim(i, "ellipsis") for i in range(axis, len(shape)))
        return result

    def _resolve_annotation_shape(self, shape_node: ast.expr, type_name: str) -> list[int] | list[ir.Expr]:
        """Resolve a shaped annotation, applying a bound tensor policy when present."""
        parameter_name = self._parameter_name
        if type_name != "Tensor" or parameter_name is None:
            return self.to_ir_shape(self.parse_shape(shape_node))

        span = self._get_span(shape_node)
        if self.bound_signature is not None:
            bound_tensor = self.bound_signature.get_tensor(parameter_name)
            if bound_tensor is not None:
                return bound_tensor.to_ir_shape(span)

        success, raw_shape = self.expr_evaluator.try_eval_expr(shape_node)
        if not success:
            raise InvalidShape(
                f"Cannot resolve shape policy for tensor parameter '{parameter_name}'",
                span=span,
                hint="Use DYNAMIC, STATIC, positive integers, or a final ellipsis",
                parser_retry=True,
            )

        from pypto_pro.runtime.shape_policy import TensorShapeSpec

        try:
            shape_spec = TensorShapeSpec.from_annotation(parameter_name, 0, raw_shape)
            if shape_spec.requires_binding:
                if isinstance(self._callsite_type, ir.TensorType):
                    return self._bind_callsite_tensor_shape(shape_spec, self._callsite_type, span)
                raise InvalidShape(
                    f"Tensor parameter '{parameter_name}' uses STATIC or ellipsis without a concrete shape binding",
                    span=span,
                    hint="Use @pl.jit with runtime arguments, or provide static_shapes for STATIC/ellipsis dimensions",
                    parser_retry=True,
                )
            return shape_spec.bind(None).to_ir_shape(span)
        except PyptoProError:
            logger.debug("Re-raising parse error in _resolve_annotation_shape", exc_info=True)
            raise
        except (TypeError, ValueError) as exc:
            raise InvalidShape(message_of(exc), span=span, parser_retry=True) from exc

    def _validate_tensor_layout(
        self,
        shape: list[int] | list[ir.Expr],
        layout: ast.expr | "ir.Layout",
        source_node: ast.expr | None = None,
    ) -> "ir.Layout":
        """Resolve and validate a Tensor layout and its shape constraints."""
        layout_node = layout if isinstance(layout, ast.expr) else None
        node = layout_node if layout_node is not None else source_node
        span = self._get_span(node) if node is not None else ir.Span.unknown()

        if layout_node is not None:
            success, layout = self.expr_evaluator.try_eval_expr(layout_node)
            if not success:
                layout_name = layout_node.attr if isinstance(layout_node, ast.Attribute) else ast.unparse(layout_node)
                raise InvalidArgument(
                    f"Unknown layout: {layout_name}",
                    span=span,
                    hint="Tensor only supports pl.ND, pl.NZ, pl.NCHW and pl.NCDHW",
                    parser_retry=True,
                )

        if not isinstance(layout, ir.Layout):
            if isinstance(layout_node, ast.Attribute):
                raise InvalidArgument(
                    f"Unknown layout: {layout_node.attr}",
                    span=span,
                    hint="Tensor only supports pl.ND, pl.NZ, pl.NCHW and pl.NCDHW",
                    parser_retry=True,
                )
            if layout_node is not None and not isinstance(layout_node, ast.Name):
                raise InvalidFormat(
                    f"Cannot resolve layout: {ast.unparse(layout_node)}",
                    span=span,
                    hint="Tensor only supports pl.ND, pl.NZ, pl.NCHW and pl.NCDHW",
                    parser_retry=True,
                )
            raise InvalidType(
                f"Tensor layout must be a Layout, got {type(layout).__name__}",
                span=span,
                hint="Tensor only supports pl.ND, pl.NZ, pl.NCHW and pl.NCDHW",
                parser_retry=True,
            )
        if layout not in self._LAYOUT_MAP.values():
            raise InvalidArgument(
                f"Unknown layout: {layout.name}",
                span=span,
                hint="Tensor only supports pl.ND, pl.NZ, pl.NCHW and pl.NCDHW",
                parser_retry=True,
            )

        if layout == ir.Layout.NZ and len(shape) < 2:
            raise InvalidShape(
                "NZ Tensor requires rank >= 2",
                span=span,
                parser_retry=True,
            )
        if layout == ir.Layout.NCHW and len(shape) != 4:
            raise InvalidShape(
                "NCHW Tensor requires rank 4 [N, C, H, W]",
                span=span,
                parser_retry=True,
            )
        if layout == ir.Layout.NCDHW and len(shape) != 5:
            raise InvalidShape(
                "NCDHW Tensor requires rank 5 [N, C, D, H, W]",
                span=span,
                parser_retry=True,
            )
        return layout

    def _resolve_tensor_direction(self, node: ast.expr) -> TensorDirection | None:
        """Resolve a public parameter role marker."""
        if isinstance(node, ast.Attribute):
            if node.attr not in {"Input", "Output", "Local"}:
                return None
        elif not isinstance(node, ast.Name):
            return None

        success, value = self.expr_evaluator.try_eval_expr(node)
        return value if success and isinstance(value, TensorDirection) else None

    def _resolve_subscript_type(self, subscript_node: ast.Subscript) -> ir.Type:
        """Resolve pl.Ptr[dtype] or pl.Tensor[shape, dtype, optional layout and direction]."""
        value = subscript_node.value
        type_name = self._get_type_name(value)

        if type_name is None:
            raise InvalidArgument(
                f"Unknown type in subscript: {ast.unparse(value)}",
                span=self._get_span(value),
                hint="Use pl.Tensor for tensor types or pl.Ptr for pointer types",
                parser_retry=True,
            )

        slice_value = subscript_node.slice

        if type_name == "Ptr":
            dtype = self.resolve_dtype(slice_value)
            # A kernel pointer parameter always addresses global memory.
            return ir.PtrType(dtype, ir.MemorySpace.DDR)

        if not isinstance(slice_value, ast.Tuple) or len(slice_value.elts) not in (2, 3, 4):
            raise InvalidArgument(
                f"Tensor requires shape and dtype with optional layout and direction, got: {ast.unparse(slice_value)}",
                span=self._get_span(slice_value),
                hint="Use pl.Tensor[[shape], dtype] or pl.Tensor[[shape], dtype, layout, pl.Input/pl.Output]",
                parser_retry=True,
            )

        shape_node, dtype_node, *options = slice_value.elts
        shape = self._resolve_annotation_shape(shape_node, type_name)
        dtype = self.resolve_dtype(dtype_node)

        direction = None
        view = None
        for element in options:
            element_direction = self._resolve_tensor_direction(element)
            if element_direction is Local:
                raise InvalidType(
                    "Local can only annotate simd_tile Tile parameters, not Tensor annotations",
                    span=self._get_span(element),
                    parser_retry=True,
                )
            if element_direction is None:
                if view is not None:
                    raise InvalidArgument(
                        "Tensor layout can be specified only once",
                        span=self._get_span(element),
                        parser_retry=True,
                    )
                view = ir.TensorView([], self._validate_tensor_layout(shape, element))
            elif direction is not None:
                raise InvalidArgument(
                    "Tensor direction can be specified only once",
                    span=self._get_span(element),
                    hint="Use one pl.Input or pl.Output value",
                    parser_retry=True,
                )
            else:
                direction = element_direction
        if direction is not None and self._parameter_index is not None:
            self.param_directions[self._parameter_index] = direction
        return ir.TensorType(shape, dtype, tensor_view=view)

    def _resolve_tuple_type(self, subscript_node: ast.Subscript) -> "ir.TupleType":
        """Resolve tuple[T1, T2, ...] return type annotation to a single TupleType.

        A tuple return is a single value (one MakeTuple expr), so it resolves to one
        ``ir.TupleType`` rather than a flattened list of element types.

        Args:
            subscript_node: AST Subscript node with tuple base

        Returns:
            A TupleType wrapping the element types
        """
        slice_value = subscript_node.slice
        elts = slice_value.elts if isinstance(slice_value, ast.Tuple) else [slice_value]

        types = []
        for elt in elts:
            resolved = self.resolve_type(elt)
            if isinstance(resolved, ir.TupleType):
                raise NotSupported(
                    "Nested tuple types are not supported",
                    span=self._get_span(elt),
                    hint="Use a flat tuple like tuple[pl.Tensor[...], pl.Tensor[...]]",
                    parser_retry=True,
                )
            types.append(resolved)
        return ir.TupleType(types)

    def _resolve_call_type(self, call_node: ast.Call) -> ir.Type:
        """Resolve a function call type annotation.

        Args:
            call_node: AST Call node

        Returns:
            IR type

        Raises:
            ValueError: If call cannot be resolved to a type
        """
        func = call_node.func
        type_name = self._get_type_name(func)

        resolvers = {"Tensor": self._resolve_tensor_type}
        resolver = resolvers.get(type_name) if type_name is not None else None
        if resolver is not None:
            return resolver(call_node)

        raise InvalidType(
            f"Unknown type constructor: {ast.unparse(func)}",
            span=self._get_span(func),
            hint="Use pl.Tensor[[shape], dtype] or a dtype like pl.DT_INT64 for scalars",
            parser_retry=True,
        )

    def _resolve_tensor_type(self, call_node: ast.Call) -> ir.TensorType:
        """Resolve a pl.Tensor((shape), dtype, optional direction) annotation."""
        if len(call_node.args) not in (2, 3):
            raise InvalidType(
                "Tensor type requires shape, dtype, and optional direction arguments, "
                f"got {len(call_node.args)}",
                span=self._get_span(call_node),
                hint="Use pl.Tensor([shape], dtype) or pl.Tensor([shape], dtype, pl.Input/pl.Output)",
                parser_retry=True,
            )

        direction = None
        if len(call_node.args) == 3:
            direction = self._resolve_tensor_direction(call_node.args[2])
            if direction is None or direction is Local:
                raise InvalidType(
                    "Tensor direction must be pl.Input or pl.Output",
                    span=self._get_span(call_node.args[2]),
                    parser_retry=True,
                )

        shape = self._resolve_annotation_shape(call_node.args[0], "Tensor")
        dtype = self.resolve_dtype(call_node.args[1])
        if direction is not None and self._parameter_index is not None:
            self.param_directions[self._parameter_index] = direction
        return ir.TensorType(shape, dtype)

    def _parse_dim_elements(self, elts: list[ast.expr]) -> list[int | ir.Expr]:
        """Parse a list of dimension elements (int literal, variable, or evaluable expression).

        Used by both shape and stride parsing since both follow identical element syntax.

        Args:
            elts: List of AST expression nodes for each dimension

        Returns:
            List of dimensions
        """
        dims: list[int | ir.Expr] = []
        for elt in elts:
            if isinstance(elt, ast.Constant) and type(elt.value) is int:
                dims.append(self._validate_dim_value(elt.value, ast.unparse(elt), self._get_span(elt)))
            elif isinstance(elt, ast.Name):
                dims.append(self._resolve_shape_dim(elt))
            else:
                # Try evaluating arbitrary expressions (e.g., x * 2, len(shape))
                success, value = self.expr_evaluator.try_eval_expr(elt)
                if success:
                    dims.append(self._validate_dim_value(value, ast.unparse(elt), self._get_span(elt)))
                else:
                    raise InvalidType(
                        f"Dimension must be int literal, variable, or evaluable expression: {ast.unparse(elt)}",
                        span=self._get_span(elt),
                        hint="Use integer literals, variables, or expressions for dimensions",
                        parser_retry=True,
                    )
        return dims

    def _get_span(self, node: ast.AST) -> ir.Span:
        """Get span for an AST node, falling back to unknown."""
        if self.span_tracker is not None:
            return self.span_tracker.get_span(node)
        return ir.Span.unknown()

    def _resolve_shape_dim(self, name_node: ast.Name) -> int | ir.Expr:
        """Resolve a variable name used as a shape dimension.

        Resolution order:
        1. ExprEvaluator (compile-time integer from closure)
        2. Parser scope variables (Scalar IR vars from function body)

        Args:
            name_node: AST Name node for the variable

        Returns:
            int for compile-time constants, ir.Expr for dynamic dimensions
        """
        name = name_node.id
        span = self._get_span(name_node)

        # Fast path: direct dict lookup avoids compile+eval overhead for simple names
        if name in self.expr_evaluator.closure_vars:
            return self._validate_dim_value(self.expr_evaluator.closure_vars[name], name, span)

        # 2. Check parser scope (Scalar IR vars in function body)
        if self.scope_lookup:
            var = self.scope_lookup(name)
            if var is not None:
                return var

        raise InvalidArgument(
            f"Unknown shape variable: {name}",
            span=span,
            hint="Use a positive integer or a Scalar variable defined earlier",
            parser_retry=True,
        )
