#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Store an operator declaration for registration, export and execution.

_OpDefinition shares the kernel, callbacks and attribute specifications.
Derived values, such as input count and factory signature, are computed
on first access and cached. Invalid values raise when first requested.
The declaration retains the supplied AttrSpec objects rather than copying them.
"""
import inspect

from . import return_annotations
from .authoring import _detect_factory_signature, _direct_declared_annotations

__all__ = ()

_UNRESOLVED = object()


class _OpDefinition:
    """Store one operator's declarations and cache values derived from them.

    Construct through _resolve. Derived properties are computed on first access;
    the supplied callbacks and attribute objects remain available directly.
    """

    __slots__ = ("_infer_shape", "_infer_dtype", "_attrs", "_factory", "_jit_kernel",
                 "_torch_defn", "_torch_op_qualname", "_memo")

    def __init__(self, *, infer_shape, infer_dtype, attrs, factory, jit_kernel,
                 torch_defn, torch_op_qualname):
        self._infer_shape = infer_shape
        self._infer_dtype = infer_dtype
        # The author's own spec objects, by identity. See the module docstring.
        self._attrs = tuple(attrs) if attrs else ()
        self._factory = factory
        self._jit_kernel = jit_kernel
        self._torch_defn = torch_defn
        self._torch_op_qualname = torch_op_qualname
        self._memo = {}

    # ---- the declared pieces, verbatim ----
    @property
    def infer_shape(self):
        """The author's ``infer_shape`` callable, or ``None``."""
        return self._infer_shape

    @property
    def infer_dtype(self):
        """The author's ``infer_dtype`` callable, or ``None``."""
        return self._infer_dtype

    @property
    def attrs(self) -> tuple:
        """The declared attrs, the author's own ``AttrSpec`` objects in declaration order."""
        return self._attrs

    @property
    def torch_defn(self):
        """The author's eager ``torch_defn`` callable, or ``None``."""
        return self._torch_defn

    @property
    def torch_op_qualname(self):
        """The declared ``<namespace>::<op_name>``, or ``None``."""
        return self._torch_op_qualname

    @property
    def factory(self):
        """The author's kernel factory, or ``None`` for a directly declared kernel."""
        return self._factory

    @property
    def jit_kernel(self):
        """The author's decorated kernel, or ``None`` for a factory."""
        return self._jit_kernel

    # ---- derived properties ----
    @property
    def n_inputs(self) -> int:
        """Return the tensor-input count from infer_dtype's parameter count.

        infer_dtype takes one parameter per tensor input and no attributes.
        infer_shape can also take shape-affecting attributes, so its total
        parameter count is not the tensor-input count.
        """
        return self._cached("n_inputs", lambda: len(inspect.signature(self._infer_dtype).parameters))

    @property
    def n_outputs(self) -> int:
        """Output arity, from ``infer_shape``'s return annotation (raises for a malformed annotation)."""
        return self._cached(
            "n_outputs", lambda: return_annotations.infer_shape_output_arity(self._infer_shape))

    @property
    def kernel_mode(self):
        """``"jit_kernel"`` (DIRECT), ``"factory"``, or ``None`` when neither kernel form was declared."""
        if self._jit_kernel is not None:
            return "jit_kernel"
        return "factory" if self._factory is not None else None

    @property
    def factory_signature(self):
        """Return the factory calling convention: "single", "lists" or "full".

        Return None for a directly supplied JIT kernel. An unsupported factory
        signature raises when this property is first accessed.
        """
        if self.kernel_mode != "factory":
            return None
        return self._cached("factory_signature", lambda: _detect_factory_signature(self._factory))

    @property
    def declared_annotations(self):
        """Return constant shape and dtype annotations from a directly supplied JIT kernel.

        Return None for factories; this property does not inspect their returned kernels.
        Also return None when the direct kernel has no constant annotations.
        """
        if self.kernel_mode != "jit_kernel":
            return None
        return self._cached("declared_annotations",
                            lambda: _direct_declared_annotations(self._jit_kernel))

    @property
    def shape_attr_names(self) -> tuple:
        """Return infer_shape's attribute parameter names, in callback order.

        These follow the tensor parameters. Dispatch matches them by name,
        so their order may differ from AttrSpec declarations. Return () if there are none.
        """
        return self._cached("shape_attr_names", self._resolve_shape_attr_names)

    @property
    def undeclared_shape_attr_names(self) -> tuple:
        """Trailing ``infer_shape`` parameter names that name no declared attr (sorted); empty when valid."""
        declared = {getattr(spec, "name", None) for spec in self._attrs}
        return tuple(sorted(set(self.shape_attr_names) - declared))

    def shape_attr_names_for(self, n_tensors: int) -> tuple:
        """Return infer_shape parameter names after the first n_tensors parameters.

        Use the supplied tensor count to separate tensor shapes from attributes. shape_attr_names uses the
        declaration's own input count; dispatch can supply the count from the actual tensor operands.
        Attribute values are subsequently matched to these names.
        """
        if self._infer_shape is None:
            return ()
        return tuple(list(inspect.signature(self._infer_shape).parameters)[n_tensors:])

    def _resolve_shape_attr_names(self) -> tuple:
        if self._infer_shape is None or self._infer_dtype is None:
            return ()
        return self.shape_attr_names_for(self.n_inputs)

    def _cached(self, key, compute):
        """Cache a successful compute() result under key. If compute() raises, leave the key
        uncached so the next access retries it.
        """
        value = self._memo.get(key, _UNRESOLVED)
        if value is _UNRESOLVED:
            value = compute()
            self._memo[key] = value
        return value


def _resolve(*, infer_shape, infer_dtype, attrs=(), factory=None, jit_kernel=None,
            torch_defn=None, torch_op_qualname=None) -> _OpDefinition:
    """Create an _OpDefinition from the supplied kernel, callbacks and attributes.

    This call stores those inputs. It does not compute tensor counts, classify
    the factory signature or read constant kernel annotations.
    Those operations run when their corresponding properties are requested.
    """
    return _OpDefinition(infer_shape=infer_shape, infer_dtype=infer_dtype, attrs=attrs,
                         factory=factory, jit_kernel=jit_kernel, torch_defn=torch_defn,
                         torch_op_qualname=torch_op_qualname)
