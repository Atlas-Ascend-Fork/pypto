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
"""Read custom-op node metadata through registered format handlers."""
from typing import Any, Iterator

from ._format_adapter import _registered_format_handlers
from .node_meta import (
    _LOCAL_NODE_LAYOUT_VERSION,
    _META_KEY__KERNEL_COMPILE_SNIPPET,
    _META_KEY__OP_EXPORT_RECORD,
    _META_KEY__OP_TYPE,
    _META_KEY__PYPTO_NODE_LAYOUT_VERSION,
    _META_KEY__PYPTO_PACKAGE_VERSION,
)

__all__ = (
    "check_pypto_node_layout",
    "extract_kernel_compile_snippet",
    "extract_op_export_record",
    "extract_op_type",
    "extract_pypto_package_version",
    "iter_pypto_nodes",
)


def check_pypto_node_layout(node: Any) -> None:
    raw = _extract_node_meta_string(node, _META_KEY__PYPTO_NODE_LAYOUT_VERSION)
    try:
        node_fmt = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"pypto node has an unparseable pypto_node_layout_version={raw!r} "
            "(expected an integer string)."
        ) from exc
    if node_fmt > int(_LOCAL_NODE_LAYOUT_VERSION):
        raise RuntimeError(
            f"pypto node was produced with pypto_node_layout_version={raw}, but this pypto "
            f"supports up to {_LOCAL_NODE_LAYOUT_VERSION}. Upgrade pypto to read this artifact."
        )


def _extract_node_meta_string(node: Any, meta_key: str) -> str:
    for handler in _registered_format_handlers():
        if handler.matches_node(node):
            return handler.extract_node_meta_string(node, meta_key)
    raise TypeError(f"Unsupported argument type for node-meta extraction: {type(node).__name__}")


def extract_op_type(node) -> str:
    return _extract_node_meta_string(node, _META_KEY__OP_TYPE)


def extract_kernel_compile_snippet(node) -> str:
    return _extract_node_meta_string(node, _META_KEY__KERNEL_COMPILE_SNIPPET)


def extract_op_export_record(node) -> str:
    return _extract_node_meta_string(node, _META_KEY__OP_EXPORT_RECORD)


def extract_pypto_package_version(node) -> str:
    return _extract_node_meta_string(node, _META_KEY__PYPTO_PACKAGE_VERSION)


def iter_pypto_nodes(model) -> Iterator[Any]:
    for handler in _registered_format_handlers():
        if handler.matches_model(model):
            return handler.iter_pypto_nodes(model)
    raise TypeError(f"Unsupported argument type for node iteration: {type(model).__name__}")
