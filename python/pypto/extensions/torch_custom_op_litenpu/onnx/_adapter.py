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
"""Connect the common format-handler registry to ONNX export and node readers.

Package initialization calls _register_builtin_onnx_handler; importing this module
does not register it. The external onnx package is imported only when type
checks or node reads need it, so package import does not require that dependency.
"""
from ..common._format_adapter import _FormatHandler, _register_format_handler
from ..common.torch_op import _op_ns_name
from .export import _reset_onnx_opset_floors, _synthesize_onnx
from .node_reader import _extract_string_attr_from_onnx_node, _iter_pypto_nodes_from_onnx_model, iter_all_onnx_nodes


def _validate_torch_qualname_for_onnx_export(qualname: str) -> None:
    namespace, name = _op_ns_name(qualname)
    if namespace == "onnx":
        raise ValueError(f"Cannot export {qualname!r}: Torch reserves the 'onnx::' namespace.")
    if "." in name:
        raise ValueError(f"Cannot export {qualname!r}: Torch's ONNX exporter does not support overload suffixes.")


def _matches_onnx_node(value) -> bool:
    try:
        import onnx
    except ModuleNotFoundError as exc:
        if exc.name == "onnx":
            return False
        raise
    return isinstance(value, onnx.NodeProto)


def _matches_onnx_model(value) -> bool:
    try:
        import onnx
    except ModuleNotFoundError as exc:
        if exc.name == "onnx":
            return False
        raise
    return isinstance(value, onnx.ModelProto)


_ONNX_HANDLER = _FormatHandler(
    option_key="onnx_spec",
    finalize=_synthesize_onnx,
    reset=_reset_onnx_opset_floors,
    matches_node=_matches_onnx_node,
    extract_node_meta_string=_extract_string_attr_from_onnx_node,
    matches_model=_matches_onnx_model,
    iter_pypto_nodes=_iter_pypto_nodes_from_onnx_model,
    iter_all_nodes=iter_all_onnx_nodes,
    validate_torch_qualname_for_export=_validate_torch_qualname_for_onnx_export,
)


def _register_builtin_onnx_handler() -> None:
    _register_format_handler(_ONNX_HANDLER)
