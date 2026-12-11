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
"""Shared ONNX fixture builders for the pypto-node discovery and build suites.

Each builder is used by more than one test module, so it lives here rather than in any one of them. Every
call constructs fresh protobufs: a test is free to mutate what it is handed.
"""

from __future__ import annotations

import onnx
from onnx import TensorProto, helper

from pypto.extensions.torch_custom_op_litenpu.common.node_meta import (
    _LOCAL_NODE_LAYOUT_VERSION,
    _LOCAL_PYPTO_VERSION,
    _META_KEY__PYPTO_NODE_LAYOUT_VERSION,
    _META_KEY__PYPTO_PACKAGE_VERSION,
)


def _onnx_pypto_node(
    op_type: str,
    *,
    name: str,
    fmt: str = _LOCAL_NODE_LAYOUT_VERSION,
    pkg: str = _LOCAL_PYPTO_VERSION,
) -> onnx.NodeProto:
    """Create an ONNX node with PyPTO metadata and an op_type.

    Allow callers to set the producer version directly; adding a second value
    would not replace the first matching attribute returned by the reader.
    """
    node = helper.make_node(
        op_type=op_type,
        inputs=["x"],
        outputs=[f"{name}_out"],
        domain="ai.onnx.contrib",
        name=name,
    )
    node.attribute.append(helper.make_attribute(_META_KEY__PYPTO_NODE_LAYOUT_VERSION, fmt))
    node.attribute.append(helper.make_attribute(_META_KEY__PYPTO_PACKAGE_VERSION, pkg))
    node.attribute.append(helper.make_attribute("op_type", op_type))
    return node


def _build_onnx_model(*nodes: onnx.NodeProto) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes=list(nodes),
        name="g",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    # opset_imports kept minimal: no caller reads them, and discovery walks graph.node.
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
