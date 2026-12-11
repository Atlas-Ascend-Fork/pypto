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
"""Check that attributes keep their declared order through the public API.

Declare multiple attributes in non-alphabetical order with ExportedCustomOp
and AttrSpec. Check the order returned by the authoring object.
Then check the same declaration's serialized export record.

The record carries attribute order to later build steps.
Expected names and values are written explicitly in this test.
Both checks use the same operator declaration.
"""
import json

import torch

import pypto
from pypto.extensions.torch_custom_op_litenpu import AttrSpec, ExportedCustomOp
from pypto.extensions.torch_custom_op_litenpu.common.exported_custom_op import _build_node_meta_completer
from pypto.extensions.torch_custom_op_litenpu.common.node_meta import _META_KEY__OP_EXPORT_RECORD
from pypto.extensions.torch_custom_op_litenpu.onnx.export import _onnx_encode_node_meta


# ── module-scope authoring fns: kernel_snippet reads their source, so they must be importable ──
def _every_type_factory(shapes, dtypes, attrs, soc_version, run_mode=pypto.RunMode.SIM):
    dtype = dtypes[0]
    bias = int(attrs["bias"])

    @pypto.frontend.jit(codegen_options={"soc_version": soc_version},
                        runtime_options={"run_mode": run_mode})
    def every_inner(x: pypto.Tensor([...], dtype), out: pypto.Tensor([...], dtype)):
        pypto.set_vec_tile_shapes(1, 4, 1, 64)
        out.move(x + bias)
    return every_inner


def _single_infer_dtype(x: torch.dtype) -> torch.dtype:
    return x


def _single_infer_shape(x: torch.Size) -> torch.Size:
    return x


def _every_torch(x, bias, alpha, mode, shape_pad):
    return x + bias


def _drive_export_record(op, n_dtypes):
    """Return the parsed export record produced by the operator's metadata callback.

    This exercises the JSON serialization used on exported nodes.
    Build tools later read that record to validate the operator contract.
    """
    def _stub_dtypes(*nodes):
        return [torch.float16] * n_dtypes

    export_fn = _build_node_meta_completer(
        op=op, encode_node_meta=_onnx_encode_node_meta, input_dtypes=_stub_dtypes,
        framework_kind="onnx")
    export_fn(*[object()] * n_dtypes, op_type="PyptoCustomOpX", domain="pypto",
              domain_opset_version=1)
    return json.loads(op._node_meta[_META_KEY__OP_EXPORT_RECORD])


def test_public_declared_attrs_read_back_as_declared():
    """The declared attrs read back off a real op: the author's own specs, in declaration order."""
    declared = [AttrSpec("bias", "Int", 0), AttrSpec("alpha", "Float", 0.5),
                AttrSpec("mode", "String", "sum"), AttrSpec("shape_pad", "ListInt", [4, 4])]
    op = ExportedCustomOp(kernel=_every_type_factory, infer_shape=_single_infer_shape,
                          infer_dtype=_single_infer_dtype, torch_defn=_every_torch,
                          torch_op_qualname="pypto::pub_every_type", attrs=list(declared))

    assert list(op._attr_specs) == declared
    assert [s.name for s in op._attr_specs] == ["bias", "alpha", "mode", "shape_pad"]
    assert [s.type for s in op._attr_specs] == ["Int", "Float", "String", "ListInt"]
    record = _drive_export_record(op, 1)
    assert record["attrs"] == [
        {"name": "bias", "type": "Int", "default": 0},
        {"name": "alpha", "type": "Float", "default": 0.5},
        {"name": "mode", "type": "String", "default": "sum"},
        {"name": "shape_pad", "type": "ListInt", "default": [4, 4]},
    ]
