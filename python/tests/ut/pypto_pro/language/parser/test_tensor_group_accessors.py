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
"""TensorGroup declaration, slot selection, shared cursor state, and control flow."""

import ast
from pathlib import Path
import re
import textwrap

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidShape, InvalidType, InvalidVal, NameNotFound, NotSupported
import pypto_pro.language as pl
from pypto_pro.language.parser._ast_parser import ASTParser
import pytest
from test_common import assert_ir_matches_dump


def _rebind(group, other):
    group.next()
    group = other
    return group


@pl.jit(auto_mutex=False)
def _metadata(p: pl.Ptr[pl.DT_UINT8], n: pl.DT_INT32):
    with pl.section_vector():
        a = pl.make_tensor_group(p, [4], depth=2)
        b = pl.make_tensor_group([p + 8, p + 16, p + 32], [4])
        alias = a
        left, right = (alias, b)
        returned = _rebind(left, right)
        _result = returned.next()
        packed = pl.make_tensor_group(p, [65536, 65536], depth=3, dtype=pl.DT_FP4E2M1)
        _wide = packed[n]


def test_tensor_group_metadata():
    bindings = {}

    def observe(program, parser):
        for var, depth in parser.tensor_group_meta.items():
            if isinstance(var, ir.Var):
                name = re.sub(r"^__inline_\d+_", "", var.name).rsplit("_", 1)[0]
                bindings.setdefault(name, []).append(depth)

    program, _ = _metadata.to_kernel_def().parse_target_program(ir.SectionKind.Vector, observer=observe)
    for name, depths in {"alias": [2], "left": [2], "right": [3], "group": [2, 3],
                         "returned": [3], "packed": [3]}.items():
        assert bindings[name] == depths
    golden = Path(__file__).with_name("test_tensor_group_accessors_ir") / "test_tensor_group_metadata-ir.pypto"
    assert_ir_matches_dump(program, golden)


def test_tensor_group_rejects_noninteger_index():
    @pl.jit(auto_mutex=False)
    def kernel(p: pl.Ptr[pl.DT_FP32], x: pl.DT_FP32):
        g = pl.make_tensor_group(p, [4], depth=1)
        _ = g[x]

    with pytest.raises(InvalidType, match="tensor group index must be an integer scalar"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("nested", [False, True])
def test_runtime_merge_cannot_supply_a_group(nested):
    @pl.jit(auto_mutex=False)
    def kernel(p: pl.Ptr[pl.DT_FP32], flag: pl.DT_BOOL):
        a = pl.make_tensor_group(p, [4], depth=2)
        b = pl.make_tensor_group(p + 8, [4], depth=2)
        if nested:
            a = (a, 1)
            b = (b, 2)
        choice = a if flag else b
        _ = choice

    with pytest.raises(NameNotFound, match="potentially undefined"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_loop_carried_group_cannot_be_used():
    @pl.jit(auto_mutex=False)
    def kernel(p: pl.Ptr[pl.DT_FP32], n: pl.DT_INT64):
        g = pl.make_tensor_group(p, [4], depth=2)
        for i in pl.range(n):
            g = pl.make_tensor_group(p + 8, [4], depth=2)
        g.next()

    with pytest.raises((NameNotFound, NotSupported)):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("read_after_merge", [False, True])
def test_if_group_use_stays_in_its_branch(read_after_merge):
    @pl.jit(auto_mutex=False)
    def kernel(p: pl.Ptr[pl.DT_FP32], flag: pl.DT_BOOL):
        a = pl.make_tensor_group(p, [4], depth=2)
        b = pl.make_tensor_group(p + 8, [4], depth=3)
        if flag:
            selected = a
            selected.next()[0] = 1.0
        else:
            selected = b
            selected.next()[0] = 2.0
        if read_after_merge:
            _ = selected

    if read_after_merge:
        with pytest.raises(NameNotFound, match="potentially undefined"):
            kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    else:
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def _parse_group_statement(statement, params=""):
    source = f"def kernel(entry: pl.DT_INT64, p: pl.Ptr[pl.DT_FP32]{params}):\n" + textwrap.indent(statement, "    ")
    parser = ASTParser(
        source_file=__file__,
        source_lines=source.splitlines(),
        target=ir.SectionKind.Vector,
        debug_info=ir.IRDebugInfo(),
        closure_vars={"pl": pl},
    )
    return parser.parse_function(ast.parse(source).body[0])


@pytest.mark.parametrize("dtype", ["DT_FP16", "DT_FP4E2M1"])
def test_tensor_view_rejects_nz_source(dtype):
    with pytest.raises(NotSupported, match="requires an ND source"):
        _parse_group_statement("v = pl.tensor_view(t, 0, [64, 64])",
                    params=f", t: pl.Tensor[[64, 64], pl.{dtype}, pl.NZ]")


@pytest.mark.parametrize(("args", "error", "message"), [
    ("p, [4]", InvalidArgument, "requires depth"),
    ("p, [4], depth=entry", InvalidType, "compile-time integer"),
    ("p, [4], depth=True", InvalidType, "compile-time integer"),
    ("p, [4], depth=0", InvalidVal, "at least 1"),
    ("p, [4], depth=1.5", InvalidType, "depth"),
    ("p, [4], None, None, 2", InvalidArgument, "keyword"),
    ("p, [4], depth=2, slot_stride=4", InvalidArgument, "unexpected keyword"),
    ("p, [4], depth=-1", InvalidVal, "at least 1"),
    ("p, 4, depth=1", InvalidType, "shape expects"),
    ("p, [4], stride=1, depth=1", InvalidType, "stride expects"),
    ("p, [4], dtype='FP32', depth=1", InvalidType, "dtype expects"),
    ("3.5, [4], depth=1", InvalidType, "ptr expects"),
    ("pl.make_tuple(a=p, b=p), [4]", InvalidType, "list or tuple"),
    ("[], [4]", InvalidVal, "at least 1"),
    ("[p], [4], depth=2", InvalidShape, "length 1 must equal depth 2"),
    ("entry, [4], depth=1", InvalidType, "ptr expects"),
    ("[p, entry], [4]", InvalidType, r"ptr\[1\]"),
    ("(p, q), [4]", InvalidType, r"ptr\[1\].*dtype"),
    ("[p, q], [4], dtype=pl.DT_FP32", InvalidType, r"ptr\[1\].*dtype"),
    ("nz, [4], depth=1", InvalidType, "ND layout"),
    ("[p, t], [4]", InvalidType, r"ptr\[1\].*cannot mix Ptr and Tensor"),
    ("(t, p), [4], dtype=pl.DT_FP16", InvalidType, r"ptr\[1\].*cannot mix Ptr and Tensor"),
    ("[t, pl.make_tensor(q, [4])], [4], dtype=pl.DT_FP32", InvalidType, r"ptr\[1\].*dtype"),
    ("[t, nz], [4]", InvalidType, r"ptr\[1\].*ND layout"),
    ("p, [2, 2], stride=[1], depth=1", RuntimeError, "must match stride rank"),
])
def test_tensor_group_rejects_invalid_declaration(args, error, message):
    with pytest.raises(error, match=message) as caught:
        _parse_group_statement(
            f"g = pl.make_tensor_group({args})",
            params=(", q: pl.Ptr[pl.DT_FP16], t: pl.Tensor[[4], pl.DT_FP32]"
                    ", nz: pl.Tensor[[64, 64], pl.DT_FP32, pl.NZ]"),
        )
    diagnostic = str(caught.value)
    code = InvalidShape.error_code if error is RuntimeError else error.error_code
    assert f"ErrCode: {int(code):06X}!" in diagnostic
    assert f"{__file__}:2:" in diagnostic


def test_tensor_group_method_evaluates_receiver_once(monkeypatch):
    receivers = []
    parse = ASTParser.parse_expression

    def record(parser, node, **kwargs):
        if isinstance(node, ast.Name) and node.id == "g":
            receivers.append(node)
        return parse(parser, node, **kwargs)

    monkeypatch.setattr(ASTParser, "parse_expression", record)
    _parse_group_statement("g = pl.make_tensor_group(p, [4], depth=2)\ng.next()")
    assert len(receivers) == 1
