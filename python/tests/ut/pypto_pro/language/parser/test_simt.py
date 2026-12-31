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

"""Parser tests for the Tile-first SIMT frontend."""

import ast
from pathlib import Path

from pypto_pro._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NameNotFound,
    NotSupported,
    OutOfRange,
    PyptoProError,
    RuntimeFailure,
)
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

from pypto.pypto_impl import ir


@pytest.fixture(autouse=True, params=["3510", "9201"])
def simt_arch(request, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", request.param)


@pl.vector_function(mode="simt", max_threads=256)
def _tile_add(
    dst,
    src,
    n,
    delta,
):
    tid = pl.simt.linear_thread_idx()
    if tid < n:
        dst[0, tid] = src[0, tid] + delta


@pl.vector_function(mode="simt", max_threads=256)
def _gm_add(
    dst,
    src,
    n,
    delta,
):
    tid = pl.simt.linear_thread_idx()
    if tid < n:
        dst[0, tid] = src[0, tid] + delta


@pl.vector_function(mode="simt")
def _callee_add(value, delta):
    return value + delta


@pl.vector_function(mode="simt")
def _callee_store(
    dst,
    index,
    value,
):
    dst[0, index] = value


@pl.vector_function(mode="simt")
def _callee_apply(
    dst,
    src,
    index,
    delta,
):
    value = _callee_add(src[0, index], delta)
    _callee_store(dst, index, value)


@pl.vector_function(mode="simt", max_threads=32)
def _callee_entry(
    dst,
    src,
    delta,
):
    tid = pl.simt.linear_thread_idx()
    _callee_apply(dst, src, tid, delta)


@pl.vector_function(mode="simt", max_threads=256)
def _context_probe(dst):
    thread = pl.simt.thread_idx()
    block = pl.simt.block_dim()
    block_id = pl.simt.block_idx()
    grid = pl.simt.grid_dim()
    tid = pl.simt.linear_thread_idx()
    value = (
        thread.x
        + thread.y
        + thread.z
        + block.x
        + block.y
        + block.z
        + block_id.x
        + block_id.y
        + block_id.z
        + grid.x
        + grid.y
        + grid.z
        + pl.simt.warp_size()
    )
    dst[0, tid] = value


@pl.vector_function(mode="simt", max_threads=256)
def _tile_valid_shape_access(
    dst,
    src,
):
    tid = pl.simt.linear_thread_idx()
    rows = src.valid_shape[0]
    cols = src.valid_shape[1]
    row = tid // cols
    col = tid % cols
    if row < rows:
        dst[row, col] = src[row, col]


@pl.jit
def _simt_tile_kernel(n: pl.DT_UINT32, delta: pl.DT_FP32):
    tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    src = pl.make_tile(tile_type, addr=0x0000)
    dst = pl.make_tile(tile_type, addr=0x0400)
    with pl.section_vector():
        _tile_add[256](dst, src, n, delta)


@pl.jit
def _simt_gm_kernel(
    x: pl.Tensor[[1, 256], pl.DT_FP32],
    out: pl.Tensor[[1, 256], pl.DT_FP32],
    n: pl.DT_UINT32,
    delta: pl.DT_FP32,
):
    with pl.section_vector():
        _gm_add[256](out, x, n, delta)


@pl.jit
def _simt_context_kernel(_jit_entry: pl.DT_INT64):
    tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
    dst = pl.make_tile(tile_type, addr=0x0000)
    with pl.section_vector():
        _context_probe[8, 4, 8](dst)


@pl.jit
def _simt_callee_kernel(delta: pl.DT_INT32):
    tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    dst = pl.make_tile(tile_type, addr=0x0000)
    src = pl.make_tile(tile_type, addr=0x0080)
    with pl.section_vector():
        _callee_entry[32](dst, src, delta)


def _make_tile_launch_kernel(shape, dtype, target_memory, layout):
    @pl.jit
    def kernel(n: pl.DT_UINT32, delta: pl.DT_FP32):
        tile_type = pl.TileType(
            shape=shape,
            dtype=dtype,
            target_memory=target_memory,
            layout=layout,
        )
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x0400)
        with pl.section_vector():
            _tile_add[256](dst, src, n, delta)

    return kernel


def test_launchable_simt_vector_function_requires_indexed_invocation():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry():
        return

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            entry()

    with pytest.raises(InvalidOperation, match="cannot be called directly outside a SIMT function"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_helper_can_only_be_called_from_simt_function():
    @pl.vector_function(mode="simt")
    def helper():
        return

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            helper()

    with pytest.raises(InvalidOperation, match="cannot be called directly outside a SIMT function"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_index_rejects_more_than_three_dimensions():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry():
        return

    source = "def kernel(_jit_entry: pl.DT_INT64):\n    with pl.section_vector():\n        entry[1, 1, 1, 1]()\n"
    from pypto_pro.language.parser._ast_parser import ASTParser

    parser = ASTParser(
        source_file=__file__,
        source_lines=source.splitlines(),
        target=ir.SectionKind.Vector,
        debug_info=ir.IRDebugInfo(),
        closure_vars={"pl": pl, "entry": entry},
    )
    with pytest.raises(InvalidShape, match="one to three dimensions"):
        parser.parse_function(ast.parse(source).body[0])


def test_simt_kernel_binds_static_axes_and_keeps_dynamic_axes():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(x: pl.Tensor[[pl.STATIC, pl.DYNAMIC, ...], pl.DT_INT32]):
        x[0, 0, 0] = 1

    bound = kernel._bind_static_shapes({"x": [2, 5, 8]})
    program = parse_target_program(kernel, ir.SectionKind.Vector, bound_signature=bound).program
    tensor = program.get_function("kernel").params[0].type
    assert [dim.value for dim in tensor.shape] == [2, -1, 8]
    assert [step.value for step in tensor.tensor_view.stride] == [-1, 8, 1]


@pytest.mark.parametrize(
    "annotation, error_type, message",
    [
        ("pl.Ptr[pl.DT_FP32]", InvalidVal, "must resolve to a scalar or Tensor"),
        ("pl.Tensor[[32], pl.DT_INT4]", NotSupported, "unsupported sub-byte dtype"),
        ("pl.Tensor[[128, 32], pl.DT_UINT8, pl.Layout.HIF4_A_ZZ]", InvalidVal, "requires ND, NZ, NCHW or NCDHW layout"),
    ],
)
def test_simt_kernel_parser_rejects_unsupported_parameters(annotation, error_type, message):
    from pypto_pro.language.parser._ast_parser import ASTParser

    source = f"def kernel(value: {annotation}):\n    return\n"
    parser = ASTParser(
        source_file=__file__,
        source_lines=source.splitlines(),
        target=ir.SectionKind.Vector,
        debug_info=ir.IRDebugInfo(),
        closure_vars={"pl": pl},
    )
    with pytest.raises(error_type, match=message) as exc_info:
        parser.parse_function(ast.parse(source).body[0], func_type=ir.FunctionType.SimtKernel)
    assert exc_info.value.span is not None
    assert exc_info.value.span["filename"] == __file__
    assert exc_info.value.span["line"] == 1


def test_simt_kernel_nz_tensor_has_no_implicit_stride():
    @pl.jit(mode="simt", max_threads=1)
    def kernel(x: pl.Tensor[[32, pl.DYNAMIC], pl.DT_INT32, pl.NZ]):
        x[0, 0] = x.stride[0]

    with pytest.raises(InvalidType, match="requires an explicit stride"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_indexed_invocation_accepts_keyword_arguments():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        return

    @pl.jit
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            entry[32](value=value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    assert program.get_function("entry") is not None


def test_simt_call_rejects_compile_time_argument():
    @pl.vector_function(mode="simt")
    def helper(dtype):
        return

    @pl.vector_function(mode="simt", max_threads=32)
    def entry():
        helper(pl.DT_FP32)

    @pl.jit
    def kernel():
        with pl.section_vector():
            entry[32]()

    with pytest.raises(NotSupported, match="does not support compile-time arguments"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_tile_function_and_launch_build_vector_program():
    parsed = parse_target_program(_simt_tile_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    function = program.get_function("_tile_add")

    assert matched
    assert callable(_tile_add)
    assert not isinstance(_tile_add, ir.Function)
    assert function.func_type == ir.FunctionType.SimtVF
    assert function.has_attr("max_threads")
    assert function.get_attr("max_threads") == 256
    assert "#type(SimtVF)" in str(function)
    assert "simt.linear_thread_idx" in str(function)
    assert "block.getval" in str(function)
    assert "block.setval" in str(function)
    assert set(program.functions) == {"_tile_add", "_simt_tile_kernel"}
    assert "simt.launch" in str(program)


@pytest.mark.parametrize(
    "kernel,callee",
    [(_simt_tile_kernel, "_tile_add"), (_simt_gm_kernel, "_gm_add")],
    ids=["tile", "tensor"],
)
def test_simt_launch_parses_tile_and_tensor(kernel, callee):
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched

    assert matched and parsed.requires_simt
    assert program.get_function(callee).func_type == ir.FunctionType.SimtVF
    assert "simt.launch" in str(program)


def test_9201_simd_kernel_does_not_parse_unused_simt_function(monkeypatch, assert_golden):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.vector_function(mode="simt", max_threads=1)
    def unused():
        return

    @pl.jit(arch="9201", auto_mutex=False)
    def kernel(x: pl.Tensor[[1, 8], pl.DT_FP32], out: pl.Tensor[[1, 8], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0)
        dst = pl.make_tile(tile_type, addr=32)
        with pl.section_vector():
            pl.load(src, x, [0, 0])
            pl.add(dst, src, src)
            pl.store(out, dst, [0, 0])

    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched

    assert_golden(program, case="test_9201_simd_kernel_does_not_parse_unused_simt_function")
    assert callable(unused)
    assert matched
    assert set(program.functions) == {"kernel"}
    assert "block.add" in str(program)
    assert "simt.launch" not in str(program)
    assert not parsed.requires_simt


def test_simt_callee_records_type_calls_and_reachable_dependencies():
    parsed = parse_target_program(_simt_callee_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    callee = program.get_function("_callee_add")

    assert matched
    assert callee.func_type == ir.FunctionType.SimtCallee
    assert not callee.has_attr("max_threads")
    assert "#type(SimtCallee)" in str(callee)
    assert len(callee.return_types) == 1
    assert set(program.functions) == {
        "_callee_add",
        "_callee_store",
        "_callee_apply",
        "_callee_entry",
        "_simt_callee_kernel",
    }
    assert program.get_function("_callee_apply").func_type == ir.FunctionType.SimtCallee
    assert "_callee_add" in str(program.get_function("_callee_apply"))
    assert "_callee_store" in str(program.get_function("_callee_apply"))


def test_simt_gm_tensor_function_and_launch_reuse_scalar_tensor_access():
    parsed = parse_target_program(_simt_gm_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    function = program.get_function("_gm_add")
    function_ir = str(function)

    assert matched
    assert function.func_type == ir.FunctionType.SimtVF
    assert function_ir.count("block.getval") == 1
    assert function_ir.count("block.setval") == 1
    assert set(program.functions) == {"_gm_add", "_simt_gm_kernel"}
    assert "simt.launch" in str(program)


def test_simt_launch_preserves_channel_first_tensor_layouts():
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(x, y):
        y[0, 0, 0, 1, 2] = x[0, 0, 1, 2]

    @pl.jit
    def kernel(
        x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP32, pl.NCHW],
        y: pl.Tensor[[1, 16, 4, 8, 8], pl.DT_FP32, pl.NCDHW],
    ):
        with pl.section_vector():
            entry[1](x, y)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    x, y = program.get_function("entry").params
    assert x.type.tensor_view.layout == pl.NCHW
    assert y.type.tensor_view.layout == pl.NCDHW


def test_simt_callee_rejects_nz_for_default_nd_annotation():
    @pl.vector_function(mode="simt")
    def leaf(data: pl.Tensor[[16, pl.DYNAMIC], pl.DT_FP32]):
        return data[0, 0]

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(src: pl.Tensor[[16, pl.DYNAMIC], pl.DT_FP32, pl.NZ]):
        src[0, 1] = leaf(src)

    @pl.jit
    def kernel(x: pl.Tensor[[16, 32], pl.DT_FP32, pl.NZ]):
        with pl.section_vector():
            entry[1](x)

    with pytest.raises(InvalidVal, match="VF parameter 'data' annotated as"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_dynamic_tensor_annotation_preserves_explicit_nd_stride():
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data: pl.Tensor[[16, pl.DYNAMIC], pl.DT_FP32]):
        data[1, 2] = data[0, 0]

    @pl.jit
    def kernel(x: pl.Tensor[[16, 64], pl.DT_FP32]):
        with pl.section_vector():
            view = pl.make_tensor(x, shape=[16, 32], stride=[64, 1])
            entry[1](view)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    data = program.get_function("entry").params[0].type
    assert [dim.value for dim in data.shape] == [16, 32]
    assert [step.value for step in data.tensor_view.stride] == [64, 1]


def test_simt_dynamic_shape_is_local_to_each_vf_and_helper_parameter():
    @pl.vector_function(mode="simt")
    def leaf(data: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32]):
        return data.shape[1]

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(a, b):
        a[0, 0] = b[0, leaf(b) - 1]

    @pl.jit
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32]):
        with pl.section_vector():
            entry[1](x, x)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    vf = program.get_function("entry")
    helper = program.get_function("leaf")
    params = [program.get_function("kernel").params[0], *vf.params, helper.params[0]]
    assert len(params) == 4
    assert all(p.type.shape[0].value == 2 for p in params)
    assert all(p.type.shape[1].value == -1 for p in params)
    assert all(not lhs.same_as(rhs) for i, lhs in enumerate(params) for rhs in params[i + 1:])
    returned = helper.body.stmts[-1].value[0]
    assert isinstance(returned, ir.Var)
    (extent,) = (
        stmt.value for stmt in helper.body.stmts
        if isinstance(stmt, ir.AssignStmt) and len(stmt.targets) == 1 and stmt.targets[0].same_as(returned)
    )
    assert isinstance(extent, ir.Call) and extent.name == "tensor.shape"
    assert extent.args[0].same_as(helper.params[0]) and extent.kwargs["axis"] == 1


def test_simt_vf_and_callee_specialize_from_actual_tensor_shapes():
    @pl.vector_function(mode="simt")
    def leaf(data: pl.Tensor[[pl.STATIC, pl.DYNAMIC, ...], pl.DT_INT32]):
        return data[0, 0]

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32]):
        data[0, 0] = leaf(data)

    @pl.jit
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32], y: pl.Tensor[[2, 32], pl.DT_INT32]):
        with pl.section_vector():
            entry[1](x)
            entry[1](y)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    for name in ("entry", "leaf"):
        dynamic = program.get_function(name).params[0].type.shape
        static = program.get_function(name + "_version_1").params[0].type.shape
        assert [dim.value for dim in dynamic] == [2, -1]
        assert [dim.value for dim in static] == [2, 32]


def test_simt_static_axis_cannot_override_fixed_vf_annotation():
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data: pl.Tensor[[2, pl.STATIC], pl.DT_INT32]):
        data[0, 0] = 1

    @pl.jit
    def kernel(x: pl.Tensor[[3, 32], pl.DT_INT32]):
        with pl.section_vector():
            entry[1](x)

    with pytest.raises(InvalidVal, match="VF parameter 'data' annotated as"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_dynamic_axis_cannot_satisfy_fixed_vf_annotation():
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data: pl.Tensor[[2, 32], pl.DT_INT32]):
        data[0, 0] = 1

    @pl.jit
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32]):
        with pl.section_vector():
            entry[1](x)

    with pytest.raises(InvalidVal, match="VF parameter 'data' annotated as"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_function_rejects_nested_launch():
    @pl.vector_function(mode="simt", max_threads=32)
    def nested_launch():
        _tile_add[32]()

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            nested_launch[32]()

    with pytest.raises(NotSupported, match="Nested SIMT vector-function invocation"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_context_exposes_xyz_components_and_three_dimensional_launch():
    parsed = parse_target_program(_simt_context_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    function_ir = str(program.get_function("_context_probe"))

    assert matched
    assert function_ir.count("simt.thread_idx") >= 3
    assert function_ir.count("simt.block_dim") >= 3
    assert function_ir.count("simt.block_idx") >= 3
    assert function_ir.count("simt.grid_dim") >= 3
    assert "simt.linear_thread_idx" in function_ir
    assert "simt.warp_size" in function_ir
    assert "simt.launch" in str(program)


def test_simt_context_direct_call_uses_named_tuple_field_lowering():
    @pl.vector_function(mode="simt", max_threads=32)
    def direct_context(dst):
        value = (
            pl.simt.thread_idx().x
            + pl.simt.block_dim().y
            + pl.simt.block_idx().z
            + pl.simt.grid_dim().x
        )
        dst[0, 0] = value

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            direct_context[32](dst)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function_ir = str(program.get_function("direct_context"))

    assert function_ir.count("simt.thread_idx") >= 1
    assert function_ir.count("simt.block_dim") >= 1
    assert function_ir.count("simt.block_idx") >= 1
    assert function_ir.count("simt.grid_dim") >= 1


def test_simt_dim3_contexts_can_merge_across_control_flow():
    @pl.vector_function(mode="simt", max_threads=32)
    def merge_context(dst):
        tid = pl.simt.linear_thread_idx()
        if tid > 0:
            context = pl.simt.thread_idx()
        else:
            context = pl.simt.block_idx()
        dst[0, 0] = context.x

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            merge_context[32](dst)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function_ir = str(program.get_function("merge_context"))

    assert "if " in function_ir
    assert "simt.thread_idx" in function_ir
    assert "simt.block_idx" in function_ir


def test_simt_dim3_context_rejects_plain_tuple_merge():
    @pl.vector_function(mode="simt", max_threads=32)
    def merge_context(dst):
        tid = pl.simt.linear_thread_idx()
        if tid > 0:
            context = pl.simt.thread_idx()
        else:
            context = (tid, tid, tid)
        dst[0, 0] = context.x

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            merge_context[32](dst)

    with pytest.raises(NameNotFound, match="Use of potentially undefined variable"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_context_rejects_unknown_named_tuple_field():
    @pl.vector_function(mode="simt", max_threads=32)
    def invalid_context_field(dst):
        dst[0, 0] = pl.simt.thread_idx().w

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            invalid_context_field[32](dst)

    with pytest.raises(InvalidShape, match="Standalone attribute access not supported"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize(
    ("shape", "dtype", "target_memory", "layout", "message"),
    [
        pytest.param(
            [1, 256],
            pl.DT_FP32,
            pl.MemorySpace.Mat,
            pl.NZ,
            "Vec-memory Tile",
            id="memory",
        ),
        pytest.param(
            [16, 16],
            pl.DT_FP32,
            pl.MemorySpace.Vec,
            pl.ZN,
            "must use ND, DN or NZ layout",
            id="layout",
        ),
        pytest.param(
            [256],
            pl.DT_FP32,
            pl.MemorySpace.Vec,
            pl.ND,
            "rank-2 shape",
            id="rank",
        ),
    ],
)
def test_simt_launch_requires_compatible_tile(shape, dtype, target_memory, layout, message):
    kernel = _make_tile_launch_kernel(shape, dtype, target_memory, layout)

    with pytest.raises(PyptoProError, match=message):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_function_rejects_block_operation_before_default_dispatch():
    @pl.vector_function(mode="simt", max_threads=32)
    def block_add(
        dst,
        lhs,
        rhs,
    ):
        pl.add(dst, lhs, rhs)

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        lhs = pl.make_tile(tile_type, addr=128)
        rhs = pl.make_tile(tile_type, addr=256)
        with pl.section_vector():
            block_add[32](dst, lhs, rhs)

    with pytest.raises(NotSupported, match="not supported inside a SIMT function"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_function_rejects_tile_subview():
    @pl.vector_function(mode="simt", max_threads=32)
    def tile_subview(src):
        _ = src[0:4, 0:32]

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            tile_subview[32](src)

    with pytest.raises(InvalidOperation, match="Tile subview"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_tile_parameter_exposes_runtime_valid_shape():
    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        src = pl.make_tile(tile_type, addr=2048)
        with pl.section_vector():
            _tile_valid_shape_access[32](dst, src)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function_ir = str(program.get_function("_tile_valid_shape_access"))

    assert function_ir.count("block.tile_valid_shape") == 2


def test_thread_idx_rejected_outside_simt_function():
    with pytest.raises(InvalidOperation, match="only be used inside"):

        @pl.jit(auto_mutex=False)
        def bad_thread_idx(_jit_entry: pl.DT_INT64):
            _test_result = pl.simt.thread_idx().x

        parse_target_program(bad_thread_idx, ir.SectionKind.Vector)


def test_simt_launch_rejects_threads_above_bound():
    @pl.jit
    def too_many_threads(n: pl.DT_UINT32, delta: pl.DT_FP32):
        tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x0400)
        with pl.section_vector():
            _tile_add[288](dst, src, n, delta)

    with pytest.raises(OutOfRange, match="exceed"):
        parse_target_program(too_many_threads, ir.SectionKind.Vector)


def test_simt_launch_rejects_runtime_tuple_component():
    @pl.jit
    def runtime_dimension(n: pl.DT_UINT32, delta: pl.DT_FP32):
        tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x0400)
        with pl.section_vector():
            _tile_add[8, 4, n](dst, src, n, delta)

    with pytest.raises(InvalidShape, match=r"compile-time integers.*\[1, 2048\]"):
        parse_target_program(runtime_dimension, ir.SectionKind.Vector)


def test_simt_launch_rejects_thread_count_above_hardware_limit():
    @pl.vector_function(mode="simt", max_threads=2048)
    def wide_function():
        return

    @pl.jit
    def too_wide(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            wide_function[2048, 2]()

    with pytest.raises(OutOfRange, match="must not exceed 2048"):
        parse_target_program(too_wide, ir.SectionKind.Vector)


def test_simt_function_infers_parameter_and_callee_return_types_at_call_site():
    @pl.vector_function(mode="simt")
    def inferred_callee(value):
        return value

    @pl.vector_function(mode="simt", max_threads=32)
    def inferred_entry(dst, value):
        dst[0, 0] = inferred_callee(value)

    @pl.jit
    def kernel(value: pl.DT_INT32):
        tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            inferred_entry[32](dst, value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    callee = program.get_function("inferred_callee")
    entry = program.get_function("inferred_entry")

    assert isinstance(callee.params[0].type, ir.ScalarType)
    assert callee.params[0].type.dtype == pl.DT_INT32
    assert len(callee.return_types) == 1
    assert callee.return_types[0].dtype == pl.DT_INT32
    assert isinstance(entry.params[0].type, ir.TileType)
    assert entry.params[1].type.dtype == pl.DT_INT32


@pytest.mark.parametrize(
    "max_threads, kernel_mode",
    [(None, "simd"), (None, "simt"), (32, "simd")],
    ids=["mixed_helper", "kernel_helper", "vf"],
)
def test_simt_functions_accept_optional_annotations(max_threads, kernel_mode):
    def annotated(value: pl.DT_INT32):
        return

    annotated = pl.vector_function(mode="simt", max_threads=max_threads)(annotated)
    if max_threads is None:
        @pl.vector_function(mode="simt", max_threads=32)
        def entry(value):
            annotated(value)
    else:
        entry = annotated

    if kernel_mode == "simt":
        @pl.jit(mode="simt", max_threads=32)
        def kernel(value: pl.DT_INT32):
            annotated(value)
    else:
        @pl.jit
        def kernel(value: pl.DT_INT32):
            with pl.section_vector():
                entry[32](value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function = program.get_function("annotated")
    assert function.params[0].type.dtype == pl.DT_INT32
    assert not function.return_types


@pytest.mark.parametrize("constant_dtype", [pl.DT_INT32, pl.DT_INT64])
def test_simt_helper_return_annotation_validates_inferred_type(constant_dtype):
    @pl.vector_function(mode="simt")
    def identity(value: pl.DT_INT32) -> pl.DT_INT32:
        return value

    constant = ir.ConstInt(1, constant_dtype, ir.Span.unknown())

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        identity(value)
        identity(constant)

    if constant_dtype == pl.DT_INT64:
        with pytest.raises(InvalidVal, match="Return 'identity' annotated as"):
            parse_target_program(kernel, ir.SectionKind.Vector)
        return

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    assert program.get_function("identity").return_types[0].dtype == pl.DT_INT32
    call = _discarded_calls(program.get_function("kernel"))[1]
    specialized = program.get_function(call.name)
    assert not call.args and not specialized.params
    returned = specialized.body.stmts[-1].value[0]
    assert isinstance(returned, ir.ConstInt)
    assert returned.type.dtype == pl.DT_INT32
    assert returned.value == 1


def _discarded_calls(function):
    return [
        stmt.value for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and not stmt.targets and isinstance(stmt.value, ir.Call)
    ]


@pytest.mark.parametrize("mode", ["simd", "simt"])
@pytest.mark.parametrize("first, second, dtype, constant_type", [
    (1, 2, pl.DT_INT64, ir.ConstInt),
    (-1, 0, pl.DT_INT64, ir.ConstInt),
    (True, False, pl.DT_BOOL, ir.ConstBool),
    (1.5, 2.5, pl.DT_FP32, ir.ConstFloat),
])
def test_simt_constants_propagate_through_nested_helpers(mode, first, second, dtype, constant_type):
    @pl.vector_function(mode="simt")
    def identity(value):
        return value

    @pl.vector_function(mode="simt")
    def forward(value):
        return identity(value)

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        forward(value)

    if mode == "simt":
        @pl.jit(mode="simt", max_threads=32)
        def kernel(runtime: pl.DT_INT64):
            forward(first)
            forward(second)
            forward(first)
            forward(runtime)
    else:
        @pl.jit(auto_mutex=False)
        def kernel(runtime: pl.DT_INT64):
            with pl.section_vector():
                entry[32](first)
                entry[32](second)
                entry[32](first)
                entry[32](runtime)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    root = program.get_function("kernel")
    calls = _discarded_calls(root)
    assert len(calls) == 4
    if mode == "simt":
        names = [call.name for call in calls]
        arguments = [list(call.args) for call in calls]
    else:
        assert all(call.name == "simt.launch" for call in calls)
        assert all([dim.value for dim in call.args[:3]] == [32, 1, 1] for call in calls)
        names = [call.kwargs["callee"] for call in calls]
        arguments = [list(call.args[3:]) for call in calls]
        assert all(program.get_function(name).get_attr("max_threads") == 32 for name in names)
    assert names[0] == names[2]
    assert len(set(names)) == 3
    assert [len(args) for args in arguments] == [0, 0, 0, 1]
    assert [len(program.get_function(name).params) for name in names] == [0, 0, 0, 1]

    identity_functions = [
        program.get_function(name) for name in program.functions
        if name == "identity" or name.startswith("identity_version_")
    ]
    constants = []
    for function in identity_functions:
        if function.params:
            continue
        assert len(function.params) == 0
        returned = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ReturnStmt)).value[0]
        assert isinstance(returned, constant_type)
        assert returned.type.dtype == dtype
        constants.append(repr(returned.value))
    assert sorted(constants) == sorted([repr(first), repr(second)])
    runtime_identity = next(function for function in identity_functions if function.params)
    assert len(runtime_identity.params) == 1
    assert runtime_identity.params[0].type.dtype == pl.DT_INT64


@pytest.mark.parametrize("constant_type, first_dtype, second_dtype, value", [
    (ir.ConstInt, pl.DT_INT32, pl.DT_INT64, 1),
    (ir.ConstFloat, pl.DT_FP16, pl.DT_FP32, 1.5),
])
def test_simt_constant_specializations_preserve_dtype(constant_type, first_dtype, second_dtype, value):
    first = constant_type(value, first_dtype, ir.Span.unknown())
    second = constant_type(value, second_dtype, ir.Span.unknown())

    @pl.vector_function(mode="simt")
    def identity(value):
        return value

    @pl.jit(mode="simt", max_threads=32)
    def kernel():
        identity(first)
        identity(second)
        identity(first)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    calls = _discarded_calls(program.get_function("kernel"))
    assert len(calls) == 3
    assert calls[0].name == calls[2].name
    assert calls[0].name != calls[1].name
    for call, dtype in zip(calls, [first_dtype, second_dtype, first_dtype]):
        callee = program.get_function(call.name)
        assert len(call.args) == len(callee.params) == 0
        assert callee.return_types[0].dtype == dtype


def test_simt_float_specialization_names():
    @pl.vector_function(mode="simt")
    def identity(x):
        return x

    @pl.jit(mode="simt", max_threads=32)
    def kernel():
        identity(1.5)
        identity(-2.5)
        identity(0.0)
        identity(1e20)
        identity(1e-20)
        identity(1.5)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    calls = [call.name for call in _discarded_calls(program.get_function("kernel"))]
    assert calls == ["identity", *[f"identity_version_{index}" for index in range(1, 5)], "identity"]


def test_simt_specialized_float_folds_like_literal_expression():
    @pl.vector_function(mode="simt")
    def delta(x):
        return (x + 1.0) - x

    @pl.vector_function(mode="simt")
    def literal_delta():
        return (16777216.0 + 1.0) - 16777216.0

    @pl.jit(mode="simt", max_threads=32)
    def kernel():
        delta(16777216.0)
        literal_delta()

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    specialized, direct = [
        program.get_function(call.name) for call in _discarded_calls(program.get_function("kernel"))
    ]
    assert len(specialized.params) == 0
    folded = specialized.body.stmts[-1].value[0]
    reference = direct.body.stmts[-1].value[0]
    assert isinstance(folded, ir.ConstFloat)
    assert isinstance(reference, ir.ConstFloat)
    assert folded.type.dtype == reference.type.dtype == pl.DT_FP32
    assert folded.value == reference.value


def test_simt_constant_controls_keep_api_adaptation_through_helper():
    @pl.vector_function(mode="simt")
    def shifted(value, offset, width):
        return pl.simt.warp_shfl_up(value, offset, width)

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(dst, value, offset, width):
        dst[pl.simt.linear_thread_idx()] = shifted(value, offset, width)

    @pl.jit(auto_mutex=False)
    def kernel(dst: pl.Tensor[[32], pl.DT_FP32], value: pl.DT_FP32):
        offset = 0
        with pl.section_vector():
            entry[32](dst, value, offset + 1, 32)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    launch = next(call for call in _discarded_calls(program.get_function("kernel")) if call.name == "simt.launch")
    entry_function = program.get_function(launch.kwargs["callee"])
    assert len(entry_function.params) == 2
    assert len(launch.args) == 5  # Three launch dimensions, Tensor and runtime Scalar.
    helper = program.get_function("shifted")
    assert len(helper.params) == 1
    assert helper.params[0].type.dtype == pl.DT_FP32
    shuffle = next(
        stmt.value for stmt in helper.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "simt.warp_shfl_up"
    )
    assert shuffle.name == "simt.warp_shfl_up"
    assert isinstance(shuffle.args[1], ir.ConstInt)
    assert shuffle.args[1].value == 1
    assert shuffle.args[1].type.dtype == pl.DT_INT64
    assert isinstance(shuffle.args[2], ir.ConstInt)
    assert shuffle.args[2].value == 32
    assert shuffle.args[2].type.dtype == pl.DT_INT64


def test_simt_thread_dependent_helper_argument_stays_runtime():
    @pl.vector_function(mode="simt")
    def identity(value):
        return value

    @pl.vector_function(mode="simt", max_threads=32)
    def entry():
        identity(pl.simt.lane_id() % 2)

    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            entry[32]()

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    helper = program.get_function("identity")
    assert len(helper.params) == 1
    function = program.get_function("entry")
    call = next(call for call in _discarded_calls(function) if call.name == "identity")
    assert call.name == "identity"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ir.Var)
    assert call.args[0].type.dtype == helper.params[0].type.dtype


def test_simt_callee_rejects_inconsistent_return_types_across_paths():
    @pl.vector_function(mode="simt")
    def inconsistent_return(condition, integer, floating):
        if condition:
            return integer
        return floating

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(condition, integer, floating):
        inconsistent_return(condition, integer, floating)

    @pl.jit
    def kernel(condition: pl.DT_BOOL, integer: pl.DT_INT32, floating: pl.DT_FP32):
        with pl.section_vector():
            entry[32](condition, integer, floating)

    with pytest.raises(
        InvalidType,
        match="Function 'inconsistent_return' has inconsistent return types across return paths",
    ):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_function_specializes_unannotated_argument_types():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        return

    @pl.jit
    def kernel(integer: pl.DT_INT32, floating: pl.DT_FP32):
        with pl.section_vector():
            entry[32](integer)
            entry[32](floating)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    functions = [f for f in program.functions.values() if f.func_type == ir.FunctionType.SimtVF]
    assert len(functions) == 2
    assert {f.name for f in functions} == {"entry", "entry_version_1"}
    functions = sorted(functions, key=lambda f: f.name)
    assert [f.params[0].type.dtype for f in functions] == [pl.DT_INT32, pl.DT_FP32]


def test_simt_entry_rejects_value_return():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        return value

    @pl.jit
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            entry[32](value)

    with pytest.raises(NotSupported, match="only supports bare return or return None"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_scalar_simt_callee_accepts_early_return_when_all_paths_return():
    @pl.vector_function(mode="simt")
    def absolute(value):
        if value < 0:
            return -value
        return value

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        absolute(value)

    @pl.jit
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            entry[32](value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function = program.get_function("absolute")
    assert function.func_type == ir.FunctionType.SimtCallee
    assert str(function).count("return") == 2


def test_simt_callee_cannot_be_launched_directly():
    @pl.jit
    def invalid_launch(value: pl.DT_INT32):
        with pl.section_vector():
            _callee_add[32](value, value)

    with pytest.raises(InvalidVal, match="not a launchable"):
        parse_target_program(invalid_launch, ir.SectionKind.Vector)


def test_recursive_simt_callee_is_rejected_during_instantiation():
    @pl.vector_function(mode="simt")
    def recursive(value):
        return recursive(value)

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        recursive(value)

    @pl.jit
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            entry[32](value)

    with pytest.raises(NotSupported, match="Recursive helper"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pl.vector_function(mode="simt")
def _identity(value):
    return value


def test_simt_kernel_helper_rejects_recursive_call_chain():
    @pl.vector_function(mode="simt")
    def first(value):
        return second(value)

    @pl.vector_function(mode="simt")
    def second(value):
        return first(value)

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        first(value)

    with pytest.raises(NotSupported, match="Recursive"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("nested", [False, True])
def test_simt_kernel_rejects_call_to_launchable_vf(nested):
    @pl.vector_function(mode="simt", max_threads=32)
    def vf(value):
        return

    @pl.vector_function(mode="simt")
    def helper(value):
        vf(value)

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        if nested:
            helper(value)
        else:
            vf(value)

    with pytest.raises(InvalidVal, match="must omit max_threads"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_kernel_helper_rejects_tuple_parameter():
    @pl.vector_function(mode="simt")
    def helper(value):
        return

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        helper((value, value))

    with pytest.raises((InvalidVal, NotSupported), match="scalar|Scalar|Tuple|tuple"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("through_helper", [False, True])
def test_simt_kernel_checks_launch_at_call_site(through_helper):
    @pl.vector_function(mode="simt", max_threads=32)
    def vf(value):
        return

    @pl.vector_function(mode="simt")
    def helper(value):
        vf[32](value)

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        if through_helper:
            helper(value)
        else:
            vf[32](value)

    with pytest.raises(NotSupported, match="Nested SIMT"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_kernel_helper_rejects_tensor_return():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(src: pl.Tensor[[32], pl.DT_INT32]):
        _identity(src)

    with pytest.raises(InvalidVal, match="must return None or one scalar"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_launch_auto_mutex_inserts_pipe_v_lock_unlock():
    @pl.vector_function(mode="simt", max_threads=256)
    def inplace_add(data, delta):
        tid = pl.simt.linear_thread_idx()
        data[0, tid] = data[0, tid] + delta

    @pl.jit
    def kernel(
        x: pl.Tensor[[1, 256], pl.DT_FP32],
        out: pl.Tensor[[1, 256], pl.DT_FP32],
        delta: pl.DT_FP32,
    ):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        data = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
        with pl.section_vector():
            pl.load(data.current(), x, [0, 0])
            inplace_add[256](data.current(), delta)
            pl.store(out, data.current(), [0, 0])

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    assert "system.mutex_lock_dyn" not in str(program)
    program = ir.Pass.insert_sync()(program)
    ir_str = str(program)

    assert "system.mutex_lock_dyn" in ir_str
    assert "system.mutex_unlock_dyn" in ir_str
    assert "simt.launch" in ir_str

    kernel_ir = str(program.get_function("kernel"))
    lock_pos = kernel_ir.index("system.mutex_lock_dyn")
    launch_pos = kernel_ir.index("simt.launch")
    unlock_pos = kernel_ir.index("system.mutex_unlock_dyn", launch_pos)
    assert lock_pos < launch_pos < unlock_pos


@pl.vector_function(mode="simt", max_threads=32)
def _warp_ops(value, predicate_value):
    lane = pl.simt.lane_id()
    pl.simt.lanemask_eq()
    pl.simt.lanemask_le()
    pl.simt.lanemask_lt()
    pl.simt.lanemask_ge()
    pl.simt.lanemask_gt()
    predicate = lane < 16
    pl.simt.warp_all(predicate)
    pl.simt.warp_any(predicate_value)
    pl.simt.warp_ballot(predicate)
    pl.simt.warp_active_mask()
    warp_width = pl.simt.warp_size()
    subgroup_width = pl.simt.cast(warp_width // 2, pl.DT_INT32)
    pl.simt.warp_shfl(value, 0)
    pl.simt.warp_shfl_up(value, 1, subgroup_width)
    pl.simt.warp_shfl_down(value, 1, width=8)
    pl.simt.warp_shfl_xor(value, 1)
    pl.simt.warp_reduce_add(value)
    pl.simt.warp_reduce_max(value)
    pl.simt.warp_reduce_min(value)


@pl.jit
def _warp_kernel(value: pl.DT_FP32, predicate_value: pl.DT_INT32):
    with pl.section_vector():
        _warp_ops[32](value, predicate_value)


def test_warp_operations_parse_to_registered_ir_calls():
    parsed = parse_target_program(_warp_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    function_ir = str(program.get_function("_warp_ops"))

    assert matched
    for op_name in (
        "lane_id",
        "lanemask_eq",
        "lanemask_le",
        "lanemask_lt",
        "lanemask_ge",
        "lanemask_gt",
        "warp_all",
        "warp_any",
        "warp_ballot",
        "warp_active_mask",
        "warp_size",
        "warp_shfl",
        "warp_shfl_up",
        "warp_shfl_down",
        "warp_shfl_xor",
        "warp_reduce_add",
        "warp_reduce_max",
        "warp_reduce_min",
    ):
        assert f"simt.{op_name}" in function_ir


@pl.vector_function(mode="simt", max_threads=32)
def _nop_ops():
    pl.simt.nop(4)
    pl.simt.nop(0)


@pl.jit
def _nop_kernel():
    with pl.section_vector():
        _nop_ops[32]()


def test_simt_nop_parses_with_a_constant_count():
    program = parse_target_program(_nop_kernel, ir.SectionKind.Vector).program
    function_ir = str(program.get_function("_nop_ops"))

    assert "simt.nop(4)" in function_ir
    assert "simt.nop(0)" in function_ir


def test_simt_nop_rejects_a_negative_count():
    @pl.vector_function(mode="simt", max_threads=32)
    def body():
        pl.simt.nop(-1)

    @pl.jit
    def kernel():
        with pl.section_vector():
            body[32]()

    with pytest.raises(InvalidVal, match="at least 0"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_nop_requires_a_constant_count():
    @pl.vector_function(mode="simt", max_threads=32)
    def body(n):
        pl.simt.nop(n)

    @pl.jit
    def kernel(n: pl.DT_INT32):
        with pl.section_vector():
            body[32](n)

    with pytest.raises(InvalidType, match="compile-time integer constant"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_nop_rejects_an_oversized_count():
    @pl.vector_function(mode="simt", max_threads=32)
    def body():
        pl.simt.nop(2 ** 31)

    @pl.jit
    def kernel():
        with pl.section_vector():
            body[32]()

    with pytest.raises(InvalidVal, match="at most 2147483647"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_shuffle_accepts_runtime_controls_with_asc_dtypes():
    @pl.vector_function(mode="simt", max_threads=32)
    def runtime_shuffle(
        value,
        src_lane,
        delta,
        width,
    ):
        pl.simt.warp_shfl(value, src_lane, width)
        pl.simt.warp_shfl_up(value, delta, width)
        pl.simt.warp_shfl_down(value, delta, width)
        pl.simt.warp_shfl_xor(value, src_lane, width)

    @pl.jit
    def kernel(
        value: pl.DT_FP16,
        src_lane: pl.DT_INT32,
        delta: pl.DT_UINT32,
        width: pl.DT_INT32,
    ):
        with pl.section_vector():
            runtime_shuffle[32](value, src_lane, delta, width)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function_ir = str(program.get_function("runtime_shuffle"))
    assert function_ir.count("simt.warp_shfl") == 4


@pytest.mark.parametrize("use_shuffle", [False, True])
def test_warp_controls_follow_expression_range_checks(use_shuffle):
    if use_shuffle:
        @pl.vector_function(mode="simt", max_threads=32)
        def wide_controls(value):
            pl.simt.warp_shfl_xor(value, 1, width=(1 << 70) - (1 << 70) + 32)
    else:
        @pl.vector_function(mode="simt", max_threads=32)
        def wide_controls(value):
            pl.simt.warp_all(18446744073709551616 - 18446744073709551615)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32):
        with pl.section_vector():
            wide_controls[32](value)

    with pytest.raises(OutOfRange):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_warp_operation_rejected_outside_simt_function():
    with pytest.raises(InvalidOperation, match="only be used inside"):

        @pl.jit(auto_mutex=False)
        def bad_lane_id(_jit_entry: pl.DT_INT64):
            pl.simt.lane_id()

        parse_target_program(bad_lane_id, ir.SectionKind.Vector)


@pl.vector_function(mode="simt", max_threads=32)
def atomic_probe(dst, old_values, linear):
    tid = pl.simt.linear_thread_idx()
    if linear:
        old_values[0, tid] = pl.simt.atomic_add(dst, tid, 1)
    else:
        old_values[0, tid] = pl.simt.atomic_add(dst, [0, 0], 1)


@pl.vector_function(mode="simt", max_threads=1)
def atomic_ops_probe(
    i32,
    u32,
    u64,
    fp16,
    bf16,
    fp32,
    grid,
):
    pl.simt.atomic_add(i32, [0, 0], i32[0, 1])
    pl.simt.atomic_add(u32, [0, 0], u32[0, 1])
    pl.simt.atomic_add(fp16, [0, 0], fp16[0, 1])
    pl.simt.atomic_add(bf16, [0, 0], bf16[0, 1])
    pl.simt.atomic_add(fp32, [0, 0], fp32[0, 1])
    i32[0, 1] = pl.simt.atomic_add(i32, [0, 1], -1)
    pl.simt.atomic_add(u32, [0, 1], 1)
    pl.simt.atomic_add(fp16, [0, 2], 1.0)
    pl.simt.atomic_add(bf16, [0, 2], 1.0)
    pl.simt.atomic_add(fp32, [0, 2], 1.0)
    pl.simt.atomic_sub(i32, [0, 0], 1)
    pl.simt.atomic_exch(i32, [0, 0], 1)
    pl.simt.atomic_max(i32, [0, 0], 1)
    pl.simt.atomic_min(i32, [0, 0], 1)
    i32[0, 3] = pl.simt.atomic_cas(i32, [0, 0], 0, 1)
    pl.simt.atomic_and(u32, [0, 0], 1)
    pl.simt.atomic_or(u32, [0, 0], 1)
    pl.simt.atomic_xor(u32, [0, 0], 1)
    pl.simt.atomic_inc(u32, [0, 0], 1)
    pl.simt.atomic_dec(u64, [0, 0], 1)
    u64[0, 2] = pl.simt.atomic_exch(u64, [0, 1], 18446744073709551615)
    row = pl.simt.cast(pl.simt.thread_idx().x, pl.DT_INT32)
    col = pl.simt.cast(pl.simt.thread_idx().y, pl.DT_INT32)
    old = pl.simt.atomic_add(grid, [row, col], 1)
    grid[row, col] = old


def _parse_one_tile_function(function, dtype, shape=(1, 32)):
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(tile):
        function(tile)

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=shape, dtype=dtype, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            entry[1](tile)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program.get_function(function.__name__)


def _parse_tile_scalar_function(function, tile_dtype, scalar_dtype):
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(tile, value):
        function(tile, value)

    if scalar_dtype == pl.DT_INT32:

        @pl.jit
        def kernel(value: pl.DT_INT32):
            tile_type = pl.TileType(shape=[1, 32], dtype=tile_dtype, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0)
            with pl.section_vector():
                entry[1](tile, value)

    elif scalar_dtype == pl.DT_UINT32:

        @pl.jit
        def kernel(value: pl.DT_UINT32):
            tile_type = pl.TileType(shape=[1, 32], dtype=tile_dtype, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0)
            with pl.section_vector():
                entry[1](tile, value)

    elif scalar_dtype == pl.DT_FP32:

        @pl.jit
        def kernel(value: pl.DT_FP32):
            tile_type = pl.TileType(shape=[1, 32], dtype=tile_dtype, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tile_type, addr=0)
            with pl.section_vector():
                entry[1](tile, value)

    else:
        raise ValueError(f"Unsupported scalar dtype: {scalar_dtype}")

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program.get_function(function.__name__)


def _parse_tile_atomic(offset):
    @pl.vector_function(mode="simt")
    def invalid_offset(dst):
        pl.simt.atomic_add(dst, offset, 1)

    return _parse_one_tile_function(invalid_offset, pl.DT_INT32)


def _parse_ptr_atomic(ptr_dtype, offset):
    @pl.vector_function(mode="simt", max_threads=1)
    def invalid_ptr(dst):
        pl.simt.atomic_add(dst, offset, 1)

    @pl.jit(auto_mutex=False)
    def kernel(dst: pl.Ptr[ptr_dtype]):
        with pl.section_vector():
            invalid_ptr[1](dst)

    return parse_target_program(kernel, ir.SectionKind.Vector).program


@pl.jit
def atomic_probe_kernel(
    i32: pl.Tensor[[1, 32], pl.DT_INT32],
    u32: pl.Tensor[[1, 32], pl.DT_UINT32],
    u64: pl.Tensor[[1, 4], pl.DT_UINT64],
    fp16: pl.Tensor[[1, 32], pl.DT_FP16],
    bf16: pl.Tensor[[1, 32], pl.DT_BF16],
    fp32: pl.Tensor[[1, 32], pl.DT_FP32],
    grid: pl.Tensor[[4, 8], pl.DT_INT32],
):
    tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    tile_dst = pl.make_tile(tile_type, addr=0x0000)
    tile_old = pl.make_tile(tile_type, addr=0x0080)
    with pl.section_vector():
        atomic_probe[32](tile_dst, tile_old, False)
        atomic_probe[32](pl.make_ptr(i32), i32, True)
        atomic_probe[32](i32, i32, False)
        atomic_ops_probe[1](i32, u32, u64, fp16, bf16, fp32, grid)


def test_simt_atomic_ir():
    program = parse_target_program(atomic_probe_kernel, ir.SectionKind.Vector).program
    assert_ir_matches_dump(program, Path(__file__).with_suffix("") / "atomic_probe.pypto")


def test_simt_atomic_parse_errors():
    @pl.vector_function(mode="simt")
    def old_signature(dst, value):
        pl.simt.atomic_add(dst[0, 0], value)

    @pl.vector_function(mode="simt")
    def scalar_target(dst, value):
        pl.simt.atomic_add(value, [0, 0], value)

    @pl.vector_function(mode="simt")
    def half_result(dst):
        return pl.simt.atomic_add(dst, [0, 0], 1.0)

    @pl.vector_function(mode="simt")
    def float_literal(dst):
        pl.simt.atomic_add(dst, [0, 0], 1.0)

    @pl.vector_function(mode="simt")
    def bad_subscript(dst):
        dst[0, 0] = dst[0, 0, 18446744073709551616]

    cases = [
        ("old-signature", _parse_tile_scalar_function, (old_signature, pl.DT_INT32, pl.DT_INT32),
         InvalidArgument, "value"),
        ("scalar-target", _parse_tile_scalar_function, (scalar_target, pl.DT_INT32, pl.DT_INT32),
         InvalidType, "target"),
        ("tile-rank-low", _parse_tile_atomic, ([0],), InvalidShape, "rank"),
        ("tile-rank-high", _parse_tile_atomic, ([0, 0, 0],), InvalidShape, "rank"),
        ("tile-negative", _parse_tile_atomic, ([-1, 0],), InvalidVal, "non-negative"),
        ("tile-out-of-range", _parse_tile_atomic, ([0, 32],), OutOfRange, "out of range"),
        ("tile-float", _parse_tile_atomic, ([0, 1.0],), InvalidType, "integer scalar"),
        ("tile-bool", _parse_tile_atomic, ([0, True],), InvalidType, "integer scalar"),
        ("tile-scalar-offset", _parse_tile_atomic, (0,), InvalidType, "offset"),
        ("subscript-rank", _parse_one_tile_function, (bad_subscript, pl.DT_INT32),
         InvalidShape, "Subscript has 3 indices but container has rank 2"),
        ("half-result-fp16", _parse_one_tile_function, (half_result, pl.DT_FP16),
         InvalidType, "returns no value"),
        ("half-result-bf16", _parse_one_tile_function, (half_result, pl.DT_BF16),
         InvalidType, "returns no value"),
        ("float-literal-int", _parse_one_tile_function, (float_literal, pl.DT_INT32),
         InvalidType, "integer scalar"),
        ("ptr-tuple-offset", _parse_ptr_atomic, (pl.DT_INT32, [0]), InvalidType, "Pointer offset"),
        ("ptr-negative-offset", _parse_ptr_atomic, (pl.DT_INT32, -1), InvalidVal, "non-negative"),
        ("ptr-float-offset", _parse_ptr_atomic, (pl.DT_INT32, 1.0), InvalidType,
         "offset expects Offset | int"),
        ("ptr-bool-offset", _parse_ptr_atomic, (pl.DT_INT32, True), InvalidType, "integer scalar"),
        ("ptr-unsupported-dtype", _parse_ptr_atomic, (pl.DT_UINT8, 0), NotSupported, "on GM Ptr"),
    ]
    for case_id, parse, args, exc_type, message in cases:
        with pytest.raises(exc_type) as caught:
            parse(*args)
        assert message in str(caught.value), f"{case_id}: expected {message!r} in {caught.value}"


def test_simt_cast_is_not_exported_as_shared_language_api():
    assert not hasattr(pl, "scalar_cast")


def test_simt_cast_rejects_ordinary_function():
    with pytest.raises(InvalidOperation, match="can only be used inside a SIMT function"):

        @pl.jit(auto_mutex=False)
        def unsupported_context(value: pl.DT_INT64):
            _test_result = pl.simt.cast(value, pl.DT_INT32)

        parse_target_program(unsupported_context, ir.SectionKind.Vector)


def test_simt_cast_is_available_inside_simt_helper():
    @pl.vector_function(mode="simt")
    def cast_value(value):
        _test_result = pl.simt.cast(value, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT)

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(value):
        cast_value(value)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32):
        with pl.section_vector():
            entry[1](value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    cast_value = program.get_function(cast_value.__name__)

    function_ir = str(cast_value)
    assert "simt.cast" in function_ir


def test_simt_cast_rejects_plain_integer_round_mode():
    with pytest.raises(InvalidType, match="mode expects"):

        @pl.vector_function(mode="simt", max_threads=1)
        def integer_mode(value):
            _test_result = pl.simt.cast(value, pl.DT_FP16, mode=1)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                integer_mode[1](value)

        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_cast_rejects_wrong_positional_arity():
    with pytest.raises(InvalidArgument, match="missing a required argument: 'dtype'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def missing_dtype(value):
            _test_result = pl.simt.cast(value)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                missing_dtype[1](value)

        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_cast_rejects_non_dtype_target():
    with pytest.raises(InvalidType, match="dtype expects"):

        @pl.vector_function(mode="simt", max_threads=1)
        def invalid_dtype(value):
            _test_result = pl.simt.cast(value, 1)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                invalid_dtype[1](value)

        parse_target_program(kernel, ir.SectionKind.Vector)


def test_simt_cast_rejects_unexpected_keyword():
    with pytest.raises(InvalidArgument, match="unexpected keyword argument 'saturate'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def unexpected_keyword(value):
            _test_result = pl.simt.cast(value, pl.DT_FP16, saturate=True)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                unexpected_keyword[1](value)

        parse_target_program(kernel, ir.SectionKind.Vector)


def test_scalar_math_is_available_in_simt_functions():
    @pl.vector_function(mode="simt", max_threads=1)
    def scalar_math(value, rhs, addend):
        transformed = pl.simt.min(value, pl.simt.abs(rhs))
        _test_result = pl.simt.fma(pl.simt.sqrt(transformed), rhs, addend)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32, rhs: pl.DT_FP32, addend: pl.DT_FP32):
        with pl.section_vector():
            scalar_math[1](value, rhs, addend)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    scalar_math = program.get_function(scalar_math.__name__)

    function_ir = str(scalar_math)
    for name in ("abs", "min", "sqrt", "fma"):
        assert f"simt.{name}(" in function_ir


def test_scalar_math_rejects_ordinary_function():
    with pytest.raises(InvalidOperation, match="can only be used inside a SIMT function"):

        @pl.jit(auto_mutex=False)
        def unsupported(value: pl.DT_FP32):
            _test_result = pl.simt.exp(value)

        parse_target_program(unsupported, ir.SectionKind.Vector)


def test_scalar_math_rejects_wrong_arity_and_accepts_keywords():
    with pytest.raises(InvalidArgument, match="missing a required argument: 'addend'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def missing_addend(value):
            _test_result = pl.simt.fma(value, value)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                missing_addend[1](value)

        parse_target_program(kernel, ir.SectionKind.Vector)

    @pl.vector_function(mode="simt", max_threads=1)
    def keyword_argument(value):
        _test_result = pl.simt.exp(value=value)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32):
        with pl.section_vector():
            keyword_argument[1](value)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    assert "simt.exp(" in str(program.get_function(keyword_argument.__name__))


def test_simt_operations_reject_argument_unpacking_at_common_entry():
    @pl.vector_function(mode="simt", max_threads=1)
    def positional_unpacking(value):
        _test_result = pl.simt.exp(*(value,))

    @pl.vector_function(mode="simt", max_threads=1)
    def keyword_unpacking(value):
        _test_result = pl.simt.exp(**{"value": value})

    for function in (positional_unpacking, keyword_unpacking):

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                function[1](value)

        with pytest.raises(InvalidArgument, match="does not support argument unpacking"):
            parse_target_program(kernel, ir.SectionKind.Vector)


# -----------------------------------------------------------------------------------------------------------
# SIMT cooperative group validation
# -----------------------------------------------------------------------------------------------------------


def test_group_method_requires_receiver():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        pl.simt.ThreadBlock.size()

    with pytest.raises(RuntimeFailure, match="missing .*required positional argument: 'group'"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("extra_argument,message", [
    pytest.param(True, "too many positional arguments", id="extra-query-argument"),
    pytest.param(False, "missing a required argument: 'src_rank'", id="missing-shuffle-argument"),
])
def test_group_method_checks_explicit_arguments(extra_argument, message):
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        block = pl.simt.this_thread_block()
        if extra_argument:
            block.size(1)
        else:
            tile = pl.simt.tiled_partition(block, 8)
            tile.shfl(1)

    with pytest.raises(InvalidArgument, match=message):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_group_method_rejects_unsupported_operation():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        active = pl.simt.coalesced_threads()
        active.shfl_xor(1, 1)

    with pytest.raises(NotSupported, match="shfl_xor"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_group_method_accepts_group_expression():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        pl.simt.this_thread_block().sync()

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    function = program.get_function(kernel.__name__)
    factory, sync = [
        stmt for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]
    assert factory.value.name == "simt.group.this_thread_block"
    assert sync.value.name == "simt.thread_block.sync"
    assert ir.structural_equal(sync.value.args[0], factory.targets[0])


@pytest.mark.parametrize("in_helper", [False, True])
def test_grid_group_requires_standalone_simt_entry(in_helper):
    @pl.vector_function(mode="simt")
    def helper():
        pl.simt.this_grid()

    @pl.vector_function(mode="simt", max_threads=32)
    def vf():
        if in_helper:
            helper()
        else:
            pl.simt.this_grid()

    @pl.jit
    def mixed(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            vf[32]()

    with pytest.raises(InvalidOperation, match="requires a standalone SIMT kernel"):
        parse_target_program(mixed, ir.SectionKind.Vector)
