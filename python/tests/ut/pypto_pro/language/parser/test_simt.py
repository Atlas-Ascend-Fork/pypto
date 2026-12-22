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
from pypto_pro.ir.op import simt
import pypto_pro.language as pl
import pytest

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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_helper_can_only_be_called_from_simt_function():
    @pl.vector_function(mode="simt")
    def helper():
        return

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            helper()

    with pytest.raises(InvalidOperation, match="cannot be called directly outside a SIMT function"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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


@pytest.mark.parametrize(
    "annotation, error_type, message",
    [
        ("pl.Ptr[pl.DT_FP32]", InvalidVal, "must resolve to a scalar or Tensor"),
        ("pl.Tensor[[pl.DYNAMIC], pl.DT_FP32]", InvalidType, "requires a static shape"),
        ("pl.Tensor[[32], pl.DT_INT4]", NotSupported, "unsupported sub-byte dtype"),
        ("pl.Tensor[[16, 16], pl.DT_FP32, pl.NZ]", InvalidVal, r"requires a contiguous layout \(ND/NCHW/NCDHW\)"),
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


def test_simt_indexed_invocation_accepts_keyword_arguments():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        return

    @pl.jit
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            entry[32](value=value)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_tile_function_and_launch_build_vector_program():
    program, matched = _simt_tile_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
    kernel_def = kernel.to_kernel_def()
    program, matched = kernel_def.parse_target_program(ir.SectionKind.Vector)

    assert matched and kernel_def.requires_simt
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

    kernel_def = kernel.to_kernel_def()
    program, matched = kernel_def.parse_target_program(ir.SectionKind.Vector)

    assert_golden(program, case="test_9201_simd_kernel_does_not_parse_unused_simt_function")
    assert callable(unused)
    assert matched
    assert set(program.functions) == {"kernel"}
    assert "block.add" in str(program)
    assert "simt.launch" not in str(program)
    assert not kernel_def.requires_simt


def test_simt_callee_records_type_calls_and_reachable_dependencies():
    program, matched = _simt_callee_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
    program, matched = _simt_gm_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("_gm_add")
    function_ir = str(function)

    assert matched
    assert function.func_type == ir.FunctionType.SimtVF
    assert function_ir.count("block.getval") == 1
    assert function_ir.count("block.setval") == 1
    assert set(program.functions) == {"_gm_add", "_simt_gm_kernel"}
    assert "simt.launch" in str(program)


def test_simt_function_rejects_nested_launch():
    @pl.vector_function(mode="simt", max_threads=32)
    def nested_launch():
        _tile_add[32]()

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            nested_launch[32]()

    with pytest.raises(NotSupported, match="Nested SIMT vector-function invocation"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_context_exposes_xyz_components_and_three_dimensional_launch():
    program, matched = _simt_context_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
            [8, 256],
            pl.DT_FP32,
            pl.MemorySpace.Vec,
            pl.DN,
            "ND Vec Tile",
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_tile_parameter_exposes_runtime_valid_shape():
    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        tile_type = pl.TileType(shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        src = pl.make_tile(tile_type, addr=2048)
        with pl.section_vector():
            _tile_valid_shape_access[32](dst, src)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function_ir = str(program.get_function("_tile_valid_shape_access"))

    assert function_ir.count("block.tile_valid_shape") == 2


def test_thread_idx_rejected_outside_simt_function():
    with pytest.raises(InvalidOperation, match="only be used inside"):

        @pl.jit(auto_mutex=False)
        def bad_thread_idx(_jit_entry: pl.DT_INT64):
            _test_result = pl.simt.thread_idx().x

        bad_thread_idx.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_launch_rejects_threads_above_bound():
    @pl.jit
    def too_many_threads(n: pl.DT_UINT32, delta: pl.DT_FP32):
        tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x0400)
        with pl.section_vector():
            _tile_add[288](dst, src, n, delta)

    with pytest.raises(OutOfRange, match="exceed"):
        too_many_threads.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_launch_rejects_runtime_tuple_component():
    @pl.jit
    def runtime_dimension(n: pl.DT_UINT32, delta: pl.DT_FP32):
        tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x0400)
        with pl.section_vector():
            _tile_add[8, 4, n](dst, src, n, delta)

    with pytest.raises(InvalidShape, match=r"compile-time integers.*\[1, 2048\]"):
        runtime_dimension.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_launch_rejects_thread_count_above_hardware_limit():
    @pl.vector_function(mode="simt", max_threads=2048)
    def wide_function():
        return

    @pl.jit
    def too_wide(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            wide_function[2048, 2]()

    with pytest.raises(OutOfRange, match="must not exceed 2048"):
        too_wide.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
            kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
        return

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_function_specializes_unannotated_argument_types():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry(value):
        return

    @pl.jit
    def kernel(integer: pl.DT_INT32, floating: pl.DT_FP32):
        with pl.section_vector():
            entry[32](integer)
            entry[32](floating)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("absolute")
    assert function.func_type == ir.FunctionType.SimtCallee
    assert str(function).count("return") == 2


def test_simt_callee_cannot_be_launched_directly():
    @pl.jit
    def invalid_launch(value: pl.DT_INT32):
        with pl.section_vector():
            _callee_add[32](value, value)

    with pytest.raises(InvalidVal, match="not a launchable"):
        invalid_launch.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_kernel_helper_rejects_tuple_parameter():
    @pl.vector_function(mode="simt")
    def helper(value):
        return

    @pl.jit(mode="simt", max_threads=32)
    def kernel(value: pl.DT_INT32):
        helper((value, value))

    with pytest.raises((InvalidVal, NotSupported), match="scalar|Scalar|Tuple|tuple"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_kernel_helper_rejects_tensor_return():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(src: pl.Tensor[[32], pl.DT_INT32]):
        _identity(src)

    with pytest.raises(InvalidVal, match="must return None or one scalar"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
    program, matched = _warp_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
    program, _ = _nop_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_nop_requires_a_constant_count():
    @pl.vector_function(mode="simt", max_threads=32)
    def body(n):
        pl.simt.nop(n)

    @pl.jit
    def kernel(n: pl.DT_INT32):
        with pl.section_vector():
            body[32](n)

    with pytest.raises(InvalidType, match="compile-time integer constant"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_nop_rejects_an_oversized_count():
    @pl.vector_function(mode="simt", max_threads=32)
    def body():
        pl.simt.nop(2 ** 31)

    @pl.jit
    def kernel():
        with pl.section_vector():
            body[32]()

    with pytest.raises(InvalidVal, match="at most 2147483647"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_fixed_signatures_keep_constant_only_operands():
    @pl.vector_function(mode="simt", max_threads=32)
    def literals():
        pl.simt.warp_all(1)
        pl.simt.warp_shfl_up(1, 1, width=8)
        pl.simt.jn(2, 1)
        pl.simt.byte_perm(1, 2, 3)

    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            literals[32]()

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    calls = _discarded_calls(program.get_function("literals"))
    results = {
        "simt.warp_all": pl.DT_INT32,
        "simt.warp_shfl_up": pl.DT_INT64,
        "simt.jn": pl.DT_FP32,
        "simt.byte_perm": pl.DT_UINT32,
    }
    assert [call.name for call in calls] == list(results)
    for call in calls:
        assert all(isinstance(arg, ir.ConstInt) and arg.type.dtype == pl.DT_INT64 for arg in call.args)
        assert call.type.dtype == results[call.name]


def test_warp_vote_checks_integer_constant_range():
    @pl.vector_function(mode="simt", max_threads=32)
    def vote():
        pl.simt.warp_all(2147483648)

    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            vote[32]()

    with pytest.raises(OutOfRange, match=r"simt\.warp_all"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_warp_operation_rejected_outside_simt_function():
    with pytest.raises(InvalidOperation, match="only be used inside"):

        @pl.jit(auto_mutex=False)
        def bad_lane_id(_jit_entry: pl.DT_INT64):
            pl.simt.lane_id()

        bad_lane_id.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pl.vector_function(mode="simt", max_threads=32)
def _atomic_add_tile(
    dst,
    old_values,
    value,
):
    tid = pl.simt.linear_thread_idx()
    old_values[0, tid] = pl.simt.atomic_add(dst, [0, 0], value)


@pl.vector_function(mode="simt", max_threads=32)
def _atomic_add_tensor(
    dst,
    old_values,
    value,
):
    tid = pl.simt.linear_thread_idx()
    old_values[0, tid] = pl.simt.atomic_add(dst, [0, 0], value)


@pl.vector_function(mode="simt")
def _atomic_rmw_ops(
    numeric,
    bitwise,
    counter,
    int_value,
    uint_value,
):
    pl.simt.atomic_sub(numeric, [0, 0], int_value)
    pl.simt.atomic_exch(numeric, [0, 0], int_value)
    pl.simt.atomic_max(numeric, [0, 0], int_value)
    pl.simt.atomic_min(numeric, [0, 0], int_value)
    pl.simt.atomic_cas(numeric, [0, 0], int_value, int_value)
    pl.simt.atomic_and(bitwise, [0, 0], uint_value)
    pl.simt.atomic_or(bitwise, [0, 0], uint_value)
    pl.simt.atomic_xor(bitwise, [0, 0], uint_value)
    pl.simt.atomic_inc(counter, [0, 0], uint_value)
    pl.simt.atomic_dec(counter, [0, 0], uint_value)


@pl.vector_function(mode="simt", max_threads=1)
def _atomic_rmw_ops_entry(numeric, bitwise, counter, int_value, uint_value):
    _atomic_rmw_ops(numeric, bitwise, counter, int_value, uint_value)


@pl.jit
def _atomic_add_tile_kernel(value: pl.DT_INT32):
    tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    dst = pl.make_tile(tile_type, addr=0x0000)
    old_values = pl.make_tile(tile_type, addr=0x0080)
    with pl.section_vector():
        _atomic_add_tile[32](dst, old_values, value)


@pl.jit
def _atomic_add_tensor_kernel(
    dst: pl.Tensor[[1, 32], pl.DT_INT64],
    old_values: pl.Tensor[[1, 32], pl.DT_INT64],
    value: pl.DT_INT64,
):
    with pl.section_vector():
        _atomic_add_tensor[32](dst, old_values, value)


@pl.jit
def _atomic_rmw_ops_kernel(int_value: pl.DT_INT32, uint_value: pl.DT_UINT32):
    int_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    uint_type = pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
    numeric = pl.make_tile(int_type, addr=0)
    bitwise = pl.make_tile(uint_type, addr=128)
    counter = pl.make_tile(uint_type, addr=256)
    with pl.section_vector():
        _atomic_rmw_ops_entry[1](numeric, bitwise, counter, int_value, uint_value)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    return program.get_function(function.__name__)


def _parse_two_tile_function(function, first_dtype, second_dtype):
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(first, second):
        function(first, second)

    @pl.jit
    def kernel(_jit_entry: pl.DT_INT64):
        first_type = pl.TileType(shape=[1, 32], dtype=first_dtype, target_memory=pl.MemorySpace.Vec)
        second_type = pl.TileType(shape=[1, 32], dtype=second_dtype, target_memory=pl.MemorySpace.Vec)
        first = pl.make_tile(first_type, addr=0)
        second = pl.make_tile(second_type, addr=4096)
        with pl.section_vector():
            entry[1](first, second)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    return program.get_function(function.__name__)


def test_atomic_add_uses_tile_coordinates_and_returns_old_value():
    program, matched = _atomic_add_tile_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function_ir = str(program.get_function("_atomic_add_tile"))

    assert matched
    assert function_ir.count("simt.atomic_add") == 1
    assert "block.getval" not in function_ir
    assert "block.setval" in function_ir
    assert "simt.launch" in str(program)


@pytest.mark.parametrize(
    ("kernel", "function_name"),
    ((_atomic_add_tile_kernel, "_atomic_add_tile"), (_atomic_add_tensor_kernel, "_atomic_add_tensor")),
)
def test_atomic_result_is_materialized_before_subscript_write(kernel, function_name):
    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function(function_name)
    statements = list(function.body.stmts)
    atomics = [
        (index, stmt) for index, stmt in enumerate(statements)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "simt.atomic_add"
    ]
    stores = [
        (index, stmt.value) for index, stmt in enumerate(statements)
        if isinstance(stmt, ir.AssignStmt) and not stmt.targets and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.setval"
    ]
    assert len(atomics) == len(stores) == 1
    atomic_index, assignment = atomics[0]
    store_index, store = stores[0]
    assert atomic_index < store_index
    assert len(assignment.value.args) == 3  # container, offset, value; no target load.
    assert isinstance(store.args[2], ir.Var)
    assert ir.structural_equal(store.args[2], assignment.targets[0], enable_auto_mapping=False)
    printed = str(function)
    golden = Path(__file__).with_name(
        f"test_simt__atomic_result_materialized_{function_name}.pypto"
    ).read_text(encoding="utf-8")
    assert printed.rstrip("\n") == golden.rstrip("\n")
    assert printed.count("simt.atomic_add") == 1
    assert "block.getval" not in printed


def test_atomic_add_supports_gm_int64_tensor():
    program, matched = _atomic_add_tensor_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function_ir = str(program.get_function("_atomic_add_tensor"))

    assert matched
    assert function_ir.count("simt.atomic_add") == 1
    assert "block.getval" not in function_ir
    assert "block.setval" in function_ir
    assert "simt.launch" in str(program)


@pytest.mark.parametrize("dtype", [pl.DT_INT32, pl.DT_UINT32, pl.DT_FP16, pl.DT_BF16, pl.DT_FP32])
@pytest.mark.parametrize("use_tile", [False, True], ids=["tensor", "tile"])
def test_atomic_add_accepts_loaded_elements(dtype, use_tile):
    @pl.vector_function(mode="simt")
    def loaded_values(dst, values):
        value = values[0, 0]
        pl.simt.atomic_add(dst, [0, 0], value)
        pl.simt.atomic_add(dst, [0, 1], values[0, 1])

    if use_tile:
        function = _parse_two_tile_function(loaded_values, dtype, dtype)
    else:

        @pl.vector_function(mode="simt", max_threads=1)
        def entry(dst, values):
            loaded_values(dst, values)

        @pl.jit
        def kernel(dst: pl.Tensor[[1, 32], dtype], values: pl.Tensor[[1, 32], dtype]):
            with pl.section_vector():
                entry[1](dst, values)

        program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
        function = program.get_function("loaded_values")

    loads = [
        stmt.value
        for stmt in function.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and bool(stmt.targets))
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.getval"
    ]
    assert len(loads) == 2
    assert all(load.type.dtype == dtype for load in loads)
    assert str(function).count("simt.atomic_add") == 2


def test_atomic_add_contextually_types_numeric_literals():
    @pl.vector_function(mode="simt")
    def literal_values(unsigned, signed):
        old = pl.simt.atomic_add(unsigned, [0, 0], 1)
        signed[0, 0] = pl.simt.atomic_add(signed, [0, 0], -1)
        unsigned[0, 0] = old

    function_ir = str(_parse_two_tile_function(literal_values, pl.DT_UINT32, pl.DT_INT32))
    assert function_ir.count("simt.atomic_add") == 2


def test_atomic_add_rejects_old_subscript_signature():
    @pl.vector_function(mode="simt")
    def old_signature(dst, value):
        pl.simt.atomic_add(dst[0, 0], value)

    with pytest.raises(InvalidArgument, match="value"):
        _parse_tile_scalar_function(old_signature, pl.DT_INT32, pl.DT_INT32)


def test_atomic_add_rejects_scalar_target():
    @pl.vector_function(mode="simt")
    def scalar_target(dst, value):
        pl.simt.atomic_add(value, [0, 0], value)

    with pytest.raises(InvalidType, match="target"):
        _parse_tile_scalar_function(scalar_target, pl.DT_INT32, pl.DT_INT32)


@pytest.mark.parametrize("offset, error, message", [
    ([0], InvalidShape, "rank"),
    ([0, 0, 0], InvalidShape, "rank"),
    ([-1, 0], InvalidVal, "non-negative"),
    ([0, 32], OutOfRange, "out of range"),
    ([0, 1.0], InvalidType, "integer scalar"),
    ([0, True], InvalidType, "integer scalar"),
    (0, InvalidType, "offset"),
])
def test_atomic_coordinates_are_validated(offset, error, message):
    @pl.vector_function(mode="simt")
    def invalid_offset(dst):
        pl.simt.atomic_add(dst, offset, 1)

    with pytest.raises(error, match=message):
        _parse_one_tile_function(invalid_offset, pl.DT_INT32)


def test_subscript_rank_is_checked_before_parsing_indices():
    @pl.vector_function(mode="simt")
    def invalid_subscript(dst):
        dst[0, 0] = dst[0, 0, 18446744073709551616]

    with pytest.raises(InvalidShape, match="Subscript has 3 indices but container has rank 2"):
        _parse_one_tile_function(invalid_subscript, pl.DT_INT32)


def test_atomic_coordinates_use_subscript_linearization():
    @pl.vector_function(mode="simt")
    def coordinates(dst):
        row = pl.simt.cast(pl.simt.thread_idx().x, pl.DT_INT32)
        col = pl.simt.cast(pl.simt.thread_idx().y, pl.DT_INT32)
        old = pl.simt.atomic_add(value=1, offset=[row, col], target=dst)
        dst[row, col] = old

    function = _parse_one_tile_function(coordinates, pl.DT_INT32, shape=(4, 8))
    calls = [
        stmt.value for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]
    atomic = next(call for call in calls if call.name == "simt.atomic_add")
    store = next(stmt.value for stmt in function.body.stmts
                 if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and isinstance(stmt.value, ir.Call)
                 and stmt.value.name == "block.setval")
    assert ir.structural_equal(atomic.args[1], store.args[1])
    assert all(call.name != "block.getval" for call in calls)


@pytest.mark.parametrize("dtype", [pl.DT_FP16, pl.DT_BF16])
def test_half_precision_atomic_result_cannot_be_returned(dtype):
    @pl.vector_function(mode="simt")
    def add_result(dst):
        return pl.simt.atomic_add(dst, [0, 0], 1.0)

    with pytest.raises(InvalidType, match="returns no value"):
        _parse_one_tile_function(add_result, dtype)


def test_atomic_add_integer_target_rejects_float_literal():
    @pl.vector_function(mode="simt")
    def float_literal(dst):
        pl.simt.atomic_add(dst, [0, 0], 1.5)

    with pytest.raises(InvalidType, match=r"simt\.atomic_add.*integer scalar"):
        _parse_one_tile_function(float_literal, pl.DT_INT32)


@pytest.mark.parametrize("literal", [1.0, 1.9])
def test_simt_min_rejects_float_literals_for_integer_operands(literal):
    @pl.vector_function(mode="simt")
    def mixed(dst):
        pl.simt.min(literal, dst[0, 0])

    with pytest.raises(InvalidType, match=r"simt\.min.*integer scalar"):
        _parse_one_tile_function(mixed, pl.DT_INT32)


@pytest.mark.parametrize("dtype, literal", [
    (pl.DT_UINT32, -1),
    (pl.DT_INT32, 2147483648),
    (pl.DT_FP16, 65505),
    (pl.DT_INT64, 18446744073709551615),
])
def test_mixed_constant_range_checked_before_conversion(dtype, literal):
    @pl.vector_function(mode="simt")
    def mixed(dst):
        pl.simt.min(literal, dst[0, 0])

    with pytest.raises(OutOfRange, match="simt.min") as error:
        _parse_one_tile_function(mixed, dtype)
    assert not error.value.parser_retry


def test_atomic_rmw_interfaces_build_distinct_ir_ops():
    program, _ = _atomic_rmw_ops_kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function_ir = str(program.get_function("_atomic_rmw_ops"))

    for op_name in (
        "atomic_sub",
        "atomic_exch",
        "atomic_max",
        "atomic_min",
        "atomic_cas",
        "atomic_and",
        "atomic_or",
        "atomic_xor",
        "atomic_inc",
        "atomic_dec",
    ):
        assert function_ir.count(f"simt.{op_name}") == 1
    assert "block.getval" not in function_ir


def test_atomic_cas_contextually_types_compare_and_value_literals():
    @pl.vector_function(mode="simt")
    def literal_operands(dst):
        old = pl.simt.atomic_cas(dst, [0, 0], 0, 1)
        dst[0, 0] = old

    assert "simt.atomic_cas" in str(_parse_one_tile_function(literal_operands, pl.DT_UINT32))


def test_atomic_counter_supports_gm_uint64():
    @pl.vector_function(mode="simt", max_threads=1)
    def uint64_counter(dst, limit):
        pl.simt.atomic_dec(dst, [0], limit)

    @pl.jit(auto_mutex=False)
    def kernel(dst: pl.Tensor[[1], pl.DT_UINT64], limit: pl.DT_UINT64):
        with pl.section_vector():
            uint64_counter[1](dst, limit)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    uint64_counter = program.get_function(uint64_counter.__name__)

    assert "simt.atomic_dec" in str(uint64_counter)


def test_atomic_uint64_literal_preserves_unsigned_value():
    @pl.vector_function(mode="simt", max_threads=1)
    def uint64_literal(dst):
        pl.simt.atomic_exch(dst, [0], 18446744073709551615)

    @pl.jit(auto_mutex=False)
    def kernel(dst: pl.Tensor[[1], pl.DT_UINT64]):
        with pl.section_vector():
            uint64_literal[1](dst)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    function = program.get_function("uint64_literal")
    call = next(stmt.value for stmt in function.body.stmts
                if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and isinstance(stmt.value, ir.Call)
                and stmt.value.name == "simt.atomic_exch")
    assert call.args[2].type.dtype == ir.DataType.UINT64
    assert call.args[2].value == -1


def test_simt_cast_is_not_exported_as_shared_language_api():
    assert not hasattr(pl, "scalar_cast")


def test_simt_cast_rejects_ordinary_function():
    with pytest.raises(InvalidOperation, match="can only be used inside a SIMT function"):

        @pl.jit(auto_mutex=False)
        def unsupported_context(value: pl.DT_INT64):
            _test_result = pl.simt.cast(value, pl.DT_INT32)

        unsupported_context.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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

        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_cast_rejects_wrong_positional_arity():
    with pytest.raises(InvalidArgument, match="missing a required argument: 'dtype'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def missing_dtype(value):
            _test_result = pl.simt.cast(value)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                missing_dtype[1](value)

        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_cast_rejects_non_dtype_target():
    with pytest.raises(InvalidType, match="dtype expects"):

        @pl.vector_function(mode="simt", max_threads=1)
        def invalid_dtype(value):
            _test_result = pl.simt.cast(value, 1)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                invalid_dtype[1](value)

        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_cast_rejects_unexpected_keyword():
    with pytest.raises(InvalidArgument, match="unexpected keyword argument 'saturate'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def unexpected_keyword(value):
            _test_result = pl.simt.cast(value, pl.DT_FP16, saturate=True)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                unexpected_keyword[1](value)

        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_scalar_math_is_available_in_simt_functions():
    @pl.vector_function(mode="simt", max_threads=1)
    def scalar_math(value, rhs, addend):
        transformed = pl.simt.min(value, pl.simt.abs(rhs))
        _test_result = pl.simt.fma(pl.simt.sqrt(transformed), rhs, addend)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32, rhs: pl.DT_FP32, addend: pl.DT_FP32):
        with pl.section_vector():
            scalar_math[1](value, rhs, addend)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    scalar_math = program.get_function(scalar_math.__name__)

    function_ir = str(scalar_math)
    for name in ("abs", "min", "sqrt", "fma"):
        assert f"simt.{name}(" in function_ir


def test_simt_binary_math_uses_runtime_dtype_in_either_operand_order():
    @pl.vector_function(mode="simt", max_threads=1)
    def body(half: pl.DT_FP16, single: pl.DT_FP32):
        pl.simt.min(lhs=1, rhs=half)
        pl.simt.min(lhs=half, rhs=1)
        pl.simt.max_nan(1, half)
        pl.simt.max_nan(half, 1)
        pl.simt.min_nan(1, half)
        pl.simt.min_nan(half, 1)
        pl.simt.atan2(1, single)
        pl.simt.atan2(single, 1)
        pl.simt.copysign(1, single)
        pl.simt.copysign(single, 1)
        pl.simt.nextafter(1, single)
        pl.simt.nextafter(single, 1)
        pl.simt.fmod(1, single)
        pl.simt.fmod(single, 1)

    @pl.jit(auto_mutex=False)
    def kernel(half: pl.DT_FP16, single: pl.DT_FP32):
        with pl.section_vector():
            body[1](half, single)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    calls = _discarded_calls(program.get_function("body"))
    for name in ("min", "max_nan", "min_nan", "atan2", "copysign", "nextafter", "fmod"):
        first, second = (call for call in calls if call.name == f"simt.{name}")
        for call, index in ((first, 0), (second, 1)):
            literal = call.args[index]
            assert isinstance(literal, ir.ConstInt) and literal.type.dtype == pl.DT_INT64
            assert call.type.dtype == call.args[1 - index].type.dtype


def test_simt_ir_builders_check_constant_ranges():
    span = ir.Span.unknown()
    half = ir.Var("half", ir.ScalarType(pl.DT_FP16), span)
    fp32 = ir.Var("value", ir.ScalarType(pl.DT_FP32), span)
    u32 = ir.Var("bits", ir.ScalarType(pl.DT_UINT32), span)
    large = ir.ConstInt(1 << 31, pl.DT_INT64, span)
    negative = ir.ConstInt(-1, pl.DT_INT64, span)

    with pytest.raises(OutOfRange, match=r"simt\.ldexp"):
        simt.ldexp(fp32, large)
    with pytest.raises(OutOfRange, match=r"simt\.byte_perm"):
        simt.byte_perm(u32, large, negative)
    with pytest.raises(OutOfRange, match=r"simt\.warp_all"):
        simt.warp_all(large)
    with pytest.raises(OutOfRange, match=r"simt\.min"):
        simt.min(negative, u32)
    with pytest.raises(OutOfRange, match=r"simt\.max_nan"):
        simt.max_nan(large, half)


def test_mixed_fixed_signatures_preserve_literals_and_use_declared_result_dtype():
    @pl.vector_function(mode="simt", max_threads=1)
    def fixed(value: pl.DT_FP32, selector: pl.DT_UINT32):
        pl.simt.jn(2, value)
        pl.simt.ldexp(value, 2)
        pl.simt.scalbn(value, 2147483648)
        pl.simt.byte_perm(1, 2, selector)
        pl.simt.sad(2147483648, selector, 1)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32, selector: pl.DT_UINT32):
        with pl.section_vector():
            fixed[1](value, selector)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    calls = _discarded_calls(program.get_function("fixed"))
    assert [(call.name, [arg.type.dtype for arg in call.args], call.type.dtype) for call in calls] == [
        ("simt.jn", [pl.DT_INT64, pl.DT_FP32], pl.DT_FP32),
        ("simt.ldexp", [pl.DT_FP32, pl.DT_INT64], pl.DT_FP32),
        ("simt.scalbn", [pl.DT_FP32, pl.DT_INT64], pl.DT_FP32),
        ("simt.byte_perm", [pl.DT_INT64, pl.DT_INT64, pl.DT_UINT32], pl.DT_UINT32),
        ("simt.sad", [pl.DT_INT64, pl.DT_UINT32, pl.DT_INT64], pl.DT_UINT32),
    ]


@pytest.mark.parametrize("literal, error, message", [
    (2.0, InvalidType, "integer scalar"),
    (9223372036854775808, OutOfRange, "INT64"),
])
def test_simt_scalbn_rejects_invalid_constant_exponent(literal, error, message):
    @pl.vector_function(mode="simt", max_threads=1)
    def body(value: pl.DT_FP32):
        pl.simt.scalbn(value, literal)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32):
        with pl.section_vector():
            body[1](value)

    with pytest.raises(error, match=rf"(?i)simt\.scalbn.*{message}"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_simt_fma_preserves_integer_literals():
    @pl.vector_function(mode="simt", max_threads=1)
    def body(value: pl.DT_FP16):
        pl.simt.fma(1, value, addend=2)
        pl.simt.fma(value, 1, 2)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP16):
        with pl.section_vector():
            body[1](value)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    first, second = _discarded_calls(program.get_function("body"))
    for call, index in ((first, 0), (second, 1)):
        assert call.type.dtype == pl.DT_FP16
        assert isinstance(call.args[index], ir.ConstInt) and call.args[index].value == 1
        assert isinstance(call.args[2], ir.ConstInt) and call.args[2].value == 2


@pytest.mark.parametrize("rhs_dtype, literal, error, message", [
    (pl.DT_FP32, 1.0, InvalidType, "same dtype"),
    (pl.DT_INT32, 1, InvalidType, "same dtype"),
    (pl.DT_UINT32, 1, InvalidType, "same dtype"),
    (pl.DT_FP32, 70000.0, OutOfRange, r"(?i)simt\.fma.*fp16"),
    (pl.DT_FP16, 70000, OutOfRange, r"(?i)simt\.fma.*fp16"),
])
def test_simt_fma_checks_literal_against_first_runtime_dtype(rhs_dtype, literal, error, message):
    @pl.vector_function(mode="simt")
    def mixed_types(lhs, rhs):
        pl.simt.fma(lhs[0, 0], rhs[0, 0], literal)

    with pytest.raises(error, match=message):
        _parse_two_tile_function(mixed_types, pl.DT_FP16, rhs_dtype)


def test_simt_min_preserves_constant_alias_and_folded_expression():
    @pl.vector_function(mode="simt", max_threads=1)
    def constant_ops(value: pl.DT_INT32):
        a = 1
        pl.simt.min(value, a)
        pl.simt.min(value, a + 1)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_INT32):
        with pl.section_vector():
            constant_ops[1](value)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    constants = [
        call.args[1]
        for call in _discarded_calls(program.get_function("constant_ops"))
        if call.name == "simt.min"
    ]
    assert all(isinstance(constant, ir.ConstInt) for constant in constants)
    assert [(constant.value, constant.type.dtype) for constant in constants] == [
        (1, pl.DT_INT64),
        (2, pl.DT_INT64),
    ]


def test_simt_min_with_only_constants_uses_mainline_type_validation():
    @pl.vector_function(mode="simt", max_threads=1)
    def body():
        pl.simt.min(1, 1.0)

    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            body[1]()

    with pytest.raises(InvalidType, match="same dtype"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_scalar_math_rejects_ordinary_function():
    with pytest.raises(InvalidOperation, match="can only be used inside a SIMT function"):

        @pl.jit(auto_mutex=False)
        def unsupported(value: pl.DT_FP32):
            _test_result = pl.simt.exp(value)

        unsupported.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_scalar_math_rejects_wrong_arity_and_accepts_keywords():
    with pytest.raises(InvalidArgument, match="missing a required argument: 'addend'"):

        @pl.vector_function(mode="simt", max_threads=1)
        def missing_addend(value):
            _test_result = pl.simt.fma(value, value)

        @pl.jit(auto_mutex=False)
        def kernel(value: pl.DT_FP32):
            with pl.section_vector():
                missing_addend[1](value)

        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)

    @pl.vector_function(mode="simt", max_threads=1)
    def keyword_argument(value):
        _test_result = pl.simt.exp(value=value)

    @pl.jit(auto_mutex=False)
    def kernel(value: pl.DT_FP32):
        with pl.section_vector():
            keyword_argument[1](value)

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
            kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


# -----------------------------------------------------------------------------------------------------------
# SIMT cooperative group validation
# -----------------------------------------------------------------------------------------------------------


def test_group_method_requires_receiver():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        pl.simt.ThreadBlock.size()

    with pytest.raises(RuntimeFailure, match="missing .*required positional argument: 'group'"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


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
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_group_method_rejects_unsupported_operation():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        active = pl.simt.coalesced_threads()
        active.shfl_xor(1, 1)

    with pytest.raises(NotSupported, match="shfl_xor"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_group_method_accepts_group_expression():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(_jit_entry: pl.DT_INT64):
        pl.simt.this_thread_block().sync()

    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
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
        mixed.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
