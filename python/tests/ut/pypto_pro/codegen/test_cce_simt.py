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

"""DSL-to-CCE integration tests for the 3510 and 9201 SIMT paths.

Exhaustive dtype contracts and operation-to-intrinsic mappings belong to the
native tests. Device coverage lives in the sanitizer ST test_sanitizer_simt.py.
"""

import re
from tempfile import TemporaryDirectory

from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
from pypto_pro.runtime.sanitizer_replay import RECORD_MAGIC, ScalarAxisRecord
import pytest
from sanitizer_test_utils import replay_records

from pypto.pypto_impl import ir


@pytest.fixture(autouse=True, params=["3510", "9201"])
def simt_arch(request, monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", request.param)
    return request.param


def _compile_to_cce(kernel, arch: str | None = None, *, sanitizer=None) -> str:
    from pypto_pro.runtime.jit import _codegen, _parse_ir, get_current_arch
    from pypto_pro.runtime.platform import normalize_arch
    with TemporaryDirectory() as build_dir, pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "_sanitizer", kernel._sanitizer if sanitizer is None else sanitizer)
        prepared = _parse_ir(kernel, arch=normalize_arch(arch) if arch else get_current_arch(), build_dir=build_dir)
        return _codegen(prepared).content


def _statement_calls(stmt):
    # Same structural traversal used by ir/test_insert_sync.py; no text matching.
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _statement_calls(child)
    elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt, ir.SectionStmt)):
        yield from _statement_calls(stmt.body)
    elif isinstance(stmt, ir.IfStmt):
        yield from _statement_calls(stmt.then_body)
        if stmt.else_body is not None:
            yield from _statement_calls(stmt.else_body)
    elif isinstance(stmt, ir.AssignStmt):
        call = stmt.value
        if isinstance(call, ir.Call):
            yield call


def _sanitized_program(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return ir.Pass.sanitizer()(program)


def _assert_axis_records_before_accesses(function, access_count):
    calls = list(_statement_calls(function.body))
    accesses = [i for i, call in enumerate(calls)
                if call.name in ("block.getval", "block.setval") or call.name.startswith("simt.atomic_")]
    assert len(accesses) == access_count

    axis_head = (RECORD_MAGIC << 16) | 9
    expected_records = 0
    for position in accesses:
        access = calls[position]
        assert isinstance(access.args[1], ir.MakeTuple)
        rank = len(access.args[0].type.shape)
        assert len(access.args[1].elements) == rank
        expected_records += rank
        assert position >= rank
        for axis, record in enumerate(calls[position - rank:position]):
            assert record.name == "block.sanitizer_log"
            assert record.args[0].value == axis_head
            assert record.args[2].value == axis
            assert record.args[-1].value == access.span.begin_line
    assert sum(call.name == "block.sanitizer_log" and call.args[0].value == axis_head
               for call in calls) == expected_records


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
def _callee_load(src, index):
    return src[0, index]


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
    value = _callee_add(_callee_load(src, index), delta)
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


@pl.vector_function(mode="simt", max_threads=32)
def _warp_codegen_probe(value, int_output, uint_output, float_output):
    lane = pl.simt.lane_id()
    int_output[0, lane] = lane
    predicate = lane < 16
    uint_output[0, lane] = pl.simt.warp_ballot(predicate)
    float_output[0, lane] = pl.simt.warp_shfl_down(value, 1, width=8)
    float_output[1, lane] = pl.simt.warp_reduce_add(value)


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
def _simt_tile_codegen_kernel(
    x: pl.Tensor[[1, 256], pl.DT_FP32],
    out: pl.Tensor[[1, 256], pl.DT_FP32],
    n: pl.DT_UINT32,
    delta: pl.DT_FP32,
):
    tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    src = pl.make_tile(tile_type, addr=0x0000)
    dst = pl.make_tile(tile_type, addr=0x0400)
    with pl.section_vector():
        pl.load(src, x, [0, 0])
        pl.load(dst, x, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        _tile_add[256](dst, src, n, delta)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.store(out, dst, [0, 0])


@pl.jit
def _simt_gm_codegen_kernel(
    x: pl.Tensor[[1, 256], pl.DT_FP32],
    out: pl.Tensor[[1, 256], pl.DT_FP32],
    n: pl.DT_UINT32,
    delta: pl.DT_FP32,
):
    with pl.section_vector():
        _gm_add[256](out, x, n, delta)


@pl.jit
def _simt_context_codegen_kernel(_jit_entry: pl.DT_INT64):
    tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
    dst = pl.make_tile(tile_type, addr=0x0000)
    with pl.section_vector():
        _context_probe[8, 4, 8](dst)


@pl.jit
def _simt_warp_codegen_kernel(value: pl.DT_FP32):
    int_output = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    uint_output = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    float_output = pl.make_tile(
        pl.TileType(shape=[2, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addr=0x0100,
    )
    with pl.section_vector():
        _warp_codegen_probe[32](value, int_output, uint_output, float_output)


@pl.jit
def _simt_callee_codegen_kernel(src: pl.Tensor[[1, 32], pl.DT_INT32], delta: pl.DT_INT32):
    tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    dst = pl.make_tile(tile_type, addr=0x0000)
    with pl.section_vector():
        _callee_entry[32](dst, src, delta)


@pl.jit
def _simt_valid_shape_codegen_kernel(valid_rows: pl.DT_UINT32, valid_cols: pl.DT_UINT32):
    tile_type = pl.TileType(
        shape=[8, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    dst = pl.make_tile(tile_type, addr=0x0000)
    src = pl.make_tile(tile_type, addr=0x0800)
    with pl.section_vector():
        pl.set_validshape(dst, [valid_rows, valid_cols])
        pl.set_validshape(src, [valid_rows, valid_cols])
        _tile_valid_shape_access[256](dst, src)


@pl.vector_function(mode="simt", max_threads=32)
def atomic_probe(dst, old_values, linear):
    tid = pl.simt.linear_thread_idx()
    if linear:
        old_values[0, tid] = pl.simt.atomic_add(dst, tid, 1)
    else:
        old_values[0, tid] = pl.simt.atomic_add(dst, [0, 0], 1)


@pl.vector_function(mode="simt", max_threads=1)
def atomic_discard_probe(dst):
    pl.simt.atomic_add(dst, [0, 0], 1)


@pl.vector_function(mode="simt", max_threads=1)
def atomic_half_probe(ub_fp16, ub_bf16, gm_fp16, gm_bf16):
    pl.simt.atomic_add(ub_fp16, [0, 0], 1.0)
    pl.simt.atomic_max(ub_fp16, [0, 1], 2.0)
    pl.simt.atomic_min(ub_fp16, [0, 2], 3.0)
    pl.simt.atomic_add(ub_bf16, [0, 0], 1.0)
    pl.simt.atomic_max(ub_bf16, [0, 1], 2.0)
    pl.simt.atomic_min(ub_bf16, [0, 2], 3.0)
    pl.simt.atomic_add(gm_fp16, [0, 0], 1.0)
    pl.simt.atomic_max(gm_fp16, [0, 1], 2.0)
    pl.simt.atomic_min(gm_fp16, [0, 2], 3.0)
    pl.simt.atomic_add(gm_bf16, [0, 0], 1.0)
    pl.simt.atomic_max(gm_bf16, [0, 1], 2.0)
    pl.simt.atomic_min(gm_bf16, [0, 2], 3.0)


@pl.vector_function(mode="simt")
def atomic_pure_update(state, old):
    old[0] = pl.simt.atomic_add(state, [0], 3)
    old[1] = pl.simt.atomic_cas(state, [1], 7, 3)


@pl.vector_function(mode="simt")
def atomic_pure_half_update(fp16, bf16):
    pl.simt.atomic_add(fp16, [0], 1.0)
    pl.simt.atomic_max(fp16, [1], 2.0)
    pl.simt.atomic_min(fp16, [2], -2.0)
    pl.simt.atomic_add(bf16, [0], 1.0)
    pl.simt.atomic_max(bf16, [1], 2.0)
    pl.simt.atomic_min(bf16, [2], -2.0)


@pl.jit
def atomic_codegen_kernel(
    i32: pl.Tensor[[1, 32], pl.DT_INT32],
    i64: pl.Tensor[[1, 32], pl.DT_INT64],
    gm_fp16: pl.Tensor[[1, 3], pl.DT_FP16],
    gm_bf16: pl.Tensor[[1, 3], pl.DT_BF16],
):
    tile_i32 = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    tile_old_i32 = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    ub_fp16 = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0100,
    )
    ub_bf16 = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
        addr=0x0200,
    )
    with pl.section_vector():
        atomic_probe[32](tile_i32, tile_old_i32, False)
        atomic_probe[32](pl.make_ptr(i64), i64, True)
        atomic_probe[32](i64, i64, False)
        atomic_discard_probe[1](i32)
        atomic_half_probe[1](ub_fp16, ub_bf16, gm_fp16, gm_bf16)


@pl.jit(mode="simt", max_threads=32)
def atomic_pure_codegen_kernel(
    state: pl.Tensor[[3], pl.DT_UINT64],
    old: pl.Tensor[[3], pl.DT_UINT64],
    fp16: pl.Tensor[[3], pl.DT_FP16],
    bf16: pl.Tensor[[3], pl.DT_BF16],
):
    old[2] = pl.simt.atomic_add(state, [2], 1)
    atomic_pure_update(state, old)
    atomic_pure_half_update(fp16, bf16)


def _simt_function_source(cpp: str, name: str) -> str:
    start = cpp.index(f"inline void {name}(")
    end = cpp.index("\n}\n", start)
    return cpp[start:end]


def test_simt_constant_specialization_matches_helper_and_launch_signatures():
    @pl.vector_function(mode="simt")
    def store(dst, value, index):
        dst[index] = value

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(dst, value, index):
        store(dst, value, index)

    @pl.jit(auto_mutex=False)
    def kernel(dst: pl.Tensor[[32], pl.DT_INT64], runtime: pl.DT_INT64):
        with pl.section_vector():
            entry[32](dst, 1, 0)
            entry[32](dst, 2, 1)
            entry[32](dst, runtime, 2)

    cpp = _compile_to_cce(kernel)
    for name, parameter_count in (
        ("entry", 1),
        ("entry_version_1", 1),
        ("entry_version_2", 2),
        ("store", 1),
        ("store_version_1", 1),
        ("store_version_2", 2),
    ):
        source = _simt_function_source(cpp, name)
        signature = source.splitlines()[0]
        parameters = signature.split(f"{name}(", 1)[1].rsplit(")", 1)[0]
        assert len(parameters.split(",")) == parameter_count
    for name in ("entry", "entry_version_1", "entry_version_2"):
        assert f"cce::async_invoke<{name}>" in cpp
    assert "+ (0 * (static_cast<int64_t>(1)))) = 1;" in _simt_function_source(cpp, "store")
    assert "+ (1 * (static_cast<int64_t>(1)))) = 2;" in _simt_function_source(cpp, "store_version_1")


def test_simt_tile_codegen_emits_direct_cce_function_launch_and_ub_accesses():
    cpp = _compile_to_cce(_simt_tile_codegen_kernel)

    signature = next(line for line in cpp.splitlines() if "inline void _tile_add(" in line)
    function_pos = cpp.index(signature)
    kernel_pos = cpp.index("__aicore__ inline void _simt_tile_codegen_kernel_impl_vector")
    launch_line = next(line for line in cpp.splitlines() if "cce::async_invoke<_tile_add>" in line)
    function = cpp[function_pos:kernel_pos]

    assert function_pos < kernel_pos
    assert "__simt_vf__ __launch_bounds__(256)" in signature
    for tile in ("dst", "src"):
        assert re.search(rf"__ubuf__\s+float\s*\*\s*{tile}(?:_\d+)*\b", signature)
        for axis in ("row", "col"):
            assert re.search(rf"\buint32_t\s+{tile}(?:_\d+)*__valid_{axis}\b", signature)
    assert "cce::async_invoke<_tile_add>(cce::dim3{256, 1, 1}" in launch_line
    assert launch_line.count("(__ubuf__ float*)") == 2
    assert launch_line.count(".tile.data()") == 2
    assert launch_line.count(".tile.GetValidRow()") == 2
    assert launch_line.count(".tile.GetValidCol()") == 2
    assert "pipe_barrier(PIPE_ALL);" not in cpp
    assert re.search(r"\bdst(?:_\d+)?\[", function)
    assert re.search(r"\bsrc(?:_\d+)?\[", function)
    assert ".GetValue(" not in function
    assert ".SetValue(" not in function
    assert "PTO_INLINE" not in cpp
    assert "asc_vf_call" not in cpp


def test_simt_context_codegen_uses_native_cce_xyz_context_and_tuple_launch():
    cpp = _compile_to_cce(_simt_context_codegen_kernel)
    launch_line = next(line for line in cpp.splitlines() if "cce::async_invoke<_context_probe>" in line)

    for context in ("threadIdx", "blockDim", "blockIdx", "gridDim"):
        for axis in ("x", "y", "z"):
            assert f"{context}.{axis}" in cpp
    assert "warpSize" in cpp
    assert "cce::async_invoke<_context_probe>(cce::dim3{8, 4, 8}" in launch_line


def test_simt_gm_tensor_codegen_uses_native_gm_pointers():
    cpp = _compile_to_cce(_simt_gm_codegen_kernel)
    function = _simt_function_source(cpp, "_gm_add")
    launch_line = next(line for line in cpp.splitlines() if "cce::async_invoke<_gm_add>" in line)

    assert re.search(r"__gm__\s+float\s*\*\s*dst", function)
    assert re.search(r"__gm__\s+float\s*\*\s*src", function)
    assert function.count("(__gm__ float*)") >= 2
    assert ".GetValue(" not in function
    assert ".SetValue(" not in function
    assert launch_line.count("(__gm__ float*)") == 2
    assert launch_line.count(".data()") == 2


# ---------------------------------------------------------------------------
# UT: sanitizer instrumentation, helper forwarding and backend generation.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("kernel", "function_name"),
    ((_simt_gm_codegen_kernel, "_gm_add"), (_simt_tile_codegen_kernel, "_tile_add")),
)
def test_sanitizer_simt_logs_read_and_write_axes_once(kernel, function_name):
    _compile_to_cce(kernel, sanitizer=True)  # Also exercises the backend lowering.
    function = _sanitized_program(kernel).get_function(function_name)
    assert [param.name for param in function.params[-2:]] == ["sanitizer_log", "sanitizer_log_capacity"]
    _assert_axis_records_before_accesses(function, 2)


def test_sanitizer_simt_preserves_nested_helper_calls_and_return_access():
    _compile_to_cce(_simt_callee_codegen_kernel, sanitizer=True)
    program = _sanitized_program(_simt_callee_codegen_kernel)
    calls = []
    for name in ("_callee_add", "_callee_load", "_callee_store", "_callee_apply", "_callee_entry"):
        function = program.get_function(name)
        assert [param.name for param in function.params[-2:]] == ["sanitizer_log", "sanitizer_log_capacity"]
        calls.extend(call for call in _statement_calls(function.body)
                     if call.name in ("_callee_load", "_callee_store", "_callee_apply", "_callee_add"))
    for name in ("_callee_load", "_callee_store"):
        _assert_axis_records_before_accesses(program.get_function(name), 1)
    assert len(calls) == 4
    assert all([arg.name for arg in call.args[-2:]] == ["sanitizer_log", "sanitizer_log_capacity"] for call in calls)


@pytest.mark.parametrize(
    ("kernel", "golden_name"),
    ((_simt_gm_codegen_kernel, "sanitizer_disabled_gm"),
     (_simt_tile_codegen_kernel, "sanitizer_disabled_tile"),
     (_simt_callee_codegen_kernel, "sanitizer_disabled_callee")),
)
def test_sanitizer_disabled_keeps_simt_abi_unchanged(kernel, golden_name, simt_arch, assert_kernel_source):
    cpp = assert_kernel_source(kernel, arch=simt_arch, case=golden_name)
    assert "sanitizer_log" not in cpp
    assert "__log_rec" not in cpp


def _scalar_offset_paths_kernel(index_dtype, columns):
    @pl.vector_function(mode="simt", max_threads=1)
    def simt_read(data, out, row, col):
        out[1] = data[row, col]

    if index_dtype == pl.DT_UINT32:
        @pl.jit
        def kernel(
            data: pl.Tensor[[2, columns], pl.DT_INT32],
            out: pl.Tensor[[2], pl.DT_INT32], row: pl.DT_UINT32, col: pl.DT_UINT32,
        ):
            with pl.section_vector():
                out[0] = data[row, col]
                simt_read[1](data, out, row, col)
    else:
        @pl.jit
        def kernel(
            data: pl.Tensor[[2, columns], pl.DT_INT32],
            out: pl.Tensor[[2], pl.DT_INT32], row: pl.DT_UINT64, col: pl.DT_UINT64,
        ):
            with pl.section_vector():
                out[0] = data[row, col]
                simt_read[1](data, out, row, col)

    return kernel


@pytest.mark.parametrize(
    ("index_dtype", "columns", "golden_name"),
    [(pl.DT_UINT32, 1, "scalar_offset_uint32_unit_stride"),
     (pl.DT_UINT64, 2, "scalar_offset_uint64"),
     (pl.DT_UINT64, pl.DYNAMIC, "scalar_offset_dynamic_columns")],
)
def test_scalar_coordinate_lowering_agrees_across_simd_and_simt(
    index_dtype, columns, golden_name, simt_arch, assert_kernel_source,
):
    # Both function modes retain tuples until the same backend lowering.
    # The complete source pins integer promotion and unit-stride behavior.
    assert_kernel_source(_scalar_offset_paths_kernel(index_dtype, columns), arch=simt_arch, case=golden_name)


def test_simt_static_stride_widens_uint32_product():
    cpp = _compile_to_cce(_scalar_offset_paths_kernel(pl.DT_UINT32, 65536))
    assert "row_0 * (static_cast<int64_t>(65536))" in _simt_function_source(cpp, "simt_read")


@pytest.mark.parametrize("index_dtype,columns", [(pl.DT_UINT32, 1), (pl.DT_UINT64, 2)])
def test_scalar_subscripts_preserve_axes_in_both_function_modes(index_dtype, columns):
    kernel = _scalar_offset_paths_kernel(index_dtype, columns)
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    for name, result_dtype in (("kernel", pl.DT_INT64), ("simt_read", pl.DT_INT32)):
        calls = [call for call in _statement_calls(program.get_function(name).body)
                 if call.name in ("block.getval", "block.setval")]
        assert [call.name for call in calls] == ["block.getval", "block.setval"]
        read, write = calls
        assert isinstance(read.args[1], ir.MakeTuple)
        assert len(read.args[1].elements) == 2
        assert [index.type.dtype for index in read.args[1].elements] == [index_dtype] * 2
        assert all(isinstance(index, ir.Var) for index in read.args[1].elements)
        assert read.type.dtype == result_dtype
        assert isinstance(write.args[1], ir.MakeTuple)
        assert len(write.args[1].elements) == 1
        assert write.args[1].elements[0].value == int(name == "simt_read")

    instrumented = ir.Pass.sanitizer()(program)
    for name in ("kernel", "simt_read"):
        _assert_axis_records_before_accesses(instrumented.get_function(name), 2)


def test_non_simt_tile_coordinates_use_runtime_valid_shape():
    @pl.jit(auto_mutex=False, sanitizer=True)
    def kernel(row: pl.DT_INT64, col: pl.DT_UINT64, rows: pl.DT_INT64, cols: pl.DT_INT64):
        tile_type = pl.TileType(
            shape=[4, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        tile = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            pl.set_validshape(tile, [rows, cols])
            tile[row, col] = tile[row, col] + 1

    assert "sanitizer_log_capacity" not in _compile_to_cce(kernel, sanitizer=False)
    assert "sanitizer_log_capacity" in _compile_to_cce(kernel)
    function = _sanitized_program(kernel).get_function("kernel")
    _assert_axis_records_before_accesses(function, 2)
    calls = list(_statement_calls(function.body))
    for position, call in enumerate(calls):
        if call.name not in ("block.getval", "block.setval"):
            continue
        for axis, record in enumerate(calls[position - 2:position]):
            assert record.args[1].value == 1
            assert record.args[3].value == int(axis == 1)
            bound = record.args[6].left.operand
            assert bound.name == "block.tile_valid_shape"
            assert bound.args[0].same_as(call.args[0])
            assert bound.kwargs["axis"] == axis


def test_non_simt_coordinates_preserve_dynamic_tensor_dimensions():
    @pl.jit(auto_mutex=False)
    def kernel(
        data: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
        plane: pl.DT_INT64, row: pl.DT_INT64, col: pl.DT_INT64,
    ):
        with pl.section_vector():
            data[plane, row, col] = data[plane, row, col] + 1

    _compile_to_cce(kernel, sanitizer=False)
    _compile_to_cce(kernel, sanitizer=True)
    function = _sanitized_program(kernel).get_function("kernel")
    _assert_axis_records_before_accesses(function, 2)
    calls = list(_statement_calls(function.body))
    for position, call in enumerate(calls):
        if call.name not in ("block.getval", "block.setval"):
            continue
        for axis, record in enumerate(calls[position - 3:position]):
            assert record.args[1].value == 0
            bound = record.args[6].left.operand
            assert isinstance(bound, ir.Call) and bound.name == "tensor.shape"
            assert bound.args[0].same_as(call.args[0])
            assert bound.kwargs["axis"] == axis


@pytest.mark.parametrize("layout", [pl.ND, pl.NZ])
def test_explicit_getval_setval_keep_linear_offsets(layout):
    from pypto.pypto_impl.ir import SANITIZER_RECORD_MAGIC

    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[4, 4], pl.DT_INT32, layout], offset: pl.DT_INT64):
        with pl.section_vector():
            pl.setval(data, offset, pl.getval(data, offset))

    cpp = _compile_to_cce(kernel, sanitizer=False)
    assert cpp.count("data_0.data() + offset_0") == 2
    _compile_to_cce(kernel, sanitizer=True)
    program = _sanitized_program(kernel)
    calls = list(_statement_calls(program.get_function("kernel").body))
    accesses = [i for i, call in enumerate(calls) if call.name in ("block.getval", "block.setval")]
    assert len(accesses) == 2
    for position in accesses:
        assert isinstance(calls[position].args[1], ir.Var)
        record = calls[position - 1]
        assert record.name == "block.sanitizer_log"
        assert record.args[0].value == (SANITIZER_RECORD_MAGIC << 16) | 1
        assert record.args[1].value == 0  # GmAccess linear-offset form.


def test_all_atomic_frontends_preserve_coordinates_for_sanitizer():
    @pl.vector_function(mode="simt", max_threads=1)
    def atomics(data, row, col):
        pl.simt.atomic_add(data, [row, col], 1)
        pl.simt.atomic_sub(data, [row, col], 1)
        pl.simt.atomic_exch(data, [row, col], 1)
        pl.simt.atomic_max(data, [row, col], 1)
        pl.simt.atomic_min(data, [row, col], 1)
        pl.simt.atomic_inc(data, [row, col], 1)
        pl.simt.atomic_dec(data, [row, col], 1)
        pl.simt.atomic_cas(data, [row, col], 0, 1)
        pl.simt.atomic_and(data, [row, col], 1)
        pl.simt.atomic_or(data, [row, col], 1)
        pl.simt.atomic_xor(data, [row, col], 1)

    @pl.jit(auto_mutex=False)
    def kernel(data: pl.Tensor[[4, 4], pl.DT_UINT32], row: pl.DT_INT64, col: pl.DT_INT64):
        with pl.section_vector():
            atomics[1](data, row, col)

    _compile_to_cce(kernel, sanitizer=True)
    _assert_axis_records_before_accesses(_sanitized_program(kernel).get_function("atomics"), 11)


def test_simt_atomic_sanitizer_records_container_coordinates_only():
    @pl.vector_function(mode="simt", max_threads=1)
    def atomics(tile, ptr, offset):
        pl.simt.atomic_add(tile, [0, 0], 1)
        pl.simt.atomic_add(ptr, offset, 1)

    @pl.jit(auto_mutex=False)
    def kernel(ptr: pl.Ptr[pl.DT_INT32], offset: pl.DT_INT32):
        tile = pl.make_tile(
            pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
            addr=0x0000,
        )
        with pl.section_vector():
            atomics[1](tile, ptr, offset)

    _compile_to_cce(kernel, sanitizer=True)
    calls = list(_statement_calls(_sanitized_program(kernel).get_function("atomics").body))
    accesses = [call for call in calls if call.name.startswith("simt.atomic_")]
    assert len(accesses) == 2
    tile_call, ptr_call = accesses
    assert isinstance(tile_call.args[1], ir.MakeTuple)
    assert len(tile_call.args[1].elements) == 2
    assert isinstance(ptr_call.args[1], ir.Var)
    assert sum(call.name == "block.sanitizer_log" for call in calls) == 2


def test_simt_launch_passes_runtime_tile_valid_shape_to_native_function():
    cpp = _compile_to_cce(_simt_valid_shape_codegen_kernel)
    function = _simt_function_source(cpp, "_tile_valid_shape_access")
    launch_line = next(line for line in cpp.splitlines() if "cce::async_invoke<_tile_valid_shape_access>" in line)

    assert re.search(r"\bsrc(?:_\d+)*__valid_row\b", function)
    assert re.search(r"\bsrc(?:_\d+)*__valid_col\b", function)
    assert launch_line.count(".tile.GetValidRow()") == 2
    assert launch_line.count(".tile.GetValidCol()") == 2


def test_simt_warp_codegen_connects_each_operation_family_to_cce():
    cpp = _compile_to_cce(_simt_warp_codegen_kernel)
    function = _simt_function_source(cpp, "_warp_codegen_probe")

    for intrinsic in (
        "laneid()",
        "__ballot(",
        "__shfl_down(",
        "__reduce_add(",
    ):
        assert intrinsic in function
    assert "asc_" not in function


def test_simt_nop_codegen(simt_arch, assert_kernel_source):
    @pl.vector_function(mode="simt", max_threads=32)
    def nop_probe():
        pl.simt.nop(256)

    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            nop_probe[32]()

    assert_kernel_source(kernel, arch=simt_arch, case="test_simt_nop_codegen")


def test_simt_atomic_codegen(simt_arch, assert_kernel_source):
    for case, kernel in (("mixed", atomic_codegen_kernel), ("pure", atomic_pure_codegen_kernel)):
        assert_kernel_source(kernel, arch=simt_arch, case=f"test_simt_atomic_codegen_{case}")


def test_simt_callee_codegen_emits_native_nested_calls_and_tile_abi():
    cpp = _compile_to_cce(_simt_callee_codegen_kernel)

    add_signature = next(line for line in cpp.splitlines() if "_callee_add(" in line and "__simt_callee__" in line)
    load_signature = next(line for line in cpp.splitlines() if "_callee_load(" in line and "__simt_callee__" in line)
    store_signature = next(line for line in cpp.splitlines() if "_callee_store(" in line and "__simt_callee__" in line)
    apply_signature = next(line for line in cpp.splitlines() if "_callee_apply(" in line and "__simt_callee__" in line)
    entry_signature = next(line for line in cpp.splitlines() if "inline void _callee_entry(" in line)

    assert "__simt_callee__ inline int32_t" in add_signature
    assert "__simt_callee__ inline int32_t" in load_signature
    assert "__simt_callee__ inline void" in store_signature
    for signature in (store_signature, apply_signature):
        assert re.search(r"__ubuf__\s+int32_t\s*\*\s*dst(?:_\d+)*\b", signature)
        assert re.search(r"\bdst(?:_\d+)*__valid_row\b", signature)
        assert re.search(r"\bdst(?:_\d+)*__valid_col\b", signature)
    for signature in (load_signature, apply_signature):
        assert re.search(r"__gm__\s+int32_t\s*\*\s*src(?:_\d+)*\b", signature)
        assert not re.search(r"\bsrc(?:_\d+)*__valid_row\b", signature)
        assert not re.search(r"\bsrc(?:_\d+)*__valid_col\b", signature)

    add_pos = cpp.index(add_signature)
    load_pos = cpp.index(load_signature)
    store_pos = cpp.index(store_signature)
    apply_pos = cpp.index(apply_signature)
    entry_pos = cpp.index(entry_signature)
    assert max(add_pos, load_pos, store_pos) < apply_pos < entry_pos
    apply_function = cpp[apply_pos:entry_pos]
    for callee in ("_callee_load(", "_callee_add(", "_callee_store("):
        assert callee in apply_function
    assert "_callee_apply(" in cpp[entry_pos:]


@pl.jit(mode="simt", max_threads=256)
def _simt_kernel_copy(
    out: pl.Tensor[[1024], pl.DT_FP32],
    src: pl.Tensor[[1024], pl.DT_FP32],
    count: pl.DT_UINT32,
):
    tid = pl.simt.block_idx().x * pl.simt.block_dim().x + pl.simt.thread_idx().x
    if tid < count:
        out[tid] = src[tid]


def test_simt_kernel_codegen_emits_implementation_and_headers():
    cpp = _compile_to_cce(_simt_kernel_copy)

    assert "__aicore__ inline void _simt_kernel_copy_impl(" in cpp
    assert "__global__" not in cpp
    assert "__launch_bounds__" not in cpp
    assert "threadIdx.x" in cpp
    assert "blockIdx.x" in cpp
    assert "blockDim.x" in cpp
    assert "__gm__" not in cpp
    assert re.search(r"\(src(?:_\d+)*\)\[", cpp)
    assert re.search(r"\(out(?:_\d+)*\)\[", cpp)
    assert (
        '#if defined(__DAV_VEC__)\n'
        '#include "__clang_cce_simt_fp16.h"\n'
        '#include "__clang_cce_simt_bf16.h"\n'
        '#endif\n'
    ) in cpp
    assert cpp.index("#endif") < cpp.index("__aicore__")
    assert "#include <cstdint>" in cpp
    assert "pto/pto-inst.hpp" not in cpp
    assert "using namespace pto" not in cpp
    assert "pypto_dump.h" not in cpp
    assert "__clang_cce_simt_atomic.h" not in cpp
    assert cpp.count('#include "__clang_cce_simt_fp16.h"') == 1
    assert cpp.count('#include "__clang_cce_simt_bf16.h"') == 1
    assert cpp.index("__clang_cce_simt_bf16.h") < cpp.index("__aicore__")

    mixed_cpp = _compile_to_cce(_simt_gm_codegen_kernel)
    assert "#include <pto/pto-inst.hpp>" in mixed_cpp
    assert "using namespace pto" in mixed_cpp
    assert "#include <pypto_dump.h>" in mixed_cpp


def test_simt_kernel_derives_dynamic_strides_for_scalar_and_atomic_access():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32]):
        col = pl.simt.thread_idx().x
        if col < x.shape[2]:
            pl.simt.atomic_add(x, [1, x.shape[1] - 1, col], x[0, 0, col])

    signature, body = _simt_function_source(_compile_to_cce(kernel), "kernel_impl").split("\n", 1)
    assert signature.endswith("(int32_t* x_0, int64_t __pypto_dyn_x_0_d1, int64_t __pypto_dyn_x_0_d2)")
    for access in ("(x_0)[", "__atomic_add("):
        line = next(line for line in body.splitlines() if access in line)
        assert "__pypto_dyn_x_0_d1 * __pypto_dyn_x_0_d2" in line
        assert " * (__pypto_dyn_x_0_d2)" in line
    assert "__pypto_dyn_x_0_s" not in body
    assert ".GetShape(" not in body and ".GetStride(" not in body


def test_simt_kernel_nz_scalar_and_atomic_access_use_logical_coordinates():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NZ]):
        col = pl.simt.thread_idx().x
        if col < x.shape[2]:
            pl.simt.atomic_add(x, [1, 1, col], x[0, 2, col])

    signature, body = _simt_function_source(_compile_to_cce(kernel), "kernel_impl").split("\n", 1)
    assert signature.endswith("(int32_t* x_0, int64_t __pypto_dyn_x_0_d1, int64_t __pypto_dyn_x_0_d2)")
    rows = "((__pypto_dyn_x_0_d1 + 15) / 16 * 16)"
    cols = "((__pypto_dyn_x_0_d2 + 7) / 8 * 8)"
    for access, batch, row in (("(x_0)[", 0, 2), ("__atomic_add(", 1, 1)):
        line = next(line for line in body.splitlines() if access in line)
        assert f"{batch} * {rows} * {cols} + (col_0 / 8) * {rows} * 8 + {row} * 8 + col_0 % 8" in line


def test_simt_kernel_stride_uses_static_inner_stride():
    @pl.jit(mode="simt", max_threads=1)
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC, 8], pl.DT_INT32], out: pl.Tensor[[1], pl.DT_INT64]):
        out[0] = x.stride[0]

    body = _simt_function_source(_compile_to_cce(kernel), "kernel_impl")
    assert "__pypto_dyn_x_0_d1 * static_cast<int64_t>(8)" in body
    assert "__pypto_dyn_x_0_s" not in body


def test_simt_kernel_forwards_dynamic_tensor_metadata_to_nested_helpers():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(
        src: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32],
        delta: pl.DT_INT32,
        dst: pl.Tensor[[pl.DYNAMIC, 32], pl.DT_INT32],
    ):
        index = pl.simt.linear_thread_idx()
        if index < src.shape[1]:
            _callee_apply(dst, src, index, delta)

    cpp = _compile_to_cce(kernel)
    signature, body = _simt_function_source(cpp, "kernel_impl").split("\n", 1)
    assert signature.endswith("int32_t* src_0, int32_t delta_0, int32_t* dst_0, "
                              "int64_t __pypto_dyn_src_0_d1, int64_t __pypto_dyn_dst_0_d0)")
    assert "__pypto_dyn_dst_0_s0" not in cpp
    assert "__pypto_dyn_src_0_s0" not in body
    assert ("_callee_apply(dst_0, src_0, index_0, delta_0, __pypto_dyn_dst_0_d0, "
            "__pypto_dyn_src_0_d1, __pypto_dyn_src_0_d1);" in body)
    helper = _simt_function_source(cpp, "_callee_apply")
    assert ("int64_t __pypto_dyn_dst_0_d0, int64_t __pypto_dyn_src_0_d1, "
            "int64_t __pypto_dyn_src_0_s0)" in helper)
    assert "_callee_load(src_0, index_0, __pypto_dyn_src_0_d1, __pypto_dyn_src_0_s0);" in helper
    assert "int64_t __pypto_dyn_src_0_s0 =" not in helper


@pytest.mark.parametrize("mode", ["simt", "simd"])
def test_simt_kernel_and_vf_share_nested_helpers_with_mode_specific_gm_access(mode):
    @pl.jit(mode="simt", max_threads=32)
    def pure(
        dst: pl.Tensor[[1, 32], pl.DT_INT32],
        src: pl.Tensor[[1, 32], pl.DT_INT32],
        delta: pl.DT_INT32,
    ):
        index = pl.simt.linear_thread_idx()
        _callee_apply(dst, src, index, delta)

    @pl.jit
    def mixed(
        dst: pl.Tensor[[1, 32], pl.DT_INT32],
        src: pl.Tensor[[1, 32], pl.DT_INT32],
        delta: pl.DT_INT32,
    ):
        with pl.section_vector():
            _callee_entry[32](dst, src, delta)

    cpp = _compile_to_cce(pure if mode == "simt" else mixed)
    qualifier = "__aicore__" if mode == "simt" else "__simt_callee__"
    for name, result_type in (
        ("_callee_add", "int32_t"), ("_callee_load", "int32_t"),
        ("_callee_store", "void"), ("_callee_apply", "void"),
    ):
        assert f"{qualifier} inline {result_type} {name}(" in cpp
    assert cpp.index(f"{qualifier} inline int32_t _callee_load(") < cpp.index(
        f"{qualifier} inline void _callee_apply("
    )
    assert "threadIdx.x" in cpp
    if mode == "simt":
        assert "__gm__" not in cpp
        assert re.search(r"\(src(?:_\d+)*\)\[", cpp)
        assert re.search(r"\(dst(?:_\d+)*\)\[[^\]]+\]\s*=", cpp)
    else:
        assert "__gm__ int32_t* src" in cpp
        assert "*((__gm__ int32_t*)src" in cpp
        assert "*((__gm__ int32_t*)dst" in cpp


@pytest.mark.parametrize("through_helper", [False, True])
def test_integer_load_can_feed_warp_reduce(through_helper):
    @pl.vector_function(mode="simt")
    def operations(dst, src):
        index = pl.simt.linear_thread_idx()
        reduced = pl.simt.warp_reduce_add(src[index])
        dst[index] = reduced

    @pl.jit(mode="simt", max_threads=32)
    def kernel(dst: pl.Tensor[[32], pl.DT_INT32], src: pl.Tensor[[32], pl.DT_INT32]):
        if through_helper:
            operations(dst, src)
        else:
            index = pl.simt.linear_thread_idx()
            reduced = pl.simt.warp_reduce_add(src[index])
            dst[index] = reduced

    cpp = _compile_to_cce(kernel)
    assert "__reduce_add(" in cpp
    assert "__gm__" not in cpp
    assert re.search(r"\(src(?:_\d+)*\)\[", cpp)
    assert re.search(r"\(dst(?:_\d+)*\)\[[^\]]+\]\s*=", cpp)


@pl.vector_function(mode="simt", max_threads=256)
def _simt_inplace_add(data, delta):
    tid = pl.simt.linear_thread_idx()
    data[0, tid] = data[0, tid] + delta


@pl.jit
def _simt_auto_mutex_kernel(
    x: pl.Tensor[[1, 256], pl.DT_FP32],
    out: pl.Tensor[[1, 256], pl.DT_FP32],
    delta: pl.DT_FP32,
):
    tile_type = pl.TileType(shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    data = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        pl.load(data.current(), x, [0, 0])
        _simt_inplace_add[256](data.current(), delta)
        pl.store(out, data.current(), [0, 0])


def test_simt_auto_mutex_emits_pipe_v_lock_unlock_around_launch():
    cpp = _compile_to_cce(_simt_auto_mutex_kernel)

    launch_line = next(line for line in cpp.splitlines() if "cce::async_invoke<_simt_inplace_add>" in line)
    launch_pos = cpp.index(launch_line)

    lock_match = re.search(r"get_buf\(PIPE_V,\s*\w+,\s*0\);", cpp[:launch_pos])
    assert lock_match is not None, "Expected get_buf(PIPE_V, ...) before cce::async_invoke"

    unlock_match = re.search(r"rls_buf\(PIPE_V,\s*\w+,\s*0\);", cpp[launch_pos + len(launch_line):])
    assert unlock_match is not None, "Expected rls_buf(PIPE_V, ...) after cce::async_invoke"

    assert "pipe_barrier(PIPE_ALL);" not in cpp


@pytest.mark.parametrize("arch", ["1001", "2201", "3003", "3113"])
def test_simt_codegen_rejects_unsupported_architecture(arch):
    with pytest.raises(NotSupported, match="arch '3510' or '9201'"):
        _compile_to_cce(_simt_tile_codegen_kernel, arch=arch)


def test_simt_direct_codegen_on_both_arches(assert_golden, simt_arch):
    from pypto_pro.runtime.platform import normalize_arch

    from pypto.pypto_impl.codegen import CCECodegen

    parsed = parse_target_program(_simt_callee_codegen_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched

    assert matched
    assert program.get_function("_callee_entry").func_type == ir.FunctionType.SimtVF
    assert program.get_function("_callee_apply").func_type == ir.FunctionType.SimtCallee
    assert_golden(program, case="test_simt_direct_codegen_on_both_arches")
    arch = normalize_arch(simt_arch)
    cpp = CCECodegen(ir.SectionKind.Vector).generate_single(program, arch)
    assert "__simt_vf__" in cpp
    assert "cce::async_invoke<_callee_entry>" in cpp
    assert "_callee_apply(" in cpp
    with pytest.raises(RuntimeError, match="SIMT functions can only be generated for the Vector target"):
        CCECodegen(ir.SectionKind.Cube).generate_single(program, arch)


def test_simt_tile_launch_codegen():
    cpp = _compile_to_cce(_simt_tile_codegen_kernel)
    assert "__ubuf__" in cpp
    assert "__simt_vf__" in cpp
    assert "cce::async_invoke<" in cpp


def test_simt_kernel_cast_in_helper_includes_compiler_overloads():
    @pl.vector_function(mode="simt")
    def convert(half_out, bfloat_out, src):
        half_out[0] = pl.simt.cast(src[0], pl.DT_FP16, mode=pl.RoundMode.CAST_RINT)
        bfloat_out[0] = pl.simt.cast(src[0], pl.DT_BF16, mode=pl.RoundMode.CAST_RINT)

    @pl.jit(mode="simt", max_threads=32)
    def kernel(
        half_out: pl.Tensor[[1], pl.DT_FP16],
        bfloat_out: pl.Tensor[[1], pl.DT_BF16],
        src: pl.Tensor[[1], pl.DT_INT16],
    ):
        convert(half_out, bfloat_out, src)

    cpp = _compile_to_cce(kernel)
    assert cpp.count('#include "__clang_cce_simt_fp16.h"') == 1
    assert cpp.count('#include "__clang_cce_simt_bf16.h"') == 1
    assert cpp.index("__clang_cce_simt_fp16.h") < cpp.index("__clang_cce_simt_bf16.h") < cpp.index("__aicore__")
    assert "__cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" in cpp
    assert "__cvt_bfloat16_t<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" in cpp
    assert "__clang_cce_simt_atomic.h" not in cpp


@pl.vector_function(mode="simt", max_threads=1)
def _scalar_cast_intrinsics(
    half_out,
    bfloat_out,
    integer_out,
    float_out,
    plain_out,
    value,
    integer,
):
    half_out[0, 0] = pl.simt.cast(value, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT)
    bfloat_out[0, 0] = pl.simt.cast(value, pl.DT_BF16, mode=pl.RoundMode.CAST_ROUND)
    integer_out[0, 0] = pl.simt.cast(value, pl.DT_INT32, mode=pl.RoundMode.CAST_FLOOR)
    float_out[0, 0] = pl.simt.cast(integer, pl.DT_FP32, mode=pl.RoundMode.CAST_CEIL)
    plain_out[0, 0] = pl.simt.cast(integer, pl.DT_INT32)


@pl.jit
def _scalar_cast_codegen_kernel(value: pl.DT_FP32, integer: pl.DT_INT64):
    half_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    bfloat_type = pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    int_type = pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    float_type = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    half_out = pl.make_tile(half_type, addr=0x0000)
    bfloat_out = pl.make_tile(bfloat_type, addr=0x0040)
    integer_out = pl.make_tile(int_type, addr=0x0080)
    float_out = pl.make_tile(float_type, addr=0x00C0)
    plain_out = pl.make_tile(int_type, addr=0x0100)
    with pl.section_vector():
        _scalar_cast_intrinsics[1](half_out, bfloat_out, integer_out, float_out, plain_out, value, integer)


def test_scalar_cast_codegen_maps_round_modes_and_cce_builtins():
    cpp = _compile_to_cce(_scalar_cast_codegen_kernel)
    function = _simt_function_source(cpp, "_scalar_cast_intrinsics")

    assert "__cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" in function
    assert "__cvt_bfloat16_t<ROUND::A, RoundingSaturation::RS_DISABLE_VALUE>(" in function
    assert "__cvt_int32_t<ROUND::F, RoundingSaturation::RS_ENABLE_VALUE>(" in function
    assert "__cvt_float<ROUND::C, RoundingSaturation::RS_DISABLE_VALUE>(" in function
    plain_cast = re.search(r"auto (\w+) = \(\(int32_t\)integer(?:_\d+)?\);", function)
    assert plain_cast is not None
    assert re.search(rf"plain_out(?:_\d+)?\[[^]]+\]\s*=\s*{plain_cast[1]};", function)
    assert "simt_api/" not in cpp
    assert "__float2half" not in cpp
    assert "__float2bfloat16" not in cpp
    assert "__float2int" not in cpp
    assert "__clang_cce_simt_fp16.h" not in cpp
    assert "__clang_cce_simt_bf16.h" not in cpp


@pl.vector_function(mode="simt", max_threads=1)
def _fp32_math_intrinsics(
    out,
    flags,
    value,
):
    out[0, 0] = pl.simt.abs(value)
    out[0, 1] = pl.simt.min(value, value)
    out[0, 2] = pl.simt.max(value, value)
    out[0, 3] = pl.simt.sqrt(value)
    out[0, 4] = pl.simt.rsqrt(value)
    out[0, 5] = pl.simt.exp(value)
    out[0, 6] = pl.simt.exp2(value)
    out[0, 7] = pl.simt.log(value)
    out[0, 8] = pl.simt.log2(value)
    out[0, 9] = pl.simt.log1p(value)
    out[0, 10] = pl.simt.sin(value)
    out[0, 11] = pl.simt.cos(value)
    out[0, 12] = pl.simt.tanh(value)
    out[0, 13] = pl.simt.rint(value)
    out[0, 14] = pl.simt.round(value)
    out[0, 15] = pl.simt.floor(value)
    out[0, 16] = pl.simt.ceil(value)
    out[0, 17] = pl.simt.trunc(value)
    out[0, 18] = pl.simt.fma(value, value, value)
    flags[0, 0] = pl.simt.isnan(value)
    flags[0, 1] = pl.simt.isinf(value)


@pl.jit
def _fp32_math_codegen_kernel(value: pl.DT_FP32):
    out_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    flags_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BOOL, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(out_type, addr=0x0000)
    flags = pl.make_tile(flags_type, addr=0x0080)
    with pl.section_vector():
        _fp32_math_intrinsics[1](out, flags, value)


@pl.vector_function(mode="simt", max_threads=1)
def _fp16_math_intrinsics(
    out,
    flags,
    source,
):
    value = source[0, 0]
    out[0, 0] = pl.simt.abs(value)
    out[0, 1] = pl.simt.min(value, value)
    out[0, 2] = pl.simt.max(value, value)
    out[0, 3] = pl.simt.sqrt(value)
    out[0, 4] = pl.simt.rsqrt(value)
    out[0, 5] = pl.simt.exp(value)
    out[0, 6] = pl.simt.exp2(value)
    out[0, 7] = pl.simt.log(value)
    out[0, 8] = pl.simt.log2(value)
    out[0, 9] = pl.simt.sin(value)
    out[0, 10] = pl.simt.cos(value)
    out[0, 11] = pl.simt.tanh(value)
    out[0, 12] = pl.simt.rint(value)
    out[0, 13] = pl.simt.round(value)
    out[0, 14] = pl.simt.floor(value)
    out[0, 15] = pl.simt.ceil(value)
    out[0, 16] = pl.simt.trunc(value)
    out[0, 17] = pl.simt.fma(value, value, value)
    flags[0, 0] = pl.simt.isnan(value)
    flags[0, 1] = pl.simt.isinf(value)


@pl.jit
def _fp16_math_codegen_kernel(_jit_entry: pl.DT_INT64):
    out_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    flags_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BOOL, target_memory=pl.MemorySpace.Vec)
    source_type = pl.TileType(shape=[1, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(out_type, addr=0x0000)
    flags = pl.make_tile(flags_type, addr=0x0040)
    source = pl.make_tile(source_type, addr=0x0080)
    with pl.section_vector():
        _fp16_math_intrinsics[1](out, flags, source)


@pl.vector_function(mode="simt", max_threads=1)
def _bf16_math_intrinsics(
    out,
    flags,
    source,
):
    value = source[0, 0]
    out[0, 0] = pl.simt.abs(value)
    out[0, 1] = pl.simt.min(value, value)
    out[0, 2] = pl.simt.max(value, value)
    out[0, 3] = pl.simt.sqrt(value)
    out[0, 4] = pl.simt.rsqrt(value)
    out[0, 5] = pl.simt.exp(value)
    out[0, 6] = pl.simt.exp2(value)
    out[0, 7] = pl.simt.log(value)
    out[0, 8] = pl.simt.log2(value)
    out[0, 9] = pl.simt.sin(value)
    out[0, 10] = pl.simt.cos(value)
    out[0, 11] = pl.simt.tanh(value)
    out[0, 12] = pl.simt.rint(value)
    out[0, 13] = pl.simt.round(value)
    out[0, 14] = pl.simt.floor(value)
    out[0, 15] = pl.simt.ceil(value)
    out[0, 16] = pl.simt.trunc(value)
    out[0, 17] = pl.simt.fma(value, value, value)
    flags[0, 0] = pl.simt.isnan(value)
    flags[0, 1] = pl.simt.isinf(value)


@pl.jit
def _bf16_math_codegen_kernel(_jit_entry: pl.DT_INT64):
    out_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    flags_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BOOL, target_memory=pl.MemorySpace.Vec)
    source_type = pl.TileType(shape=[1, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(out_type, addr=0x0000)
    flags = pl.make_tile(flags_type, addr=0x0040)
    source = pl.make_tile(source_type, addr=0x0080)
    with pl.section_vector():
        _bf16_math_intrinsics[1](out, flags, source)


@pl.vector_function(mode="simt", max_threads=1)
def _int64_math_intrinsics(
    out,
    source,
):
    out[0, 0] = pl.simt.abs(source[0, 0])
    out[0, 1] = pl.simt.min(source[0, 0], source[0, 1])
    out[0, 2] = pl.simt.max(source[0, 0], source[0, 1])


@pl.jit
def _int64_math_codegen_kernel(_jit_entry: pl.DT_INT64):
    out_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec)
    source_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(out_type, addr=0x0000)
    source = pl.make_tile(source_type, addr=0x0040)
    with pl.section_vector():
        _int64_math_intrinsics[1](out, source)


def test_fp32_scalar_math_codegen_maps_native_cce_intrinsics():
    cpp = _compile_to_cce(_fp32_math_codegen_kernel)
    function = _simt_function_source(cpp, "_fp32_math_intrinsics")

    for intrinsic in ("__fminf(", "__sqrtf(", "__isnan(", "__fma("):
        assert intrinsic in function
    assert re.search(r";\n +constexpr float __exp2_ln2 = ", function)
    assert re.search(r";\n +const float __log2_reciprocal = ", function)
    assert "simt_api/math_functions.h" not in cpp


def test_fp16_scalar_math_codegen_maps_cce_intrinsics_without_simt_headers():
    cpp = _compile_to_cce(_fp16_math_codegen_kernel)
    function = _simt_function_source(cpp, "_fp16_math_intrinsics")

    for intrinsic in ("__cvt_float<", "__cvt_half<"):
        assert intrinsic in function
    assert "(float)__half_lhs == 0.0f && (float)__half_rhs == 0.0f" in function
    assert "__both_zero ? (signbitf((float)__half_lhs) ? __half_lhs : __half_rhs)" in function
    assert "__both_zero ? (signbitf((float)__half_lhs) ? __half_rhs : __half_lhs)" in function
    assert "simt_api/" not in cpp


def test_bf16_scalar_math_codegen_maps_cce_intrinsics_without_simt_headers():
    cpp = _compile_to_cce(_bf16_math_codegen_kernel)
    function = _simt_function_source(cpp, "_bf16_math_intrinsics")

    for intrinsic in ("__min(", "__cvt_float<", "__cvt_bfloat16_t<"):
        assert intrinsic in function
    assert "simt_api/" not in cpp


def test_int64_scalar_math_codegen_maps_abs_min_max_and_header():
    cpp = _compile_to_cce(_int64_math_codegen_kernel)
    function = _simt_function_source(cpp, "_int64_math_intrinsics")

    assert "= abs(" in function
    assert "min((int64_t)" in function
    assert "max((int64_t)" in function
    assert "simt_api/math_functions.h" not in cpp


@pl.vector_function(mode="simt", max_threads=1)
def _fp32_transcendental_intrinsics(out, value):
    out[0, 0] = pl.simt.exp10(value)
    out[0, 1] = pl.simt.log10(value)
    out[0, 2] = pl.simt.tan(value)
    out[0, 3] = pl.simt.atan(value)
    out[0, 4] = pl.simt.expm1(value)
    out[0, 5] = pl.simt.logb(value)
    out[0, 6] = pl.simt.cosh(value)
    out[0, 7] = pl.simt.acos(value)
    out[0, 8] = pl.simt.sinh(value)
    out[0, 9] = pl.simt.asin(value)
    out[0, 10] = pl.simt.cbrt(value)


@pl.jit
def _fp32_transcendental_codegen_kernel(value: pl.DT_FP32):
    out_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(out_type, addr=0x0000)
    with pl.section_vector():
        _fp32_transcendental_intrinsics[1](out, value)


@pl.vector_function(mode="simt", max_threads=1)
def _fp16_exp_log_reciprocal_intrinsics(out, source):
    value = source[0, 0]
    out[0, 0] = pl.simt.exp10(value)
    out[0, 1] = pl.simt.log10(value)
    out[0, 2] = pl.simt.rcp(value)
    out[0, 3] = pl.simt.exp(value)


@pl.jit
def _fp16_exp_log_reciprocal_codegen_kernel(_jit_entry: pl.DT_INT64):
    tile_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    source_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(tile_type, addr=0x0000)
    source = pl.make_tile(source_type, addr=0x0040)
    with pl.section_vector():
        _fp16_exp_log_reciprocal_intrinsics[1](out, source)


@pl.vector_function(mode="simt", max_threads=1)
def _bf16_exp_log_reciprocal_intrinsics(out, source):
    value = source[0, 0]
    out[0, 0] = pl.simt.exp10(value)
    out[0, 1] = pl.simt.log10(value)
    out[0, 2] = pl.simt.rcp(value)


@pl.jit
def _bf16_exp_log_reciprocal_codegen_kernel(_jit_entry: pl.DT_INT64):
    tile_type = pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    source_type = pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    out = pl.make_tile(tile_type, addr=0x0000)
    source = pl.make_tile(source_type, addr=0x0040)
    with pl.section_vector():
        _bf16_exp_log_reciprocal_intrinsics[1](out, source)


@pl.vector_function(mode="simt", max_threads=1)
def _nan_intrinsics(out_fp16, source_fp16, out_bf16, source_bf16):
    out_fp16[0, 0] = pl.simt.max_nan(source_fp16[0, 0], source_fp16[0, 1])
    out_fp16[0, 1] = pl.simt.min_nan(source_fp16[0, 0], source_fp16[0, 1])
    out_bf16[0, 0] = pl.simt.max_nan(source_bf16[0, 0], source_bf16[0, 1])
    out_bf16[0, 1] = pl.simt.min_nan(source_bf16[0, 0], source_bf16[0, 1])


@pl.jit
def _nan_intrinsics_codegen_kernel(_jit_entry: pl.DT_INT64):
    fp16_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    bf16_type = pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    out_fp16 = pl.make_tile(fp16_type, addr=0x0000)
    source_fp16 = pl.make_tile(fp16_type, addr=0x0040)
    out_bf16 = pl.make_tile(bf16_type, addr=0x0080)
    source_bf16 = pl.make_tile(bf16_type, addr=0x00C0)
    with pl.section_vector():
        _nan_intrinsics[1](out_fp16, source_fp16, out_bf16, source_bf16)


@pl.vector_function(mode="simt", max_threads=1)
def _pi_hyperbolic_math_intrinsics(out_fp32, value):
    out_fp32[0, 0] = pl.simt.tanpi(value)
    out_fp32[0, 1] = pl.simt.atanh(value)
    out_fp32[0, 2] = pl.simt.cospi(value)
    out_fp32[0, 3] = pl.simt.acosh(value)
    out_fp32[0, 4] = pl.simt.sinpi(value)
    out_fp32[0, 5] = pl.simt.asinh(value)
    out_fp32[0, 6] = pl.simt.rcbrt(value)


@pl.jit
def _pi_hyperbolic_math_codegen_kernel(value: pl.DT_FP32):
    out_fp32 = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    with pl.section_vector():
        _pi_hyperbolic_math_intrinsics[1](out_fp32, value)


def test_fp32_transcendental_math_codegen_is_self_contained():
    cpp = _compile_to_cce(_fp32_transcendental_codegen_kernel)
    function = _simt_function_source(cpp, "_fp32_transcendental_intrinsics")

    assert "pypto_simt_" not in cpp
    assert "simt_api/" not in cpp
    assert "__logf(" in function


def test_fp16_exp_log_reciprocal_codegen_is_self_contained(simt_arch):
    cpp = _compile_to_cce(_fp16_exp_log_reciprocal_codegen_kernel)

    assert "pypto_simt_" not in cpp
    assert "simt_api/" not in cpp
    assert "0.0226898193359375f" in cpp
    assert ("0.007297515869140625f" in cpp) == (simt_arch == "3510")


def test_bf16_exp_log_reciprocal_codegen_is_self_contained():
    cpp = _compile_to_cce(_bf16_exp_log_reciprocal_codegen_kernel)
    function = _simt_function_source(cpp, "_bf16_exp_log_reciprocal_intrinsics")

    assert "pypto_simt_" not in cpp
    assert "simt_api/" not in cpp
    assert "__cvt_float<" in function
    assert "__cvt_bfloat16_t<" in function


def test_nan_select_codegen_is_self_contained():
    cpp = _compile_to_cce(_nan_intrinsics_codegen_kernel)

    assert "__hmax_nan(" not in cpp
    assert "__hmin_nan(" not in cpp
    assert "__isnan(__nan_lhs) ? __nan_lhs" in cpp
    assert "__isnan(__nan_rhs) ? __nan_rhs" in cpp
    assert "__half_lhs >= __half_rhs ? __half_lhs : __half_rhs" in cpp
    assert "__half_lhs <= __half_rhs ? __half_lhs : __half_rhs" in cpp
    assert "__both_zero ? (signbitf((float)__half_lhs) ? __half_lhs : __half_rhs)" in cpp
    assert "__both_zero ? (signbitf((float)__half_lhs) ? __half_rhs : __half_lhs)" in cpp
    assert "__min(__nan_lhs, __nan_rhs)" in cpp
    assert "__max(__nan_lhs, __nan_rhs)" in cpp
    assert "__cvt_float<" not in cpp
    assert "simt_api/" not in cpp


def test_pi_hyperbolic_math_codegen_is_self_contained():
    cpp = _compile_to_cce(_pi_hyperbolic_math_codegen_kernel)
    function = _simt_function_source(cpp, "_pi_hyperbolic_math_intrinsics")

    assert "pypto_simt_" not in cpp
    assert "simt_api/" not in cpp
    for wrapper in ("tanpif(", "atanhf(", "cospif(", "acoshf(", "sinpif(", "asinhf(", "rcbrtf("):
        assert wrapper not in function


@pl.vector_function(mode="simt", max_threads=1)
def _bessel_rounding_and_saturate_intrinsics(out_fp32, out_i64, value, order):
    out_fp32[0, 0] = pl.simt.jn(order, value)
    out_fp32[0, 1] = pl.simt.yn(order, value)
    out_fp32[0, 2] = pl.simt.cyl_bessel_i0(value)
    out_fp32[0, 3] = pl.simt.cyl_bessel_i1(value)
    out_fp32[0, 4] = pl.simt.j0(value)
    out_fp32[0, 5] = pl.simt.j1(value)
    out_fp32[0, 6] = pl.simt.y0(value)
    out_fp32[0, 7] = pl.simt.y1(value)
    out_fp32[0, 8] = pl.simt.saturate(value)
    out_i64[0, 0] = pl.simt.rint(value, dtype=pl.DT_INT64)
    out_i64[0, 1] = pl.simt.round(value, dtype=pl.DT_INT64)


@pl.jit
def _bessel_rounding_and_saturate_codegen_kernel(value: pl.DT_FP32, order: pl.DT_INT32):
    out_fp32 = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    out_i64 = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
        addr=0x0040,
    )
    with pl.section_vector():
        _bessel_rounding_and_saturate_intrinsics[1](out_fp32, out_i64, value, order)


def test_bessel_rounding_and_saturate_codegen_is_self_contained():
    cpp = _compile_to_cce(_bessel_rounding_and_saturate_codegen_kernel)
    function = _simt_function_source(cpp, "_bessel_rounding_and_saturate_intrinsics")

    assert "simt_api/" not in cpp
    assert "__cvt_int64_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(" in function
    assert "__cvt_int64_t<ROUND::A, RoundingSaturation::RS_ENABLE_VALUE>(" in function
    assert "__saturatef(" not in function
    assert "__isnan(__sat_value) ? 0.0f : __fmaxf(0.0f, __fminf(1.0f, __sat_value))" in function
    assert "({int32_t __n = (int32_t)(" in function
    assert "{\n            float __j0_input = __x;\n            __r = ({float __x = " in function
    assert "for (int32_t __k = 1; __k < __n; ++__k) {\n" in function
    for wrapper in ("j0f(", "j1f(", "y0f(", "y1f(", "jnf(", "ynf("):
        assert wrapper not in function


@pl.vector_function(mode="simt", max_threads=1)
def _integer_bit_arithmetic_intrinsics(
    signed_out,
    counts,
    unsigned_out,
    unsigned_wide,
    signed_source,
    unsigned_source,
    signed64_source,
    unsigned64_source,
):
    signed_lhs = signed_source[0, 0]
    signed_rhs = signed_source[0, 1]
    unsigned_lhs = unsigned_source[0, 0]
    unsigned_rhs = unsigned_source[0, 1]
    selector = unsigned_source[0, 2]
    unsigned_out[0, 0] = pl.simt.brev(unsigned_lhs)
    unsigned_wide[0, 0] = pl.simt.brev(unsigned64_source[0, 0])
    counts[0, 0] = pl.simt.clz(signed_lhs)
    counts[0, 1] = pl.simt.clz(signed64_source[0, 0])
    counts[0, 2] = pl.simt.ffs(signed_lhs)
    counts[0, 3] = pl.simt.ffs(signed64_source[0, 0])
    unsigned_out[0, 1] = pl.simt.byte_perm(unsigned_lhs, unsigned_rhs, selector)
    unsigned_out[0, 2] = pl.simt.sad(signed_lhs, signed_rhs, selector)
    unsigned_out[0, 3] = pl.simt.sad(unsigned_lhs, unsigned_rhs, selector)
    signed_out[0, 0] = pl.simt.mul24(signed_lhs, signed_rhs)
    unsigned_out[0, 4] = pl.simt.mul24(unsigned_lhs, unsigned_rhs)
    signed_out[0, 1] = pl.simt.hadd(signed_lhs, signed_rhs)
    unsigned_out[0, 5] = pl.simt.hadd(unsigned_lhs, unsigned_rhs)
    signed_out[0, 2] = pl.simt.rhadd(signed_lhs, signed_rhs)
    unsigned_out[0, 6] = pl.simt.rhadd(unsigned_lhs, unsigned_rhs)


@pl.jit
def _integer_bit_arithmetic_codegen_kernel(_jit_entry: pl.DT_INT64):
    signed_out = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    counts = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    unsigned_out = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addr=0x00C0,
    )
    unsigned_wide = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_UINT64, target_memory=pl.MemorySpace.Vec),
        addr=0x0100,
    )
    signed_source = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0140,
    )
    unsigned_source = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0180,
    )
    signed64_source = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
        addr=0x01C0,
    )
    unsigned64_source = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_UINT64, target_memory=pl.MemorySpace.Vec),
        addr=0x0200,
    )
    with pl.section_vector():
        _integer_bit_arithmetic_intrinsics[1](
            signed_out,
            counts,
            unsigned_out,
            unsigned_wide,
            signed_source,
            unsigned_source,
            signed64_source,
            unsigned64_source,
        )


@pl.vector_function(mode="simt", max_threads=1)
def _low_precision_fma_comparison_intrinsics(out, flags, source):
    lhs = source[0, 0]
    rhs = source[0, 1]
    out[0, 0] = pl.simt.fma_relu(lhs, rhs, lhs)
    flags[0, 0] = pl.simt.equ(lhs, rhs)
    flags[0, 1] = pl.simt.leu(lhs, rhs)
    flags[0, 2] = pl.simt.geu(lhs, rhs)
    flags[0, 3] = pl.simt.ltu(lhs, rhs)
    flags[0, 4] = pl.simt.gtu(lhs, rhs)


@pl.jit
def _fp16_fma_comparison_codegen_kernel(_jit_entry: pl.DT_INT64):
    out = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    flags = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_BOOL, target_memory=pl.MemorySpace.Vec),
        addr=0x0040,
    )
    source = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    with pl.section_vector():
        _low_precision_fma_comparison_intrinsics[1](out, flags, source)


@pl.jit
def _bf16_fma_comparison_codegen_kernel(_jit_entry: pl.DT_INT64):
    out = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    flags = pl.make_tile(
        pl.TileType(shape=[1, 32], dtype=pl.DT_BOOL, target_memory=pl.MemorySpace.Vec),
        addr=0x0040,
    )
    source = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    with pl.section_vector():
        _low_precision_fma_comparison_intrinsics[1](out, flags, source)


@pl.vector_function(mode="simt", max_threads=1)
def _fp32_binary_math_intrinsics(out, lhs, rhs):
    out[0, 0] = pl.simt.hypot(lhs, rhs)
    out[0, 1] = pl.simt.rhypot(lhs, rhs)
    out[0, 2] = pl.simt.fdim(lhs, rhs)
    out[0, 3] = pl.simt.remainder(lhs, rhs)
    out[0, 4] = pl.simt.pow(lhs, rhs)


@pl.jit
def _fp32_binary_math_codegen_kernel(lhs: pl.DT_FP32, rhs: pl.DT_FP32):
    out = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    with pl.section_vector():
        _fp32_binary_math_intrinsics[1](out, lhs, rhs)


@pl.vector_function(mode="simt", max_threads=1)
def _recognized_special_math_intrinsics(
    out_fp32,
    value,
    order,
    long_exponent,
):
    out_fp32[0, 0] = pl.simt.ldexp(value, order)
    out_fp32[0, 1] = pl.simt.scalbn(value, order)
    out_fp32[0, 2] = pl.simt.scalbn(value, long_exponent)
    out_fp32[0, 3] = pl.simt.norm3d(value, value, value)
    out_fp32[0, 4] = pl.simt.rnorm3d(value, value, value)
    out_fp32[0, 5] = pl.simt.norm4d(value, value, value, value)
    out_fp32[0, 6] = pl.simt.rnorm4d(value, value, value, value)
    out_fp32[0, 7] = pl.simt.erf(value)
    out_fp32[0, 8] = pl.simt.erfc(value)
    out_fp32[0, 9] = pl.simt.erfinv(value)
    out_fp32[0, 10] = pl.simt.erfcinv(value)
    out_fp32[0, 11] = pl.simt.erfcx(value)
    out_fp32[0, 12] = pl.simt.tgamma(value)
    out_fp32[0, 13] = pl.simt.lgamma(value)
    out_fp32[0, 14] = pl.simt.normcdf(value)
    out_fp32[0, 15] = pl.simt.normcdfinv(value)


@pl.jit
def _recognized_special_math_codegen_kernel(
    value: pl.DT_FP32,
    order: pl.DT_INT32,
    long_exponent: pl.DT_INT64,
):
    out_fp32 = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    with pl.section_vector():
        _recognized_special_math_intrinsics[1](out_fp32, value, order, long_exponent)


def test_recognized_special_math_codegen_is_self_contained():
    cpp = _compile_to_cce(_recognized_special_math_codegen_kernel)
    function = _simt_function_source(cpp, "_recognized_special_math_intrinsics")

    assert "simt_api/" not in cpp
    assert "__powf(" in function
    for wrapper in (
        "erff(",
        "erfcf(",
        "erfinvf(",
        "erfcinvf(",
        "erfcxf(",
        "tgammaf(",
        "lgammaf(",
        "normcdff(",
        "normcdfinvf(",
    ):
        assert wrapper not in function


@pl.vector_function(mode="simt", max_threads=1)
def _mul_i32_to_i64_intrinsics(signed_out, unsigned_out, signed_source, unsigned_source):
    signed_out[0, 0] = pl.simt.mul_i32_to_i64(signed_source[0, 0], signed_source[0, 1])
    unsigned_out[0, 0] = pl.simt.mul_i32_to_i64(unsigned_source[0, 0], unsigned_source[0, 1])


@pl.jit
def _mul_i32_to_i64_codegen_kernel(_jit_entry: pl.DT_INT64):
    signed_out = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
        addr=0x0000,
    )
    unsigned_out = pl.make_tile(
        pl.TileType(shape=[1, 4], dtype=pl.DT_UINT64, target_memory=pl.MemorySpace.Vec),
        addr=0x0040,
    )
    signed_source = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addr=0x0080,
    )
    unsigned_source = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addr=0x00C0,
    )
    with pl.section_vector():
        _mul_i32_to_i64_intrinsics[1](signed_out, unsigned_out, signed_source, unsigned_source)


def test_mul_i32_to_i64_codegen_uses_cce_intrinsic():
    cpp = _compile_to_cce(_mul_i32_to_i64_codegen_kernel)

    assert "__mul_i32toi64((int)(" in cpp
    assert "__mul_i32toi64((unsigned int)(" in cpp


def test_integer_bit_arithmetic_codegen_is_self_contained():
    cpp = _compile_to_cce(_integer_bit_arithmetic_codegen_kernel)

    assert "simt_api/" not in cpp
    for intrinsic in ("__brev", "__clz", "__ffs", "__byte_perm"):
        assert f"{intrinsic}(" in cpp
    for wrapper in ("__sad", "__usad", "__mul24", "__umul24", "__hadd", "__uhadd", "__rhadd", "__urhadd"):
        assert f"{wrapper}(" not in cpp
    for expression in (
        "__high == 0 ? __clz((int)__low) + 32 : __clz((int)__high)",
        "__low != 0 ? __ffs((int)__low)",
        "(__high != 0 ? __ffs((int)__high) + 32 : 0)",
        "int64_t __sad_lhs",
        "uint64_t __sad_lhs",
        "(uint32_t)__distance + (uint32_t)(",
        "& 0x00ffffffu",
        "(uint32_t)((int32_t)(__mul_lhs << 8) >> 8)",
        "(__mul_lhs * __mul_rhs)",
        "(__avg_lhs & __avg_rhs) + ((__avg_lhs ^ __avg_rhs) >> 1)",
        "+ ((__avg_lhs ^ __avg_rhs) & 1)",
    ):
        assert expression in cpp


def test_fp16_fma_comparison_codegen_is_self_contained():
    cpp = _compile_to_cce(_fp16_fma_comparison_codegen_kernel)

    assert "simt_api/" not in cpp
    for wrapper in ("__hfma_relu", "__hequ", "__hleu", "__hgeu", "__hltu", "__hgtu"):
        assert f"{wrapper}(" not in cpp
    assert "__fma(" in cpp
    assert "__isnan(__nan_lhs) ? __nan_lhs" in cpp
    assert "__both_zero ? (signbitf((float)__half_lhs) ? __half_rhs : __half_lhs)" in cpp
    for comparison in ("==", "<=", ">=", "<", ">"):
        assert f"(__cmp_lhs {comparison} __cmp_rhs) || __isnan(__cmp_lhs) || __isnan(__cmp_rhs)" in cpp
    assert cpp.count("auto __cmp_lhs = (") == 5
    assert cpp.count("auto __cmp_rhs = (") == 5


def test_bf16_fma_comparison_codegen_is_self_contained():
    cpp = _compile_to_cce(_bf16_fma_comparison_codegen_kernel)

    assert "simt_api/" not in cpp
    for wrapper in ("__hfma_relu", "__hequ", "__hleu", "__hgeu", "__hltu", "__hgtu"):
        assert f"{wrapper}(" not in cpp
    assert "__fma(" in cpp
    assert "__isnan(__nan_lhs) ? __nan_lhs" in cpp
    for comparison in ("==", "<=", ">=", "<", ">"):
        assert f"(__cmp_lhs {comparison} __cmp_rhs) || __isnan(__cmp_lhs) || __isnan(__cmp_rhs)" in cpp
    assert cpp.count("auto __cmp_lhs = (") == 5
    assert cpp.count("auto __cmp_rhs = (") == 5


def test_fp32_binary_math_codegen_is_self_contained():
    cpp = _compile_to_cce(_fp32_binary_math_codegen_kernel)
    function = _simt_function_source(cpp, "_fp32_binary_math_intrinsics")

    assert "simt_api/" not in cpp
    assert "__sqrtf(" in function
    assert "__fma(" in function
    for wrapper in ("hypotf", "rhypotf", "fdimf", "remainderf", "powf"):
        assert f"{wrapper}(" not in function


# ---------------------------------------------------------------------------
# UT: scalar op type deduction and Sanitizer Pass, without NPU execution.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("detection,name,fields", [
    (1, "GmAccess", [
        ("ndim", "u"), ("off0", "s"), ("off1", "s"), ("off2", "s"), ("off3", "s"), ("off4", "s"),
        ("dim0", "s"), ("dim1", "s"), ("dim2", "s"), ("dim3", "s"), ("dim4", "s"),
        ("acc_row", "u"), ("acc_col", "u"), ("win_ax0", "s"), ("win_ax1", "s"),
    ]),
    (2, "TileAccess", [
        ("dim_row", "s"), ("dim_col", "s"), ("off_row", "s"), ("off_col", "s"), ("acc_row", "s"), ("acc_col", "s"),
        ("layout_kind", "s"), ("inner_rows", "s"), ("inner_cols", "s"), ("base_addr", "s"),
        ("shape_row", "s"), ("shape_col", "s"), ("dtype_bits", "s"),
    ]),
    (3, "MutexAccess", [("mutex_id", "u"), ("pipe", "u"), ("is_lock", "u")]),
    (4, "ViewShape", [
        ("dim0", "s"), ("dim1", "s"), ("dim2", "s"), ("dim3", "s"), ("dim4", "s"),
        ("src_dim0", "s"), ("src_dim1", "s"), ("src_dim2", "s"), ("src_dim3", "s"), ("src_dim4", "s"),
        ("fp_bytes", "s"), ("src_bytes", "s"),
    ]),
    (5, "TileScalar", [("dim_row", "u"), ("dim_col", "u"), ("offset", "s")]),
    (6, "TileDecl", [("addr", "s"), ("size", "s"), ("space", "u"), ("numel", "u"), ("decl_idx", "u")]),
    (7, "PhaseAccess", [
        ("op_kind", "u"), ("phase", "u"), ("acc_addr", "s"), ("acc_src_addr", "s"),
        ("acc_valid_rows", "s"), ("acc_valid_cols", "s"), ("acc_src_valid_rows", "s"), ("acc_src_valid_cols", "s"),
    ]),
    (8, "SyncAccess", [("event_id", "s"), ("set_pipe", "u"), ("wait_pipe", "u"), ("is_src", "u")]),
    (9, "ScalarAxis", [
        ("is_tile", "u"), ("axis", "u"), ("is_unsigned", "u"), ("index_lo", "u"),
        ("index_hi", "u"), ("bound_lo", "u"), ("bound_hi", "u"),
    ]),
])
def test_sanitizer_legacy_record_layouts(detection, name, fields):
    assert ir.sanitizer_record_layouts()[detection] == (name, fields + [("line", "u")])


def _sanitizer_log_args(detection=9):
    span = ir.Span("sanitizer_record.py", 42, 1)
    _, fields = ir.sanitizer_record_layouts()[detection]
    zero = ir.ConstInt(0, pl.DT_INT64, span)
    head = ir.ConstInt((RECORD_MAGIC << 16) | detection, pl.DT_INT64, span)
    log = ir.Var("log", ir.PtrType(pl.DT_INT8), span)
    capacity = ir.Var("capacity", ir.ScalarType(pl.DT_UINT32), span)
    line = ir.ConstInt(42, pl.DT_INT64, span)
    return [head, *([zero] * (len(fields) - 1)), log, capacity, line], span


@pytest.mark.parametrize("detection", sorted(ir.sanitizer_record_layouts()))
def test_sanitizer_log_public_construction_has_no_result(detection):
    args, span = _sanitizer_log_args(detection)
    call = ir.create_op_call("block.sanitizer_log", args, {}, span)
    assert call.name == "block.sanitizer_log"
    assert isinstance(call.type, ir.NoneType)


@pytest.mark.parametrize("invalid", [
    "short", "field_count", "extra_field", "dynamic_head", "negative_head", "bad_magic", "unknown_detection",
    "log_type", "field_type", "capacity_type", "line_type",
])
def test_sanitizer_log_public_construction_rejects_invalid_record(invalid):
    args, span = _sanitizer_log_args()
    if invalid == "short":
        args = args[:3]
    elif invalid == "field_count":
        del args[1]
    elif invalid == "extra_field":
        args.insert(1, ir.ConstInt(0, pl.DT_INT64, span))
    elif invalid == "dynamic_head":
        args[0] = ir.Var("head", ir.ScalarType(pl.DT_INT64), span)
    elif invalid == "negative_head":
        args[0] = ir.ConstInt(-1, pl.DT_INT64, span)
    elif invalid == "bad_magic":
        args[0] = ir.ConstInt(9, pl.DT_INT64, span)
    elif invalid == "unknown_detection":
        args[0] = ir.ConstInt(RECORD_MAGIC << 16, pl.DT_INT64, span)
    elif invalid == "log_type":
        args[-3] = ir.ConstInt(0, pl.DT_INT64, span)
    else:
        index = {"field_type": 1, "capacity_type": -2, "line_type": -1}[invalid]
        args[index] = ir.Var("floating", ir.ScalarType(pl.DT_FP32), span)
    with pytest.raises(RuntimeError, match="block.sanitizer_log"):
        ir.create_op_call("block.sanitizer_log", args, {}, span)


@pytest.mark.parametrize("source,target", [(1, 10), (10, 1)])
def test_sanitizer_log_rejects_swapped_gm_layouts(source, target):
    args, span = _sanitizer_log_args(source)
    args[0] = ir.ConstInt((RECORD_MAGIC << 16) | target, pl.DT_INT64, span)
    with pytest.raises(RuntimeError, match="block.sanitizer_log"):
        ir.create_op_call("block.sanitizer_log", args, {}, span)


def _instrument_scalar_access(call, params):
    span = call.span
    access = ir.AssignStmt([], call, span)
    function = ir.Function("access", params, [], access, span, ir.FunctionType.SimtVF)
    entry = ir.Function("entry", [], [], ir.ReturnStmt([], span), span, ir.FunctionType.Opaque, True)
    program = ir.Program([entry, function], "scalar_axes", span)
    return ir.Pass.sanitizer()(program).get_function("access"), access


@pytest.mark.parametrize("op_name", ["block.getval", "block.setval"])
@pytest.mark.parametrize("tile,record_id", [(False, 1), (True, 5)], ids=["gm", "tile"])
def test_sanitizer_linear_scalar_access_emits_one_record(op_name, tile, record_id):
    span = ir.Span("linear.py", 42, 1)
    data_type = ir.TileType([2, 8], pl.DT_UINT32) if tile else ir.TensorType([2, 8], pl.DT_UINT32)
    data = ir.Var("data", data_type, span)
    offset = ir.Var("offset", ir.ScalarType(pl.DT_INT64), span)
    args = [data, offset]
    if op_name == "block.setval":
        args.append(ir.ConstInt(1, pl.DT_UINT32, span))
    call = ir.create_op_call(op_name, args, {}, span)
    function, access = _instrument_scalar_access(call, [data, offset])
    log_stmt, operation = function.body.stmts
    assert operation.same_as(access)
    record = log_stmt.value
    assert record.name == "block.sanitizer_log"
    assert record.args[0].value == (RECORD_MAGIC << 16) | record_id
    assert record.args[-1].value == 42
    if tile:
        assert [record.args[1].value, record.args[2].value] == [2, 8]
        assert record.args[3].same_as(offset)
    else:
        assert record.args[1].value == 0
        assert record.args[2].same_as(offset)


@pytest.mark.parametrize("op_name", ["block.getval", "block.setval", "simt.atomic_add"])
@pytest.mark.parametrize("invalid_index", ["empty", "short", "long", "float", "bool"])
def test_sanitizer_scalar_coordinate_validation(op_name, invalid_index):
    span = ir.Span("scalar_axes.py", 42, 1)
    data = ir.Var("data", ir.TensorType([2, 8], pl.DT_UINT32), span)
    value = ir.Var("value", ir.ScalarType(pl.DT_UINT32), span)
    zero = ir.ConstInt(0, pl.DT_INT64, span)
    invalid = {
        "empty": [], "short": [zero], "long": [zero, zero, zero],
        "float": [ir.Var("floating", ir.ScalarType(pl.DT_FP32), span), value],
        "bool": [value, ir.Var("boolean", ir.ScalarType(pl.DT_BOOL), span)],
    }
    args = [data, ir.MakeTuple(invalid[invalid_index], span)]
    if op_name != "block.getval":
        args.append(value)
    # PRO_IR_CHECK raises tile_fwk::Error, translated to RuntimeError by the binding.
    with pytest.raises(RuntimeError):
        ir.create_op_call(op_name, args, {}, span)
    args[1] = ir.MakeTuple([zero, zero], span)
    assert isinstance(ir.create_op_call(op_name, args, {}, span), ir.Call)


@pytest.mark.parametrize("tile", [False, True], ids=["gm", "tile"])
@pytest.mark.parametrize("op_name", [
    "block.getval", "block.setval", "simt.atomic_add", "simt.atomic_sub", "simt.atomic_exch",
    "simt.atomic_max", "simt.atomic_min", "simt.atomic_inc", "simt.atomic_dec", "simt.atomic_cas",
    "simt.atomic_and", "simt.atomic_or", "simt.atomic_xor",
])
def test_sanitizer_scalar_accesses_record_runtime_bounds(op_name, tile):
    from pypto.pypto_impl.ir import SANITIZER_RECORD_MAGIC

    span = ir.Span("scalar_axes.py", 42, 1)
    container_type = ir.TileType([2, 8], pl.DT_UINT32) if tile else ir.TensorType([2, 8], pl.DT_UINT32)
    data = ir.Var("data", container_type, span)
    row = ir.Var("row", ir.ScalarType(pl.DT_INT64), span)
    col = ir.Var("col", ir.ScalarType(pl.DT_UINT64), span)
    coordinates = ir.MakeTuple([row, col], span)
    value = ir.ConstInt(1, pl.DT_UINT32, span)
    args = [data, coordinates]
    if op_name != "block.getval":
        args.append(value)
    if op_name == "simt.atomic_cas":
        args.append(value)
    call = ir.create_op_call(op_name, args, {}, span)
    function, access = _instrument_scalar_access(call, [data, row, col])
    statements = list(function.body.stmts)
    assert len(statements) == 3
    assert statements[-1].same_as(access)
    for axis, statement in enumerate(statements[:-1]):
        record = statement.value
        assert record.name == "block.sanitizer_log"
        assert record.args[0].value == (SANITIZER_RECORD_MAGIC << 16) | 9
        assert record.args[1].value == int(tile)
        assert record.args[2].value == axis
        assert record.args[3].value == int(axis == 1)
        assert record.args[4].left.operand.same_as(coordinates.elements[axis])
        bound = record.args[6].left.operand
        if tile:
            assert isinstance(bound, ir.Call)
            assert bound.name == "block.tile_valid_shape"
            assert bound.args[0].same_as(data)
            assert bound.kwargs["axis"] == axis
        else:
            assert bound.same_as(container_type.shape[axis])
        assert record.args[-1].value == span.begin_line


def test_sanitizer_scalar_coordinates_have_no_five_dimension_limit():
    span = ir.Span("six_axes.py", 42, 1)
    data = ir.Var("data", ir.TensorType([1, 1, 1, 1, 1, 8], pl.DT_INT32), span)
    index = ir.Var("index", ir.ScalarType(pl.DT_INT64), span)
    coordinates = ir.MakeTuple([ir.ConstInt(0, pl.DT_INT64, span)] * 5 + [index], span)
    call = ir.create_op_call("block.getval", [data, coordinates], {}, span)
    function, access = _instrument_scalar_access(call, [data, index])
    statements = list(function.body.stmts)
    assert len(statements) == 7
    assert statements[-1].same_as(access)
    assert [statement.value.args[2].value for statement in statements[:-1]] == list(range(6))


# ---------------------------------------------------------------------------
# UT: 64-bit wire/replay, compensated coordinates, zero bounds and per-axis hits.
# ---------------------------------------------------------------------------

def _axis(index, bound, *, axis=0, tile=False, unsigned=False, line=42):
    mask = (1 << 32) - 1
    return ScalarAxisRecord(
        is_tile=int(tile), axis=axis, is_unsigned=int(unsigned),
        index_lo=index & mask, index_hi=(index >> 32) & mask,
        bound_lo=bound & mask, bound_hi=(bound >> 32) & mask, line=line,
    )


@pytest.mark.parametrize("tile", (False, True))
@pytest.mark.parametrize(
    "index,bound,unsigned,invalid",
    [(0, 4, False, False), (3, 4, False, False), (4, 4, False, True),
     (-1, 4, False, True), (0, 0, False, True), (0, -1, False, True),
     ((1 << 32) + 3, 4, False, True), (-(1 << 40), 4, False, True),
     ((1 << 40) - 1, 1 << 40, False, False),
     ((1 << 64) - 1, 4, True, True)],
)
def test_scalar_axis_bounds_preserve_width_and_zero_bounds(tile, index, bound, unsigned, invalid):
    findings = replay_records([_axis(index, bound, tile=tile, unsigned=unsigned)])
    assert len(findings) == int(invalid)
    if invalid:
        finding = findings[0]
        assert finding.kind == ("TILE_OUT_OF_BOUNDS" if tile else "GM_OUT_OF_BOUNDS")
        assert finding.location == "kernel.py:42"
        assert str(index) in finding.message
        assert ("runtime valid_shape" if tile else "logical shape") in finding.message


@pytest.mark.parametrize("row,col,bad_axis", [(1, 5, 1), (1, -1, 1), (-1, 5, 0)])
def test_compensated_coordinates_are_checked_before_flattening(row, col, bad_axis):
    # Flattening alone would accept every example, including the negative indices.
    assert 0 <= row * 4 + col < 16
    records = [_axis(row, 4, axis=0), _axis(col, 4, axis=1)]
    findings = replay_records(records)
    expected_axes = [axis for axis, value in enumerate((row, col)) if not 0 <= value < 4]
    assert len(findings) == len(expected_axes)
    assert any(f"dim{bad_axis}" in finding.hint for finding in findings)


def test_scalar_axis_replay_reports_axis_specific_hits():
    records = [_axis(-1, 4, axis=0), _axis(5, 4, axis=1), _axis(6, 4, axis=1)]
    findings = replay_records(records)
    assert len(findings) == 2
    assert [finding.hits for finding in findings] == [1, 2]


def test_scalar_axis_replay_preserves_region_ids():
    first = _axis(-1, 4, line=10)
    second = _axis(4, 4, line=20)._replace(region=1)
    findings = replay_records([second, first, second])
    assert [(finding.location, finding.hits) for finding in findings] == [("kernel.py:10", 1), ("kernel.py:20", 2)]


def test_tile_valid_shape_reports_effective_region_instead_of_allocation():
    # Declared [2,8], valid [1,4]: index [0,6] is physically inside the Tile.
    assert 0 <= 0 * 8 + 6 < 2 * 8
    findings = replay_records([_axis(0, 1, tile=True), _axis(6, 4, axis=1, tile=True)])
    assert len(findings) == 1
    assert "dim1" in findings[0].message
    assert "runtime valid_shape" in findings[0].message


@pytest.mark.parametrize("view", ["direct", "selected", "dynamic_stride"])
def test_simt_launch_uses_nonunit_innermost_stride(view):
    @pl.vector_function(mode="simt", max_threads=1)
    def write(data):
        data[1] = 5

    @pl.jit
    def kernel(a: pl.Tensor[[8], pl.DT_INT32], b: pl.Tensor[[8], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            selected = pl.make_tensor(a, [4], [n if view == "dynamic_stride" else 2])
            if view == "selected":
                if n > 0:
                    selected = pl.make_tensor(b, [4], [2])
            write[1](selected)

    cpp = _compile_to_cce(kernel)
    launch = next(line for line in cpp.splitlines() if "async_invoke<write>" in line)
    signature, body = _simt_function_source(cpp, "write").split("\n", 1)
    if view == "dynamic_stride":
        assert signature.endswith(", int64_t __pypto_dyn_data_0_s0)")
        assert launch.endswith(", selected_0.GetStride(0));")
        assert "1 * (__pypto_dyn_data_0_s0)" in body
    else:
        assert "__pypto_dyn_" not in signature and "GetStride" not in launch
        assert "1 * (static_cast<int64_t>(2))" in body


@pytest.mark.parametrize("sanitizer", [False, True])
def test_simt_launch_forwards_dynamic_tensor_shape(sanitizer):
    @pl.vector_function(mode="simt", max_threads=1)
    def dynamic_access(data):
        pl.simt.atomic_add(data, [data.shape[0] - 1, data.shape[1] - 1, data.shape[2] - 1], 1)

    @pl.jit
    def kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32]):
        with pl.section_vector():
            dynamic_access[1](x)

    cpp = _compile_to_cce(kernel, sanitizer=sanitizer)
    launch = next(line for line in cpp.splitlines() if "async_invoke<dynamic_access>" in line)
    signature, body = _simt_function_source(cpp, "dynamic_access").split("\n", 1)
    assert launch.endswith(
        ", x_0.GetShape(0), x_0.GetShape(1), x_0.GetShape(2), x_0.GetStride(0), x_0.GetStride(1));"
    )
    assert signature.endswith(
        ", int64_t __pypto_dyn_data_0_d0, int64_t __pypto_dyn_data_0_d1, int64_t __pypto_dyn_data_0_d2"
        ", int64_t __pypto_dyn_data_0_s0, int64_t __pypto_dyn_data_0_s1)"
    )
    atomic = next(line for line in body.splitlines() if "atomicAdd(" in line)
    assert "__pypto_dyn_data_0_s0" in atomic and "__pypto_dyn_data_0_s1" in atomic
    assert "__pypto_dyn_x_" not in body
    for axis in range(3):
        assert f"__pypto_dyn_data_0_d{axis}" in body
    if sanitizer:
        function = _sanitized_program(kernel).get_function("dynamic_access")
        _assert_axis_records_before_accesses(function, 1)
        records = [call for call in _statement_calls(function.body) if call.name == "block.sanitizer_log"]
        for axis, record in enumerate(records):
            bound = record.args[6].left.operand
            assert isinstance(bound, ir.Call) and bound.name == "tensor.shape"
            assert bound.args[0].same_as(function.params[0])
            assert bound.kwargs["axis"] == axis


def test_simt_dynamic_tensor_dims_follow_formals_across_calls():
    @pl.vector_function(mode="simt")
    def copy_last(dst, src):
        dst[1, dst.stride[0] - 1] = src[1, src.shape[1] - 1]

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(a, b):
        copy_last(b, a)

    @pl.jit
    def kernel(x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32], y: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32]):
        with pl.section_vector():
            entry[1](x, x)
            entry[1](x, y)

    cpp = _compile_to_cce(kernel)
    launches = [line for line in cpp.splitlines() if "async_invoke<entry" in line]
    assert len(launches) == 2
    assert launches[0].endswith(", x_0.GetShape(1), x_0.GetStride(0), x_0.GetShape(1), x_0.GetStride(0));")
    assert launches[1].endswith(", x_0.GetShape(1), x_0.GetStride(0), y_0.GetShape(1), y_0.GetStride(0));")
    vf = _simt_function_source(cpp, "entry")
    assert ("int64_t __pypto_dyn_a_0_d1, int64_t __pypto_dyn_a_0_s0, "
            "int64_t __pypto_dyn_b_0_d1, int64_t __pypto_dyn_b_0_s0)") in vf
    assert ("copy_last(b_0, a_0, __pypto_dyn_b_0_d1, __pypto_dyn_b_0_s0, "
            "__pypto_dyn_a_0_d1, __pypto_dyn_a_0_s0);") in vf
    helper = _simt_function_source(cpp, "copy_last")
    assert ("int64_t __pypto_dyn_dst_0_d1, int64_t __pypto_dyn_dst_0_s0, "
            "int64_t __pypto_dyn_src_0_d1, int64_t __pypto_dyn_src_0_s0)") in helper
    # dst.stride[0] and the store offset read the same forwarded stride.
    assert helper.split("\n", 1)[1].count("__pypto_dyn_dst_0_s0") == 2
    assert "__pypto_dyn_dst_0_d0" not in helper
    assert ".GetStride(" not in helper


@pytest.mark.parametrize("layout", [pl.ND, pl.DN, pl.NZ])
def test_simt_dynamic_tensor_and_tile_dims_reach_nested_helpers(layout):
    @pl.jit
    def kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32], delta: pl.DT_INT32):
        tile_type = pl.TileType(
            shape=[16, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], layout=layout
        )
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            pl.set_validshape(dst, [x.shape[0], x.shape[1] - 1])
            _callee_entry[32](dst, x, delta)

    cpp = _compile_to_cce(kernel)
    launch = next(line for line in cpp.splitlines() if "async_invoke<_callee_entry>" in line)
    assert "GetValidRow()" in launch and "GetValidCol()" in launch
    assert launch.endswith(", delta_0, x_0.GetShape(0), x_0.GetShape(1), x_0.GetStride(0));")
    entry = _simt_function_source(cpp, "_callee_entry")
    assert ("_callee_apply(dst_0, dst_0__valid_row, dst_0__valid_col, src_0, tid_0, delta_0, "
            "__pypto_dyn_src_0_d0, __pypto_dyn_src_0_d1, __pypto_dyn_src_0_s0);") in entry
    helper = _simt_function_source(cpp, "_callee_apply")
    assert ("_callee_load(src_0, index_0, __pypto_dyn_src_0_d0, __pypto_dyn_src_0_d1, "
            "__pypto_dyn_src_0_s0);") in helper


@pytest.mark.parametrize("runtime_stride", [False, True])
def test_simt_launch_uses_dynamic_tensor_with_explicit_stride(runtime_stride):
    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data):
        data[1, 0] = 1

    @pl.jit
    def kernel(x: pl.Tensor[[pl.DYNAMIC, 32], pl.DT_INT32]):
        with pl.section_vector():
            if runtime_stride:
                # Both the explicit pitch and an inferred pitch would normalize to -1.
                view = pl.make_tensor(x, shape=[2, x.shape[0]], stride=[x.shape[0] + 1, 1])
            else:
                view = pl.make_tensor(x, shape=[x.shape[0], 16], stride=[32, 1])
            entry[1](view)

    cpp = _compile_to_cce(kernel)
    launch = next(line for line in cpp.splitlines() if "async_invoke<entry>" in line)
    signature, body = _simt_function_source(cpp, "entry").split("\n", 1)
    if runtime_stride:
        assert launch.endswith(", view_0.GetShape(1), view_0.GetStride(0));")
        assert signature.endswith(", int64_t __pypto_dyn_data_0_d1, int64_t __pypto_dyn_data_0_s0)")
        assert "1 * (__pypto_dyn_data_0_s0)" in body and "__pypto_dyn_data_0_d1" not in body
    else:
        assert launch.endswith(", view_0.GetShape(0));")
        assert signature.endswith(", int64_t __pypto_dyn_data_0_d0)")
        assert "1 * (static_cast<int64_t>(32))" in body


def test_simt_nd_and_nz_specializations_forward_different_metadata():
    @pl.vector_function(mode="simt")
    def write(data):
        data[1, 17] = 5

    @pl.vector_function(mode="simt", max_threads=1)
    def entry(data):
        write(data)

    @pl.jit
    def kernel(
        x: pl.Tensor[[32, pl.DYNAMIC], pl.DT_INT32],
        y: pl.Tensor[[32, pl.DYNAMIC], pl.DT_INT32, pl.NZ],
    ):
        with pl.section_vector():
            entry[1](x)
            entry[1](y)

    cpp = _compile_to_cce(kernel)
    nd = next(line for line in cpp.splitlines() if "async_invoke<entry>" in line)
    nz = next(line for line in cpp.splitlines() if "async_invoke<entry_version_1>" in line)
    assert nd.endswith(", x_0.GetShape(1), x_0.GetStride(0));")
    assert nz.endswith(", y_0.GetShape(1));")
    assert "write_version_1(data_0, __pypto_dyn_data_0_d1);" in _simt_function_source(cpp, "entry_version_1")
    assert "1 * (__pypto_dyn_data_0_s0)" in _simt_function_source(cpp, "write")
    nz_write = _simt_function_source(cpp, "write_version_1")
    assert "(17 / 8) * ((32 + 15) / 16 * 16) * 8 + 1 * 8 + 17 % 8" in nz_write


def test_simt_specializes_equal_shapes_with_different_static_strides():
    @pl.vector_function(mode="simt", max_threads=1)
    def write(data):
        data[1, 2] = 5

    @pl.jit
    def kernel(x: pl.Tensor[[4, 8], pl.DT_INT32]):
        with pl.section_vector():
            dense = pl.make_tensor(x, [2, 4])
            window = pl.tensor_view(x, [1, 0], [2, 4])
            write[1](dense)
            write[1](window)

    cpp = _compile_to_cce(kernel)
    assert "1 * (static_cast<int64_t>(4))" in _simt_function_source(cpp, "write")
    assert "1 * (static_cast<int64_t>(8))" in _simt_function_source(cpp, "write_version_1")
    launches = [line for line in cpp.splitlines() if "async_invoke<write" in line]
    assert len(launches) == 2 and all("GetStride" not in line for line in launches)


# -----------------------------------------------------------------------------------------------------------
# SIMT cooperative groups
# -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["simt", "simd"])
def test_simt_group_codegen_uses_cce_operations(mode):
    @pl.vector_function(mode="simt")
    def group_ops(out, width):
        block = pl.simt.this_thread_block()
        tile = pl.simt.tiled_partition(block, width)
        active = pl.simt.coalesced_threads()
        rank = tile.thread_rank()
        split = pl.simt.binary_partition(active, rank < 4)
        out[0] = tile.shfl(rank, 0)
        out[1] = split.shfl(rank, 0)
        out[2] = split.ballot(rank < 4)
        block.sync()
        tile.sync()
        active.sync()

    @pl.vector_function(mode="simt", max_threads=32)
    def entry(out, width):
        group_ops(out, width)

    @pl.jit(mode="simt", max_threads=32)
    def pure(out: pl.Tensor[[3], pl.DT_UINT32], width: pl.DT_UINT32):
        group_ops(out, width)

    @pl.jit
    def mixed(out: pl.Tensor[[3], pl.DT_UINT32], width: pl.DT_UINT32):
        with pl.section_vector():
            entry[32](out, width)

    cpp = _compile_to_cce(pure if mode == "simt" else mixed)
    function = _simt_function_source(cpp, "group_ops")
    group_header = "#include <pypto_simt_group.h>"
    assert cpp.count(group_header) == 1
    assert cpp.index(group_header) < cpp.index("inline void group_ops(")
    assert not re.search(r"\bpypto::simt::ThreadBlock\b", cpp)
    assert re.search(r"__cg_size\s*=\s*static_cast<unsigned int>\(width(?:_\d+)*\)", function)
    assert function.count("__activemask()") == 1
    assert "__shfl(" in function
    assert "__ballot(" in function
    assert "__cg_select_mask" in function
    assert "__cg_packed" in function
    assert function.count("__sync_workitems();") == 1
    assert function.count("__threadfence_block();") == 2


def test_simt_grid_group_codegen_uses_grid_barrier():
    @pl.jit(mode="simt", max_threads=32)
    def kernel(out: pl.Tensor[[2], pl.DT_UINT64], rounds: pl.DT_INT64):
        if rounds > 0:
            grid = pl.simt.this_grid()
        else:
            grid = pl.simt.this_grid()
        block = pl.simt.this_thread_block()
        for _ in pl.range(rounds):
            block = pl.simt.this_thread_block()
        out[0] = grid.size()
        out[1] = block.size()
        grid.sync()

    cpp = _compile_to_cce(kernel)
    assert "#include <pypto_simt_group.h>" not in cpp
    assert cpp.count('#include "__clang_cce_simt_atomic.h"') == 1
    assert not re.search(r"\bpypto::simt::(?:ThreadBlock|GridGroup)\b", cpp)
    assert "(blockDim.x * blockDim.y * blockDim.z)" in cpp
    assert "static_cast<uint64_t>(gridDim.x)" in cpp
    assert "__cce_simt_get_para_base_imp()" in cpp
    assert "__atomic_add(" in cpp
    assert cpp.count("__sync_workitems();") == 2


def test_simt_group_codegen_resets_header_state(simt_arch):
    from pypto_pro.runtime.platform import normalize_arch

    from pypto.pypto_impl.codegen import CCECodegen

    @pl.jit(mode="simt", max_threads=32)
    def with_groups(out: pl.Tensor[[1], pl.DT_UINT32]):
        active = pl.simt.coalesced_threads()
        out[0] = active.size()

    @pl.jit(mode="simt", max_threads=32)
    def without_groups(out: pl.Tensor[[1], pl.DT_UINT32]):
        out[0] = pl.simt.linear_thread_idx()

    codegen = CCECodegen(ir.SectionKind.Vector)
    group_header = "#include <pypto_simt_group.h>"
    for kernel, needs_header in ((with_groups, True), (without_groups, False), (with_groups, True)):
        program = parse_target_program(kernel, ir.SectionKind.Vector).program
        cpp = codegen.generate_single(program, normalize_arch(simt_arch))
        assert cpp.count(group_header) == int(needs_header)
