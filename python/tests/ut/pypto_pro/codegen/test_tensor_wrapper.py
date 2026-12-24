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
"""Tensor values must survive control flow and retain their own GM metadata."""

from pypto_pro import ir
from pypto_pro._errors import InvalidFormat, InvalidShape, InvalidType, InvalidVal, NameNotFound, OutOfRange
import pypto_pro.language as pl
from pypto_pro.runtime.jit import _codegen_target_cce, _parse_target_programs
from pypto_pro.runtime.kernel import extract_func_source_info, parse_target_program
from pypto_pro.runtime.platform import normalize_arch
import pytest
from test_common import capture_codegen_targets


@pl.jit(arch="3510", auto_mutex=False)
def _select_view(x: pl.Tensor[[pl.DYNAMIC, 32], pl.DT_FP16], y: pl.Ptr[pl.DT_FP16], i: pl.DT_INT32):
    with pl.section_vector():
        other = pl.make_tensor(y, [x.shape[0] // 2, 32], [32, 1])
        selected = x
        if i > 0:
            selected = other
        views = (selected, x)
        src = views[i]
        dst = pl.tensor_view(selected, [0, 0], [selected.shape[0], selected.shape[1]])
        t = pl.make_tile(pl.TileType(shape=[8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec), addr=0)
        pl.load(t, src, [0, 0])
        pl.store(dst, t, [0, 0])


@pl.jit(arch="3510", auto_mutex=False)
def _high_rank(x: pl.Tensor[[2, 8, 2, 2, 2, 2, 2, 16], pl.DT_FP16]):
    with pl.section_vector():
        t = pl.make_tile(pl.TileType(shape=[8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec), addr=0)
        pl.load(t, x, [1, 0, 1, 0, 0, 1, 0, 0], order=[1, 7])


def test_select_view(assert_golden):
    program = parse_target_program(_select_view, ir.SectionKind.Vector).program
    func = program.get_function("_select_view")
    x, y, i = func.params
    assert isinstance(x.type, ir.TensorType)
    assert isinstance(y.type, ir.PtrType)
    assert isinstance(i.type, ir.ScalarType)
    assert [dim.value for dim in x.type.shape] == [-1, 32]
    assert [step.value for step in x.type.tensor_view.stride] == [32, 1]
    _, vector = capture_codegen_targets(_select_view, normalize_arch("3510"), "")
    code = vector.content
    assert_golden(code, "cce")
    assert "TensorWrapper<half, 2>" in code
    assert ".GetShape(0)" in code
    assert ".GetStride(0)" in code
    assert code.count("GlobalTensor<") == 1
    assert code.count(".SetStride<") == 2
    assert code.index(".SetStride<") < code.index("TLOAD") < code.rindex(".SetStride<") < code.index("TSTORE")


def test_high_rank(assert_golden):
    _, vector = capture_codegen_targets(_high_rank, normalize_arch("3510"), "")
    code = vector.content
    assert_golden(code, "cce")
    assert "TensorWrapper<half, 8>" in code
    assert ".GetStride(0)" in code
    assert ".GetStride(1)" in code and ".GetStride(7)" in code


def test_dynamic_tensor_keeps_dimension_after_sanitizer_arguments():
    @pl.jit(arch="3510", auto_mutex=False, sanitizer=True)
    def dynamic_kernel(x: pl.Tensor[[pl.DYNAMIC, 16], pl.DT_FP16], __pypto_dyn_limit: pl.DT_INT32):
        with pl.section_vector():
            pl.setval(x, 0, 1.0)

    arch = normalize_arch("3510")
    source_info = extract_func_source_info(dynamic_kernel._func)
    programs, directions, _ = _parse_target_programs(dynamic_kernel, source_info, arch=arch)
    program = programs[ir.SectionKind.Vector]
    vector = _codegen_target_cce(program, arch, "", ir.SectionKind.Vector, directions)
    specs = vector.param_specs
    func = program.get_function("dynamic_kernel")
    x, limit, log, capacity = func.params
    assert isinstance(x.type, ir.TensorType)
    assert limit.name == specs[1].name == "__pypto_dyn_limit_0"
    assert [log.name, capacity.name] == ["sanitizer_log", "sanitizer_log_capacity"]
    assert len(specs) == 4
    assert specs[0].shape == ["__pypto_dyn_x_0_d0", 16]
    assert "sanitizer_log, int64_t sanitizer_log_capacity, int64_t __pypto_dyn_x_0_d0)" in vector.content


def test_dynamic_tensor_parameters_have_independent_abi_slots():
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(
        x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
        n: pl.DT_INT32,
        y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
    ):
        with pl.section_vector():
            selected = (x, y)[n]
            selected[0, 0] = 7

    _, vector = capture_codegen_targets(kernel, normalize_arch("3510"), "")
    axes = ["__pypto_dyn_x_0_d0", "__pypto_dyn_x_0_d1", "__pypto_dyn_y_0_d0", "__pypto_dyn_y_0_d1"]
    assert vector.param_specs[0].shape == axes[:2]
    assert vector.param_specs[2].shape == axes[2:]
    assert [name for _, name, _ in vector.entry_params[3:]] == axes
    assert ", ".join(f"int64_t {axis}" for axis in axes) + ")" in vector.content


def test_mx_load_checks_declared_phase_extent_and_reads_runtime_strides(assert_golden):
    @pl.jit(arch="3510", auto_mutex=False)
    def mx_kernel(scale: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, 2], pl.DT_FP8E8M0]):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[64, 2], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.ZZ),
                addr=0,
            )
            pl.load(tile, scale, [0, 0, 0])
            pl.load_tile(tile, scale, [0, 0, 0])

    cube, _ = capture_codegen_targets(mx_kernel, normalize_arch("3510"), "")
    assert_golden(cube.content, "cce")
    assert "Layout::MX_A_ND" in cube.content
    assert cube.content.count(".SetStride<2, 3>(scale_0.GetStride(0), scale_0.GetStride(1))") == 2


def test_nz_scalar_and_transfer_offsets(assert_golden):
    @pl.jit(arch="3510", auto_mutex=False)
    def nz_offsets(x: pl.Tensor[[32, pl.DYNAMIC], pl.DT_FP16, pl.NZ], col: pl.DT_INT32):
        with pl.section_vector():
            tile = pl.make_tile(
                pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
                addr=0,
            )
            pl.load(tile, x, [0, col])
            x[0, 0] = x[1, 17]

    _, vector = capture_codegen_targets(nz_offsets, normalize_arch("3510"), "")
    assert_golden(vector.content, "cce")


def test_hif4_scalar_access(assert_golden):
    @pl.jit(arch="9201", auto_mutex=False)
    def hif4_scalar(x: pl.Tensor[[128, pl.DYNAMIC], pl.DT_UINT8, pl.Layout.HIF4_A_ZZ]):
        with pl.section_vector():
            x[3, 2] = x[1, 4]

    _, vector = capture_codegen_targets(hif4_scalar, normalize_arch("9201"), "")
    assert_golden(vector.content, "cce")


@pytest.mark.parametrize("tile_offsets", [False, True])
def test_hif4_load_rejects_missing_offset_before_codegen(monkeypatch, tile_offsets):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(arch="9201", auto_mutex=False)
    def load(x: pl.Tensor[[2, 64], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN]):
        with pl.section_cube():
            tile = pl.make_tile(pl.TileType(shape=[8, 64], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                                            layout=pl.NN, fractal=32), addr=0)
            if tile_offsets:
                pl.load_tile(tile, x, [0])
            else:
                pl.load(tile, x, [0])

    with pytest.raises(InvalidShape, match="requires exactly 2 offsets, got 1"):
        parse_target_program(load, ir.SectionKind.Cube)


def test_sanitizer_uses_runtime_shape_and_stride_for_view_capacity():
    @pl.jit(arch="3510", auto_mutex=False, sanitizer=True)
    def view(ptr: pl.Ptr[pl.DT_FP32], rows: pl.DT_INT64, pitch: pl.DT_INT64):
        with pl.section_vector():
            x = pl.make_tensor(ptr, [rows, 16], [pitch, 1])
            _view = pl.make_tensor(x, [16], [1])

    source_info = extract_func_source_info(view._func)
    programs, _, _ = _parse_target_programs(view, source_info, arch=normalize_arch("3510"))
    func = programs[ir.SectionKind.Vector].get_function("view")
    logs = [s.value for s in func.body.stmts if isinstance(s, ir.AssignStmt)
            and isinstance(s.value, ir.Call) and s.value.name == "block.sanitizer_log"]
    ptr_log, view_log = logs
    assert ptr_log.args[12].value == -1
    capacity = str(view_log.args[12])
    assert "tensor.shape(" in capacity
    assert "tensor.stride(" in capacity


def test_shape_and_stride_are_inferred_independently():
    @pl.jit(arch="3510", auto_mutex=False)
    def mixed(x: pl.Tensor[[8, pl.DYNAMIC, 16], pl.DT_INT32], step: pl.DT_INT64):
        with pl.section_vector():
            v = pl.make_tensor(x, x.shape, [step, 16, 1])
            _copy = pl.make_tensor(v, v.shape, v.stride)

    program = parse_target_program(mixed, ir.SectionKind.Vector).program
    func = program.get_function("mixed")
    entry = func.params[0]
    view, copy = [s.value for s in func.body.stmts if isinstance(s, ir.AssignStmt)
                  and isinstance(s.value, ir.Call) and s.value.name == "ptr.make_tensor"]
    for tensor in (entry, view, copy):
        assert [d.value for d in tensor.type.shape] == [8, -1, 16]
        assert [d.value for d in tensor.type.tensor_view.stride] == [-1, 16, 1]
    shape, stride = copy.args[1].elements, copy.args[2].elements
    assert shape[0].value == 8 and shape[1].name == "tensor.shape" and shape[2].value == 16
    assert stride[0].name == "tensor.stride" and stride[1].value == 16 and stride[2].value == 1

    _, vector = capture_codegen_targets(mixed, normalize_arch("3510"), "")
    view_decl = next(line for line in vector.content.splitlines() if "auto v_0 =" in line)
    assert "x_0.data()" in view_decl
    assert "static_cast<int64_t>(x_0.GetShape(1))" in view_decl
    assert "static_cast<int64_t>(step_0)" in view_decl


def test_packed_tensor_can_reuse_its_own_shape_and_stride():
    @pl.jit(arch="3510", auto_mutex=False)
    def packed(x: pl.Tensor[[16, 64], pl.DT_FP4E2M1]):
        with pl.section_vector():
            _view = pl.make_tensor(x, x.shape, x.stride)

    program = parse_target_program(packed, ir.SectionKind.Vector).program
    func = program.get_function("packed")
    [view] = [s.value for s in func.body.stmts if isinstance(s, ir.AssignStmt)
              and isinstance(s.value, ir.Call) and s.value.name == "ptr.make_tensor"]
    row, col = view.args[2].elements
    assert row.value == 64
    assert col.value == 1


@pytest.mark.parametrize("tile_offsets", [False, True])
def test_acc_nz_store_rejects_partial_rows_across_fractals(tile_offsets):
    @pl.jit(arch="3510", auto_mutex=False)
    def store(x: pl.Tensor[[64, 64], pl.DT_FP32, pl.NZ]):
        with pl.section_cube():
            tile = pl.make_tile(pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                                            layout=pl.NZ, fractal=1024), addr=0)
            if tile_offsets:
                pl.store_tile(x, tile, [0, 0])
            else:
                pl.store(x, tile, [0, 0])

    with pytest.raises(InvalidFormat, match="partial-M store"):
        capture_codegen_targets(store, normalize_arch("3510"), "")


@pytest.mark.parametrize("use_fill", [False, True])
@pytest.mark.parametrize("selection", ["index", "branch", "unpack", "loop", "rebuild", "single", "alias"])
def test_selected_tensor_retains_common_static_bounds(use_fill, selection):
    branch = selection in ("branch", "unpack")
    loop = selection in ("loop", "rebuild")

    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[4], pl.DT_INT32], b: pl.Tensor[[4], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            pair = (a, b)
            if branch:
                if n > 0:
                    pair = (b, a)
            if selection == "unpack":
                selected, _ = pair
            else:
                selected = pair[n % 2]
            if selection == "single":
                if n > 0:
                    selected = a
                else:
                    return
            if selection == "alias":
                extent = selected.shape[0]
                selected = pl.make_tensor(selected, [extent])
            if loop:
                for i in pl.range(n):
                    if use_fill:
                        pl.init_output(selected, size=5, value=0)
                    else:
                        selected[4] = 7
                    if selection == "rebuild":
                        selected = pl.make_tensor(selected, selected.shape, selected.stride)
                    else:
                        selected = a
            elif use_fill:
                pl.init_output(selected, size=5, value=0)
            else:
                selected[4] = 7

    with pytest.raises(InvalidShape if use_fill else OutOfRange):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("in_body", [False, True])
def test_while_tensor_distinguishes_carried_and_break_values(in_body):
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[4], pl.DT_INT32], b: pl.Tensor[[8], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            v = a if in_body else b
            while True:
                if n > 0:
                    v = b if in_body else a
                    break
                if in_body:
                    v[4] = 7
                n = n + 1
            if not in_body:
                v[4] = 7

    with pytest.raises(OutOfRange, match="dimension size 4"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("difference", ["shape", "stride", "dynamic_shape", "dynamic_stride"])
def test_dynamic_tuple_index_requires_equal_tensor_types(difference):
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[4], pl.DT_INT32], b: pl.Tensor[[8], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            if difference == "shape":
                other = b
            elif difference == "stride":
                other = pl.make_tensor(b, [4], [2])
            elif difference == "dynamic_shape":
                other = pl.make_tensor(b, [n])
            else:
                other = pl.make_tensor(b, [4], [n])
            selected = (a, other)[n % 2]
            selected[0] = 7

    with pytest.raises(InvalidType, match="same type"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_branch_cannot_use_tensor_with_inconsistent_stride():
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[4], pl.DT_INT32], b: pl.Tensor[[8], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            selected = a
            if n > 0:
                selected = pl.make_tensor(b, [4], [2])
            selected[0] = 7

    # As for Tile, a branch type mismatch leaves the result undefined until use.
    with pytest.raises(NameNotFound, match="potentially undefined variable 'selected'"):
        parse_target_program(kernel, ir.SectionKind.Vector)


def test_loop_carried_tensor_requires_equal_shapes():
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[4], pl.DT_INT32], b: pl.Tensor[[8], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            selected = a
            for i in pl.range(n):
                selected[3] = 7
                selected = b

    with pytest.raises(InvalidVal, match="Inconsistent types in control flow"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("operation, error", [("index", OutOfRange), ("fill", InvalidShape), ("dump", InvalidVal)])
def test_static_tensor_metadata_is_checked_in_offsets(operation, error):
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(x: pl.Tensor[[4], pl.DT_INT32]):
        with pl.section_vector():
            if operation == "index":
                x[x.shape[0]] = 7
            elif operation == "fill":
                pl.init_output(x, size=1, offset=x.shape[0], value=0)
            else:
                pl.dump_data(x, offsets=[x.shape[0]], shapes=[1])

    with pytest.raises(error):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("in_loop", [False, True])
def test_dump_checks_static_window_before_reading_runtime_metadata(in_loop):
    @pl.jit(arch="3510", auto_mutex=False)
    def dump(x: pl.Tensor[[4], pl.DT_INT32], n: pl.DT_INT64):
        with pl.section_vector():
            if in_loop:
                view = x
                for i in pl.range(n):
                    pl.dump_data(view, offsets=[5], shapes=[1])
                    view = x
            else:
                pl.dump_data(x, offsets=[5], shapes=[1])

    with pytest.raises(InvalidVal, match="offset at axis 0"):
        parse_target_program(dump, ir.SectionKind.Vector)


@pytest.mark.parametrize("explicit_extent", [False, True])
def test_conv_weight_requires_static_filter_dimensions(explicit_extent):
    @pl.jit(arch="3510", auto_mutex=False)
    def load(w: pl.Tensor[[16, 16, pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(pl.TileType(shape=[9, 1, 16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                                            layout=pl.Layout.FRACTAL_Z), addr=0)
            if explicit_extent:
                pl.load_extent(tile, w, [0, 0, 0, 0], extent=[16, 16, 3, 3])
            else:
                pl.load(tile, w, [0, 0, 0, 0])

    program = parse_target_program(load, ir.SectionKind.Cube).program
    with pytest.raises(InvalidShape, match="requires compile-time constant filter dims"):
        _codegen_target_cce(program, normalize_arch("3510"), "", ir.SectionKind.Cube)


@pytest.mark.parametrize("ellipsis", [False, True])
def test_dynamic_axis_does_not_satisfy_static_helper_annotation(ellipsis):
    def static_helper(x: pl.Tensor[[pl.STATIC], pl.DT_INT32]):
        x[0] = 1

    def tail_helper(x: pl.Tensor[[...], pl.DT_INT32]):
        x[0] = 1

    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(a: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32]):
        with pl.section_vector():
            if ellipsis:
                tail_helper(a)
            else:
                static_helper(a)

    with pytest.raises(InvalidShape, match="requires a constant caller dimension"):
        parse_target_program(kernel, ir.SectionKind.Vector)
