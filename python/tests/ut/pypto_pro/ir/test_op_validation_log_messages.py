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
"""Operator argument validation logs must name the actual offending value."""

import re

from pypto_pro._errors import InvalidArgument, InvalidShape
from pypto_pro.ir.op.memory_ops import _ir_fillpad
from pypto_pro.ir.op.tile_ops import make_mutex_tile_expr
import pypto_pro.language as pl
import pytest

from pypto.pypto_impl import ir

SPAN = ir.Span("test_op_validation_log_messages.py", 1, 1)
ARGUMENT_COUNT_OPS = [
    "block.make_mutex_tile",
    "block.ssbuf_store",
    "block.ssbuf_load",
    "block.row_sum",
    "block.row_max",
    "block.row_min",
    "block.col_max",
    "block.col_sum",
    "block.col_min",
    "block.row_prod",
    "block.col_prod",
]
AXIS_OPS = [
    ("simt.thread_block.group_index", "simt.group.this_thread_block", 3),
    ("simt.thread_block.thread_index", "simt.group.this_thread_block", 3),
    ("simt.thread_block.group_dim", "simt.group.this_thread_block", -1),
    ("simt.grid_group.group_dim", "simt.group.this_grid", 3),
    ("simt.grid_group.block_index", "simt.group.this_grid", 3),
]


def _const(value, dtype=ir.DataType.INT64):
    return ir.ConstInt(value, dtype, SPAN)


def _int32(value):
    return _const(value, ir.DataType.INT32)


def _tile(shape, memory=ir.MemorySpace.Vec, pad=None, layout=None):
    return make_mutex_tile_expr(shape, ir.DataType.FP32, memory, addr=0, pad=pad, layout=layout)


def _group(op_name):
    return ir.create_op_call(op_name, [], {}, SPAN)


def _expect(exc_type, expected):
    return pytest.raises(exc_type, match=re.escape(expected))


@pytest.mark.parametrize("op_name", ARGUMENT_COUNT_OPS)
def test_argument_count_log_reports_actual_count(op_name):
    with _expect(RuntimeError, ", but got 0"):
        ir.create_op_call(op_name, [], {}, SPAN)


def test_make_mutex_tile_log_reports_actual_rank():
    with _expect(RuntimeError, "only supports rank-2 shape, but got rank 3"):
        make_mutex_tile_expr([2, 2, 2], ir.DataType.FP32, ir.MemorySpace.Vec, addr=0, size=64, mutex_ids=[1])


def test_tile_mutex_id_log_distinguishes_tile_without_mutex_binding():
    plain = ir.Var("tile", ir.TileType([2, 8], ir.DataType.FP32), SPAN)
    with _expect(ValueError, "requires a tile with a mutex binding, but got "):
        ir.create_op_call("block.tile_mutex_id", [plain, _const(0)], {}, SPAN)


def test_tile_mutex_id_log_reports_actual_index_and_count():
    tile = make_mutex_tile_expr([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec, addr=0, mutex_ids=[1, 2])
    with _expect(ValueError, "outside the tile's mutex binding, got index 2, mutex count 2"):
        ir.create_op_call("block.tile_mutex_id", [tile, _const(2)], {}, SPAN)


def test_fillpad_log_reports_actual_pad():
    with _expect(InvalidArgument, "must not be TilePad.null, but got 0"):
        _ir_fillpad(None, _tile([2, 8], pad=pl.TilePad.null), _tile([2, 8], pad=pl.TilePad.zero), span=SPAN)


def test_fillpad_log_reports_actual_mat_layouts():
    out = _tile([2, 64], memory=ir.MemorySpace.Mat)
    src = _tile([2, 64], memory=ir.MemorySpace.Mat)
    expected = (
        f"must use NZ layout, but got conv_layout=-1, blayout={int(ir.TileLayout.row_major.value)}, "
        f"slayout={int(ir.TileLayout.none_box.value)}"
    )
    with _expect(InvalidArgument, expected):
        _ir_fillpad(None, out, src, span=SPAN)


def test_fillpad_log_reports_actual_mat_pad():
    out = _tile([2, 64], memory=ir.MemorySpace.Mat, pad=ir.TilePad.max.value, layout=pl.Layout.NZ)
    src = _tile([2, 64], memory=ir.MemorySpace.Mat, pad=ir.TilePad.max.value, layout=pl.Layout.NZ)
    with _expect(InvalidArgument, "for a Mat tile, but got 2"):
        _ir_fillpad(None, out, src, span=SPAN)


def test_fillpad_logs_report_actual_rows_and_cols():
    out = _tile([2, 4], pad=1)
    src = _tile([2, 8], pad=1)
    with _expect(InvalidShape, "rows/cols must match, but got out=(2, 4), src=(2, 8)"):
        _ir_fillpad(None, out, src, span=SPAN)
    with _expect(InvalidShape, "must be >= src tile rows/cols, but got out=(2, 4), src=(2, 8)"):
        _ir_fillpad(None, out, src, mode=pl.FillPadMode.EXPAND, span=SPAN)


def test_window_get_log_reports_valid_field_range():
    window_struct = ir.StructType("Window", [], SPAN, True)
    window = ir.Var("window", ir.PtrType(window_struct, ir.MemorySpace.DDR), SPAN)
    with _expect(RuntimeError, "valid scalar field index range is [0, 1]"):
        ir.create_op_call("dist.window_get", [window, _const(2)], {}, SPAN)


def test_coordinate_count_log_reports_actual_count():
    tensor = ir.Var("tensor", ir.TensorType([4, 8], ir.DataType.FP32), SPAN)
    coordinates = ir.MakeTuple([_const(0), _const(1), _const(2)], SPAN)
    with _expect(RuntimeError, "getval coordinate count must match container rank 2, but got 3"):
        ir.create_op_call("block.getval", [tensor, coordinates], {}, SPAN)


def _channel_args(op_name):
    ptr = ir.Var("dst", ir.PtrType(ir.DataType.FP32), SPAN)
    tensor = ir.Var("tensor", ir.TensorType([64], ir.DataType.FP32), SPAN)
    struct_name = "BufferChannel" if op_name.startswith("buffer_channel.") else "Channel"
    struct_type = ir.StructType(struct_name, [], SPAN, True)
    channel = ir.Var("ch", ir.PtrType(struct_type, ir.MemorySpace.Local), SPAN)
    return [channel, ptr, _const(64), tensor]


@pytest.mark.parametrize(
    ("op_name", "kwargs"),
    [
        ("channel.write", {"submit": True, "option": -1}),
        ("buffer_channel.read", {"option": -1}),
        ("channel.write_reduce", {"reduce_op": 10, "option": -1}),
    ],
)
def test_option_log_reports_non_negative_requirement(op_name, kwargs):
    expected = f"{op_name} option sets unsupported WQE flag bits, got -1"
    expected += ", valid bits are within mask 0x2F and option must be non-negative"
    with _expect(RuntimeError, expected):
        ir.create_op_call(op_name, _channel_args(op_name), kwargs, SPAN)


@pytest.mark.parametrize(("op_name", "group_op", "axis"), AXIS_OPS)
def test_coordinate_axis_log_reports_actual_axis(op_name, group_op, axis):
    with _expect(RuntimeError, f"Invalid coordinate axis, got axis={axis}, expected range [0, 3)"):
        ir.create_op_call(op_name, [_group(group_op)], {"axis": axis}, SPAN)


@pytest.mark.parametrize(
    ("op_name", "control", "expected"),
    [
        ("simt.warp_shfl", 0, "simt.warp_shfl width must be one of 1, 2, 4, 8, 16, or 32, got 3"),
        ("simt.warp_shfl", 32, "simt.warp_shfl src_lane must be in [0, 31], got 32"),
        ("simt.warp_shfl_up", 32, "simt.warp_shfl_up delta must be in [0, 31], got 32"),
        ("simt.warp_shfl_xor", 32, "simt.warp_shfl_xor lane_mask must be in [0, 31], got 32"),
        ("simt.warp_shfl_xor", 1, "simt.warp_shfl_xor lane_mask must be less than width, got lane_mask=1, width=1"),
    ],
)
def test_warp_shuffle_logs_report_actual_values(op_name, control, expected):
    control_dtype = ir.DataType.UINT32 if op_name == "simt.warp_shfl_up" else ir.DataType.INT32
    width = 3 if control == 0 else 1
    with _expect(RuntimeError, expected):
        ir.create_op_call(op_name, [_int32(1), _const(control, control_dtype), _int32(width)], {}, SPAN)


def test_launch_log_reports_actual_max_threads():
    kwargs = {"callee": "kernel", "max_threads": 0}
    with _expect(RuntimeError, "simt.launch max_threads must be in [1, 2048], got max_threads=0"):
        ir.create_op_call("simt.launch", [_const(1)] * 3, kwargs, SPAN)


def test_tiled_partition_log_reports_actual_size():
    parent = _group("simt.group.this_thread_block")
    with _expect(RuntimeError, "tiled_partition size must be a power of two in [1, 32], got size=3"):
        ir.create_op_call("simt.group.tiled_partition", [parent, _int32(3)], {}, SPAN)


@pytest.mark.parametrize(
    ("op_name", "kwargs", "expected"),
    [
        ("block.make_mutex_tile", {"dtype": 1}, "expects a DataType or dtype string, but got incompatible type long"),
        ("block.make_mutex_tile", {"pad": 1.5}, "expects int64, but got incompatible type double"),
        (
            "block.make_mutex_tile",
            {"target_memory": 1},
            "expects a MemorySpace or memory-space string, but got incompatible type long",
        ),
        ("block.load", {"tile_dims": 1.5}, "expects std::vector<int64_t>, but got incompatible type double"),
        (
            "struct.create",
            {"name": "s", "fields": 1.5},
            "expects std::vector<std::string>, but got incompatible type double",
        ),
        ("block.getval", {"preserve_dtype": 1.5}, "has incompatible type, expected bool, but got double"),
    ],
)
def test_kwarg_type_log_reports_actual_type(op_name, kwargs, expected):
    with _expect(RuntimeError, expected):
        ir.create_op_call(op_name, [], kwargs, SPAN)
