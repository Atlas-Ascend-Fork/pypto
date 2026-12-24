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
"""CCE code generation for per-access tensor layout (the ``order`` kwarg).

``order`` picks which tensor axes an access walks and whether it walks them transposed, but
only the layout and dtype determine the transfer type. Each access binds the current
tensor's address, window and strides to its shared descriptor.

These read the generated C++ directly, so they need no device and no bisheng. The same
kernels are run for real in
tests/st/pypto_pro/frontend/datacopy/test_load_order_variants.py.
"""

import re

from pypto_pro._errors import InvalidShape
import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets

DIM = 16
TILE = 64


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def _global_tensor_decls(source: str) -> list[str]:
    return re.findall(r"using \w+Type = pto::GlobalTensor<half, [^;]*;", source)


def _tload_sources(source: str) -> list[str]:
    """The GlobalTensor instance each TLOAD reads through, in program order."""
    return re.findall(r"TLOAD\([^,]+,\s*([^)]+)\);", source)


@pl.jit
def _mixed_row_axis_kernel(
    x: pl.Tensor[[DIM, DIM, DIM, DIM], pl.DT_FP16],
    inner: pl.Tensor[[DIM, DIM, DIM, DIM], pl.DT_FP16],
    middle: pl.Tensor[[DIM, DIM, DIM, DIM], pl.DT_FP16],
):
    tile_type = pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    inner_group = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    middle_group = pl.make_tile_group(type=tile_type, addrs=0x1000, mutex_ids=[1])
    with pl.section_vector():
        inner_tile = inner_group.current()
        middle_tile = middle_group.current()
        pl.load(inner_tile, x, [0, 0, 0, 0], order=[2, 3])
        pl.load(middle_tile, x, [0, 0, 0, 0], order=[1, 3])
        pl.store(inner, inner_tile, [0, 0, 0, 0], order=[2, 3])
        pl.store(middle, middle_tile, [0, 0, 0, 0], order=[2, 3])


@pl.jit
def _single_order_kernel(
    x: pl.Tensor[[DIM, DIM, DIM, DIM], pl.DT_FP16],
    out: pl.Tensor[[DIM, DIM, DIM, DIM], pl.DT_FP16],
):
    tile_type = pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    group = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        tile = group.current()
        pl.load(tile, x, [0, 0, 0, 0], order=[2, 3])
        pl.load(tile, x, [0, 0, 0, 0], order=[2, 3])
        pl.store(out, tile, [0, 0, 0, 0], order=[2, 3])


@pl.jit
def _transposed_only_kernel(x: pl.Tensor[[TILE, TILE], pl.DT_FP16], out: pl.Tensor[[TILE, TILE], pl.DT_FP32]):
    l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0x00000, mutex_ids=[0])
    left = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
        addrs=0x0000, mutex_ids=[1])
    right = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right),
        addrs=0x0000, mutex_ids=[2])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0x0000, mutex_ids=[3])
    with pl.section_cube():
        tile = l1.current()
        pl.load(tile, x, [0, 0], order=[1, 0])
        pl.move(left.current(), tile)
        pl.move(right.current(), tile)
        pl.matmul(acc.current(), left.current(), right.current())
        pl.store(out, acc.current(), [0, 0])


def test_two_row_axes_share_one_declaration(assert_golden):
    source = _compile_to_cce(_mixed_row_axis_kernel)
    assert_golden(source, "cce", case="mixed_row_axis_kernel")
    assert len(_global_tensor_decls(source)) == 1


def test_each_load_walks_the_axes_its_own_order_names(assert_golden):
    source = _compile_to_cce(_mixed_row_axis_kernel)
    assert_golden(source, "cce", case="mixed_row_axis_kernel")
    inner_src, middle_src = _tload_sources(source)
    assert inner_src == middle_src
    first, second, stores = source.split("TLOAD(")
    assert f"{inner_src}.SetStride<3, 4>(x_0.GetStride(2), x_0.GetStride(3))" in first
    assert f"{middle_src}.SetStride<3, 4>(x_0.GetStride(1), x_0.GetStride(3))" in second
    assert stores.count(f"{inner_src}.SetStride<") == 2


def test_row_major_and_transposed_do_not_share_a_declaration(assert_golden):
    """A transposed load must not drag the row-major one into Layout::DN with it."""
    source = _compile_to_cce(_transposed_only_kernel)
    assert_golden(source, "cce", case="transposed_only_kernel")
    decls = _global_tensor_decls(source)

    assert len(decls) == 1, f"one layout must stay one declaration, got {decls}"
    assert "Layout::DN" in decls[0]
    assert "Layout::ND>;" in source


def test_repeating_one_order_reuses_its_declaration(assert_golden):
    """Only a *differing* layout adds a declaration; the same order twice does not."""
    source = _compile_to_cce(_single_order_kernel)
    assert_golden(source, "cce", case="single_order_kernel")
    decls = _global_tensor_decls(source)

    assert len(decls) == 1, f"one layout must stay one declaration, got {decls}"
    assert "Layout::ND" in decls[0]
    assert len(set(_tload_sources(source))) == 1


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("order", [[0], [1]])
def test_single_axis_order_is_rejected(dynamic, order):
    """Explicit singleton orders fail during parsing for static and dynamic tensors."""
    width = pl.DYNAMIC if dynamic else 96

    @pl.jit
    def kernel(x: pl.Tensor[[2, 3, width], pl.DT_BF16]):
        group = pl.make_tile_group(
            type=pl.TileType(shape=[1, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
            addrs=0, mutex_ids=[0])
        with pl.section_vector():
            pl.load(group.current(), x, [1, 1, 16], order=order)

    with pytest.raises(InvalidShape, match="order must name 2 axes.*omit order"):
        _compile_to_cce(kernel)
