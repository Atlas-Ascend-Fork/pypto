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
"""CCE code-generation tests for pointer and tensor re-view APIs."""

from pypto_pro import ir
import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


@pl.jit
def _make_ptr_cce_kernel(p: pl.Ptr[pl.DT_UINT8], out: pl.Tensor[[64, 128], pl.DT_FP16]):
    fp16_ptr = pl.make_ptr(p, dtype=pl.DT_FP16)
    ws = pl.make_tensor(fp16_ptr, [64, 128], [128, 1])
    tile = pl.make_tile(
        pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0,
    )
    with pl.section_vector():
        pl.load(tile, ws, [0, 0])
        pl.store(out, tile, [0, 0])


@pl.jit
def _retensor_cce_kernel(src: pl.Tensor[[64, 128], pl.DT_FP16], out: pl.Tensor[[64, 128], pl.DT_FP16]):
    reshaped = pl.make_tensor(src, [64, 128], [128, 1])
    tile = pl.make_tile(
        pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0,
    )
    with pl.section_vector():
        pl.load(tile, reshaped, [0, 0])
        pl.store(out, tile, [0, 0])


@pl.jit
def _retensor_cce_dtype_kernel(src: pl.Tensor[[64, 128], pl.DT_FP16], out: pl.Tensor[[64, 256], pl.DT_UINT8]):
    as_u8 = pl.make_tensor(src, [64, 256], [256, 1], dtype=pl.DT_UINT8)
    tile = pl.make_tile(
        pl.TileType(shape=[64, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
        addr=0x0,
    )
    with pl.section_vector():
        pl.load(tile, as_u8, [0, 0])
        pl.store(out, tile, [0, 0])


def test_make_ptr_cce_emits_reinterpret_cast():
    cpp = _compile_to_cce(_make_ptr_cce_kernel)
    # Raw uint8 param p reinterpreted as half*.
    assert "((__gm__ half*)(p_0))" in cpp


def test_make_tensor_from_tensor_cce_reuses_source_pointer(assert_codegen):
    cpp = assert_codegen(_retensor_cce_kernel)
    assert "reshaped_0 = pypto::TensorWrapper<half, 2>{src_0.data()" in cpp


def test_make_tensor_from_tensor_cce_dtype_cast(assert_codegen):
    cpp = assert_codegen(_retensor_cce_dtype_kernel)
    # Reinterpreting fp16 -> uint8 emits a cast of the source pointer.
    assert "reinterpret_cast<__gm__ uint8_t*>(src_0.data())" in cpp


@pl.jit
def _tensor_view_cce_kernel(src: pl.Tensor[[64, 128], pl.DT_FP16], out: pl.Tensor[[32, 64], pl.DT_FP16]):
    view = pl.tensor_view(src, [16, 32], [32, 64])
    tile = pl.make_tile(
        pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addr=0x0,
    )
    with pl.section_vector():
        pl.load(tile, view, [0, 0])
        pl.store(out, tile, [0, 0])


def test_tensor_view_cce_rebases_pointer_and_keeps_stride(assert_codegen):
    cpp = assert_codegen(_tensor_view_cce_kernel)
    assert f"src_0.data() + {16 * 128 + 32}" in cpp
    assert ".SetStride<3, 4>(view_0.GetStride(0), view_0.GetStride(1))" in cpp


def test_make_tensor_nz_load(assert_codegen):
    @pl.jit(arch="3510", auto_mutex=False)
    def load_weight(ptr: pl.Ptr[pl.DT_UINT8], rows: pl.DT_INT32):
        with pl.section_cube():
            weight = pl.make_tensor(ptr, [rows, 128], dtype=pl.DT_FP16, layout=pl.NZ)
            tile = pl.make_tile(
                pl.TileType(shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                addr=0,
            )
            pl.load(tile, weight, [16, 32])

    assert_codegen(load_weight, target=ir.SectionKind.Cube)


def test_null_check_reads_the_selected_tensor_pointer():
    @pl.jit
    def kernel(a: pl.Tensor[[16], pl.DT_INT32], b: pl.Tensor[[16], pl.DT_INT32], sel: pl.DT_INT32,
               out: pl.Tensor[[1], pl.DT_INT32]):
        with pl.section_vector():
            selected = a
            if sel > 0:
                selected = b
            if selected is not None:
                out[0] = 1

    cpp = _compile_to_cce(kernel)
    assert "((uint64_t)selected_2.data()) != 0" in cpp


@pytest.mark.parametrize("dtype", [pl.DT_UINT8, pl.DT_BF16])
def test_optional_pointer_null_checks_codegen(dtype):
    @pl.jit
    def kernel(p: pl.Ptr[dtype], out: pl.Tensor[[2], pl.DT_INT32]):
        with pl.section_vector():
            if p is None:
                out[0] = 1
            else:
                out[0] = 0
            if p is not None:
                out[1] = 1
            else:
                out[1] = 0

    cpp = _compile_to_cce(kernel)
    assert "((uint64_t)p_0)" in cpp
    assert "== 0" in cpp
    assert "!= 0" in cpp
    assert "pypto_scalar::Cast" not in cpp


@pl.jit
def _ptr_phi_cce_kernel(p: pl.Ptr[pl.DT_INT32], q: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[1], pl.DT_INT32],
                        sel: pl.DT_INT64):
    with pl.section_vector():
        ref = p  # noqa: F841 - only the merge slot is under test
        if sel > 0:
            ref = q  # noqa: F841
        out[0] = sel


def test_ptr_phi_slot_keeps_gm_address_space():
    cpp = _compile_to_cce(_ptr_phi_cce_kernel)
    # The uninitialized merge slot must keep the GM qualifier, otherwise
    # assigning a __gm__ parameter pointer changes the address space.
    assert "__gm__ int32_t* ref_" in cpp
    assert "\n    int32_t *ref_" not in cpp
