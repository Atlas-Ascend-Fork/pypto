# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for parser-collected SIMT dynamic UB inference."""

import importlib
from types import SimpleNamespace

import pypto_pro.language as pl
from pypto_pro.runtime.kernel import ParsedTarget, parse_target_program
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import ir

jit = importlib.import_module("pypto_pro.runtime.jit")


@pytest.mark.parametrize(
    "arch", [NpuArch.DAV_3510, NpuArch.DAV_9201],
)
@pytest.mark.parametrize(
    ("requires_simt", "tile_high_water", "expected_dynamic_ub"),
    (
        (False, 216 * 1024 + 32, 0),
        (False, 256 * 1024, 0),
        (True, 0, 0),
        (True, 8 * 1024, 0),
        (True, 8 * 1024 + 1, 32),
        (True, 8 * 1024 + 32, 32),
        (True, 24 * 1024, 16 * 1024),
        (True, 216 * 1024 - 1, 208 * 1024),
        (True, 216 * 1024, 208 * 1024),
    ),
)
def test_dynamic_ub_inference(arch, requires_simt, tile_high_water, expected_dynamic_ub):
    assert jit._infer_dynamic_ub_size(requires_simt, tile_high_water, arch) == expected_dynamic_ub


@pytest.mark.parametrize(
    ("arch", "user_limit_kib", "dynamic_limit_kib"),
    [(NpuArch.DAV_3510, 216, 208), (NpuArch.DAV_9201, 344, 336)],
)
@pytest.mark.parametrize("offset", [-1, 0, 1, 32, 24 * 1024, 40 * 1024])
def test_dynamic_ub_inference_caps_at_target_limit(arch, user_limit_kib, dynamic_limit_kib, offset):
    assert jit._infer_dynamic_ub_size(True, user_limit_kib * 1024 + offset, arch) == dynamic_limit_kib * 1024


def test_parser_collects_vec_high_water_from_tile_group():
    @pl.jit
    def kernel(_src: pl.Tensor[[1, 1], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        _tiles = pl.make_tile_group(type=tile_type, addrs=[2048, 8192], mutex_ids=[0, 1])

    parsed = parse_target_program(kernel, ir.SectionKind.Vector)

    assert parsed.max_vec_tile_end == 8192 + 32
    assert not parsed.requires_simt


def test_parser_marks_only_the_kernel_that_launches_simt():
    @pl.vector_function(mode="simt", max_threads=1)
    def simt_copy(src, out):
        out[0, 0] = src[0, 0]

    @pl.jit
    def simt_kernel(
        src: pl.Tensor[[1, 1], pl.DT_FP32],
        out: pl.Tensor[[1, 1], pl.DT_FP32],
    ):
        with pl.section_vector():
            simt_copy[1](src, out)

    @pl.jit
    def simd_kernel(_src: pl.Tensor[[1, 1], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        _tiles = pl.make_tile_group(type=tile_type, addrs=24 * 1024 - 32, mutex_ids=[0])

    simt_result = parse_target_program(simt_kernel, ir.SectionKind.Vector)
    simd_result = parse_target_program(simd_kernel, ir.SectionKind.Vector)

    assert simt_result.requires_simt
    assert not simd_result.requires_simt
    assert simd_result.max_vec_tile_end == 24 * 1024


@pytest.mark.parametrize(
    ("arch", "cube_high_water", "expected_dynamic_ub"),
    (
        (NpuArch.DAV_3510, 216 * 1024, 208 * 1024),
        (NpuArch.DAV_3510, 256 * 1024, 208 * 1024),
        (NpuArch.DAV_9201, 300 * 1024, 292 * 1024),
        (NpuArch.DAV_9201, 345 * 1024, 336 * 1024),
    ),
)
def test_cube_and_vector_facts_are_aggregated_for_one_kernel(monkeypatch, arch, cube_high_water, expected_dynamic_ub):
    @pl.jit(auto_mutex=False)
    def kernel():
        pass

    def parse_target(_kernel, target, _source, *_args):
        cube = target == ir.SectionKind.Cube
        return ParsedTarget(
            program=ir.Program([], str(target), ir.Span.unknown()), matched=True,
            param_directions={}, max_vec_tile_end=cube_high_water if cube else 8 * 1024, requires_simt=not cube,
            has_tile_function=False,
        )

    monkeypatch.setattr(jit, "parse_target_program", parse_target)
    recorded_dynamic_ub = {}

    def fake_codegen(
        prog,
        arch,
        build_dir,
        target,
        declared_directions=None,
        required_dynamic_ub_size=0,
        debug_line_info=False,
        enable_debug_print=True,
        tiling_mode="local_copy",
    ):
        assert debug_line_info is False
        assert enable_debug_print is True
        assert tiling_mode == "local_copy"
        recorded_dynamic_ub[target] = required_dynamic_ub_size
        return SimpleNamespace(sanitizer=False)

    monkeypatch.setattr(jit, "_codegen_target_cce", fake_codegen)

    capture_codegen_targets(kernel, arch, "unused")

    assert recorded_dynamic_ub == {
        ir.SectionKind.Cube: expected_dynamic_ub,
        ir.SectionKind.Vector: expected_dynamic_ub,
    }
