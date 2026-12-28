# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check move batching and fallback in the same kernels used for device comparisons."""

from pypto_pro import ir
from pypto_pro._errors import InvalidOperation
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from st.pypto_pro.frontend.datacopy import test_move_many_onboard as cases

TILE = cases.TILE


def _ir_ops(kernel, assert_golden):
    program = parse_target_program(kernel, ir.SectionKind.Cube).program
    function = program.get_function(kernel.__name__)
    assert_golden(function)
    text = str(function)
    return [line.strip() for line in text.splitlines() if "block.move" in line]


def _merged(ops):
    return [op for op in ops if "block.move_many" in op]


def test_move_many_l0a_static_diagonal(assert_golden):
    ops = _ir_ops(cases._k_l0a_diagonal, assert_golden)
    merged = _merged(ops)
    assert len(merged) == 1 and "count=4" in merged[0] and "m_step=1" in merged[0]


def test_move_many_l0b_zn_merge(assert_golden):
    merged = _merged(_ir_ops(cases._k_l0b_zn, assert_golden))
    assert len(merged) == 1 and "count=4" in merged[0]


def test_move_many_dynamic_rotation_loop(assert_golden):
    merged = _merged(_ir_ops(cases._k_dynamic_rotation, assert_golden))
    assert len(merged) == 1 and "count=4" in merged[0]


def test_move_many_runtime_valid_shape_fallback(assert_golden):
    merged = _merged(_ir_ops(cases._k_runtime_valid_fallback, assert_golden))
    # Two touched tiles split the run: pair 0 alone, pairs 1..3 merged.
    assert len(merged) == 1 and "count=3" in merged[0]


def test_move_many_static_tail_valid_shape(assert_golden):
    merged = _merged(_ir_ops(cases._k_tail_valid_shape, assert_golden))
    assert len(merged) == 1 and "count=2" in merged[0] and "m_step=2" in merged[0]


def test_move_many_l0b_transpose_fallback(assert_golden):
    ops = _ir_ops(cases._k_l0b_transpose_fallback, assert_golden)
    assert not _merged(ops)
    assert sum("block.move(" in op for op in ops) == 6


def test_move_many_mixed_bases_split(assert_golden):
    merged = _merged(_ir_ops(cases._k_mixed_bases, assert_golden))
    assert len(merged) == 2 and all("count=2" in op for op in merged)


def test_move_many_cross_side_mixed(assert_golden):
    merged = _merged(_ir_ops(cases._k_cross_side, assert_golden))
    assert len(merged) == 1 and "count=2" in merged[0]


def test_move_many_runtime_offset_falls_back(assert_golden):
    ops = _ir_ops(cases._k_runtime_offset, assert_golden)
    assert not _merged(ops)
    assert sum("tuple(%row_0" in op for op in ops) == 1


def test_move_many_multifractal(assert_golden):
    merged = _merged(_ir_ops(cases._k_multifractal, assert_golden))
    assert len(merged) == 1 and "count=2" in merged[0] and "m_step=2" in merged[0]


@pytest.mark.parametrize("case", cases._DTYPE_CASES, ids=[case[0] for case in cases._DTYPE_CASES])
def test_move_many_dtype_matrix(case, assert_golden):
    kernel = case[1]
    merged = _merged(_ir_ops(kernel, assert_golden))
    assert len(merged) == 1 and "count=4" in merged[0]


def test_move_many_dtype_fp32(assert_golden):
    merged = _merged(_ir_ops(cases._k_dtype_fp32, assert_golden))
    assert len(merged) == 1 and "count=4" in merged[0] and "m_step=1" in merged[0]


def test_move_many_auto_pipeline(assert_golden):
    merged = _merged(_ir_ops(cases._k_pipeline, assert_golden))
    assert len(merged) == 1 and "count=4" in merged[0]


def _sliced_matmul_kernel(api):
    @pl.jit(auto_mutex=False)
    def kernel(_e: pl.DT_INT64):
        lt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        rt = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
        ct = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                         layout=pl.NZ, fractal=1024)
        dst = pl.make_tile(ct, addr=0)
        lhs = pl.make_tile(lt, addr=0)
        rhs = pl.make_tile(rt, addr=0)
        if api == "matmul":
            pl.matmul(dst, lhs[0:16, 0:16], rhs)
        elif api == "matmul_acc":
            pl.matmul_acc(dst, dst, lhs[0:16, 0:16], rhs)
        else:
            sat = pl.TileType(shape=[TILE, 2], dtype=pl.DT_FP8E8M0,
                              target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ)
            sbt = pl.TileType(shape=[2, TILE], dtype=pl.DT_FP8E8M0,
                              target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN)
            sa = pl.make_tile(sat, addr=0)
            sb = pl.make_tile(sbt, addr=0)
            if api == "matmul_mx":
                pl.matmul_mx(dst, lhs[0:16, 0:16], rhs, scale_a=sa, scale_b=sb)
            else:
                pl.matmul_mx_acc(dst, dst, lhs[0:16, 0:16], rhs, scale_a=sa, scale_b=sb)
    return kernel


@pytest.mark.parametrize("api", ["matmul", "matmul_acc", "matmul_mx", "matmul_mx_acc"])
def test_matmul_family_rejects_sliced_l0_operands(api):
    kernel = _sliced_matmul_kernel(api)
    with pytest.raises(InvalidOperation, match="sub-view of an L0A/L0B tile"):
        parse_target_program(kernel, ir.SectionKind.Cube)
