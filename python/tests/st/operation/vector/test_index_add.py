#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""ST for pypto.index_add out-of-place accumulation along a given axis."""

from dataclasses import dataclass
import os

import pytest
import torch
from vector_test_utils import assert_outputs

import pypto


@dataclass(frozen=True)
class IndexAddCase:
    case_name: str
    source_shape: tuple[int, ...]
    index: tuple[int, ...]
    dtype: torch.dtype
    index_dtype: torch.dtype
    axis: int
    alpha: float | int
    tile_shape: tuple[int, ...]


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def index_add_kernel(
    target: pypto.Tensor(), source: pypto.Tensor(), index: pypto.Tensor(), value: pypto.Tensor(), case: IndexAddCase
):
    pypto.set_vec_tile_shapes(*case.tile_shape)
    target[:] = pypto.index_add(source, case.axis, index, value, alpha=case.alpha)


INDEX_ADD_ST_CASES = (
    IndexAddCase(
        case_name="fp32_16x16_axis1_unique",
        source_shape=(16, 16),
        index=tuple(range(8)),
        dtype=torch.float32,
        index_dtype=torch.int32,
        axis=1,
        alpha=0.5,
        tile_shape=(8, 16),
    ),
    IndexAddCase(
        case_name="fp32_4x16x32_axis1_dup",
        source_shape=(4, 16, 32),
        index=tuple(range(16)) + (0, 5, 10, 15, 3, 7, 11, 1),
        dtype=torch.float32,
        index_dtype=torch.int32,
        axis=1,
        alpha=0.25,
        tile_shape=(4, 8, 16),
    ),
)


def run_index_add_case(case: IndexAddCase) -> torch.Tensor:
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    torch.manual_seed(42)

    index = torch.tensor(case.index, dtype=case.index_dtype)
    value_shape = list(case.source_shape)
    value_shape[case.axis % len(case.source_shape)] = len(case.index)
    if case.dtype.is_floating_point:
        source = torch.rand(case.source_shape, dtype=case.dtype) * 10
        value = torch.rand(value_shape, dtype=case.dtype) * 10
        target = torch.rand(case.source_shape, dtype=case.dtype) * 10
    else:
        source = torch.randint(-100, 100, case.source_shape, dtype=case.dtype)
        value = torch.randint(-100, 100, value_shape, dtype=case.dtype)
        target = torch.randint(-100, 100, case.source_shape, dtype=case.dtype)

    expected = torch.index_add(source, case.axis, index.long(), value, alpha=case.alpha)

    target_npu = target.to(f"npu:{device_id}")
    source_npu = source.to(f"npu:{device_id}")
    index_npu = index.to(f"npu:{device_id}")
    value_npu = value.to(f"npu:{device_id}")

    index_add_kernel(target_npu, source_npu, index_npu, value_npu, case)
    source_after = source_npu.cpu()
    assert torch.equal(source_after, source), (
        f"index_add must not modify source, max diff = {(source_after - source).abs().max().item()}"
    )
    index_after = index_npu.cpu()
    assert torch.equal(index_after, index), "index_add must not modify index"
    value_after = value_npu.cpu()
    assert torch.equal(value_after, value), "index_add must not modify value"
    assert_outputs([target_npu], [expected])
    return target_npu.cpu()


@pytest.mark.parametrize("case", INDEX_ADD_ST_CASES, ids=[case.case_name for case in INDEX_ADD_ST_CASES])
def test_index_add(case: IndexAddCase):
    run_index_add_case(case)


if __name__ == "__main__":
    for case in INDEX_ADD_ST_CASES:
        run_index_add_case(case)
        print(f"pypto.index_add {case.case_name} PASSED")
