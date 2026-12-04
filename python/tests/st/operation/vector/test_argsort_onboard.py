#!/usr/bin/env python3
# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------
"""System tests for ArgSort migrated from the C++ vector ST."""

import os

import pytest
import torch
from vector_test_utils import assert_outputs, make_inputs, make_outputs
from vector_testcase.argsort_onboard_test_case import ARGSORT_ONBOARD_TESTS, ArgsortOnboardConfig
from vector_testcase.vector_test_case import TORCH_DTYPES

import pypto


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def argsort_onboard_1d_1input_1d_output_kernel(
    input0: pypto.Tensor(), output0: pypto.Tensor(), config: ArgsortOnboardConfig
):
    pypto.set_vec_tile_shapes(*config.tile_shape)
    for index_0 in pypto.loop(config.loop_ranges[0]):
        offsets = [index_0 * config.execution_view_shape[0]]
        input0_offset = [0 if config.input_shapes[0][axis] == 1 else offsets[axis] for axis in range(1)]
        input0_view = pypto.view(input0, config.input_view_shapes[0], input0_offset)
        result = pypto.argsort(input0_view, config.dims[0], config.descending[0])
        output_offset = [
            0 if config.output_offset_map[axis] < 0 else offsets[config.output_offset_map[axis]] for axis in range(1)
        ]
        pypto.assemble(result, output_offset, output0)


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def argsort_onboard_2d_1input_2d_output_kernel(
    input0: pypto.Tensor(), output0: pypto.Tensor(), config: ArgsortOnboardConfig
):
    pypto.set_vec_tile_shapes(*config.tile_shape)
    for index_0 in pypto.loop(config.loop_ranges[0]):
        for index_1 in pypto.loop(config.loop_ranges[1]):
            offsets = [index_0 * config.execution_view_shape[0], index_1 * config.execution_view_shape[1]]
            input0_offset = [0 if config.input_shapes[0][axis] == 1 else offsets[axis] for axis in range(2)]
            input0_view = pypto.view(input0, config.input_view_shapes[0], input0_offset)
            result = pypto.argsort(input0_view, config.dims[0], config.descending[0])
            output_offset = [
                0 if config.output_offset_map[axis] < 0 else offsets[config.output_offset_map[axis]]
                for axis in range(2)
            ]
            pypto.assemble(result, output_offset, output0)


KERNELS = {
    (1, 1, 1, 1): argsort_onboard_1d_1input_1d_output_kernel,
    (2, 1, 1, 2): argsort_onboard_2d_1input_2d_output_kernel,
}


def run_argsort_onboard_test(case: dict):
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    config = ArgsortOnboardConfig.from_test_case(case)
    inputs_cpu = make_inputs(config)
    expected = [
        torch.argsort(inputs_cpu[0], dim=config.dims[0], descending=config.descending[0]).to(
            TORCH_DTYPES[config.output_tensors[0].dtype]
        )
    ]
    inputs = [tensor.to(f"npu:{device_id}") for tensor in inputs_cpu]
    outputs = make_outputs(config, f"npu:{device_id}")
    KERNELS[(len(config.execution_view_shape), len(inputs), len(outputs), len(config.output_shapes[0]))](
        *inputs, *outputs, config
    )
    assert_outputs(outputs, expected)


@pytest.mark.parametrize("case", ARGSORT_ONBOARD_TESTS, ids=[case["case_name"] for case in ARGSORT_ONBOARD_TESTS])
def test_argsort_onboard(case: dict):
    run_argsort_onboard_test(case)
