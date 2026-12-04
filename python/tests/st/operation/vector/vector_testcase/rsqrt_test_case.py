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
"""Testcase configuration for Rsqrt vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class RsqrtConfig(VectorConfig):
    OPERATION = 'Rsqrt'


RSQRT_TESTS = [
    {
        'case_index': 0,
        'case_name': 'Rsqrt_test_0',
        'operation': 'Rsqrt',
        'input_tensors': [
            {'name': 'input0', 'shape': (16, 32), 'dtype': 'fp16', 'data_range': {'min': 0, 'max': 1}, 'format': 'ND'}
        ],
        'output_tensors': [{'name': 'output0', 'shape': (16, 32), 'dtype': 'fp16', 'format': 'ND'}],
        'view_shape': (16, 32),
        'tile_shape': (16, 32),
        'params': {},
        'source_case_index': 0,
    },
    {
        'case_index': 2,
        'case_name': 'Rsqrt_test_2',
        'operation': 'Rsqrt',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (1024, 2048),
                'dtype': 'fp32',
                'data_range': {'min': 0, 'max': 1},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (1024, 2048), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (128, 128),
        'tile_shape': (32, 32),
        'params': {},
        'source_case_index': 2,
    },
    {
        'case_index': 3,
        'case_name': 'Rsqrt_test_3',
        'operation': 'Rsqrt',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (1024, 128, 64),
                'dtype': 'fp32',
                'data_range': {'min': 0, 'max': 1},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (1024, 128, 64), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (64, 64, 64),
        'tile_shape': (16, 16, 32),
        'params': {},
        'source_case_index': 3,
    },
]
