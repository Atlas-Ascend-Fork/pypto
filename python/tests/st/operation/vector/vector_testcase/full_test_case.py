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
"""Testcase configuration for Full vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class FullConfig(VectorConfig):
    OPERATION = 'Full'


FULL_TESTS = [
    {
        'case_index': 0,
        'case_name': 'Full_test_0',
        'operation': 'Full',
        'input_tensors': [
            {'name': 'input0', 'shape': (3072, 1), 'dtype': 'fp32', 'data_range': {'min': -1, 'max': 1}, 'format': 'ND'}
        ],
        'output_tensors': [{'name': 'output0', 'shape': (3072, 1), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (128, 1),
        'tile_shape': (32, 32),
        'params': {'scalar': 1e-05, 'scalar_type': 'fp32'},
        'source_case_index': 0,
    },
    {
        'case_index': 5,
        'case_name': 'Full_test_5',
        'operation': 'Full',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (6144, 64, 64),
                'dtype': 'fp32',
                'data_range': {'min': -100, 'max': 100},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (6144, 64, 64), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (64, 64, 64),
        'tile_shape': (32, 32, 32),
        'params': {'scalar': 2.0, 'scalar_type': 'fp32'},
        'source_case_index': 5,
    },
    {
        'case_index': 9,
        'case_name': 'Full_test_9',
        'operation': 'Full',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (48, 64, 128, 32),
                'dtype': 'fp32',
                'data_range': {'min': -100, 'max': 100},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (48, 64, 128, 32), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (48, 64, 32, 16),
        'tile_shape': (16, 16, 16, 8),
        'params': {'scalar': 2.0, 'scalar_type': 'fp32'},
        'source_case_index': 9,
    },
]
