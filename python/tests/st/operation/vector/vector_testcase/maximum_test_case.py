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
"""Testcase configuration for Maximum vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class MaximumConfig(VectorConfig):
    OPERATION = 'Maximum'


MAXIMUM_TESTS = [
    {
        'case_index': 12,
        'case_name': 'Maximum_test_13',
        'operation': 'Maximum',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (32, 128, 1, 1),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10, 'max': 10},
            },
            {
                'name': 'input1',
                'shape': (1, 128, 1, 1),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10, 'max': 10},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (32, 128, 1, 1), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (1, 49, 2, 2),
        'tile_shape': (31, 2, 3, 40),
        'params': {'scalar': None, 'scalar_type': None},
        'source_case_index': 12,
    },
    {
        'case_index': 19,
        'case_name': 'MaxS_test_4',
        'operation': 'Maximum',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (32, 128, 64),
                'dtype': 'fp16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -100, 'max': 100},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (32, 128, 64), 'dtype': 'fp16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (16, 16, 16),
        'tile_shape': (8, 8, 8),
        'params': {'scalar': 50.000195313, 'scalar_type': 'fp16'},
        'source_case_index': 19,
    },
]
