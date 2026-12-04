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
"""Testcase configuration for Divs vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class DivsOnboardConfig(VectorConfig):
    OPERATION = 'Divs'


DIVS_ONBOARD_TESTS = [
    {
        'case_index': 0,
        'case_name': 'Divs_test_1',
        'operation': 'Divs',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (64, 128),
                'dtype': 'fp32',
                'data_range': {'min': -10, 'max': 10},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (64, 128), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (7, 43),
        'tile_shape': (192, 120),
        'params': {'scalar': 1.5, 'scalar_type': 'fp32'},
        'source_case_index': 0,
    },
    {
        'case_index': 1,
        'case_name': 'Divs_test_2',
        'operation': 'Divs',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (16, 128, 64),
                'dtype': 'fp32',
                'data_range': {'min': -10, 'max': 10},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (16, 128, 64), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (3, 4, 8),
        'tile_shape': (5, 142, 8),
        'params': {'scalar': 10.0, 'scalar_type': 'fp32'},
        'source_case_index': 1,
    },
    {
        'case_index': 2,
        'case_name': 'Divs_test_3',
        'operation': 'Divs',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (64, 1024, 16, 128),
                'dtype': 'fp32',
                'data_range': {'min': -100, 'max': 100},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (64, 1024, 16, 128), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (25, 477, 6, 7),
        'tile_shape': (16, 1, 169, 8),
        'params': {'scalar': 0.125, 'scalar_type': 'fp32'},
        'source_case_index': 2,
    },
]
