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
"""Testcase configuration for Remainder vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class RemainderOnboardConfig(VectorConfig):
    OPERATION = 'Remainder'


REMAINDER_ONBOARD_TESTS = [
    {
        'case_index': 3,
        'case_name': 'Remainder_2D_2',
        'operation': 'Remainder',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (32, 32),
                'dtype': 'bf16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 1, 'max': 100},
            },
            {
                'name': 'input1',
                'shape': (32, 32),
                'dtype': 'bf16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -100, 'max': -1},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (32, 32), 'dtype': 'bf16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (16, 16),
        'tile_shape': (3, 16),
        'params': {},
        'source_case_index': 3,
    },
    {
        'case_index': 12,
        'case_name': 'Remainder_2D_11',
        'operation': 'Remainder',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (1, 10),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -100, 'max': -1},
            },
            {
                'name': 'input1',
                'shape': (10, 1),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 1, 'max': 100},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (10, 10), 'dtype': 'int32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (8, 16),
        'tile_shape': (8, 16),
        'params': {},
        'source_case_index': 12,
    },
]
