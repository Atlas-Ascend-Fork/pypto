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
"""Testcase configuration for Erfc vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class ErfcOnboardConfig(VectorConfig):
    OPERATION = 'Erfc'


ERFC_ONBOARD_TESTS = [
    {
        'case_index': 0,
        'case_name': 'Erfc_test_0',
        'operation': 'Erfc',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (3072, 1),
                'dtype': 'fp16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 1},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (3072, 1), 'dtype': 'fp16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (128, 1),
        'tile_shape': (32, 1),
        'params': {},
        'source_case_index': 0,
    },
    {
        'case_index': 1,
        'case_name': 'Erfc_test_1',
        'operation': 'Erfc',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (3072, 1),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 1},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (3072, 1), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (128, 1),
        'tile_shape': (16, 1),
        'params': {},
        'source_case_index': 1,
    },
    {
        'case_index': 2,
        'case_name': 'Erfc_test_2',
        'operation': 'Erfc',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (1001, 2),
                'dtype': 'fp16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -1, 'max': 1},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (1001, 2), 'dtype': 'fp16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (100, 2),
        'tile_shape': (33, 1),
        'params': {},
        'source_case_index': 2,
    },
]
