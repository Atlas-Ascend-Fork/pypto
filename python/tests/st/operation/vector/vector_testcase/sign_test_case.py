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
"""Testcase configuration for Sign vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class SignConfig(VectorConfig):
    OPERATION = 'Sign'


SIGN_TESTS = [
    {
        'case_index': 3,
        'case_name': 'Sign_test_3',
        'operation': 'Sign',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (4096, 8),
                'dtype': 'int8',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -128, 'max': 127},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (4096, 8), 'dtype': 'int8', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (64, 64),
        'tile_shape': (32, 16),
        'params': {},
        'source_case_index': 3,
    },
    {
        'case_index': 18,
        'case_name': 'Sign_test_18',
        'operation': 'Sign',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (64, 16),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -100.0, 'max': 100.0},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (64, 16), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (64, 16),
        'tile_shape': (32, 16),
        'params': {},
        'source_case_index': 18,
    },
]
