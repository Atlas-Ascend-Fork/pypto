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
"""Testcase configuration for Atan2 vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class Atan2Config(VectorConfig):
    OPERATION = 'Atan2'


ATAN2_TESTS = [
    {
        'case_index': 5,
        'case_name': 'Atan2_test_5',
        'operation': 'Atan2',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (61, 37),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -2, 'max': 2},
            },
            {
                'name': 'input1',
                'shape': (61, 37),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -2, 'max': 2},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (61, 37), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (7, 23),
        'tile_shape': (5, 17),
        'params': {},
        'source_case_index': 5,
    }
]
