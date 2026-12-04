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
"""Testcase configuration for OneHot vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class OnehotConfig(VectorConfig):
    OPERATION = 'OneHot'


ONEHOT_TESTS = [
    {
        'case_index': 7,
        'case_name': 'OneHot_test_7',
        'operation': 'OneHot',
        'input_tensors': [
            {'name': 'input0', 'shape': (32, 32), 'dtype': 'int32', 'data_range': {'min': 0, 'max': 31}, 'format': 'ND'}
        ],
        'output_tensors': [{'name': 'output0', 'shape': (32, 32, 32), 'dtype': 'int64', 'format': 'ND'}],
        'view_shape': (16, 8, 32),
        'tile_shape': (16, 8, 32),
        'params': {'num_classes': 32},
        'source_case_index': 7,
    },
    {
        'case_index': 14,
        'case_name': 'OneHot_test_14',
        'operation': 'OneHot',
        'input_tensors': [
            {'name': 'input0', 'shape': (120,), 'dtype': 'int32', 'data_range': {'min': 0, 'max': 63}, 'format': 'ND'}
        ],
        'output_tensors': [{'name': 'output0', 'shape': (120, 64), 'dtype': 'int64', 'format': 'ND'}],
        'view_shape': (32, 64),
        'tile_shape': (32, 64),
        'params': {'num_classes': 64},
        'source_case_index': 14,
    },
    {
        'case_index': 16,
        'case_name': 'OneHot_test_16',
        'operation': 'OneHot',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (128,),
                'dtype': 'int32',
                'data_range': {'min': 451, 'max': 975},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (128, 1007), 'dtype': 'int64', 'format': 'ND'}],
        'view_shape': (32, 1007),
        'tile_shape': (8, 1007),
        'params': {'num_classes': 1007},
        'source_case_index': 16,
    },
]
