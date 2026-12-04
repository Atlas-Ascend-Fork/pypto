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
"""Testcase configuration for IndexPut_ vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class IndexputOnboardConfig(VectorConfig):
    OPERATION = 'IndexPut_'


INDEXPUT_ONBOARD_TESTS = [
    {
        'case_index': 37,
        'case_name': 'IndexPutInplace_test_37',
        'operation': 'IndexPut_',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (5, 11, 13, 31),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -1, 'max': 1},
            },
            {
                'name': 'input1',
                'shape': (3, 11, 13, 31),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10, 'max': 10},
            },
            {
                'name': 'input2',
                'shape': (3,),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 5},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (5, 11, 13, 31), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (7,),
        'tile_shape': (3, 5, 7, 9),
        'params': {'accumulate': False},
        'source_case_index': 37,
    },
    {
        'case_index': 42,
        'case_name': 'IndexPutInplace_test_42',
        'operation': 'IndexPut_',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (5, 11, 13, 31),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -1, 'max': 1},
            },
            {
                'name': 'input1',
                'shape': (10, 31),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10, 'max': 10},
            },
            {
                'name': 'input2',
                'shape': (10,),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 5},
            },
            {
                'name': 'input3',
                'shape': (10,),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 11},
            },
            {
                'name': 'input4',
                'shape': (10,),
                'dtype': 'int32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 0, 'max': 13},
            },
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (5, 11, 13, 31), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (7,),
        'tile_shape': (3, 5),
        'params': {'accumulate': False},
        'source_case_index': 42,
    },
]
