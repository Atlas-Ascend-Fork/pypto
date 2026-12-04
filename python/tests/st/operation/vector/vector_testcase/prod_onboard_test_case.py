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
"""Testcase configuration for Prod vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class ProdOnboardConfig(VectorConfig):
    OPERATION = 'Prod'


PROD_ONBOARD_TESTS = [
    {
        'case_index': 1,
        'case_name': 'RowProd_fp32_3D_dim0_non32_nokeepdim',
        'operation': 'Prod',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (32, 32, 16),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10.0, 'max': 10.0},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (32, 16), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (32, 16, 32),
        'tile_shape': (32, 16, 32),
        'params': {'dims': [0], 'keepDim': False},
        'source_case_index': 1,
    },
    {
        'case_index': 9,
        'case_name': 'RowProd_fp32_2D_tail_non32_keepdim',
        'operation': 'Prod',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (40, 400),
                'dtype': 'fp32',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -10.0, 'max': 10.0},
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (40, 1), 'dtype': 'fp32', 'format': 'ND', 'need_trans': False}],
        'view_shape': (20, 800),
        'tile_shape': (20, 800),
        'params': {'dims': [-1], 'keepDim': True},
        'source_case_index': 9,
    },
    {
        'case_index': 30,
        'case_name': 'RowProd_int16_64_256_safe_keepdim_true',
        'operation': 'Prod',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (64, 256),
                'dtype': 'int16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': 5, 'max': 5},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (64, 1), 'dtype': 'int16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (64, 256),
        'tile_shape': (64, 256),
        'params': {'dims': [-1], 'keepDim': True},
        'source_case_index': 30,
    },
]
