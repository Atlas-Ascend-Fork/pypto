#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest

import pypto
from pypto.error import PyptoError


@pytest.mark.parametrize("op", [pypto.uniform, pypto.normal], ids=["uniform", "normal"])
@pytest.mark.parametrize(
    ("parameter", "value", "diagnostic"),
    [
        ("shape", [], "output shape dim should be in [1, 4], but got 0."),
        ("shape", [1, 1, 1, 1, 1], "output shape dim should be in [1, 4], but got 5."),
        ("key", [], "input key number should be 1, but got 0."),
        ("counter", [0], "input counter number should be 2, but got 1."),
        ("alg", [], "input alg number should be 1, but got 0."),
        ("alg", [2], "alg only supports Philox (1 or 3), but got 2."),
    ],
    ids=["empty_shape", "excess_dimensions", "key_count", "counter_count", "alg_count", "unsupported_alg"],
)
def test_random_invalid_parameters_identify_operator(op, parameter, value, diagnostic):
    arguments = {"shape": [16], "key": [0], "counter": [0, 0], "alg": [1], "dtype": pypto.DT_FP32}
    arguments[parameter] = value

    with pytest.raises(PyptoError) as error:
        op(**arguments)

    assert str(error.value) == f"ErrCode: F00002, ValueError: {op.__name__}: {diagnostic}"
