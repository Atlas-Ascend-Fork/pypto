# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify direct tiling reads on both targets across successive launches."""

from __future__ import annotations

from dataclasses import dataclass
import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


@dataclass
class DirectTiling:
    index: int
    values: int[4]
    bias: int


@pl.jit(tiling_mode="direct_read")
def kernel_direct_tiling(out: pl.Tensor[[32], pl.DT_INT64], tiling: DirectTiling):
    with pl.section_cube():
        out[0] = tiling.bias
        out[1] = tiling.values[0]

    with pl.section_vector():
        # Use one AIV and keep its writes on a separate cache line from the AIC.
        if pl.get_subblock_idx() == 0:
            out[16] = tiling.index
            out[17] = tiling.values[tiling.index]


@pytest.mark.soc("950", "960")
def test_direct_tiling_mixed_kernel():
    torch.npu.set_device(ST_DEVICE)
    for tiling in (
        DirectTiling(index=3, values=[11, 23, 37, 41], bias=2**33 + 7),
        DirectTiling(index=0, values=[-53, 67, 79, 83], bias=-103),
    ):
        out = torch.full((32,), -1, device=ST_DEVICE, dtype=torch.int64)
        kernel_direct_tiling[None, 1](out, tiling)

        expected = [-1] * 32
        expected[0:2] = [tiling.bias, tiling.values[0]]
        expected[16:18] = [tiling.index, tiling.values[tiling.index]]
        assert out.cpu().tolist() == expected
