# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Value-depend runtime-check cache key regression test.

Regression scenario: loop count = A.shape[0] + B[0] where B is a device INT32
tensor without a cpu twin. The value-depend cache key must cover the shapes of ALL
tensors, not only the value-depend tensor data: with A's first dim 16 -> 32 and B
unchanged, the stale 19-iteration cache must not replay (35 iterations expected).
"""

import os

from numpy.testing import assert_allclose
import pytest
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

import pypto

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
N = 128
OUT_ROWS = 64


@pypto.frontend.jit()
def vd_shape_value_kernel(
    a: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
    b: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_INT32),
    out: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
):
    extra = b[0, 0]  # GetTensorData: device value without a cpu twin -> value-depend
    stop = a.shape[0] + extra  # loop count = A.shape[0] + B[0]
    pypto.set_vec_tile_shapes(1, 128)
    for row in pypto.loop(0, stop, 1, name="OUTER_LOOP", idx_name="row"):
        result = pypto.full([1, N], 1.0, pypto.DT_FP32)
        pypto.assemble(result, [row, 0], out)


def _run(a_rows, b_val):
    a = torch.zeros(a_rows, N, dtype=torch.float32).npu()  # only its shape matters
    b = torch.tensor([[b_val]], dtype=torch.int32).npu()  # device value, no cpu twin
    out = torch.zeros(OUT_ROWS, N, dtype=torch.float32).npu()
    vd_shape_value_kernel(a, b, out)
    torch.npu.synchronize()
    return out.cpu().numpy()


def _check(got, stop):
    golden = torch.zeros(OUT_ROWS, N)
    golden[:stop, :] = 1.0
    assert_allclose(got, golden.numpy(), atol=0, rtol=0, err_msg=f"expected {stop} written rows")


@pytest.mark.parametrize("a_rows,b_val,stop", [(16, 3, 19), (32, 3, 35), (32, 5, 37), (16, 3, 19)])
def test_value_depend_shape_value_key(a_rows, b_val, stop):
    torch.npu.set_device(ST_DEVICE_ID)
    # calendar_dump keeps the value-depend cache path active (staging + hash + build/replay);
    # without a calendar mode the launch falls back to the original flow and never caches.
    pypto.set_options(runtime_options={"calendar_dump": True})
    _check(_run(a_rows, b_val), stop)
