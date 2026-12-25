# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Value-depend mixed-input cache key regression test (backend.cpp overwrite bug).

Regression scenario: loop count = A[0] + B[0] with ready_on_host_tensors=[["a",
"a_cpu"]] (A has a cpu twin) and B without one. The cache key must cover BOTH inputs: with A's
value changed (same shape) and B unchanged, the stale cache must not replay the old iteration
count. Only B is copied back at launch; A is hashed through its cpu twin.

calendar_dump keeps the value-depend cache path active (staging + hash + build/replay).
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


@pypto.frontend.jit(runtime_options={"ready_on_host_tensors": [["a", "a_cpu"]]})
def vd_mixed_kernel(
    a: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_INT32),
    a_cpu: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_INT32),
    b: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_INT32),
    out: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
):
    stop = a[0, 0] + b[0, 0]  # a: cpu twin registered; b: device-only -> mixed value-depend
    pypto.set_vec_tile_shapes(1, 128)
    for row in pypto.loop(0, stop, 1, name="OUTER_LOOP", idx_name="row"):
        result = pypto.full([1, N], 1.0, pypto.DT_FP32)
        pypto.assemble(result, [row, 0], out)


def _run(a_val, b_val):
    a = torch.tensor([[a_val]], dtype=torch.int32).npu()  # device tensor (read by device)
    a_cpu = torch.tensor([[a_val]], dtype=torch.int32)  # host twin: hashed instead of D2H
    b = torch.tensor([[b_val]], dtype=torch.int32).npu()  # device-only value-depend
    out = torch.zeros(OUT_ROWS, N, dtype=torch.float32).npu()
    vd_mixed_kernel(a, a_cpu, b, out)
    torch.npu.synchronize()
    return out.cpu().numpy()


def _check(got, stop):
    golden = torch.zeros(OUT_ROWS, N)
    golden[:stop, :] = 1.0
    assert_allclose(got, golden.numpy(), atol=0, rtol=0, err_msg=f"expected {stop} written rows")


@pytest.mark.parametrize("a_val,b_val,stop", [(3, 4, 7), (6, 4, 10), (6, 8, 14), (3, 4, 7)])
def test_value_depend_mixed_key(a_val, b_val, stop):
    torch.npu.set_device(ST_DEVICE_ID)
    pypto.set_options(runtime_options={"calendar_dump": True})
    _check(_run(a_val, b_val), stop)
