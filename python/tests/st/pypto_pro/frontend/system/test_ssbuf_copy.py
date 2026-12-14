# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------
"""Transfer structured metadata from Vector to Cube through SSBUF."""

import logging
import os

import pypto_pro.language as pl
import pytest
import torch

from pypto import pypto_impl

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


def _require_3510_or_9201(device):
    try:
        torch.npu.set_device(device)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if pypto_impl.GetNPUArch() not in ("DAV_3510", "DAV_9201"):
        pytest.skip(f"Current device is {name}, not 3510/9201. Skip.")


@pl.jit()
def ssbuf_copy_kernel(out: pl.Tensor[[3], pl.DT_INT32]):
    message = pl.struct("Message", batch=0, block=0, offset=0)

    with pl.section_vector():
        message.batch = 8
        message.block = 1
        message.offset = 32768
        if pl.get_subblock_idx() == 0:
            pl.ssbuf_store(message, 0)
            pl.system.set_cross_core(pipe=pl.PipeType.S, event_id=15)

    with pl.section_cube():
        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=15, sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK)
        pl.ssbuf_load(message, 0)
        out[0] = message.batch
        out[1] = message.block
        out[2] = message.offset


@pytest.mark.soc("950", "960")
def test_ssbuf_copy_kernel():
    device = ST_DEVICE
    _require_3510_or_9201(device)
    out = torch.full((3,), -1, dtype=torch.int32, device=device)
    ssbuf_copy_kernel(out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.tensor([8, 1, 32768], dtype=torch.int32), rtol=0, atol=0)
    logging.info("ssbuf_copy transferred all three fields correctly.")
