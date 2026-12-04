# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check AICore tensor devices against the selected NPU stream end to end."""

import os
import re

from pypto_pro._errors import InvalidArgument
import pypto_pro.language as pl
import pytest
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

TILE = 64


@pl.jit()
def _copy_for_stream_device_check(
    src: pl.Tensor[[1, TILE], pl.DT_INT32],
    out: pl.Tensor[[1, TILE], pl.DT_INT32],
):
    group = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, TILE], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        ),
        addrs=0x0000,
        mutex_ids=[4],
    )
    with pl.section_vector():
        tile = group.next()
        pl.load(tile, src, [0, 0])
        pl.store(out, tile, [0, 0])


@pytest.mark.soc("950", "960")
@pytest.mark.skip_jit_discovery(reason="Cross-device checks require the real launch entry")
def test_aicore_launch_checks_stream_device():
    device_count = torch.npu.device_count()
    if device_count < 2:
        pytest.skip("requires two visible NPUs")

    primary = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    device_name = torch.npu.get_device_name(primary)
    peer = next(
        (
            index for index in range(device_count)
            if index != primary and torch.npu.get_device_name(index) == device_name
        ),
        None,
    )
    if peer is None:
        pytest.skip("requires a second NPU of the same model")

    primary_device = torch.device("npu", primary)
    peer_device = torch.device("npu", peer)
    expected = torch.arange(TILE, dtype=torch.int32).reshape(1, TILE)
    launch_default = _copy_for_stream_device_check[1]

    with torch.npu.device(primary_device):
        local_src = expected.to(primary_device)
        local_out = torch.full_like(local_src, -1)
        launch_default(local_src, local_out)
        torch.npu.synchronize(primary_device)
        torch.testing.assert_close(local_out.cpu(), expected, rtol=0, atol=0)

    with torch.npu.device(peer_device):
        peer_stream = torch.npu.Stream()
        with torch.npu.stream(peer_stream):
            peer_src = expected.to(peer_device)
            peer_out = torch.full_like(peer_src, -1)
        peer_stream.synchronize()
    launch_explicit = _copy_for_stream_device_check[peer_stream, 1]

    with torch.npu.device(primary_device):
        with pytest.raises(InvalidArgument, match=re.escape(f"'{primary_device}', got '{peer_device}'")):
            launch_default(peer_src, peer_out)
        with pytest.raises(InvalidArgument, match=re.escape(f"'{peer_device}', got '{primary_device}'")):
            launch_explicit(local_src, local_out)

    with torch.npu.device(peer_device):
        launch_explicit(peer_src, peer_out)
        peer_stream.synchronize()
        torch.testing.assert_close(peer_out.cpu(), expected, rtol=0, atol=0)
