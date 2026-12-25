# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import logging
import os
import sys

import torch
import torch_npu  # noqa: F401 -- registers the npu backend

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

device_id = os.environ.get("TILE_FWK_DEVICE_ID")
if device_id is None or not device_id.strip().isdigit():
    log.error("TILE_FWK_DEVICE_ID env var is not set or is not a valid device id: %r", device_id)
    sys.exit(1)

try:
    props = torch.npu.get_device_properties(int(device_id))
except Exception as exc:
    log.error("Failed to get properties of device %s: %s", device_id, exc)
    sys.exit(1)
log.info(f"DEVICE NAME: {props.name}")
log.info(f"CUBE_CORES: {props.cube_core_num}")
log.info(f"VECTOR_CORES: {props.vector_core_num}")
