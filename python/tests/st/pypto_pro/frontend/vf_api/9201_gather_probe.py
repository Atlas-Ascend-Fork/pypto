# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Collect raw 9201 packed Gather observations, without a semantic PASS/FAIL oracle.

Run the same source/index bytes through the public ASC int4x2_t Gather overload
before using these observations to settle the physical nibble/byte mapping.
This tool is intentionally outside pytest collection and is not a passing ST.
"""

import argparse
import json
import os
from pathlib import Path

from _9201_gather_common import _gather_kernel, _gather_source
import torch


def _indices():
    yield "zero", torch.zeros((1, 256), dtype=torch.uint8)
    for byte in (0x01, 0x10):
        yield f"uniform_byte_{byte:02x}", torch.full((1, 256), byte, dtype=torch.uint8)
    for offset in (0, 1, 2, 4, 32):
        index = torch.zeros((1, 256), dtype=torch.uint8)
        index[0, offset] = 0x01
        yield f"byte_{offset}_01", index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("TILE_FWK_DEVICE_ID", 0)))
    parser.add_argument("--output", type=Path, required=True, help="JSON raw observations; no semantic verdict")
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    report = {"diagnostic_only": True, "semantic_result": "NOT_EVALUATED", "complete": False,
              "device": device, "jit_arch": os.environ.get("PYPTOPRO_JIT_ARCH"),
              "byte_order": "little", "register_bytes": 256, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for dtype_name in ("uint8", "uint16"):
        source = _gather_source(dtype_name)
        source_device = source.to(device)
        for name, index in _indices():
            out = torch.full((1, 256), 0xA5, dtype=torch.uint8, device=device)
            _gather_kernel(dtype_name)[None, 1](source_device, index.to(device), out)
            torch.npu.synchronize()
            report["cases"].append({"name": name, "dtype": dtype_name,
                                    "source_bytes": source.flatten().tolist(),
                                    "index_bytes": index.flatten().tolist(),
                                    "output_bytes": out.cpu().flatten().tolist()})
            # Preserve completed observations even if a later launch fails.
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"DIAGNOSTIC_ONLY: recorded {len(report['cases'])} cases in {args.output}; semantics NOT_EVALUATED")


if __name__ == "__main__":
    main()
