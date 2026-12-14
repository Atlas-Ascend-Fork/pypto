# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the public ASC packed Gather and compare with Pro raw data and a CPU candidate.

The candidate comes from the 9201 diagrams and round-three observations. A device
confirmation requires --execution hardware; simulator results remain separate.
No PyPTO or torch dependency is needed to execute this comparison.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

# Direct script invocation puts only asc_gather_reference/ on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _9201_gather_common import gather_reference  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True, help="Complete 16-case Pro diagnostic JSON")
    parser.add_argument("--asc-include", type=Path, required=True, help="The build's ASC public include directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--execution", choices=("hardware", "simulator"), required=True)
    args = parser.parse_args()
    executable = args.executable.resolve()
    if args.output.resolve() in (args.raw.resolve(), executable):
        parser.error("Output must not overwrite the input or executable")
    # Invalidate an older success before checking headers/inputs or launching.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"status": "VALIDATING", "execution": args.execution,
                                      "cases": []}, indent=2)+"\n", encoding="utf-8")
    header = (args.asc_include/"basic_api/reg_compute/kernel_reg_compute_gather_mask_intf.h").resolve()
    asc_root = header.parents[3]
    headers = [header, asc_root.parent/"include/version/asc_devkit_version.h",
               asc_root/"impl/basic_api/reg_compute/kernel_reg_compute_gather_mask_intf_impl.h",
               asc_root/"impl/basic_api/reg_compute/dav_9201/kernel_reg_compute_gather_mask_impl.h"]
    header_hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in headers}
    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    cases = raw["cases"]
    names = {"zero", "uniform_byte_01", "uniform_byte_10", "byte_0_01", "byte_1_01",
             "byte_2_01", "byte_4_01", "byte_32_01"}
    required = {(dtype, name) for dtype in ("uint8", "uint16") for name in names}
    if not raw.get("complete") or len(cases) != 16 or {(c["dtype"], c["name"]) for c in cases} != required:
        raise ValueError("Expected all 16 distinct completed probe cases")
    for case in cases:
        for field in ("source_bytes", "index_bytes", "output_bytes"):
            values = case[field]
            if len(values) != 256 or any(type(v) is not int or not 0 <= v <= 255 for v in values):
                raise ValueError(f"Invalid raw bytes: {case['dtype']}/{case['name']}/{field}")
    report = {"status": "RUNNING", "execution": args.execution, "device": args.device,
              "api": "AscendC::Reg::Gather(RegTensor<T>&, RegTensor<T>&, RegTensor<int4x2_t>&)",
              "asc_header_sha256": header_hashes,
              "raw_sha256": hashlib.sha256(args.raw.read_bytes()).hexdigest(),
              "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(), "cases": []}
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory(prefix="asc-gather-", dir=args.output.parent) as directory:
            for dtype, width in (("uint8", 1), ("uint16", 2)):
                group = [c for c in cases if c["dtype"] == dtype]
                input_path = Path(directory)/f"{dtype}.input.bin"
                output_path = Path(directory)/f"{dtype}.output.bin"
                input_path.write_bytes(b"".join(bytes(c["source_bytes"]+c["index_bytes"]) for c in group))
                subprocess.run([str(executable), str(width), str(args.device), str(input_path), str(output_path)],
                               check=True)
                output = output_path.read_bytes()
                if len(output) != len(group)*256:
                    raise ValueError("ASC output length does not match the input batch")
                for number, case in enumerate(group):
                    actual = list(output[number*256:(number+1)*256])
                    expected = gather_reference(case["source_bytes"], case["index_bytes"], width)
                    pro_mismatches = sum(a != b for a, b in zip(actual, case["output_bytes"]))
                    candidate_mismatches = sum(a != b for a, b in zip(actual, expected))
                    report["cases"].append({"dtype": dtype, "name": case["name"], "asc_output_bytes": actual,
                                            "asc_pro_mismatches": pro_mismatches,
                                            "asc_candidate_mismatches": candidate_mismatches})
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        report["status"] = "EXECUTION_ERROR"
        report["error"] = str(error)
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        raise
    matched = all(c["asc_pro_mismatches"] == c["asc_candidate_mismatches"] == 0 for c in report["cases"])
    report["status"] = ("ASC_DEVICE_CONFIRMED" if args.execution == "hardware" else "ASC_SIMULATOR_CONFIRMED") \
        if matched else "MISMATCH"
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"{report['status']}: {len(report['cases'])} cases; {args.output}")
    raise SystemExit(0 if matched else 1)


if __name__ == "__main__":
    main()
