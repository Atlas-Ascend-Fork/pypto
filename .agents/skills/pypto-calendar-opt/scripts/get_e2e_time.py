#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import json
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def get_aicore_e2e_us(json_path):
    """AICore E2E Time (us): time from the start of the first task on AI cores
    (AIC/AIV) to the end of the last one. Fake events are excluded."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    tid_to_core = {}
    for event in data['traceEvents']:
        if event.get('name') == 'thread_name' and event.get('ph') == 'M':
            tid = event.get('tid')
            if tid is not None:
                tid_to_core[tid] = event.get('args', {}).get('name', '')

    spans = [
        (event['ts'], event['ts'] + event['dur'])
        for event in data['traceEvents']
        if event.get('ph') == 'X' and 'dur' in event
        and tid_to_core.get(event.get('tid'), 'Unknown') != 'Unknown'
        and '(fake)' not in event.get('name', '')
    ]

    if not spans:
        raise Exception(f"no AI core task events found in {json_path}")

    end = max(t for _, t in spans)
    start = min(s for s, _ in spans)
    return end - start


def main():
    parser = argparse.ArgumentParser(
        description="Print the AICore E2E time (us) from merged_swimlane.json")
    parser.add_argument('merged_swimlane',
                        help='Path to the merged_swimlane.json file')
    args = parser.parse_args()

    try:
        e2e_us = get_aicore_e2e_us(args.merged_swimlane)
    except Exception:
        log.exception("Failed to compute AICore E2E time from %s", args.merged_swimlane)
        sys.exit(1)
    log.info("AICore E2E time (%s): %s us", args.merged_swimlane, e2e_us)


if __name__ == "__main__":
    main()
