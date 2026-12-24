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

"""Build committed sanitizer regions for host replay tests."""

import struct

from pypto_pro.runtime.sanitizer_replay import (
    RECORD_MAGIC,
    REGION_HEADER_WORDS,
    initial_region_header,
    replay_committed_regions,
)

from pypto.pypto_impl import ir

WORD_BYTES = 4


def encode_record(record):
    words = [getattr(record, field) for field in record._fields if field != "region"]
    return record.STRUCT.pack((RECORD_MAGIC << 16) | record.det_id, *words)


def encode_region(capacity, *records, dropped=0):
    """One committed region: header, then every record behind its three-word commit marker."""
    payload = bytearray()
    for record in records:
        body = encode_record(record)
        checksum = sum(word for (word,) in struct.iter_unpack("<I", body)) & 0xFFFFFFFF
        payload += struct.pack("<III", len(payload) // WORD_BYTES + 1, len(body) // WORD_BYTES, checksum)
        payload += body
    words = len(payload) // WORD_BYTES
    header = list(initial_region_header(words if capacity is None else capacity))
    header[ir.SANITIZER_HEADER_ATTEMPTED_RECORDS] = len(records) + dropped
    header[ir.SANITIZER_HEADER_COMMITTED_RECORDS] = len(records)
    header[ir.SANITIZER_HEADER_DROPPED_RECORDS] = dropped
    header[ir.SANITIZER_HEADER_STATE] = ir.SANITIZER_REGION_OVERFLOW if dropped else 0
    header[ir.SANITIZER_HEADER_COMMITTED_WORDS] = header[ir.SANITIZER_HEADER_RESERVED_WORDS] = words
    return struct.pack(f"<{REGION_HEADER_WORDS}I", *header) + bytes(payload)


def replay_records(records, source_file="kernel.py"):
    """Keep records in arrival order within each region, using the region id as the chunk index."""
    regions = {}
    for record in records:
        regions.setdefault(record.region, []).append(record)
    assert sorted(regions) == list(range(len(regions)))
    chunks = [encode_region(None, *regions[index]) for index in range(len(regions))]
    return replay_committed_regions(chunks, source_file, execution_complete=True)[0]
