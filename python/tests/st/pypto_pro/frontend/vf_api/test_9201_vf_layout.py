# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent raw-bit references for the defined 9201 Gather/PackDataBlock layouts.

The 9201 PackDataBlock diagram selects the lowest element of every 32-byte block
and packs these into the low output region. Its remaining output is unspecified.
The Gather diagrams select local element n (b16) or 2*n (b8) for a nibble n.
Uniform nibbles avoid relying on physical field order. Two mixed-index cases
exercise the diagram/round-three candidate; confirm it with the public ASC
comparison before accepting their device result as a specification closure.
The separate 9201_gather_probe.py collects observations without declaring PASS.
"""

from functools import lru_cache
import os

from _9201_gather_common import _gather_kernel, _gather_source, gather_reference
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pytest
import torch

pytestmark = pytest.mark.soc("960")

_REGISTER_BYTES = 256
_BLOCK_BYTES = 32
_TYPES = {"uint8": (pl.DT_UINT8, 1), "int8": (pl.DT_INT8, 1),
          "uint16": (pl.DT_UINT16, 2), "int16": (pl.DT_INT16, 2), "fp16": (pl.DT_FP16, 2),
          "uint32": (pl.DT_UINT32, 4), "int32": (pl.DT_INT32, 4), "fp32": (pl.DT_FP32, 4),
          "uint64": (pl.DT_UINT64, 8), "int64": (pl.DT_INT64, 8)}
_PACK_TYPES = ("uint16", "int16", "fp16", "uint32", "int32", "fp32", "uint64", "int64")
_GATHER_TYPES = ("uint8", "int8", "uint16", "int16")


@pytest.fixture(scope="module")
def device():
    import torch_npu  # noqa: F401
    index = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(index)
    return f"npu:{index}"


@lru_cache(maxsize=None)
def _uint4_raw_kernel():
    @pl.vector_function
    def body(tx, ty):
        p = vf.create_mask(dtype=pl.DT_UINT8)
        packed = vf.load_align(tx, dtype=pl.DT_UINT4)
        raw = vf.bit_cast(packed, dtype=pl.DT_UINT8)
        packed = vf.bit_cast(raw, dtype=pl.DT_UINT4)
        result = vf.bit_cast(packed, dtype=pl.DT_UINT8)
        vf.store_align(ty, result, p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 256], pl.DT_UINT8], y: pl.Tensor[[1, 256], pl.DT_UINT8]):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            body(src, dst)
            pl.store(y, dst, [0, 0])
    return kernel


def test_a6_uint4_raw_roundtrip(device):
    # All 256 byte patterns exercise both nibbles, including their high bits.
    source = torch.tensor([(73*i+19) & 255 for i in range(256)], dtype=torch.uint8).reshape(1, 256)
    out = torch.full((1, 256), 0xA5, dtype=torch.uint8, device=device)
    _uint4_raw_kernel()[None, 1](source.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), source, rtol=0, atol=0)


@lru_cache(maxsize=None)
def _pack_kernel(dtype_name):
    dtype, _ = _TYPES[dtype_name]

    @pl.vector_function
    def body(tx, ty):
        all_p = vf.create_mask(dtype=pl.DT_UINT8)
        raw = vf.load_align(tx, 0)
        src = vf.bit_cast(raw, dtype=dtype)
        packed = vf.pack_datablock(src)
        result = vf.bit_cast(packed, dtype=pl.DT_UINT8)
        vf.store_align(ty, result, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 256], pl.DT_UINT8], y: pl.Tensor[[1, 256], pl.DT_UINT8]):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            body(src, dst)
            pl.store(y, dst, [0, 0])
    return kernel


def _pack_source(dtype_name):
    _, width = _TYPES[dtype_name]
    words = []
    for lane in range(_REGISTER_BYTES // width):
        if dtype_name == "fp16":
            word = 0x2000 + 13*lane  # finite, distinct values
        elif dtype_name == "fp32":
            word = 0x3E000000 + 0x10203*lane
        else:
            word = (lane+1)*0x9E3779B97F4A7C15
            word &= (1 << (8*width))-1
        words.extend(word.to_bytes(width, "little"))
    return torch.tensor(words, dtype=torch.uint8).reshape(1, _REGISTER_BYTES)


def _pack_reference(source, width):
    # dst[k] = src[k*(32/sizeof(T))]; no contract for the output tail.
    return source.reshape(-1, _BLOCK_BYTES)[:, :width].flatten()


def _uniform_gather_reference(source, width, nibble):
    # Every control field is n, so unknown field/lane ordering cannot affect this reference.
    offset = nibble if width == 2 else 2*nibble
    blocks = source.reshape(-1, _BLOCK_BYTES)
    selected = blocks[:, offset*width:(offset+1)*width]
    return selected.repeat(1, _BLOCK_BYTES // width).reshape(1, _REGISTER_BYTES)


@pytest.mark.parametrize("dtype_name", _PACK_TYPES)
def test_a6_pack_datablock_defined_region(dtype_name, device):
    source = _pack_source(dtype_name)
    _, width = _TYPES[dtype_name]
    expected = _pack_reference(source, width)
    out = torch.full((1, _REGISTER_BYTES), 0xA5, dtype=torch.uint8, device=device)
    _pack_kernel(dtype_name)[None, 1](source.to(device), out)
    torch.npu.synchronize()
    # Store the full register, but assert only the eight documented output elements.
    torch.testing.assert_close(out.cpu().flatten()[:expected.numel()], expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype_name", _GATHER_TYPES)
@pytest.mark.parametrize("nibble", [0, 7, 15], ids=["first", "middle", "last"])
def test_a6_gather_uniform_nibbles(dtype_name, nibble, device):
    # Representative low/middle/high indices; raw 0xF is index 15, not signed -1.
    source = _gather_source(dtype_name)
    _, width = _TYPES[dtype_name]
    expected = _uniform_gather_reference(source, width, nibble)
    index = torch.full((1, _REGISTER_BYTES), nibble*0x11, dtype=torch.uint8, device=device)
    out = torch.full((1, _REGISTER_BYTES), 0xA5, dtype=torch.uint8, device=device)
    _gather_kernel(dtype_name)[None, 1](source.to(device), index, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _mixed_gather_inputs(width):
    source = torch.tensor([((109*i) ^ 0xB7) & 0xFF for i in range(256)], dtype=torch.uint8)
    index = torch.tensor([(29*i+0xD3) & 0xFF for i in range(256)], dtype=torch.uint8)
    # Poison unused bytes, then place distinct low/high fields in each block.
    for block in range(8):
        for pair in range(16 // width):
            low = (5*pair+3*block+2) & 15
            high = (9*pair+7*block+11) & 15
            index[32*block+2*width*pair] = low | (high << 4)
    return source.reshape(1, 256), index.reshape(1, 256)


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16"], ids=["b8", "b16"])
def test_a6_gather_mixed_nibbles(dtype_name, device):
    _, width = _TYPES[dtype_name]
    source, index = _mixed_gather_inputs(width)
    expected = torch.tensor(gather_reference(source.flatten().tolist(), index.flatten().tolist(), width),
                            dtype=torch.uint8).reshape(1, 256)
    out = torch.full((1, 256), 0xA5, dtype=torch.uint8, device=device)
    _gather_kernel(dtype_name)[None, 1](source.to(device), index.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
