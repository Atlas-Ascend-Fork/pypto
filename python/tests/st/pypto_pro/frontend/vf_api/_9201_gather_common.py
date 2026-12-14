# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared 9201 packed Gather reference and test inputs.

The byte oracle is pure stdlib. PyPTO and torch are imported only when a kernel
or tensor factory is called, keeping the independent ASC CLI usable without them.
"""

from functools import lru_cache

_WIDTHS = {"uint8": 1, "int8": 1, "uint16": 2, "int16": 2}
_REGISTER_BYTES = 256


def gather_reference(source, index, width):
    """Raw-byte reference; the 32*q control offset is bytes, not b16 elements."""
    if width not in (1, 2) or len(source) != 256 or len(index) != 256:
        raise ValueError("Expected width 1/2 and two 256-byte registers")
    output = []
    for block in range(8):
        for lane in range(32 // width):
            control = index[32*block + 2*width*(lane//2)]
            nibble = (control >> (4*(lane % 2))) & 15
            offset = 32*block + 2*nibble
            output.extend(source[offset:offset+width])
    return output


@lru_cache(maxsize=None)
def _gather_kernel(dtype_name):
    import pypto_pro.language as pl
    from pypto_pro.language import Vf as vf  # noqa: N813

    dtype = getattr(pl, "DT_" + dtype_name.upper())

    @pl.vector_function
    def body(tx, ti, ty):
        all_p = vf.create_mask(dtype=pl.DT_UINT8)
        raw = vf.load_align(tx, 0)
        src = vf.bit_cast(raw, dtype=dtype)
        index_raw = vf.load_align(ti, 0)
        index = vf.bit_cast(index_raw, dtype=pl.DT_INT4)
        gathered = vf.gather(src, index)
        result = vf.bit_cast(gathered, dtype=pl.DT_UINT8)
        vf.store_align(ty, result, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 256], pl.DT_UINT8], index: pl.Tensor[[1, 256], pl.DT_UINT8],
               y: pl.Tensor[[1, 256], pl.DT_UINT8]):
        tt = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        gi = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        gy = pl.make_tile_group(type=tt, addrs=[1024], mutex_ids=[2])
        with pl.section_vector():
            src = gx.next()
            idx = gi.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            pl.load(idx, index, [0, 0])
            body(src, idx, dst)
            pl.store(y, dst, [0, 0])
    return kernel


def _gather_source(dtype_name):
    import torch

    width = _WIDTHS[dtype_name]
    words = []
    for lane in range(_REGISTER_BYTES // width):
        word = ((73*lane+19) & 0xFF) if width == 1 else ((257*lane+0x9023) & 0xFFFF)
        words.extend(word.to_bytes(width, "little"))
    return torch.tensor(words, dtype=torch.uint8).reshape(1, _REGISTER_BYTES)
