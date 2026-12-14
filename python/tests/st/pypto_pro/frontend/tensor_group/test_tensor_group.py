# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------

"""Check GM slot addresses against independently indexed host storage."""

import os

import pypto_pro.language as pl
import pytest
import torch

pytestmark = pytest.mark.soc("950")


@pytest.fixture
def device():
    target = f"npu:{os.environ.get('TILE_FWK_DEVICE_ID', '0')}"
    torch.npu.set_device(target)
    return target


def _copy_row(slot, tile, out, row):
    pl.load(tile, slot, [1, 0])
    pl.store(out, tile, [row, 0])


def _rotating_kernel(explicit):
    @pl.jit(auto_mutex=True)
    def rotate(src: pl.Ptr[pl.DT_FP32], out: pl.Tensor[[10, 16], pl.DT_FP32], pitch: pl.DT_INT32):
        tt = pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        buf = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        with pl.section_vector():
            if explicit:
                g = pl.make_tensor_group([src + 224, src + 16, src + 144], [2, 16], [pitch, 1])
            else:
                g = pl.make_tensor_group(src + 16, [2, 16], [pitch, 1], depth=3)
            tile = buf.current()
            alias = g
            _copy_row(g.current(), tile, out, 0)
            _copy_row(g.previous(), tile, out, 1)
            saved = alias.next()
            _copy_row(g.next(), tile, out, 2)
            _copy_row(saved, tile, out, 3)
            for i in pl.range(3):
                _copy_row(g[i], tile, out, 4 + i)
            _copy_row(g.current(), tile, out, 7)
            _copy_row(g.next(), tile, out, 8)
            _copy_row(g.next(), tile, out, 9)

    return rotate


@pytest.mark.parametrize("explicit", [False, True], ids=["contiguous", "pointer_list"])
def test_rotating_tensor_views(device, explicit):
    host = torch.arange(320, dtype=torch.float32)
    src = host.to(device)
    out = torch.full((10, 16), -1.0, dtype=torch.float32, device=device)
    _rotating_kernel(explicit)[None, 1](src, out, 32)
    torch.npu.synchronize()

    # Row 1 begins 32 elements into each slot. The single-base slot span is 48.
    row_starts = [256, 48, 176] if explicit else [48, 96, 144]
    expected = torch.stack([host[row_starts[i]:row_starts[i] + 16] for i in (2, 1, 1, 0, 0, 1, 2, 1, 2, 0)])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.jit(auto_mutex=True)
def _packed_slot(src: pl.Ptr[pl.DT_UINT8], dst: pl.Ptr[pl.DT_UINT8], i: pl.DT_INT32, pitch: pl.DT_INT32):
    tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Vec)
    buf = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
    with pl.section_vector():
        g = pl.make_tensor_group(src, [2, 64], [pitch, 1], dtype=pl.DT_FP4E2M1, depth=3)
        out = pl.make_tensor(dst, [1, 64], dtype=pl.DT_FP4E2M1)
        tile = buf.current()
        pl.load(tile, g[i], [1, 0])
        pl.store(out, tile, [0, 0])


def test_packed_tensor_slot(device):
    host = torch.arange(288, dtype=torch.int32).to(torch.uint8)
    src = host.to(device)
    out = torch.empty(32, dtype=torch.uint8, device=device)
    _packed_slot[None, 1](src, out, 1, 128)
    torch.npu.synchronize()
    # Slot 1 starts at byte 96. Row 1 begins another 64 bytes into the slot.
    torch.testing.assert_close(out.cpu(), host[160:192], rtol=0, atol=0)


@pl.jit(auto_mutex=False)
def _advance_in_loop(p: pl.Ptr[pl.DT_INT32], n: pl.DT_INT64):
    with pl.section_vector():
        group = pl.make_tensor_group(p, [1], depth=3)
        for i in pl.range(n):
            if i == 1:
                continue
            if i == 3:
                break
            group.next()
        group.current()[0] = 17


@pytest.mark.parametrize(("count", "slot"), [(0, 2), (1, 0), (6, 1)])
def test_cursor_after_loop(device, count, slot):
    out = torch.zeros(3, device=device, dtype=torch.int32)
    _advance_in_loop[None, 1](out, count)
    torch.npu.synchronize()
    expected = torch.zeros(3, dtype=torch.int32)
    expected[slot] = 17
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _advance(group):
    return group.next()[0]


def _switch(group, other, out):
    out[0] = _advance(group)
    group = other
    out[1] = _advance(group)
    return group


def _identity(group):
    return group


def _forward(group):
    return _identity(group)


def _alias_kernel(mode):
    @pl.jit(auto_mutex=False)
    def aliases(p: pl.Ptr[pl.DT_INT32], q: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[6], pl.DT_INT32]):
        with pl.section_vector():
            a = pl.make_tensor_group(p, [1], depth=2)
            b = pl.make_tensor_group(q, [1], depth=3)
            if mode == "assign":
                x = a
                y = x
                out[0] = x.next()[0]
                out[1] = y.next()[0]
                x = b
                out[2] = x.next()[0]
                out[3] = a.current()[0]
                out[4] = y.current()[0]
                out[5] = b.current()[0]
            elif mode == "argument":
                out[0] = _advance(a)
                out[1] = _advance(b)
                out[2] = _advance(a)
                out[3] = a.current()[0]
                out[4] = b.current()[0]
            elif mode == "return":
                returned = _switch(a, b, out)
                out[2] = _advance(returned)
                out[3] = _advance(returned)
                out[4] = a.current()[0]
                out[5] = b.current()[0]
            else:
                left, right = (a, b)
                returned = _forward(left)
                out[0] = _advance(returned)
                out[1] = _advance(left)
                out[2] = _advance(right)
    return aliases


@pytest.mark.parametrize(("mode", "expected"), [
    ("assign", [100, 101, 200, 101, 101, 200]),
    ("argument", [100, 200, 101, 101, 200, -1]),
    ("return", [100, 200, 201, 202, 100, 202]),
    ("unpack", [100, 101, 200, -1, -1, -1]),
])
def test_group_propagation(device, mode, expected):
    a = torch.tensor([100, 101], dtype=torch.int32, device=device)
    b = torch.tensor([200, 201, 202], dtype=torch.int32, device=device)
    out = torch.full((6,), -1, dtype=torch.int32, device=device)
    _alias_kernel(mode)[None, 1](a, b, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == expected


def _write_kernel(separate, indexed):
    @pl.jit(auto_mutex=True)
    def write_tensor_rows(src: pl.Tensor[[8, 16], pl.DT_FP32], a: pl.Ptr[pl.DT_FP32], b: pl.Ptr[pl.DT_FP32],
              c: pl.Ptr[pl.DT_FP32], current: pl.Tensor[[2, 16], pl.DT_FP32]):
        tt = pl.TileType(shape=[2, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tiles = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0, 1])
        with pl.section_vector():
            if separate:
                g = pl.make_tensor_group((c + 8, a + 32, b + 16), [2, 16], [32, 1])
            else:
                g = pl.make_tensor_group(a + 16, [2, 16], [32, 1], depth=3)
            for j in pl.range(4):
                tile = tiles.next()
                pl.load(tile, src, [2 * j, 0])
                if indexed:
                    pl.store(g[j % 3], tile, [0, 0])
                else:
                    pl.store(g.next(), tile, [0, 0])
            tile = tiles.current()
            pl.load(tile, g.current(), [0, 0])
            pl.store(current, tile, [0, 0])
    return write_tensor_rows


@pytest.mark.parametrize("separate", [False, True], ids=["base", "list"])
@pytest.mark.parametrize("indexed", [False, True], ids=["next", "index"])
def test_group_store_guard_regions(device, separate, indexed):
    src = torch.tensor([[1000 * j + 100 * r + c for c in range(16)] for j in range(4) for r in range(2)],
                       dtype=torch.float32)
    expected = [torch.full((n,), -999.0) for n in (256 if not separate else 128, 128, 128)]
    buffers = [buf.to(device) for buf in expected]
    current = torch.empty((2, 16), dtype=torch.float32, device=device)
    _write_kernel(separate, indexed)[None, 1](src.to(device), *buffers, current)
    torch.npu.synchronize()

    # Absolute locations in the original allocations, independent of the DSL addressing code.
    starts = [(2, 8), (0, 32), (1, 16)] if separate else [(0, 16), (0, 64), (0, 112)]
    for j in range(4):
        target, start = starts[j % 3]
        expected[target][start:start + 16] = src[2 * j]
        expected[target][start + 32:start + 48] = src[2 * j + 1]
    for actual, reference in zip(buffers, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(current.cpu(), src[4:6] if indexed else src[6:8], rtol=0, atol=0)


def _one_tensor(form):
    @pl.jit(auto_mutex=False)
    def read_one_tensor(p: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[4], pl.DT_INT32]):
        with pl.section_vector():
            if form == "pointer":
                g = pl.make_tensor_group(p, [1], [0], depth=1)
            elif form == "list":
                g = pl.make_tensor_group([p], [1], [0])
            elif form == "none":
                g = pl.make_tensor_group([p], [1], [0], depth=None)
            else:
                g = pl.make_tensor_group((p,), [1], [0], depth=1)
            out[0] = g.previous()[0]
            out[1] = g.next()[0]
            out[2] = g.current()[0]
            out[3] = g[0][0]
    return read_one_tensor


@pytest.mark.parametrize("form", ["pointer", "list", "none", "tuple"])
def test_single_tensor_group(device, form):
    source = torch.tensor([87], dtype=torch.int32, device=device)
    out = torch.full((4,), -1, dtype=torch.int32, device=device)
    _one_tensor(form)[None, 1](source, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [87] * 4


@pl.jit(auto_mutex=True)
def _dynamic_inputs(p: pl.Ptr[pl.DT_INT32], start: pl.DT_INT32, n: pl.DT_INT32,
                    pitch: pl.DT_INT32, i: pl.DT_INT32, out: pl.Tensor[[4], pl.DT_INT32],
                    row: pl.Tensor[[1, 4], pl.DT_INT32]):
    tt = pl.TileType(shape=[1, 8], valid_shape=[1, 4], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    tiles = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
    with pl.section_vector():
        group = pl.make_tensor_group(p + start, [n, 4], [pitch, 1], depth=3)
        out[0] = group.current()[0, 0]
        out[1] = group[0][0, 0]
        out[2] = group[2][0, 0]
        tile = tiles.current()
        pl.load(tile, group[i], [n - 1, 0])
        pl.store(row, tile, [0, 0])
        out[3] = group.current()[0, 0]


@pytest.mark.parametrize(("n", "pitch", "i", "offsets"), [
    (1, 4, 0, [24, 16, 24, 19, 24]), (1, 8, 2, [24, 16, 24, 27, 24]),
    (2, 8, 2, [40, 16, 40, 51, 40]),
])
def test_dynamic_tensor_address(device, n, pitch, i, offsets):
    host = torch.arange(64, dtype=torch.int32) * 3 + 1
    out = torch.full((4,), -1, dtype=torch.int32, device=device)
    row = torch.full((1, 4), -1, dtype=torch.int32, device=device)
    _dynamic_inputs[None, 1](host.to(device), 16, n, pitch, i, out, row)
    torch.npu.synchronize()
    assert out.cpu().tolist() == host[[offsets[0], offsets[1], offsets[2], offsets[4]]].tolist()
    last = offsets[3]
    torch.testing.assert_close(row.cpu()[0], host[last - 3:last + 1], rtol=0, atol=0)


@pl.jit(auto_mutex=False)
def _early_return(p: pl.Ptr[pl.DT_INT32], n: pl.DT_INT64, out: pl.Tensor[[2], pl.DT_INT32]):
    with pl.section_vector():
        g = pl.make_tensor_group(p, [1], depth=3)
        i = 0
        while i < n:
            g.next()
            i += 1
            if i == 2:
                out[0] = g.current()[0]
                return
        out[1] = g.current()[0]


@pytest.mark.parametrize(("n", "expected"), [(0, [-1, 102]), (1, [-1, 100]), (5, [101, -1])])
@pytest.mark.post_smoke
def test_while_and_early_return(device, n, expected):
    data = torch.tensor([100, 101, 102], dtype=torch.int32, device=device)
    out = torch.full((2,), -1, dtype=torch.int32, device=device)
    _early_return[None, 1](data, n, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == expected


@pl.jit(auto_mutex=False)
def _wrap(p: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[29], pl.DT_INT32]):
    with pl.section_vector():
        g = pl.make_tensor_group(p, [1], depth=3)
        saved = g.next()
        out[0] = saved[0]
        out[1] = g.previous()[0]
        out[2] = g.current()[0]
        out[3] = g[0][0]
        for i in pl.range(1, 7):
            out[i * 4] = g.next()[0]
            out[i * 4 + 1] = g.previous()[0]
            out[i * 4 + 2] = g.current()[0]
            out[i * 4 + 3] = g[i % 3][0]
        out[28] = saved[0]


@pytest.mark.post_smoke
def test_repeated_wrap(device):
    values = [13, 21, 34]
    out = torch.full((29,), -1, dtype=torch.int32, device=device)
    _wrap[None, 1](torch.tensor(values, dtype=torch.int32, device=device), out)
    torch.npu.synchronize()
    expected = []
    for i in range(7):
        expected.extend([values[i % 3], values[(i - 1) % 3], values[i % 3], values[i % 3]])
    assert out.cpu().tolist() == expected + [13]


@pl.jit(auto_mutex=False)
def _same_storage(p: pl.Ptr[pl.DT_INT32], sentinel: pl.Ptr[pl.DT_INT32], out: pl.Tensor[[2], pl.DT_INT32]):
    with pl.section_vector():
        group = pl.make_tensor_group((p, p), [1])
        group[0][0] = 1234
        out[0] = group[1][0]
        out[1] = pl.make_tensor(sentinel, [1])[0]


@pytest.mark.post_smoke
def test_repeated_pointer(device):
    p = torch.zeros(1, dtype=torch.int32, device=device)
    q = torch.full_like(p, -17)
    out = torch.empty(2, dtype=torch.int32, device=device)
    _same_storage[None, 1](p, q, out)
    torch.npu.synchronize()
    assert (p.item(), q.item(), out.cpu().tolist()) == (1234, -17, [1234, -17])


def _pitched(shape, strides, dynamic):
    @pl.jit(auto_mutex=False)
    def read_pitched_tensor(p: pl.Ptr[pl.DT_INT32], rows: pl.DT_INT32, out: pl.Tensor[[1], pl.DT_INT32]):
        with pl.section_vector():
            if dynamic:
                if len(shape) == 3:
                    dims = [rows, shape[1], shape[2]]
                else:
                    dims = [rows, shape[1]]
            else:
                dims = shape
            g = pl.make_tensor_group(p, dims, strides, depth=2)
            view = g[1]
            out[0] = pl.getval(view, 0)
    return read_pitched_tensor


@pytest.mark.parametrize(("shape", "strides", "span"), [
    ([2, 4, 100], [512, 128, 1], 996), ([1, 64, 128], [1048576, 128, 1], 8192), ([2, 4], [0, 1], 4),
])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.post_smoke
def test_span_in_elements(device, shape, strides, span, dynamic):
    host = torch.arange(2 * span, dtype=torch.int32)
    out = torch.full((1,), -1, dtype=torch.int32, device=device)
    _pitched(shape, strides, dynamic)[None, 1](host.to(device), shape[0], out)
    torch.npu.synchronize()
    assert out.item() == span


def _declaration_kernel(form):
    @pl.jit(auto_mutex=True)
    def read_declarations(raw: pl.Ptr[pl.DT_UINT8], src: pl.Tensor[[8, 64], pl.DT_UINT8],
                          dst: pl.Ptr[pl.DT_UINT8]):
        tile_type = pl.TileType(shape=[1, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        tiles = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
        with pl.section_vector():
            middle = pl.tensor_view(src, [2, 0], [4, 64])
            if form == "ptr":
                group = pl.make_tensor_group(raw, [2, 16], dtype=pl.DT_FP16, depth=2)
            elif form == "tensor":
                group = pl.make_tensor_group(middle, [2, 16], [32, 1], dtype=pl.DT_FP16, depth=2)
            elif form == "infer":
                group = pl.make_tensor_group([raw, pl.make_ptr(middle)], [2, 16], [32, 1], dtype=pl.DT_FP16)
            else:
                first = pl.make_tensor(raw, [96])
                group = pl.make_tensor_group((first, middle), [2, 16], [32, 1], dtype=pl.DT_FP16, depth=2)
            out = pl.make_tensor(dst, [2, 16], dtype=pl.DT_FP16)
            tile = tiles.current()
            for i in pl.range(2):
                pl.load(tile, group.next(), [1, 0])
                pl.store(out, tile, [i, 0])
    return read_declarations


@pytest.mark.parametrize("form", ["ptr", "tensor", "infer", "explicit"])
def test_reinterpret_sources_on_declaration(device, form):
    # Exactly representable FP16 data, passed through UINT8 so offsets are independently observable.
    a = torch.arange(256, dtype=torch.float16)
    b = a + 512
    out = torch.empty(64, dtype=torch.uint8, device=device)
    k = _declaration_kernel(form)
    k[None, 1](a.view(torch.uint8).to(device), b.view(torch.uint8).reshape(8, 64).to(device), out)
    torch.npu.synchronize()
    if form == "ptr":
        expected = torch.cat((a[16:32], a[48:64]))
    elif form == "tensor":
        expected = torch.cat((b[96:112], b[144:160]))
    else:
        expected = torch.cat((a[32:48], b[96:112]))
    torch.testing.assert_close(out.cpu(), expected.view(torch.uint8), rtol=0, atol=0)


def _view_offset_kernel(dtype, coordinates, small):
    columns, stride, width = (32, 32, 16) if small else (128, 160, 64)

    @pl.jit(auto_mutex=True)
    def copy_typed_view(src: pl.Ptr[pl.DT_UINT8], dst: pl.Ptr[pl.DT_UINT8], offset: pl.DT_INT64):
        tt = pl.TileType(shape=[1, 64], valid_shape=[1, width], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        tiles = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0])
        with pl.section_vector():
            base = pl.make_tensor(src, [8, columns], [stride, 1], dtype=dtype)
            if coordinates:
                v = pl.tensor_view(base, [offset // stride, offset % stride], [1, width])
            else:
                v = pl.tensor_view(base, offset, [1, width])
            out = pl.make_tensor(dst, [1, width], dtype=dtype)
            tile = tiles.current()
            pl.load(tile, v, [0, 0])
            pl.store(out, tile, [0, 0])
    return copy_typed_view


@pytest.mark.parametrize("dtype", [pl.DT_FP4E2M1, pl.DT_FP4E1M2, pl.DT_FP16], ids=["e2m1", "e1m2", "fp16"])
@pytest.mark.parametrize("coordinates", [False, True], ids=["linear", "coordinates"])
@pytest.mark.parametrize("layout,offsets", [
    ("compact", (70,)),
    ("pitched", (64, 224, 384)),
    pytest.param("compact", (0, 2), marks=pytest.mark.post_smoke, id="byte-boundary"),
])
def test_public_view_bytes(device, dtype, coordinates, layout, offsets):
    small = layout == "compact"
    width = dtype.get_bit()
    host = torch.arange(1280, dtype=torch.float16) if width == 16 else torch.arange(640, dtype=torch.int32).byte()
    data = host.view(torch.uint8)
    src = data.to(device)
    out = torch.empty((16 if small else 64) * width // 8, dtype=torch.uint8, device=device)
    kernel = _view_offset_kernel(dtype, coordinates, small)
    for offset in offsets:
        kernel[None, 1](src, out, offset)
        torch.npu.synchronize()
        start = offset * width // 8
        torch.testing.assert_close(out.cpu(), data[start:start + out.numel()], rtol=0, atol=0)


@pl.jit(auto_mutex=True)
def _shared_matrices(p: pl.Ptr[pl.DT_FP16], plain: pl.Tensor[[64, 64], pl.DT_FP16],
                     product: pl.Tensor[[64, 64], pl.DT_FP32]):
    matrices = pl.make_tensor_group(p, [64, 64], depth=2)
    vec = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[0])
    lhs_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0x00000, mutex_ids=[1])
    rhs_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0x20000, mutex_ids=[2])
    lhs_l0a = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
        addrs=0x0000, mutex_ids=[3])
    rhs_l0b = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right),
        addrs=0x0000, mutex_ids=[4])
    acc_l0c = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0x0000, mutex_ids=[5])
    with pl.section_vector():
        vec_tile = vec.current()
        pl.load(vec_tile, matrices.next(), [0, 0], order=[0, 1])
        pl.store(plain, vec_tile, [0, 0])
    with pl.section_cube():
        lhs, rhs = lhs_l1.current(), rhs_l1.current()
        pl.load(lhs, matrices[1], [0, 0])
        pl.load(rhs, matrices[1], [0, 0], order=[1, 0])
        pl.move(lhs_l0a.current(), lhs)
        pl.move(rhs_l0b.current(), rhs)
        pl.matmul(acc_l0c.current(), lhs_l0a.current(), rhs_l0b.current())
        pl.store(product, acc_l0c.current(), [0, 0])


@pytest.mark.post_smoke
def test_shared_declaration_cube_vector(device):
    a = torch.arange(4096, dtype=torch.int32).remainder(11).reshape(64, 64).half()
    b = (torch.arange(4096, dtype=torch.int32) * 7).remainder(13).reshape(64, 64).half()
    src = torch.stack((a, b)).to(device)
    plain = torch.empty_like(src[0])
    product = torch.empty((64, 64), dtype=torch.float32, device=device)
    _shared_matrices[None, 1](src, plain, product)
    torch.npu.synchronize()
    torch.testing.assert_close(plain.cpu(), a, rtol=0, atol=0)
    torch.testing.assert_close(product.cpu(), b.float() @ b.float().T, rtol=0, atol=0)


@pl.jit(auto_mutex=True)
def _rotate_preloaded_tiles(src: pl.Tensor[[2, 16], pl.DT_FP32], dst: pl.Ptr[pl.DT_FP32]):
    tt = pl.TileType(shape=[1, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    tiles = pl.make_tile_group(type=tt, addrs=0, mutex_ids=[0, 1])
    with pl.section_vector():
        group = pl.make_tensor_group(dst, [1, 16], depth=2)
        pl.load(tiles[0], src, [0, 0])
        pl.load(tiles[1], src, [1, 0])
        pl.store(group.next(), tiles.next(), [0, 0])
        pl.store(group.next(), tiles.next(), [0, 0])


def test_rotate_distinct_tiles_and_tensors(device):
    host = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    out = torch.full_like(host, -1, device=device)
    _rotate_preloaded_tiles[None, 1](host.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), host, rtol=0, atol=0)


@pl.jit(auto_mutex=False)
def _tensor_sequence_depth(p: pl.Ptr[pl.DT_FP32], src: pl.Tensor[[2, 16], pl.DT_FP32], out: pl.Tensor[[5], pl.DT_FP32]):
    with pl.section_vector():
        single = pl.make_tensor_group(src, [1, 16], depth=2)
        view = single[1]
        first = pl.make_tensor(p, [1, 16])
        inferred = pl.make_tensor_group([first, view], [1, 16])
        explicit = pl.make_tensor_group((first, view), [1, 16], depth=2)
        out[0] = view[0, 0]
        out[1] = inferred.next()[0, 0]
        out[2] = inferred.next()[0, 0]
        out[3] = explicit.next()[0, 0]
        out[4] = explicit.next()[0, 0]


def test_inherited_dtype_and_depth(device):
    source = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    raw = torch.full((16,), 87.0, dtype=torch.float32, device=device)
    out = torch.full((5,), -1.0, dtype=torch.float32, device=device)
    _tensor_sequence_depth[None, 1](raw, source.to(device), out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [16, 87, 16, 87, 16]
