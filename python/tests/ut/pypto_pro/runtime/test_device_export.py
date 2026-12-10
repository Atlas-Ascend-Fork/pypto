# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device callables expose the lowered GM effects without creating a host launcher."""

from pypto_pro import interop
from pypto_pro._errors import PyptoProError
import pypto_pro.language as pl
import pytest


@pl.jit(auto_mutex=False)
def pro_double(x: pl.Tensor[[1, 64], pl.DT_FP32], out: pl.Tensor[[1, 64], pl.DT_FP32]):
    tile = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    a = pl.make_tile(tile, addr=0)
    b = pl.make_tile(tile, addr=256)
    with pl.section_vector():
        pl.load(a, x, [0, 0])
        pl.system.bar_all()
        pl.add(b, a, a)
        pl.system.bar_all()
        pl.store(out, b, [0, 0])


def test_export_real_vector_kernel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert interop.inspect_kernel(object()) is None
    assert tuple(interop.inspect_kernel(pro_double).parameters) == ("x", "out")
    kernel = interop.export_device(pro_double, shapes={"x": (1, 64), "out": (1, 64)})
    assert kernel.cores == ("aiv",)
    assert kernel.symbol in kernel.source
    assert kernel.abi_version == 1
    assert [(p.name, p.dtype, p.shape, p.access) for p in kernel.parameters] == [
        ("x", "float", (1, 64), "read"),
        ("out", "float", (1, 64), "write"),
    ]
    assert "pypto_block_meta.h" in dict(kernel.headers)
    assert "__global__" not in kernel.source
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("shapes", [{"x": (1, 64)}, {"x": (2, 32), "out": (1, 64)}])
def test_reject_incompatible_shape(shapes):
    with pytest.raises(PyptoProError):
        interop.export_device(pro_double, shapes=shapes)


def test_scalar_tensor_access_tracks_reads_and_writes():
    @pl.jit(auto_mutex=False)
    def scalar_copy(x: pl.Tensor[[1, 64], pl.DT_FP32], out: pl.Tensor[[1, 64], pl.DT_FP32]):
        with pl.section_vector():
            value = pl.getval(x, 0)
            pl.setval(out, 0, value)

    artifact = interop.export_device(scalar_copy, shapes={"x": (1, 64), "out": (1, 64)})
    assert [p.access for p in artifact.parameters] == ["read", "write"]


def test_target_sections_set_the_callable_topology():
    @pl.jit(auto_mutex=False)
    def cube_only():
        with pl.section_cube():
            pl.system.bar_all()

    @pl.jit(auto_mutex=False)
    def mixed_sections():
        with pl.section_cube():
            pl.system.bar_all()
        with pl.section_vector():
            pl.system.bar_all()

    assert interop.export_device(cube_only, shapes={}).cores == ("aic",)
    mixed = interop.export_device(mixed_sections, shapes={})
    assert mixed.cores == ("aic", "aiv")
    assert "#define PYPTO_DEVICE_CALLABLE_AIV_LANES 2" in mixed.source
