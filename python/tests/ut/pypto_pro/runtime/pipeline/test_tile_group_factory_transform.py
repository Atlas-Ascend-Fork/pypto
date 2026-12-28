# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Factory and inline declarations must yield the same cross-core handshake."""

from pipeline_test_common import transform
import pytest
from st.pypto_pro.frontend.auto_pipeline.test_tile_group_factory import _kernel


def _split_off_the_declaration(generated: str) -> tuple:
    """The generated lines, with the one that binds ``sh`` held back.

    The transform never rewrites a declaration -- it only adds its own statements beside it --
    so the declaration is the one line that legitimately differs between the variants.
    """
    kept, declaration = [], []
    for line in generated.splitlines():
        (declaration if line.strip().startswith("sh = ") else kept).append(line)
    return kept, declaration


def _handshake(generated: str) -> list:
    return [line.strip() for line in generated.splitlines() if "_cross_core(" in line]


@pytest.mark.parametrize(
    "how",
    [
        "factory",       # a factory of this module's own, configured from names the kernel lacks
        "factory_arg",   # the base address comes in as an argument
        "imported",      # the factory lives in another module, like fag_buffers.py
    ],
)
def test_a_factory_declared_group_is_handed_over_like_an_inline_one(how):
    inline = transform(_kernel("inline", f"tgf_inline_{how}")).source
    assert _handshake(inline), "the inline twin emits no handshake, so there is nothing to match"

    expected, inline_declaration = _split_off_the_declaration(inline)
    produced, factory_declaration = _split_off_the_declaration(transform(_kernel(how, f"tgf_{how}")).source)
    assert len(inline_declaration) == 1 and len(factory_declaration) == 1
    assert produced == expected
