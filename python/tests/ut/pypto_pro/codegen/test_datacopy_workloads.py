# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the device workloads' cache hints and compact column layout."""

import re

from st.pypto_pro.frontend.datacopy import test_column_access_variant, test_l2_cache_mode


def test_l2_cache_mode_cube_hints(assert_kernel_source):
    source = assert_kernel_source(test_l2_cache_mode.l2_cache_mode_cube_kernel)
    assert "TLOAD<TLoadL2Hint::NotAllocKeep>" in source
    assert "TLOAD<TLoadL2Hint::NormalLastVictim>" in source
    assert "TSTORE<TStoreL2Hint::NormalPersistent" in source


def test_l2_cache_mode_vector_hints(assert_kernel_source):
    source = assert_kernel_source(test_l2_cache_mode.l2_cache_mode_vector_kernel)
    assert "TLOAD<TLoadL2Hint::NormalFirstVictim>" in source
    assert "TSTORE<TStoreL2Hint::NotAllocClean" in source


def test_compact_column_tile_is_emitted(assert_kernel_source):
    # A contiguous transfer also round-trips if codegen silently drops compact=1.
    source = assert_kernel_source(test_column_access_variant._compact_column_kernel)
    column_type = re.search(
        r"using _tg_column_group_tiles_0_0_Type = SyncedTile<(Tile<[^;]*>), [0-9]+>;", source
    )
    assert column_type is not None
    assert "BLayout::ColMajor" in column_type.group(1)
    assert "CompactMode::Normal" in column_type.group(1)
