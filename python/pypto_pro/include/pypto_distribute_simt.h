/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cstdint>
#include <tilefwk/distribute_context.h>

#if defined(__DAV_VEC__)
namespace pypto::dist {

// SIMT-callable variant for MIX SIMT VFs and their callees. Invalid region,
// peer, or missing UB_MEM mapping traps the device.
__simt_callee__ inline __gm__ uint8_t* RemotePtrSimt(__gm__ Window* win, int64_t local_ptr, int32_t peer)
{
    __gm__ RegionEntry* table = reinterpret_cast<__gm__ RegionEntry*>(win->region_table);
    int64_t offset = 0;
    int32_t region = -1;
    for (int32_t i = 0; i < win->num_regions; ++i) {
        const int64_t base = table[i].remote_ptrs[win->rank];
        if (base != 0 && local_ptr >= base && local_ptr - base < table[i].size) {
            offset = local_ptr - base;
            region = i;
            break;
        }
    }
    if (region < 0 || peer < 0 || peer >= win->nrank) {
        __builtin_cce_trap();
        return nullptr;
    }
    const int64_t base = table[region].remote_ptrs[peer];
    if (base == 0) {
        __builtin_cce_trap();
        return nullptr;
    }
    return reinterpret_cast<__gm__ uint8_t*>(base + offset);
}

} // namespace pypto::dist
#endif
