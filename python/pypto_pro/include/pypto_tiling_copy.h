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

#ifndef CONST_TILING
namespace pypto::tiling {

#if defined(__DAV_CUBE__)
template <typename Tiling>
__aicore__ inline void LoadCube(Tiling& tiling, __gm__ uint8_t* src)
{
    constexpr uint32_t tilingBytes = sizeof(Tiling);
    copy_data_align64(reinterpret_cast<uint8_t*>(&tiling), src, tilingBytes);
}
#endif

#if defined(__DAV_VEC__)
template <typename Tiling>
__aicore__ inline void LoadVector(Tiling& tiling, __gm__ uint8_t* src)
{
    auto* dst = reinterpret_cast<uint8_t*>(&tiling);
    constexpr uint32_t tilingBytes = sizeof(Tiling);
#if defined(__ENABLE_VEC_TAIL_TILING_COPY__) && (__NPU_ARCH__ == 3510)
#ifdef __ASC_DISABLE_RESERVED_UBUF__
#error "Tail tiling copy requires the reserved UB"
#endif
    // The 3510 mixed kernel reserves the last 8 KiB of UB for staging tiling data.
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(248 * 1024));
    constexpr uint32_t chunkBytes = 8 * 1024;
    for (uint32_t offset = 0; offset < tilingBytes; offset += chunkBytes) {
        const uint32_t remaining = tilingBytes - offset;
        const uint32_t count = remaining < chunkBytes ? remaining : chunkBytes;
        copy_gm_to_ubuf_align_v2(scratch, src + offset, 0, 1, count, 0, 0, false, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        copy_data_align64(dst + offset, scratch, count);
        // Finish the scalar read before MTE2 overwrites the same scratch for the next chunk.
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
#else
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(get_imm(0));
    constexpr uint32_t burstBytes = (tilingBytes + 31) / 32 * 32;
#if __NPU_ARCH__ == 9201
    copy_gm_to_ubuf_align_v2(scratch, src, 0, 1, burstBytes, 0, 0, false, false, 0, 0, 0, false);
#else
    copy_gm_to_ubuf_align_v2(scratch, src, 0, 1, burstBytes, 0, 0, false, 0, 0, 0);
#endif
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_data_align64(dst, scratch, tilingBytes);
#endif
    // The next tiling parameter or kernel operation may reuse the UB scratch.
    pipe_barrier(PIPE_ALL);
}
#endif

} // namespace pypto::tiling
#endif
