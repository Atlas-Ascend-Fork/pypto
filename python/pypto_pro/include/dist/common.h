/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#pragma once

#include <cstddef>
#include <cstdint>

#define __noinline __attribute__((noinline))

// The CANN device headers must come before pypto_assert.h: both CANN and PyPTO's
// vendored debug headers define the same debug globals, and only the PyPTO copy defers
// to the CANN include guards, so CANN has to be seen first.
#if defined(__DAV_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator_sys_var_intf.h"
#include "hcomm/hcomm.h"
#include "c_api/vector_datamove/vector_datamove.h"
#define PYPTO_DIST_HAVE_HCOMM 1
#endif

#include <pypto_assert.h>

#if defined(__DAV_VEC__)
namespace pypto::dist {

// Lightweight poll/barrier backoff. Inline nops only: AscendC::Nop<N>() wraps the nops
// in PipeBarrier<PIPE_ALL>, which is not a lightweight relaxation.
// Small counts unroll fully. Large counts repeat 64-nop chunks (rounded down to a multiple
// of 64): a non-unrolled loop costs ~10 extra control instructions per iteration, so a
// per-nop loop is far too slow.
template <int32_t kRelaxNopCount>
__aicore__ inline void Relax()
{
    constexpr int32_t kUnrollLimit = 64;
    if constexpr (kRelaxNopCount <= kUnrollLimit) {
#pragma unroll
        for (int32_t i = 0; i < kRelaxNopCount; ++i) {
            asm volatile("nop");
        }
    } else {
#pragma unroll 1
        for (int32_t i = 0; i < kRelaxNopCount / kUnrollLimit; ++i) {
#pragma unroll
            for (int32_t j = 0; j < kUnrollLimit; ++j) {
                asm volatile("nop");
            }
        }
    }
}

__aicore__ inline bool CounterBefore(uint32_t current, uint32_t target)
{
    const uint32_t distance = target - current;
    return distance != 0U && distance < 0x80000000U;
}

__aicore__ inline constexpr uint16_t bswap16(uint16_t value) { return __builtin_bswap16(value); }

__aicore__ inline constexpr uint32_t bswap32(uint32_t value) { return __builtin_bswap32(value); }

__aicore__ inline constexpr uint64_t bswap64(uint64_t value) { return __builtin_bswap64(value); }

__aicore__ inline constexpr uint64_t PackWords(uint32_t low, uint32_t high)
{
    return low | (static_cast<uint64_t>(high) << 32U);
}

#if defined(PYPTO_DIST_HAVE_HCOMM)
constexpr uint32_t kDistWqebbBytes = 64U;
constexpr uint32_t kDistNearFullThreshold = 10U;
constexpr uint32_t kDistReclaimBatch = 32U;

// Cross-AIV channel lock word values (the vendor ChannelEntity protocol: free = 0,
// held = 1) and the contended-retry backoff.
constexpr uint32_t kDistLockFree = 0U;
constexpr uint32_t kDistLockHeld = 1U;
constexpr uint32_t kDistLockBackoff = 800U;
#endif

} // namespace pypto::dist
#endif
