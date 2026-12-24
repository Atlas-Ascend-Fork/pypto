/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_INCLUDE_PYPTO_SANITIZER_H_
#define PYPTO_PRO_INCLUDE_PYPTO_SANITIZER_H_

#include <cstdint>
#include <tilefwk/sanitizer_constants.h>
#include <pypto_block_meta.h>

// Device-side writer of the two-phase commit log; a kernel entry and a SIMT callee need different qualifiers

// Base of this core's region. AIV regions follow the AIC range; Vector and SIMT share the AIV region
template <bool kIsVector>
__aicore__ inline __gm__ int8_t* PyptoSanitizerLogRegion(__gm__ int8_t* log, uint32_t capacity)
{
    if (log == nullptr) {
        return log;
    }
    uint32_t region = __pypto_block_idx_value();
    if constexpr (kIsVector) {
        region = __pypto_block_num_value() + region;
    }
    return log + static_cast<uint64_t>(region) *
                     (static_cast<uint64_t>(capacity) + pypto::ir::kSanitizerRegionHeaderWords) * sizeof(uint32_t);
}

#define PYPTO_SANITIZER_WRITE_RECORD_BODY(FENCE)                                                                       \
    {                                                                                                                  \
        __gm__ uint32_t* base = reinterpret_cast<__gm__ uint32_t*>(log);                                               \
        __gm__ uint32_t* payload = base + pypto::ir::kSanitizerRegionHeaderWords;                                      \
        const uint32_t cap = static_cast<uint32_t>(capacity);                                                          \
        constexpr uint32_t marker = pypto::ir::kSanitizerCommitMarkerWords;                                            \
        const uint32_t recordWords = count + marker;                                                                   \
        atomicAdd(base + static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::AttemptedRecords), 1u);          \
        __gm__ uint32_t* reserved = base +                                                                             \
                                    static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::ReservedWords);       \
        uint32_t offset = atomicCAS(reserved, 0u, 0u);                                                                 \
        /* others may have reserved since offset was read */                                                           \
        while (offset <= cap && recordWords <= cap - offset) {                                                         \
            const uint32_t seen = atomicCAS(reserved, offset, offset + recordWords);                                   \
            if (seen == offset) {                                                                                      \
                break;                                                                                                 \
            }                                                                                                          \
            offset = seen;                                                                                             \
        }                                                                                                              \
        if (offset <= cap && recordWords <= cap - offset) {                                                            \
            __gm__ uint32_t* recordMarker = payload + offset;                                                          \
            __gm__ uint32_t* record = recordMarker + marker;                                                           \
            uint32_t sum = 0u;                                                                                         \
            for (uint32_t i = 0u; i < count; ++i) {                                                                    \
                atomicExch(record + i, words[i]);                                                                      \
                sum += words[i];                                                                                       \
            }                                                                                                          \
            atomicExch(recordMarker + 1u, count);                                                                      \
            atomicExch(recordMarker + 2u, sum);                                                                        \
            /* make the body visible before the ready word */                                                          \
            FENCE;                                                                                                     \
            atomicExch(recordMarker, offset + 1u);                                                                     \
            FENCE;                                                                                                     \
            /* advance the frontier up to the first unpublished record */                                              \
            __gm__ uint32_t* committed = base +                                                                        \
                                         static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::CommittedWords); \
            uint32_t front = atomicCAS(committed, 0u, 0u);                                                             \
            while (front <= cap && marker <= cap - front) {                                                            \
                __gm__ uint32_t* next = payload + front;                                                               \
                if (atomicCAS(next, 0u, 0u) != front + 1u) {                                                           \
                    break;                                                                                             \
                }                                                                                                      \
                const uint32_t length = atomicCAS(next + 1u, 0u, 0u);                                                  \
                if (length < 2u || length > cap - front - marker) {                                                    \
                    break;                                                                                             \
                }                                                                                                      \
                const uint32_t end = front + marker + length;                                                          \
                const uint32_t previous = atomicCAS(committed, front, end);                                            \
                if (previous == front) {                                                                               \
                    atomicAdd(base + static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::CommittedRecords),   \
                              1u);                                                                                     \
                    front = end;                                                                                       \
                } else {                                                                                               \
                    front = previous;                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
        } else {                                                                                                       \
            atomicAdd(base + static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::DroppedRecords), 1u);        \
            atomicExch(base + static_cast<uint32_t>(pypto::ir::SanitizerRegionHeaderField::State),                     \
                       pypto::ir::kSanitizerRegionOverflow);                                                           \
        }                                                                                                              \
        FENCE;                                                                                                         \
    }

__aicore__ inline void PyptoSanitizerWriteRecord(__gm__ int8_t* log, uint32_t capacity, const uint32_t* words,
                                                 uint32_t count) PYPTO_SANITIZER_WRITE_RECORD_BODY(dsb(DSB_DDR))

#if defined(__DAV_VEC__)
    __simt_callee__
    inline void PyptoSanitizerWriteRecordSimt(__gm__ int8_t* log, uint32_t capacity, const uint32_t* words,
                                              uint32_t count) PYPTO_SANITIZER_WRITE_RECORD_BODY(__threadfence())
#endif

#undef PYPTO_SANITIZER_WRITE_RECORD_BODY

// The generated code makes one call per record and passes the record head and the fields as arguments
#define PYPTO_SANITIZER_LOG_BODY(WRITER)                             \
    {                                                                \
        if (log == nullptr) {                                        \
            return;                                                  \
        }                                                            \
        const uint32_t record[] = {static_cast<uint32_t>(words)...}; \
        WRITER(log, capacity, record, sizeof...(Words));             \
    }

        template <typename... Words>
        __aicore__ inline void PyptoSanitizerLog(__gm__ int8_t* log, uint32_t capacity, Words... words)
            PYPTO_SANITIZER_LOG_BODY(PyptoSanitizerWriteRecord)

#if defined(__DAV_VEC__)
                template <typename... Words>
                __simt_callee__ inline void PyptoSanitizerLogSimt(__gm__ int8_t* log, uint32_t capacity, Words... words)
                    PYPTO_SANITIZER_LOG_BODY(PyptoSanitizerWriteRecordSimt)
#endif

#undef PYPTO_SANITIZER_LOG_BODY

#endif // PYPTO_PRO_INCLUDE_PYPTO_SANITIZER_H_
