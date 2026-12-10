/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pld_window_host.h
 * \brief Host-only helpers shared by libpypto_comm and its unit tests.
 *
 * No ACL/HCCL/dlog dependency. The domain pool is sized only from the
 * PYPTO_COMM_BUFFSIZE byte string passed in; HCCL_BUFFSIZE is not an input.
 */

#ifndef PYPTO_COMM_PLD_WINDOW_HOST_H
#define PYPTO_COMM_PLD_WINDOW_HOST_H

#include "pypto/comm/pld_window.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace pypto {
namespace pld {

inline constexpr uint64_t kRegionAlign = PYPTO_COMM_REGION_ALIGN;
inline constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultPoolMiB = 200ULL;
inline constexpr uint64_t kDefaultPoolBytes = kDefaultPoolMiB * kBytesPerMiB;

inline uint64_t AlignUp(uint64_t value, uint64_t align) { return (value + align - 1) / align * align; }

inline uint64_t ParsePositiveU64(const char* text, bool* ok)
{
    // Whole string, digits only. A sign, a suffix ("200MB", "12abc"), or a value
    // that cannot be 32-byte aligned without wrapping is not a usable size.
    if (text == nullptr || text[0] < '1' || text[0] > '9') {
        *ok = false;
        return 0;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    const uint64_t alignHeadroom = kRegionAlign - 1;
    if (errno == ERANGE || end == text || *end != '\0' || value == 0 ||
        value > std::numeric_limits<uint64_t>::max() - alignHeadroom) {
        *ok = false;
        return 0;
    }
    *ok = true;
    return static_cast<uint64_t>(value);
}

struct PoolBytes {
    uint64_t bytes = 0;
    bool invalid = false; // non-empty PYPTO_COMM_BUFFSIZE that could not be used
};

// pyptoCommBuffsize is the PYPTO_COMM_BUFFSIZE value (nullptr when unset).
inline PoolBytes ResolvePoolBytes(const char* pyptoCommBuffsize)
{
    PoolBytes out;
    bool ok = false;
    if (pyptoCommBuffsize != nullptr) {
        const uint64_t bytes = ParsePositiveU64(pyptoCommBuffsize, &ok);
        if (ok) {
            out.bytes = AlignUp(bytes, kRegionAlign);
            return out;
        }
        out.invalid = true;
    }
    out.bytes = AlignUp(kDefaultPoolBytes, kRegionAlign);
    return out;
}

// Copy the prefix the caller asked for. Fields past structSize stay untouched.
// structSize is the first field, so save it before the copy and write back the
// byte count actually published; otherwise the library sizeof overwrites it.
inline void PublishWindowInfo(const PyptoCommWindowInfo& full, PyptoCommWindowInfo* out)
{
    const uint32_t callerSize = out->structSize;
    const size_t bytes = std::min<size_t>(callerSize, sizeof(full));
    if (bytes > 0) {
        std::memcpy(out, &full, bytes);
    }
    if (bytes >= sizeof(uint32_t)) {
        out->structSize = static_cast<uint32_t>(bytes);
    }
}

// multi-issuer reports the resolved AIV cap; per-peer reports one jetty per remote rank.
inline int32_t EffectiveJettyCount(bool multiIssuer, int32_t numJetties, size_t channelCount)
{
    return multiIssuer ? numJetties : static_cast<int32_t>(channelCount);
}

} // namespace pld
} // namespace pypto

#endif // PYPTO_COMM_PLD_WINDOW_HOST_H
