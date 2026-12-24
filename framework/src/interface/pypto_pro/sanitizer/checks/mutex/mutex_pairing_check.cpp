/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/mutex/mutex_pairing_check.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace pypto::sanitizer::checks::mutex_pairing {

namespace {

struct MutexKey {
    uint32_t region;
    uint32_t mutex_id;
    uint32_t pipe;

    bool operator==(const MutexKey& other) const
    {
        return region == other.region && mutex_id == other.mutex_id && pipe == other.pipe;
    }
};

std::string MutexKeyIdentity(const MutexKey& key)
{
    return GroupKey({Key(key.region), Key(key.mutex_id), Key(key.pipe)});
}

std::string MutexKeyDescription(const MutexKey& key)
{
    return Format("mutex_id={}, pipe={}, region={}", key.mutex_id, PipeName(key.pipe), key.region);
}

} // namespace

std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    struct Pending {
        MutexKey key;
        uint32_t line;
    };
    // Insertion-ordered like the Python dict: the final sweep reports the pending keys in this order
    std::vector<Pending> pending;
    std::vector<MutexKey> blocked;
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& record = stamped.record;
        const MutexKey key{stamped.region, record.mutex_id, record.pipe};
        // A double lock stalls the pipe for good, so later records of this key never execute
        if (std::find(blocked.begin(), blocked.end(), key) != blocked.end()) {
            continue;
        }
        const auto held = std::find_if(pending.begin(), pending.end(),
                                       [&](const Pending& entry) { return entry.key == key; });
        if (record.is_lock != 0) {
            if (held != pending.end()) {
                const auto message = Format("mutex_lock({}) executes before the previous lock was unlocked and will "
                                            "block this pipe permanently",
                                            MutexKeyDescription(key));
                findings.push_back(ctx.MakeFinding(stamped.line, "MUTEX_DOUBLE_LOCK", message,
                                                   "A mutex key must alternate lock and unlock; do not lock the same "
                                                   "(region, mutex_id, pipe) twice",
                                                   MutexKeyIdentity(key), "LOCK"));
                blocked.push_back(key);
                pending.erase(held);
            } else {
                pending.push_back({key, stamped.line});
            }
            continue;
        }
        if (held != pending.end()) {
            pending.erase(held);
            continue;
        }
        const auto message = Format("mutex_unlock({}) without a preceding mutex_lock", MutexKeyDescription(key));
        findings.push_back(ctx.MakeFinding(stamped.line, "MUTEX_UNLOCK_BEFORE_LOCK", message,
                                           "Every mutex_unlock must be paired with a mutex_lock on the same "
                                           "(region, mutex_id, pipe)",
                                           MutexKeyIdentity(key)));
    }
    for (const auto& entry : pending) {
        if (!ctx.RegionComplete(entry.key.region)) {
            continue;
        }
        const auto message = Format("mutex_lock({}) never unlocked", MutexKeyDescription(entry.key));
        findings.push_back(ctx.MakeFinding(entry.line, "UNPAIRED_MUTEX_LOCK", message,
                                           "Every mutex_lock must be followed by a mutex_unlock on the same "
                                           "(region, mutex_id, pipe)",
                                           MutexKeyIdentity(entry.key)));
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::mutex_pairing
