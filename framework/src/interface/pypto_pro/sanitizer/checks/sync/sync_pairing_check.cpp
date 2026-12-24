/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/sync/sync_pairing_check.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace pypto::sanitizer::checks::sync_pairing {

namespace {

struct SyncKey {
    uint32_t region;
    uint32_t set_pipe;
    uint32_t wait_pipe;
    int32_t event_id;

    bool operator==(const SyncKey& other) const
    {
        return region == other.region && set_pipe == other.set_pipe && wait_pipe == other.wait_pipe &&
               event_id == other.event_id;
    }
};

std::string SyncKeyIdentity(const SyncKey& key)
{
    return GroupKey({Key(key.region), Key(key.set_pipe), Key(key.wait_pipe), Key(key.event_id)});
}

std::string SyncKeyDescription(const SyncKey& key)
{
    return Format("region={}, event_id={}, set_pipe={}, wait_pipe={}", key.region, key.event_id, PipeName(key.set_pipe),
                  PipeName(key.wait_pipe));
}

} // namespace

std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    struct State {
        SyncKey key;
        bool expecting_src = true;
        uint32_t pending_src_line = 0;
    };
    // Insertion-ordered like the Python dict: the end-of-stream sweep reports the keys in this order
    std::vector<State> state;
    std::vector<Finding> findings;
    for (const auto& stamped : records) {
        const auto& record = stamped.record;
        const SyncKey key{stamped.region, record.set_pipe, record.wait_pipe, record.event_id};
        auto found = std::find_if(state.begin(), state.end(), [&](const State& entry) { return entry.key == key; });
        if (found == state.end()) {
            found = state.insert(state.end(), State{key, true, stamped.line});
        }
        State& entry = *found;
        const bool is_src = record.is_src != 0;
        if (entry.expecting_src) {
            if (!is_src) {
                const auto message = Format(
                    "sync_dst on {} waits for a flag no sync_src has set (deadlock: the wait never completes)",
                    SyncKeyDescription(key));
                findings.push_back(
                    ctx.MakeFinding(stamped.line, "SYNC_UNPAIRED_DST", message,
                                    "Every sync_dst must be preceded by a matching sync_src with the same "
                                    "set_pipe, wait_pipe and event_id",
                                    SyncKeyIdentity(key), "WAIT"));
            } else {
                entry.expecting_src = false;
                entry.pending_src_line = stamped.line;
            }
        } else if (is_src) {
            const auto message = Format("sync_src on {} fires again before the previous sync_dst consumed the event "
                                        "(the pending flag is overwritten)",
                                        SyncKeyDescription(key));
            findings.push_back(ctx.MakeFinding(stamped.line, "SYNC_EVENT_REUSE", message,
                                               "The same event_id may only be reused after its sync_dst has "
                                               "completed the wait",
                                               SyncKeyIdentity(key)));
            entry.pending_src_line = stamped.line;
        } else {
            entry.expecting_src = true;
        }
    }
    for (const auto& entry : state) {
        if (entry.expecting_src || !ctx.RegionComplete(entry.key.region)) {
            continue;
        }
        const auto message = Format("sync_src on {} sets a flag no sync_dst waits for "
                                    "(data race: the consumer runs unordered against the producer)",
                                    SyncKeyDescription(entry.key));
        findings.push_back(ctx.MakeFinding(entry.pending_src_line, "SYNC_UNPAIRED_SRC", message,
                                           "Every sync_src must be followed by a matching sync_dst with the same "
                                           "set_pipe, wait_pipe and event_id",
                                           SyncKeyIdentity(entry.key)));
    }
    return findings;
}

} // namespace pypto::sanitizer::checks::sync_pairing
