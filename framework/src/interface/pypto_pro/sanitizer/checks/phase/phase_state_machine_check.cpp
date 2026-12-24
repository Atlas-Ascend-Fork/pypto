/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/sanitizer/checks/phase/phase_state_machine_check.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common.h"
#include "ir/kind_traits.h"
#include "ir/memory_space.h"
#include "ir/memref.h"
#include "ir/op_attr_types.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto::sanitizer::checks::phase_state_machine {

using ir::collectors::Int64Const;
using ir::collectors::RuntimeTileAddr;
using ir::collectors::TileDim;

ir::StmtPtr Detection::CollectPhase(CollectorContext& ctx, const ir::CallPtr& call, ir::PhaseOpKind kind,
                                    uint32_t accTileIdx, int32_t accSrcIdx)
{
    if (kind == ir::PhaseOpKind::Matmul && call->args_.size() == NUM_VALUE_4) {
        kind = ir::PhaseOpKind::MatmulBias;
    }
    // Every op with a tile in Acc gets a phase record, phase-less ones included; acc_addr is the runtime Tile address
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accTileIdx < call->args_.size())
        << "sanitizer: " << call->name_ << " phase record tile index " << accTileIdx << " out of range [0, "
        << call->args_.size() << ")";
    auto tileType = ir::As<ir::TileType>(call->args_[accTileIdx]->GetType());
    if (tileType == nullptr)
        return nullptr;
    auto memref = tileType->memref_.has_value() ? *tileType->memref_ : nullptr;
    if (memref == nullptr)
        return nullptr;
    if (memref->GetMemorySpace() != ir::MemorySpace::Acc)
        return nullptr;
    const int phase = call->GetKwarg<int>("phase", 0);
    auto accAddr = RuntimeTileAddr(call->args_[accTileIdx]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accAddr != nullptr)
        << "sanitizer: Acc tile has no resolvable phase address";
    ir::ExprPtr accSrcAddr = Int64Const(-1);
    // Non-accumulating operations have no pair of tile views to compare
    std::array<ir::ExprPtr, NUM_VALUE_4> accValidShapes;
    accValidShapes.fill(Int64Const(-1));
    if (accSrcIdx >= 0) {
        const auto srcIdx = static_cast<uint32_t>(accSrcIdx);
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, srcIdx < call->args_.size())
            << "sanitizer: " << call->name_ << " accumulator source index " << srcIdx << " out of range [0, "
            << call->args_.size() << ")";
        auto accType = ir::As<ir::TileType>(call->args_[srcIdx]->GetType());
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accType != nullptr)
            << "sanitizer: " << call->name_ << " accumulator source is not a Tile";
        auto accMemref = accType->memref_.has_value() ? *accType->memref_ : nullptr;
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accMemref != nullptr)
            << "sanitizer: " << call->name_ << " accumulator source has no memref";
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                                accMemref->GetMemorySpace() == ir::MemorySpace::Acc)
            << "sanitizer: " << call->name_ << " accumulator source is not in Acc memory";
        accSrcAddr = RuntimeTileAddr(call->args_[srcIdx]);
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accSrcAddr != nullptr)
            << "sanitizer: accumulator source has no resolvable phase address";
        const auto& dst = call->args_[accTileIdx];
        const auto& src = call->args_[srcIdx];
        // valid_shape can change after declaration or through a TileGroup slot
        accValidShapes = {TileDim(dst, 0), TileDim(dst, 1), TileDim(src, 0), TileDim(src, 1)};
    }
    return ctx.Log<ir::PhaseAccessRecord>(call, Int64Const(static_cast<int64_t>(kind)), Int64Const(phase), accAddr,
                                          accSrcAddr, accValidShapes[0], accValidShapes[1], accValidShapes[2],
                                          accValidShapes[3]);
}

namespace {

// Phase record constants; the op kinds are the wire values declared in sanitizer_layout.h
constexpr uint32_t PHASE_UNSPECIFIED = static_cast<uint32_t>(ir::AccPhase::Unspecified);
constexpr uint32_t PHASE_PARTIAL = static_cast<uint32_t>(ir::AccPhase::Partial);
constexpr uint32_t PHASE_FINAL = static_cast<uint32_t>(ir::AccPhase::Final);
constexpr std::array<uint32_t, 5> PHASE_WRITE_KINDS{
    static_cast<uint32_t>(ir::PhaseOpKind::Matmul), static_cast<uint32_t>(ir::PhaseOpKind::MatmulAcc),
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulBias), static_cast<uint32_t>(ir::PhaseOpKind::MatmulMx),
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulMxAcc)}; // matmul family (dst Acc tile)
constexpr std::array<uint32_t, 2> PHASE_ACC_KINDS{
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulAcc),
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulMxAcc)}; // matmul_acc / matmul_mx_acc: accumulate
constexpr std::array<uint32_t, 1> PHASE_BIAS_KINDS{
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulBias)}; // matmul with bias: initializes L0C (chain head only)
constexpr std::array<uint32_t, 2> PHASE_OVERWRITE_KINDS{
    static_cast<uint32_t>(ir::PhaseOpKind::Matmul),
    static_cast<uint32_t>(ir::PhaseOpKind::MatmulMx)}; // matmul / matmul_mx: overwrite (chain head only)
constexpr int32_t PHASE_NO_ACC_SRC_ADDR = -1;

constexpr uint32_t PHASE_EXPECT_WRITE = 0;
constexpr uint32_t PHASE_EXPECT_READ = 1;

template <size_t N>
bool IsKind(uint32_t op_kind, const std::array<uint32_t, N>& kinds)
{
    return std::find(kinds.begin(), kinds.end(), op_kind) != kinds.end();
}

// Python's dict.setdefault: entries keep first-seen key order, the order Python iterates a dict in
template <typename Key, typename Value>
Value& SetDefault(std::vector<std::pair<Key, Value>>& entries, Key key)
{
    const auto found = std::find_if(entries.begin(), entries.end(),
                                    [key](const std::pair<Key, Value>& entry) { return entry.first == key; });
    if (found == entries.end()) {
        entries.emplace_back(key, Value{});
        return entries.back().second;
    }
    return found->second;
}

// A phase finding anchored to one exact record
struct PhaseIssue {
    Finding finding;
    size_t record_index = 0;
};

// Result of a phase check that may make later records unreachable
struct PhaseCheckResult {
    std::optional<PhaseIssue> issue;
    bool fatal = false;
};

struct KChainState {
    bool round_has_write = false;
    bool chain_closed = false;
};

// One normalized record consumed by the unified phase scanner
struct PhaseToken {
    size_t record_index = 0;
    uint32_t region = 0;
    ir::PhaseAccessRecord record{};
    uint32_t line = 0;
    bool is_write = false;
    bool is_phased = false;
};

// All state that belongs to one (region, acc_addr) timeline
struct PhaseAccState {
    bool seen_phased_write = false;
    bool seen_unspec_write = false;
    bool seen_unspec_read = false;
    uint32_t flag = PHASE_EXPECT_WRITE;
    std::optional<PhaseToken> flag_set_by;
    KChainState kchain;
    bool blocked = false;
};

// All phase timelines owned by one execution region; acc_states is keyed by the Acc tile address
struct PhaseRegionState {
    std::vector<std::pair<int32_t, PhaseAccState>> acc_states;
};

std::string TileDesc(const PhaseToken& token)
{
    return Format("region {}, Acc tile 0x{}", token.region, Hex(token.record.acc_addr));
}

// Every phase finding is identified by its (region, acc_addr) timeline
PhaseIssue MakePhaseIssue(const PhaseToken& token, const ReplayContext& ctx, const char* kind, std::string message,
                          const char* hint, std::vector<std::string> identity = {})
{
    std::vector<std::string> key{Key(token.region), Key(token.record.acc_addr)};
    key.insert(key.end(), identity.begin(), identity.end());
    const char* stop = std::string_view(kind) == "PHASE_DEADLOCK" ? "WAIT" : "";
    return PhaseIssue{ctx.MakeFinding(token.line, kind, std::move(message), hint, GroupKey(key), stop),
                      token.record_index};
}

std::optional<PhaseIssue> CheckInPlaceAccContract(const PhaseToken& token, const ReplayContext& ctx)
{
    const auto& rec = token.record;
    if (!IsKind(rec.op_kind, PHASE_ACC_KINDS)) {
        return std::nullopt;
    }
    if (rec.acc_src_addr == PHASE_NO_ACC_SRC_ADDR) {
        return std::nullopt;
    }
    const bool addr_differs = rec.acc_addr != rec.acc_src_addr;
    const bool shape_differs = rec.acc_valid_rows != rec.acc_src_valid_rows ||
                               rec.acc_valid_cols != rec.acc_src_valid_cols;
    if (!addr_differs && !shape_differs) {
        return std::nullopt;
    }
    const auto addr_detail = Format("dst=0x{}, acc=0x{}", Hex(rec.acc_addr), Hex(rec.acc_src_addr));
    const auto shape_detail = Format("dst={}, acc={}", PyTuple({rec.acc_valid_rows, rec.acc_valid_cols}),
                                     PyTuple({rec.acc_src_valid_rows, rec.acc_src_valid_cols}));
    const std::string tile_desc = TileDesc(token);
    std::string message;
    if (addr_differs && shape_differs) {
        message = Format("{}: dst_tile and acc_tile differ in both address and valid_shape: address {}; valid_shape {}",
                         tile_desc, addr_detail, shape_detail);
    } else if (addr_differs) {
        message = Format("{}: dst_tile and acc_tile differ in address: {}", tile_desc, addr_detail);
    } else {
        message = Format("{}: dst_tile and acc_tile differ in valid_shape: {}", tile_desc, shape_detail);
    }
    // Per-record mismatch values ride in the key so distinct violations stay visible
    return MakePhaseIssue(token, ctx, "PHASE_MISMATCH", message, "dst_tile and acc_tile must be the same Tile",
                          {Key(rec.acc_src_addr), Key(rec.acc_valid_rows), Key(rec.acc_valid_cols),
                           Key(rec.acc_src_valid_rows), Key(rec.acc_src_valid_cols)});
}

PhaseIssue ModeMixWriteIssue(const PhaseToken& token, const std::string& tile_desc, const ReplayContext& ctx)
{
    return MakePhaseIssue(
        token, ctx, "PHASE_MISMATCH",
        Format("{}: matmul ops mix phase and phase-less writes on one block -- the hardware unit_flag handshake "
               "and the software sync do not order against each other (silent wrong result)",
               tile_desc),
        "A K chain must run under one sync regime: either every matmul block uses AccPhase, or none does");
}

PhaseIssue ModeMixReadIssue(const PhaseToken& token, const std::string& tile_desc, const ReplayContext& ctx)
{
    return MakePhaseIssue(
        token, ctx, "PHASE_MISMATCH",
        Format("{}: matmul uses phase (hardware unit_flag sync) while a store/move on the same block omits STPhase "
               "(software sync) -- the two mechanisms mix and Fixpipe may read data before the matmul finishes",
               tile_desc),
        "When any matmul of a chain uses phase, the consuming store/move must use STPhase as well");
}

PhaseCheckResult CheckRoundWriteModeMix(PhaseAccState& state, const PhaseToken& token, const ReplayContext& ctx)
{
    const std::string tile_desc = TileDesc(token);
    std::optional<PhaseIssue> issue;
    bool fatal = false;

    if (token.is_write) {
        const bool opposite_write_seen = token.is_phased ? state.seen_unspec_write : state.seen_phased_write;
        if (opposite_write_seen) {
            issue = ModeMixWriteIssue(token, tile_desc, ctx);
        }
        if (token.is_phased) {
            state.seen_phased_write = true;
        } else {
            state.seen_unspec_write = true;
        }
    } else if (!token.is_phased && state.seen_phased_write) {
        issue = ModeMixReadIssue(token, tile_desc, ctx);
    } else if (token.is_phased && state.seen_unspec_write && !state.seen_phased_write) {
        issue = MakePhaseIssue(
            token, ctx, "PHASE_DEADLOCK",
            Format("{}: a phase-less matmul uses software sync, but a phased store/move waits for the hardware "
                   "unit_flag that the matmul never sets",
                   tile_desc),
            "Use matching AccPhase/STPhase on both sides, or omit phase on both sides");
        fatal = true;
    }
    return {std::move(issue), fatal};
}

PhaseCheckResult CheckFlagPermission(PhaseAccState& state, const PhaseToken& token, const ReplayContext& ctx)
{
    if (!token.is_phased) {
        return {};
    }
    const auto& rec = token.record;
    const std::string tile_desc = TileDesc(token);
    if (token.is_write) {
        if (state.flag != PHASE_EXPECT_WRITE) {
            return {
                MakePhaseIssue(token, ctx, "PHASE_DEADLOCK",
                               Format("matmul write on {} waits for the unit_flag to clear, but it is still set by an "
                                      "unconsumed Final write",
                                      tile_desc),
                               "Every Final write must be followed by a Final read before the next write"),
                true};
        }
        if (rec.phase == PHASE_FINAL) {
            state.flag = PHASE_EXPECT_READ;
            state.flag_set_by = token;
        }
        return {};
    }

    if (state.flag != PHASE_EXPECT_READ) {
        return {MakePhaseIssue(token, ctx, "PHASE_DEADLOCK",
                               Format("store/move read on {} waits for the unit_flag to be set, but no Final write "
                                      "has set it",
                                      tile_desc),
                               "The last matmul of the chain must use AccPhase.Final before an STPhase read"),
                true};
    }
    if (rec.phase == PHASE_FINAL) {
        state.flag = PHASE_EXPECT_WRITE;
        state.flag_set_by.reset();
    }
    return {};
}

std::optional<PhaseIssue> CheckKShape(PhaseAccState& state, const PhaseToken& token, const ReplayContext& ctx)
{
    const auto& rec = token.record;
    KChainState& kchain = state.kchain;
    if (!token.is_write) {
        if (rec.phase == PHASE_FINAL) {
            kchain.chain_closed = true;
        }
        return std::nullopt;
    }

    if (kchain.chain_closed) {
        kchain.chain_closed = false;
        kchain.round_has_write = false;
    }

    if (rec.phase == PHASE_UNSPECIFIED) {
        kchain.round_has_write = true;
        return std::nullopt;
    }

    const std::string tile_desc = TileDesc(token);
    std::optional<PhaseIssue> issue;
    if (IsKind(rec.op_kind, PHASE_ACC_KINDS)) {
        if (!kchain.round_has_write) {
            issue = MakePhaseIssue(
                token, ctx, "PHASE_MISMATCH",
                Format("matmul_acc is the first write of a chain on {}: it accumulates onto leftover or "
                       "uninitialized L0C data instead of overwriting it",
                       tile_desc),
                "Start an in-place chain with matmul (overwrite), not matmul_acc");
        }
    } else if (kchain.round_has_write && IsKind(rec.op_kind, PHASE_BIAS_KINDS)) {
        issue = MakePhaseIssue(token, ctx, "PHASE_MISMATCH",
                               Format("matmul with bias appears mid-chain on {}: its L0C initialization wipes the "
                                      "partial sums accumulated so far",
                                      tile_desc),
                               "matmul with bias is only valid as the first block of a K chain");
    } else if (kchain.round_has_write && IsKind(rec.op_kind, PHASE_OVERWRITE_KINDS)) {
        issue = MakePhaseIssue(
            token, ctx, "PHASE_MISMATCH",
            Format("matmul appears mid-chain on {}: its overwrite discards the partial sums accumulated so far",
                   tile_desc),
            "Only the first block of a K chain may overwrite; use matmul_acc later");
    }

    kchain.round_has_write = true;
    return issue;
}

void CloseOrRecoverPhaseRound(PhaseAccState& state, const PhaseToken& token)
{
    const auto& rec = token.record;
    if (token.is_write) {
        const bool software_restart = !token.is_phased && !IsKind(rec.op_kind, PHASE_ACC_KINDS) &&
                                      state.seen_unspec_read;
        if (token.is_phased) {
            state.seen_unspec_read = false;
        }
        if (!software_restart || state.flag != PHASE_EXPECT_WRITE) {
            return;
        }
    } else {
        if (!token.is_phased && state.kchain.round_has_write) {
            state.seen_unspec_read = true;
        }
        if (state.flag != PHASE_EXPECT_WRITE) {
            return;
        }
        const bool hardware_round_closed = token.is_phased && rec.phase == PHASE_FINAL;
        const bool software_round_closed = !token.is_phased && state.seen_unspec_write && !state.seen_phased_write;
        if (!(hardware_round_closed || software_round_closed)) {
            return;
        }
    }
    state.seen_phased_write = false;
    state.seen_unspec_write = false;
    state.seen_unspec_read = false;
    state.kchain = KChainState{};
}

std::optional<PhaseIssue> TerminalFlagIssue(const PhaseAccState& state, const ReplayContext& ctx)
{
    if (!state.flag_set_by.has_value()) {
        return std::nullopt;
    }
    const PhaseToken& token = *state.flag_set_by;
    return MakePhaseIssue(token, ctx, "PHASE_DEADLOCK",
                          Format("{} ends with the unit_flag still set: the Final write has no Final read to "
                                 "consume it",
                                 TileDesc(token)),
                          "A Final write must be followed by a Final read (store/move) in the same chain");
}

// Keep every diagnosis, in record and detector order
std::vector<Finding> MergePhaseIssues(std::vector<PhaseIssue>& issues)
{
    std::vector<size_t> order(issues.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&issues](size_t a, size_t b) {
        return std::tie(issues[a].record_index, a) < std::tie(issues[b].record_index, b);
    });
    std::vector<Finding> findings;
    for (const size_t index : order) {
        findings.push_back(std::move(issues[index].finding));
    }
    return findings;
}

} // namespace

std::vector<Finding> Detection::Run(const Records<Record>& records, const ReplayContext& ctx)
{
    std::vector<PhaseIssue> issues;
    std::vector<std::pair<uint32_t, PhaseRegionState>> regions;
    for (size_t record_index = 0; record_index < records.size(); ++record_index) {
        const auto& stamped = records[record_index];
        const PhaseToken token{record_index,
                               stamped.region,
                               stamped.record,
                               stamped.line,
                               IsKind(stamped.record.op_kind, PHASE_WRITE_KINDS),
                               stamped.record.phase != PHASE_UNSPECIFIED};
        PhaseRegionState& region_state = SetDefault(regions, stamped.region);
        PhaseAccState& acc_state = SetDefault(region_state.acc_states, stamped.record.acc_addr);
        // Checked before reachability pruning so an earlier deadlock cannot hide a malformed matmul_acc
        if (const auto contract_issue = CheckInPlaceAccContract(token, ctx); contract_issue.has_value()) {
            issues.push_back(std::move(*contract_issue));
        }
        if (acc_state.blocked) {
            continue;
        }

        if (token.is_write) {
            CloseOrRecoverPhaseRound(acc_state, token);
        }
        const PhaseCheckResult mode_result = CheckRoundWriteModeMix(acc_state, token, ctx);
        if (mode_result.issue.has_value()) {
            issues.push_back(std::move(*mode_result.issue));
        }
        if (mode_result.fatal) {
            acc_state.blocked = true;
            continue;
        }

        // Mode findings do not suppress subsequent hardware flag checks
        const PhaseCheckResult flag_result = CheckFlagPermission(acc_state, token, ctx);
        if (flag_result.issue.has_value()) {
            issues.push_back(std::move(*flag_result.issue));
        }
        // This record may also violate the K chain, so evaluate it before blocking the timeline and keep both findings
        if (const auto k_issue = CheckKShape(acc_state, token, ctx); k_issue.has_value()) {
            issues.push_back(std::move(*k_issue));
        }
        if (!flag_result.fatal && !token.is_write) {
            CloseOrRecoverPhaseRound(acc_state, token);
        }
        if (flag_result.fatal) {
            acc_state.blocked = true;
            continue;
        }
    }

    for (const auto& region : regions) {
        if (!ctx.RegionComplete(region.first)) {
            continue;
        }
        for (const auto& timeline : region.second.acc_states) {
            // Only an address-local fatal finding makes a timeline's end-of-stream state unreachable
            if (timeline.second.blocked) {
                continue;
            }
            if (const auto terminal_issue = TerminalFlagIssue(timeline.second, ctx); terminal_issue.has_value()) {
                issues.push_back(std::move(*terminal_issue));
            }
        }
    }
    return MergePhaseIssues(issues);
}

} // namespace pypto::sanitizer::checks::phase_state_machine
