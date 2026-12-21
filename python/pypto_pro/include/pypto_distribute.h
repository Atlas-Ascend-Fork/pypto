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
#include <cstddef>
#include <cstdint>
#include <type_traits>

// The CANN device headers must come before pypto_assert.h: both CANN and PyPTO's
// vendored debug headers define the same debug globals, and only the PyPTO copy defers
// to the CANN include guards, so CANN has to be seen first.
#if defined(__DAV_VEC__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator_sys_var_intf.h"
#include "hcomm/hcomm.h"
#include "c_api/vector_datamove/vector_datamove.h"
#define PYPTO_DIST_HAVE_URMA_WQ 1
#endif

#include <pypto_assert.h>
// The descriptor is a plain POD shared with the host writer; the helpers below run on
// the vector core only.
#include <tilefwk/distribute_context.h>

#if defined(__DAV_VEC__)

namespace pypto::dist {
#if defined(PYPTO_DIST_HAVE_URMA_WQ)
struct alignas(8) PeerEntity {
    uint64_t tp_id_num_sges_remote_token_id; // tpId [23:0] | numSges [31:24] | remoteTokenId [51:32]
    uint64_t remote_eid[2];
    uint64_t remote_token_value_udf;
    uint64_t remote_base_addr;
    uint64_t remote_buffer_size;
};

struct alignas(8) WorkQueueInfo {
    uint64_t sq_base_addr;
    uint64_t sq_head_addr;
    uint64_t sq_tail_addr;
    uint64_t sq_doorbell_addr;
    uint64_t cq_base_addr;
    uint64_t cq_tail_addr;
    uint64_t cq_doorbell_addr;
    uint64_t packed_head; // SQ head in the low 32 bits, expected CQ head in the high 32
    uint32_t num_wqebb_bytes;
    uint32_t num_cqe_bytes;
    uint32_t sq_depth;
    uint32_t cq_depth;
};

static_assert(sizeof(PeerEntity) == 48U, "UB_CTP peer entity must be 48 bytes");
static_assert(sizeof(WorkQueueInfo) == 80U, "UB_CTP work-queue info must be 80 bytes");
static_assert(offsetof(WorkQueueInfo, packed_head) == 56U, "packed head must sit at the hcomm ABI offset");
static_assert(offsetof(WorkQueueInfo, num_wqebb_bytes) == 64U, "queue scalars must sit at the hcomm ABI offset");
// Entity offsets relied on below; they are the hcomm device ABI.
static_assert(offsetof(AscendC::ChannelEntity, remoteBufferNum) == 36U &&
                  offsetof(AscendC::ChannelEntity, localBufferAddr) == 64U &&
                  offsetof(AscendC::ChannelEntity, remoteBufferAddr) == 72U &&
                  offsetof(AscendC::ChannelEntity, sqContextAddr) == 80U &&
                  offsetof(AscendC::ChannelEntity, cqContextAddr) == 88U,
              "hcomm ChannelEntity layout drift");

__aicore__ inline int64_t ChannelAt(__gm__ Window* win, uint32_t index)
{
    pypto_assert(index < static_cast<uint32_t>(win->num_jetties), "dist.channel: channel %u out of range [0, %d)\n",
                 index, win->num_jetties);
    const uint64_t entry = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(win->jetty_ptrs) + index);
    pypto_assert(entry != 0U, "dist.channel: channel table entry %u is null\n", index);
    return static_cast<int64_t>(entry);
}

__aicore__ inline int64_t ChannelAtPeer(__gm__ Window* win, int32_t peer)
{
    uint32_t idx = 0;
    if (win->is_shared != 0) {
        idx = static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid());
    } else {
        if (peer < 0) {
            pypto_panic("dist.channel: invalid peer %d\n", peer);
        }
        idx = static_cast<uint32_t>(peer < win->rank ? peer : peer - 1);
    }
    return ChannelAt(win, idx);
}

// Resolve the remote SQE words the way asc-comm does: the last registered remote
// buffer carries the token metadata and the default SQ context carries the IDs.
struct Peer {
    __ubuf__ PeerEntity* entity;

    __aicore__ inline Peer() = default;

    __aicore__ inline Peer(__ubuf__ PeerEntity* entity_, __gm__ AscendC::ChannelEntity* channel) : entity(entity_)
    {
        pypto_assert(channel->remoteBufferNum != 0U && channel->remoteBufferAddr != nullptr,
                     "dist.channel: channel has no remote buffer registered\n");
        auto* remote_buffer = channel->remoteBufferAddr + (channel->remoteBufferNum - 1U);
        auto* sq_context = channel->sqContextAddr;
        entity->remote_base_addr = remote_buffer->bufferInfo.rma.addr;
        entity->remote_buffer_size = remote_buffer->bufferInfo.rma.size;
        entity->remote_token_value_udf = remote_buffer->bufferInfo.rma.protectionInfo.memInfo.ub.tokenValue;
        entity->tp_id_num_sges_remote_token_id = static_cast<uint64_t>(sq_context->contextInfo.ubJfs.tpID) |
                                                 (static_cast<uint64_t>(
                                                      remote_buffer->bufferInfo.rma.protectionInfo.memInfo.ub.tokenId)
                                                  << 32U);
        auto* remote_eid = reinterpret_cast<const uint32_t*>(sq_context->contextInfo.ubJfs.remoteEID);
        entity->remote_eid[0] = static_cast<uint64_t>(remote_eid[0]) | (static_cast<uint64_t>(remote_eid[1]) << 32U);
        entity->remote_eid[1] = static_cast<uint64_t>(remote_eid[2]) | (static_cast<uint64_t>(remote_eid[3]) << 32U);
    }
};

// Bind the UB descriptor to the channel's SQ/CQ contexts, reload the persisted producer
// head, and publish the head through the SQ doorbell like asc-comm's work queue.
struct WorkQueue {
    __ubuf__ WorkQueueInfo* info_;

    __aicore__ inline WorkQueue() = default;

    __aicore__ inline WorkQueue(__ubuf__ WorkQueueInfo* info, __gm__ AscendC::ChannelEntity* channel) : info_(info)
    {
        auto* sq_context = channel->sqContextAddr;
        auto* cq_context = channel->cqContextAddr;
        info_->sq_base_addr = sq_context->contextInfo.ubJfs.sqVa;
        info_->sq_head_addr = sq_context->contextInfo.ubJfs.headAddr;
        info_->sq_tail_addr = sq_context->contextInfo.ubJfs.tailAddr;
        info_->sq_doorbell_addr = sq_context->contextInfo.ubJfs.dbVa;
        info_->cq_base_addr = cq_context->contextInfo.ubJfc.scqVa;
        info_->cq_tail_addr = cq_context->contextInfo.ubJfc.tailAddr;
        info_->cq_doorbell_addr = cq_context->contextInfo.ubJfc.dbVa;
        info_->packed_head = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(info_->sq_head_addr));
        info_->num_wqebb_bytes = sq_context->contextInfo.ubJfs.wqeSize;
        info_->num_cqe_bytes = cq_context->contextInfo.ubJfc.cqeSize;
        info_->sq_depth = sq_context->contextInfo.ubJfs.sqDepth;
        info_->cq_depth = cq_context->contextInfo.ubJfc.cqDepth;
    }

    __aicore__ inline void ring_doorbell()
    {
        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->sq_doorbell_addr),
                                     static_cast<uint32_t>(info_->packed_head));
    }
};
#endif

constexpr int32_t kControlRegion = 0;

__aicore__ inline __gm__ RegionEntry* GetRegionEntry(__gm__ Window* win, int32_t region)
{
    pypto_assert(region >= 0 && region < win->num_regions, "dist: region %d out of range [0, %d)\n", region,
                 win->num_regions);
    return reinterpret_cast<__gm__ RegionEntry*>(win->region_table) + region;
}

// Region containing `local_ptr`, with its byte offset from the region base. The pointer
// may sit anywhere inside a region, not only at its base; region sizes match across
// ranks, so the same offset locates the byte in a peer's copy.
__aicore__ inline int32_t RegionOfPtr(__gm__ Window* win, int64_t local_ptr, int64_t* offset)
{
    __gm__ RegionEntry* table = reinterpret_cast<__gm__ RegionEntry*>(win->region_table);
    for (int32_t i = 0; i < win->num_regions; ++i) {
        const int64_t base = table[i].remote_ptrs[win->rank];
        if (base != 0 && local_ptr >= base && local_ptr - base < table[i].size) {
            *offset = local_ptr - base;
            return i;
        }
    }
    pypto_panic("dist: memory 0x%llx is not inside a registered region of this window\n",
                static_cast<unsigned long long>(local_ptr));
    return -1;
}

// Byte pointer to `local_ptr`'s byte in the peer's UB_MEM copy of its region. The region
// and in-region offset are resolved from the pointer at runtime; only the UB_MEM plane has
// a direct peer-VA suitable for pl.load/pl.store.
__aicore__ inline __gm__ uint8_t* RemotePtr(__gm__ Window* win, int64_t local_ptr, int32_t peer)
{
    int64_t offset = 0;
    const int32_t region = RegionOfPtr(win, local_ptr, &offset);
    __gm__ RegionEntry* entry = GetRegionEntry(win, region);
    pypto_assert(peer >= 0 && peer < win->nrank, "dist: peer %d out of range [0, %d)\n", peer, win->nrank);
    const int64_t base = entry->remote_ptrs[peer];
    if (base == 0) {
        pypto_panic("dist.remote_ptr: region %d has no UB_MEM address for peer %d "
                    "(register it with Protocol.UB_MEM)\n",
                    region, peer);
    }
    return reinterpret_cast<__gm__ uint8_t*>(base + offset);
}

__aicore__ inline __gm__ uint8_t* RemoteControlPtr(__gm__ Window* win, int32_t peer)
{
    const int64_t localBase = GetRegionEntry(win, kControlRegion)->remote_ptrs[win->rank];
    return RemotePtr(win, localBase, peer);
}

__aicore__ inline void CpuRelax()
{
    constexpr int32_t kRelaxNopCount = 300;
#pragma unroll 1
    for (int32_t i = 0; i < kRelaxNopCount; ++i) {
        asm volatile("nop");
    }
}

__aicore__ inline bool CounterBefore(uint32_t current, uint32_t target)
{
    const uint32_t distance = target - current;
    return distance != 0U && distance < 0x80000000U;
}

// Lightweight CQ poll backoff. Inline nops only: AscendC::Nop<N>() wraps the nops
// in PipeBarrier<PIPE_ALL>, which is not a lightweight poll relaxation.
__aicore__ inline void CqRelax()
{
    constexpr int32_t kRelaxNopCount = 16;
#pragma unroll 1
    for (int32_t i = 0; i < kRelaxNopCount; ++i) {
        asm volatile("nop");
    }
}

template <int64_t kTimeoutCycles, bool kFlushStore = true>
__aicore__ inline void BarrierSync(__gm__ Window* win)
{
    if constexpr (kFlushStore) {
        // Store flush: drain this AIV's outstanding MTE3 stores (e.g. a preceding pl.store
        // TSTORE) into the vector pipe before the arrival exchange. Event id 0 is hardcoded
        // — the barrier owns the MTE3->V event-0 slot, so a kernel must not keep its own
        // MTE3->V event 0 in flight across a barrier call.
        set_flag(PIPE_MTE3, PIPE_V, 0);
        wait_flag(PIPE_MTE3, PIPE_V, 0);
    }

#if defined(__PYPTO_SK_BLOCK__)
    // A fused sub-kernel's raw grid is the container's; use the seeded sub-kernel
    // values so the peer stride covers exactly this launch's AIVs.
    int32_t aiv_idx = static_cast<int32_t>(__pypto_block_idx_value());
    int32_t num_aivs = static_cast<int32_t>(__pypto_block_num_value() * __pypto_subblock_num_value());
#else
    int32_t aiv_idx = get_block_idx() * get_subblockdim() + get_subblockid();
    int32_t num_aivs = static_cast<int32_t>(get_block_num() * get_subblockdim());
#endif

    int32_t nrank = win->nrank;
    __gm__ Barrier* bar = reinterpret_cast<__gm__ Barrier*>(RemoteControlPtr(win, win->rank));
    __gm__ uint64_t* counter = reinterpret_cast<__gm__ uint64_t*>(&bar->barrier_counter);

    uint64_t epoch = AscendC::ReadGmBypassDCache(counter);
    int32_t slot = epoch & 1U;
    int32_t delta = (epoch & 2U) != 0U ? -1 : 1;
    int32_t target = (epoch & 2U) != 0U ? 0 : nrank;
    int64_t slot_off = offsetof(Barrier, barrier_signals) + slot * sizeof(int32_t);

    AscendC::SyncAll();

    if (aiv_idx == 0) {
        AscendC::WriteGmBypassDCache(counter, epoch + 1U);
        // st_dev is a posted write; publish the epoch before the arrival sends so
        // every AIV observes it when it reads the counter on the next round.
        dsb(DSB_DDR);
    }

    __gm__ RegionEntry* entry = reinterpret_cast<__gm__ RegionEntry*>(win->region_table) + kControlRegion;
    for (int32_t peer = aiv_idx; peer < nrank; peer += num_aivs) {
        auto* remote_signal = reinterpret_cast<__gm__ int32_t*>(entry->remote_ptrs[peer] + slot_off);
        atomicAdd(remote_signal, delta);
    }

    if (aiv_idx == 0) {
        // The leader waits for every rank's arrival in this rank's own signal slot.
        __gm__ int32_t* sig_addr = reinterpret_cast<__gm__ int32_t*>(&bar->barrier_signals[slot]);
        const int64_t t0 = get_sys_cnt();
        while (true) {
            int32_t sig = static_cast<int32_t>(AscendC::ReadGmBypassDCache(sig_addr));
            if (sig == target) {
                break;
            }
            if (get_sys_cnt() - t0 >= kTimeoutCycles) {
                pypto_panic("dist.barrier timeout: nrank %d, signal %d, target %d, epoch %lld\n", nrank, sig, target,
                            static_cast<long long>(epoch));
            }
            CpuRelax();
        }
    }

    AscendC::SyncAll();
}

#if defined(PYPTO_DIST_HAVE_URMA_WQ)
// SQE wire layout: one 64B WQEBB holds a 48B HcommUrmaSqeCtx header (words 0-5)
// followed by one 16B HcommUrmaSgeCtx (words 6-7). Every indexed row is one such
// single-SGE WQEBB.
constexpr uint32_t kDistWqebbBytes = 64U;
constexpr uint64_t kDistMaxTransferBytes = 256ULL * 1024ULL * 1024ULL;

// SQE word0 flag byte (bits 16-23), mirroring hcomm's UrmaWqeEntry. The scalar write
// forms stage the caller's UrmaOption here; the batch publish path marks its last SQE
// with kDistSqePublishFlags, so one AdvanceSq commits the whole batch and accounts for
// exactly one CQE. RingDoorbell publishes the committed prefix.
constexpr uint32_t kDistSqeFlagShift = 16U;
constexpr uint64_t kDistSqeFixedBits = (1ULL << 28U) | (1ULL << 29U); // tokenEn, rmtJettyType
// Word-0 fields outside the flag byte; the reduce descriptor lives in word 4.
constexpr uint32_t kDistSqeOpcodeShift = 40U;
constexpr uint32_t kDistSqeSgeNumShift = 24U;
constexpr uint32_t kDistSqeOwnerBit = 31U;
constexpr uint32_t kDistSqeSeqMask = 0xFFFFU;
constexpr uint32_t kDistSqeInlineSizeShift = 54U;
constexpr uint64_t kDistSqeInlineFlag = 0x40ULL; // inlineEn, bit 6 of the flag byte
constexpr uint32_t kDistWqe4ReduceDataTypeShift = 40U;
constexpr uint32_t kDistWqe4ReduceOpShift = 44U;
constexpr uint64_t kDistSqePublishFlags = 0x28ULL << kDistSqeFlagShift;

enum class UrmaOpCode : uint32_t {
    SEND = 0,
    SEND_WITH_IMM = 1,
    SEND_WITH_INVAL = 2,
    WRITE = 3,
    WRITE_WITH_IMM = 4,
    WRITE_WITH_NOTIFY = 5,
    READ = 6,
    ATOMIC_CAS = 7,
    ATOMIC_SWAP = 8,
    ATOMIC_STORE = 9,
    ATOMIC_LOAD = 10,
    ATOMIC_FADD = 11,
    ATOMIC_FSUB = 12,
    ATOMIC_FAND = 13,
    ATOMIC_FOR = 14,
    ATOMIC_FXOR = 15,
    NOP = 0x11,
};

// write_reduce rides the WRITE opcode with the UDF flag bit set and the reduce
// fields in SQE word 4 above the remote token value (bits [43:40] / [47:44], the
// vendor HcommUrmaSqeCtx layout): standalone-final flags 0x2D | 0x80 = 0xAD.
constexpr uint64_t kDistSqeUdfFlag = 0x80ULL << 16U;

template <uint32_t kSqeOption>
constexpr uint64_t kSqeFlags = static_cast<uint64_t>(kSqeOption) << kDistSqeFlagShift;

template <typename T>
constexpr uint64_t kInlineValueBits = (kDistSqeInlineFlag << kDistSqeFlagShift) |
                                      (static_cast<uint64_t>(sizeof(T)) << kDistSqeInlineSizeShift);

// Engine reduce data-type codes (vendor HCOMM_URMA_REDUCE_DATA_TYPE).
enum class ReduceDataType : uint32_t {
    INT8 = 0x0,
    INT16 = 0x1,
    INT32 = 0x2,
    UINT32 = 0x5,
    FP16 = 0x6,
    FP32 = 0x7,
    BF16 = 0x8,
    INVALID = 0xF,
};

template <typename T>
__aicore__ constexpr ReduceDataType GetReduceDataType()
{
    if constexpr (std::is_same_v<T, int8_t>) {
        return ReduceDataType::INT8;
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return ReduceDataType::INT16;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return ReduceDataType::INT32;
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        return ReduceDataType::UINT32;
    } else if constexpr (std::is_same_v<T, half>) {
        return ReduceDataType::FP16;
    } else if constexpr (std::is_same_v<T, float>) {
        return ReduceDataType::FP32;
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return ReduceDataType::BF16;
    } else {
        return ReduceDataType::INVALID;
    }
}

template <typename T, uint32_t kReduceOp>
__aicore__ constexpr uint64_t ReduceDescriptorBits()
{
    return (static_cast<uint64_t>(GetReduceDataType<T>()) << kDistWqe4ReduceDataTypeShift) |
           (static_cast<uint64_t>(kReduceOp) << kDistWqe4ReduceOpShift);
}

constexpr uint32_t kDistWqebbWords = kDistWqebbBytes / sizeof(uint64_t);
constexpr uint32_t kDistNearFullThreshold = 10U;

// Cross-AIV channel lock word values (the vendor ChannelEntity protocol: free = 0,
// held = 1) and the contended-retry backoff.
constexpr uint32_t kDistLockFree = 0U;
constexpr uint32_t kDistLockHeld = 1U;
constexpr uint32_t kDistLockBackoff = 800U;

// --- WQE option and operand checks -------------------------------------------
// Flag byte: odr[2:0], fence[3], se[4], cqe[5]. A standalone post must carry cqe
// (drain accounts one completion per post); a staged append must not (the batch
// publish adds fence+cqe to the last staged WQE header).
template <uint32_t kSqeOption>
__aicore__ inline void CheckSqeFlagBits()
{
    static_assert((kSqeOption & ~0x2FU) == 0U, "WQE option sets unsupported flag bits");
    static_assert((kSqeOption & 0x3U) != 0x3U, "WQE option cannot set the relaxed and strong order bits together");
}

template <uint32_t kSqeOption>
__aicore__ inline void CheckSqeOption()
{
    CheckSqeFlagBits<kSqeOption>();
    static_assert((kSqeOption & 0x20U) != 0U, "dist.channel option must include cqe");
}

template <uint32_t kSqeOption>
__aicore__ inline void CheckStagedSqeOption()
{
    CheckSqeFlagBits<kSqeOption>();
    static_assert((kSqeOption & 0x20U) == 0U, "dist.buffer_channel option must not set cqe (submit owns completion)");
}

// Atomics move one 32/64-bit integer word; reductions accept the element types the
// wire's reduceDataType field can describe.
template <typename T>
__aicore__ inline void CheckAtomicWord()
{
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int64_t> ||
                      std::is_same_v<T, uint64_t>,
                  "atomic operations support 32/64-bit integer words only");
}

template <typename T, uint32_t kReduceOp>
__aicore__ inline void CheckReduceType()
{
    static_assert(GetReduceDataType<T>() != ReduceDataType::INVALID,
                  "reduce operations support int8/int16/int32/uint32/half/float/bfloat16 only");
    static_assert(kReduceOp == 0x8U || kReduceOp == 0x9U || kReduceOp == 0xAU,
                  "reduce operations support ReduceOp.MAX/MIN/SUM only");
}

// A single WQE carries at most kDistMaxTransferBytes.
__aicore__ inline void CheckWqeMaxBytes(int64_t num_bytes)
{
    pypto_assert(num_bytes > 0 && num_bytes <= static_cast<int64_t>(kDistMaxTransferBytes),
                 "dist transfer: num_bytes %lld exceeds the 256 MiB single-WQE limit\n",
                 static_cast<long long>(num_bytes));
}

// Immutable per-channel peer metadata cache.
struct PeerInfo {
    uint32_t sqDepth;
    uint64_t peerWord1;
    uint64_t peerEid0;
    uint64_t peerEid1;
    uint64_t peerWord4;
};

// A notify descriptor occupies four words immediately before the data SGE.
__aicore__ inline void FillNotifyDescriptor(__ubuf__ uint64_t* words, const PeerInfo& peer, GM_ADDR addr,
                                            uint64_t value)
{
    words[0] = ((peer.peerWord1 >> 32U) & 0xFFFFFU) | ((peer.peerWord4 & 0xFFFFFFFFULL) << 32U);
    words[1] = reinterpret_cast<uint64_t>(addr);
    words[2] = value;
    words[3] = 0U;
}

// Words 0..5 of a one-SGE WQE from the channel's peer snapshot.
template <UrmaOpCode kOpCode, uint64_t kFlags, uint64_t kExtraWord0, bool kWithSeq, uint64_t kExtraWord4 = 0U>
__aicore__ inline void FillSqeWords(__ubuf__ uint64_t* w, uint32_t seq, const PeerInfo& peer, uint32_t sgeNum,
                                    GM_ADDR remote)
{
    uint64_t word0 = kFlags | kExtraWord0 | kDistSqeFixedBits | (static_cast<uint64_t>(kOpCode) << kDistSqeOpcodeShift);
    if constexpr (kWithSeq) {
        word0 |= static_cast<uint64_t>((seq + 1U) & kDistSqeSeqMask);
    }
    if ((seq & peer.sqDepth) == 0U) {
        word0 |= 1ULL << kDistSqeOwnerBit;
    }
    w[0] = word0;
    w[1] = peer.peerWord1 | (static_cast<uint64_t>(sgeNum) << kDistSqeSgeNumShift);
    w[2] = peer.peerEid0;
    w[3] = peer.peerEid1;
    w[4] = peer.peerWord4 | kExtraWord4;
    w[5] = reinterpret_cast<uint64_t>(remote);
}

template <UrmaOpCode kOpCode, uint64_t kFlags>
__aicore__ inline void FillFixedSqeWords(__ubuf__ uint64_t* w, uint32_t seq, const PeerInfo& peer)
{
    uint64_t word0 = kFlags | kDistSqeFixedBits | (static_cast<uint64_t>(kOpCode) << kDistSqeOpcodeShift) |
                     static_cast<uint64_t>((seq + 1U) & kDistSqeSeqMask);
    if ((seq & peer.sqDepth) == 0U) {
        word0 |= 1ULL << kDistSqeOwnerBit;
    }
    for (uint32_t i = 0U; i < kDistWqebbWords; ++i) {
        w[i] = 0U;
    }
    w[0] = word0;
}

struct Channel {
#if defined(__PYPTO_SANITIZER__)
    __gm__ AscendC::ChannelEntity* entity_ = nullptr;
    __ubuf__ PeerEntity* peerEntity_ = nullptr;
    __ubuf__ WorkQueueInfo* info_ = nullptr;
    __ubuf__ uint8_t* stage_ = nullptr;
#else
    __gm__ AscendC::ChannelEntity* entity_;
    __ubuf__ PeerEntity* peerEntity_;
    __ubuf__ WorkQueueInfo* info_;
    __ubuf__ uint8_t* stage_;
#endif
    Peer peer_;
    WorkQueue wq_;
    PeerInfo peerInfo_;

    __aicore__ inline Channel() = default;

    __aicore__ inline void Init(__gm__ AscendC::ChannelEntity* entity, __ubuf__ uint8_t* ubuf)
    {
        pypto_assert(entity != nullptr, "dist.channel: null channel entity\n");
        entity_ = entity;
        peerEntity_ = PeerEntityOf(ubuf);
        info_ = WorkQueueInfoOf(ubuf);
        stage_ = UbufSqe(ubuf);
        peer_ = Peer(peerEntity_, entity);
        wq_ = WorkQueue(info_, entity);
        if (info_->num_wqebb_bytes != kDistWqebbBytes || info_->num_cqe_bytes == 0U || info_->sq_depth == 0U ||
            (info_->sq_depth & (info_->sq_depth - 1U)) != 0U || info_->cq_depth == 0U ||
            (info_->cq_depth & (info_->cq_depth - 1U)) != 0U || info_->cq_depth <= kDistNearFullThreshold) {
            pypto_panic("dist.channel: unsupported work queue (wqebb %u, cqe %u, sqDepth %u, cqDepth %u)\n",
                        info_->num_wqebb_bytes, info_->num_cqe_bytes, info_->sq_depth, info_->cq_depth);
        }
        auto* peer_info = peer_.entity;
        peerInfo_.sqDepth = info_->sq_depth;
        peerInfo_.peerWord1 = peer_info->tp_id_num_sges_remote_token_id;
        peerInfo_.peerEid0 = peer_info->remote_eid[0];
        peerInfo_.peerEid1 = peer_info->remote_eid[1];
        peerInfo_.peerWord4 = peer_info->remote_token_value_udf;
    }

    __aicore__ inline Channel(__gm__ Window* w, __ubuf__ uint8_t* ubuf, int32_t peer)
    {
        Init(reinterpret_cast<__gm__ AscendC::ChannelEntity*>(static_cast<uint64_t>(ChannelAtPeer(w, peer))), ubuf);
    }

    // URMA-plane byte pointer to the peer's copy of the byte at `local_ptr` (anywhere inside
    // a region registered on this channel). The channel entity carries the exchanged local
    // and remote buffer descriptors in the same order, so the local base identifies the
    // region without a window-side index. Resolve once, then pass the result to Write/... .
    template <typename T>
    __aicore__ inline __gm__ T* RemoteAddr(int64_t local_ptr) const
    {
        return reinterpret_cast<__gm__ T*>(RemoteAddrOf(local_ptr));
    }

private:
    // SQE words 0..5 into stage_: the opcode, the standalone-final flag byte and the
    // remote address come from the caller; word 0 carries the per-post sequence number
    // and owner bit, word 1 keeps one SGE. Words 6/7 (SGE length, local VA) and any
    // opcode payload stay the caller's per-op fill. Declared before its template users:
    // the CCE frontend binds non-template names in member-template bodies at first parse.
    template <UrmaOpCode kOpCode, uint64_t kFinalFlags>
    __aicore__ inline void FillSqeHeader(GM_ADDR remote)
    {
        FillSqeWords<kOpCode, kFinalFlags, 0U, true>(reinterpret_cast<__ubuf__ uint64_t*>(stage_),
                                                     static_cast<uint32_t>(info_->packed_head), peerInfo_, 1U, remote);
    }

    // Wrap-aware two-segment UB->SQ copy (the vendor CopyWqeToSq shape). The caller
    // owns the head: the publish paths differ in when they advance it, but the copy
    // and its PIPE_S<->PIPE_MTE3 handshake are common. kWqebbBytes == 0 reads the
    // per-channel size, non-zero keeps the caller's compile-time constant.
    template <uint32_t kWqebbBytes>
    __aicore__ inline void CopyWqesToSq(uint32_t head, uint32_t num_wqebbs, __ubuf__ uint8_t* src)
    {
        const uint32_t wqebb_bytes = kWqebbBytes != 0U ? kWqebbBytes : info_->num_wqebb_bytes;
        const uint32_t sq_idx = head & (info_->sq_depth - 1U);
        const uint32_t first = num_wqebbs < info_->sq_depth - sq_idx ? num_wqebbs : info_->sq_depth - sq_idx;
        set_flag(PIPE_S, PIPE_MTE3, 0);
        wait_flag(PIPE_S, PIPE_MTE3, 0);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(info_->sq_base_addr + static_cast<uint64_t>(wqebb_bytes) * sq_idx), src,
            1, wqebb_bytes * first, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
        if (first < num_wqebbs) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(info_->sq_base_addr),
                                 src + static_cast<uint64_t>(wqebb_bytes) * first, 1,
                                 wqebb_bytes * (num_wqebbs - first), asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
        }
        set_flag(PIPE_MTE3, PIPE_S, 0);
        wait_flag(PIPE_MTE3, PIPE_S, 0);
    }

    // The channel's cross-AIV lock word lives at the default CQ context's ubJfc.headAddr.
    // Resolve it the way hcomm does: cqContextAddr shares a cache line with the channel
    // counters, so read it bypassing the DCache — a cached entity field would hand back a
    // stale lock address before the lock is even acquired.
    __aicore__ inline __gm__ uint32_t* LockWord() const
    {
        pypto_assert(entity_ != nullptr, "dist.channel: channel not initialized\n");
        __gm__ uint64_t* cqContextsAddrField = reinterpret_cast<__gm__ uint64_t*>(
            reinterpret_cast<__gm__ uint8_t*>(entity_) + offsetof(AscendC::ChannelEntity, cqContextAddr));
        const uint64_t cqContextsAddr = AscendC::ReadGmBypassDCache<uint64_t>(cqContextsAddrField);
        auto* cqContext = reinterpret_cast<__gm__ AscendC::CqContext*>(cqContextsAddr);
        return reinterpret_cast<__gm__ uint32_t*>(cqContext->contextInfo.ubJfc.headAddr);
    }

    // Post a staged WQE to the SQ, optionally ringing the doorbell.
    // ReserveOrWait ensures SQ/CQ capacity (one CQE per WQE, regardless of WQEBBs)
    // and submits pending WQEs when space must be reclaimed, preventing deadlock
    // with submit=false. Copy the WQE from UB to SQ before advancing the head,
    // using PIPE_S <-> PIPE_MTE3 synchronization to ensure DMA completion.
    template <int64_t kTimeoutCycles, bool kSubmit>
    __aicore__ inline void PostSqe(uint32_t numWqebbs)
    {
        ReserveOrWait<kTimeoutCycles>(numWqebbs, 1U);
        const uint32_t head = static_cast<uint32_t>(info_->packed_head);
        CopySqeToSq(head, numWqebbs, stage_);
        AdvanceSq(numWqebbs);
        if constexpr (kSubmit) {
            wq_.ring_doorbell();
        }
    }

public:
    template <int64_t kTimeoutCycles, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void Write(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes)
    {
        CheckWqeMaxBytes(num_bytes);
        BuildWriteSqe<kSqeOption, false>(dst, src, static_cast<uint64_t>(num_bytes), nullptr, 0);
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    template <int64_t kTimeoutCycles, typename T, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void WriteValue(GM_ADDR dst, T value)
    {
        BuildWriteValueSqe<kSqeOption, T>(dst, value);
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    template <int64_t kTimeoutCycles, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void Nop()
    {
        CheckSqeOption<kSqeOption>();
        FillFixedSqeWords<UrmaOpCode::NOP, kSqeFlags<kSqeOption>>(reinterpret_cast<__ubuf__ uint64_t*>(stage_),
                                                                  static_cast<uint32_t>(info_->packed_head), peerInfo_);
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    // Engine read: pull the remote source into the local GM destination (at most
    // 256 MiB; larger transfers must be split by the caller). The data is
    // engine-written, so it is readable only after Drain().
    template <int64_t kTimeoutCycles, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void Read(GM_ADDR src, __gm__ uint8_t* dst, int64_t num_bytes)
    {
        CheckSqeOption<kSqeOption>();
        CheckWqeMaxBytes(num_bytes);
        FillSqeHeader<UrmaOpCode::READ, kSqeFlags<kSqeOption>>(src);
        auto* w = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        w[6] = static_cast<uint64_t>(num_bytes); // SGE length
        w[7] = reinterpret_cast<uint64_t>(dst);  // SGE local VA
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    // Engine-side reduction of the local GM source into the remote destination,
    // element-wise in T (at most 256 MiB; larger transfers must be split by the
    // caller). Concurrent reduces from several ranks into one target are
    // hardware-serialized; the result is not ordered against other engine ops —
    // Drain() first.
    template <int64_t kTimeoutCycles, typename T, uint32_t kReduceOp, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void WriteReduce(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes)
    {
        CheckSqeOption<kSqeOption>();
        CheckReduceType<T, kReduceOp>();
        CheckWqeMaxBytes(num_bytes);
        // udfEn rides above the caller's option: the reduce fields in SQE word 4
        // only take effect when the UDF flag byte bit is set.
        FillSqeHeader<UrmaOpCode::WRITE, kDistSqeUdfFlag | kSqeFlags<kSqeOption>>(dst);
        auto* w = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        w[4] |= ReduceDescriptorBits<T, kReduceOp>();
        w[6] = static_cast<uint64_t>(num_bytes); // SGE length (bytes)
        w[7] = reinterpret_cast<uint64_t>(src);  // SGE local VA
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    // Reduce-on-read: fetch remote `src` and accumulate it into local `dst` in T
    // (<= 256 MiB; split larger transfers). Read `dst` only after Drain().
    // Accumulations into one target are serialized but unordered across peers.
    // Strong placement orders only one peer's work-queue chain
    // (ODR_STRONG | ODR_IN_ORDER_COMPLETION | CQE); different peer queues run
    // concurrently, so submit and drain one peer at a time for a fixed order.
    template <int64_t kTimeoutCycles, typename T, uint32_t kReduceOp, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void ReadReduce(GM_ADDR src, __gm__ uint8_t* dst, int64_t num_bytes)
    {
        CheckSqeOption<kSqeOption>();
        CheckReduceType<T, kReduceOp>();
        CheckWqeMaxBytes(num_bytes);
        // The word-4 reduce fields only take effect with the UDF flag set.
        FillSqeHeader<UrmaOpCode::READ, kDistSqeUdfFlag | kSqeFlags<kSqeOption>>(src);
        auto* w = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        w[4] |= ReduceDescriptorBits<T, kReduceOp>();
        w[6] = static_cast<uint64_t>(num_bytes); // SGE length
        w[7] = reinterpret_cast<uint64_t>(dst);  // local accumulate destination
        PostSqe<kTimeoutCycles, kSubmit>(1U);
    }

    template <int64_t kTimeoutCycles, uint32_t kSqeOption, bool kSubmit = true>
    __aicore__ inline void WriteNotify(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes, __gm__ uint8_t* notify_addr,
                                       uint64_t val)
    {
        CheckWqeMaxBytes(num_bytes);
        BuildWriteSqe<kSqeOption, true>(dst, src, static_cast<uint64_t>(num_bytes), notify_addr, val);
        PostSqe<kTimeoutCycles, kSubmit>(2U);
    }

    // Remote fetch-and-add of one aligned 32/64-bit integer word: the engine adds
    // `value` and writes the PREVIOUS remote value into the local GM `fetch` word
    // (two WQEBBs — the immediate rides the second; readable after Drain()).
    template <int64_t kTimeoutCycles, typename T, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void AtomicFetchAdd(GM_ADDR dst, __gm__ uint8_t* fetch, T value)
    {
        CheckSqeOption<kSqeOption>();
        CheckAtomicWord<T>();
        if (reinterpret_cast<uint64_t>(dst) % sizeof(T) != 0U) {
            pypto_panic("dist.channel.atomic_fetch_add: destination 0x%llx is not %u-byte aligned\n",
                        static_cast<unsigned long long>(reinterpret_cast<uint64_t>(dst)),
                        static_cast<unsigned>(sizeof(T)));
        }
        FillSqeHeader<UrmaOpCode::ATOMIC_FADD, kSqeFlags<kSqeOption>>(dst);
        auto* w = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        w[6] = sizeof(T);                         // SGE length
        w[7] = reinterpret_cast<uint64_t>(fetch); // SGE local VA (fetch destination)
        *reinterpret_cast<__ubuf__ T*>(stage_ + kDistWqebbBytes) = value;
        for (uint32_t i = kDistWqebbBytes + sizeof(T); i < 2U * kDistWqebbBytes; i += 4U) {
            *reinterpret_cast<__ubuf__ uint32_t*>(stage_ + i) = 0U;
        }
        PostSqe<kTimeoutCycles, kSubmit>(2U);
    }

    // Remote compare-and-swap of one aligned word: swaps `desired` in when the
    // remote word equals `expected` and writes the PREVIOUS value into `fetch`
    // either way — success iff fetch == expected. Two WQEBBs; vendor payload order:
    // swap value at byte 64, compare value right after it.
    template <int64_t kTimeoutCycles, typename T, bool kSubmit, uint32_t kSqeOption>
    __aicore__ inline void AtomicCas(GM_ADDR dst, __gm__ uint8_t* fetch, T expected, T desired)
    {
        CheckSqeOption<kSqeOption>();
        CheckAtomicWord<T>();
        if (reinterpret_cast<uint64_t>(dst) % sizeof(T) != 0U) {
            pypto_panic("dist.channel.atomic_cas: destination 0x%llx is not %u-byte aligned\n",
                        static_cast<unsigned long long>(reinterpret_cast<uint64_t>(dst)),
                        static_cast<unsigned>(sizeof(T)));
        }
        FillSqeHeader<UrmaOpCode::ATOMIC_CAS, kSqeFlags<kSqeOption>>(dst);
        auto* w = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        w[6] = sizeof(T);                         // SGE length
        w[7] = reinterpret_cast<uint64_t>(fetch); // SGE local VA (fetch destination)
        *reinterpret_cast<__ubuf__ T*>(stage_ + kDistWqebbBytes) = desired;
        *reinterpret_cast<__ubuf__ T*>(stage_ + kDistWqebbBytes + sizeof(T)) = expected;
        for (uint32_t i = kDistWqebbBytes + 2U * sizeof(T); i < 2U * kDistWqebbBytes; i += 4U) {
            *reinterpret_cast<__ubuf__ uint32_t*>(stage_ + i) = 0U;
        }
        PostSqe<kTimeoutCycles, kSubmit>(2U);
    }

    // Publish the current head (doorbell) and return the current CQ PI — the expected
    // CQE count, suitable as a Drain(target).
    __aicore__ inline uint32_t Submit()
    {
        wq_.ring_doorbell();
        return CqPi();
    }

    // Queue cursors. sq_ci/cq_ci are software cursors advanced by CQ polling; read
    // them under lock() when the per-peer queue is shared by the AIVs.
    __aicore__ inline uint32_t SqPi() const { return static_cast<uint32_t>(info_->packed_head); }
    __aicore__ inline uint32_t SqCi() const
    {
        return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->sq_tail_addr));
    }
    __aicore__ inline uint32_t SqDepth() const { return info_->sq_depth; }
    __aicore__ inline uint32_t CqPi() const { return static_cast<uint32_t>(info_->packed_head >> 32U); }
    __aicore__ inline uint32_t CqCi() const
    {
        return AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_tail_addr));
    }
    __aicore__ inline uint32_t CqDepth() const { return info_->cq_depth; }

    // Positioned publish: the caller produced num_wqebb WQEBBs at
    // [SqPi(), SqPi()+num_wqebb) without advancing the head and requests num_cqe
    // completions for that interval. Advances and persists the head, rings, and
    // returns the new CQ PI (expected CQE count) — the Drain(target) for this
    // interval. A zero-WQEBB call is a plain doorbell.
    __aicore__ inline uint32_t SubmitPositioned(uint32_t num_wqebb, uint32_t num_cqe)
    {
        // Unconditional (release too): an over-count would make a later drain wait
        // forever on a completion the engine never posts.
        if (num_cqe > num_wqebb) {
            pypto_panic("dist.channel: num_cqe %u exceeds num_wqebb %u\n", num_cqe, num_wqebb);
        }
        uint32_t target = CqPi();
        if (num_wqebb != 0U) {
            const uint32_t sqDepth = info_->sq_depth;
            const uint32_t usedSq = SqPi() - SqCi();
            pypto_assert(usedSq <= sqDepth && num_wqebb <= sqDepth - usedSq,
                         "dist.channel: num_wqebb %u exceeds free SQ space (sq_depth %u, used %u)\n", num_wqebb,
                         sqDepth, usedSq);
            target += num_cqe;
            const uint32_t end = SqPi() + num_wqebb;
            info_->packed_head = static_cast<uint64_t>(end) | (static_cast<uint64_t>(target) << 32U);
            AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(info_->sq_head_addr), info_->packed_head);
            dsb(DSB_DDR);
        }
        wq_.ring_doorbell();
        return target;
    }

    template <int64_t kTimeoutCycles>
    __aicore__ inline void Drain()
    {
        PollCqUntil<kTimeoutCycles>(CqPi());
    }

    template <int64_t kTimeoutCycles>
    __aicore__ inline void Drain(uint32_t target)
    {
        PollCqUntil<kTimeoutCycles>(target);
    }

    // Non-blocking: true iff every posted completion has its CQE.
    // With in-order completion (the default), the newest expected CQE's owner bit decides.
    // One load; no wait, no reclaim, no trap.
    __aicore__ inline bool TryDrain()
    {
        const uint32_t expected = static_cast<uint32_t>(info_->packed_head >> 32U);
        const uint32_t tail = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_tail_addr));
        // A consumed tail at or past the expected count means another issuer already
        // drained these completions; nothing is outstanding for this channel.
        if (expected == 0U || !CounterBefore(tail, expected)) {
            return true;
        }
        const uint32_t index = expected - 1U;
        auto* cqe = reinterpret_cast<__gm__ uint32_t*>(
            info_->cq_base_addr + static_cast<uint64_t>(index & (info_->cq_depth - 1U)) * info_->num_cqe_bytes);
        const uint32_t phase = (index / info_->cq_depth) & 1U;
        // The hardware toggles the owner bit when it publishes the CQE; a slot still owned
        // by the previous phase has not completed.
        return ((AscendC::ReadGmBypassDCache(cqe) >> 2U) & 1U) != phase;
    }

    // Cross-AIV lock over the channel's queue. Lock acquires the lock and reloads the
    // producer head from GM; Unlock publishes it and releases the lock.
    __aicore__ inline void Lock()
    {
        __gm__ uint32_t* lock = LockWord();
        while (atomicCAS(lock, kDistLockFree, kDistLockHeld) != kDistLockFree) {
            AscendC::Nop<kDistLockBackoff>(); // vendor backoff: reduce atomic contention
        }
        // from GM rather than from this AIV's stale copy (the vendor does the same).
        info_->packed_head = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(info_->sq_head_addr));
    }

    __aicore__ inline void Unlock()
    {
        // Hand the cached producer state (head + expected CQEs) over before the next AIV
        // can read it. The store bypasses the DCache, which is what the vendor's
        // CacheWriteThrough flush achieves for its cached counters; no extra fence.
        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(info_->sq_head_addr), info_->packed_head);
        (void)atomicCAS(LockWord(), kDistLockHeld, kDistLockFree);
    }

    // Narrow view for BufferChannel, which composes on this channel: it needs the head,
    // the SQ depth, the peer metadata and the head advance, not the transport objects.
    __aicore__ inline uint32_t PackedHead() const { return static_cast<uint32_t>(info_->packed_head); }

    __aicore__ inline void AdvanceSq(uint32_t num_wqebbs)
    {
        const uint32_t head = static_cast<uint32_t>(info_->packed_head) + num_wqebbs;
        const uint32_t expected = static_cast<uint32_t>(info_->packed_head >> 32U) + 1U;
        info_->packed_head = static_cast<uint64_t>(head) | (static_cast<uint64_t>(expected) << 32U);
        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(info_->sq_head_addr), info_->packed_head);
        dsb(DSB_DDR);
    }

private:
    // Stage the inline-value WQE (one WQEBB) with the caller's flag byte; inlineEn is
    // inherent to the form, so it is always set.
    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void BuildWriteValueSqe(GM_ADDR dst, T value)
    {
        CheckSqeOption<kSqeOption>();
        auto* words = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        FillSqeWords<UrmaOpCode::WRITE, kSqeFlags<kSqeOption>, kInlineValueBits<T>, false>(
            words, static_cast<uint32_t>(info_->packed_head), peerInfo_, 0U, dst);
        *reinterpret_cast<__ubuf__ T*>(words + 6U) = value;
    }

    // Stage one write WQE (two WQEBBs with notify) in `stage_`, mirroring hcomm's
    // BuildWriteSqe but with the caller's flag byte instead of URMA_DEFAULT_CFG.
    template <uint32_t kSqeOption, bool kWithNotify>
    __aicore__ inline void BuildWriteSqe(GM_ADDR dst, __gm__ uint8_t* src, uint64_t num_bytes, GM_ADDR notify_addr,
                                         uint64_t notify_value)
    {
        CheckSqeOption<kSqeOption>();
        constexpr UrmaOpCode kOpCode = kWithNotify ? UrmaOpCode::WRITE_WITH_NOTIFY : UrmaOpCode::WRITE;

        __ubuf__ uint64_t* words = reinterpret_cast<__ubuf__ uint64_t*>(stage_);
        // SQE header: flag byte, fixed bits 28/29, owner, opcode; inlineMsgLen stays 0.
        FillSqeWords<kOpCode, kSqeFlags<kSqeOption>, 0U, false>(words, static_cast<uint32_t>(info_->packed_head),
                                                                peerInfo_, 1U, dst);
        __ubuf__ uint64_t* sge = words + 6U;
        if constexpr (kWithNotify) {
            FillNotifyDescriptor(sge, peerInfo_, notify_addr, notify_value);
            sge += 4U;
            // Clear the trailer of the second WQEBB
            for (uint32_t i = 12U; i < 2U * kDistWqebbWords; ++i) {
                words[i] = 0U;
            }
        }
        sge[0] = static_cast<uint32_t>(num_bytes);
        sge[1] = reinterpret_cast<uint64_t>(src);
    }

    // SQ/CQ publish and capacity primitives, shared with BufferChannel (which
    // composes on this channel instead of copying it).
public:
    // Wrap-aware two-segment UB -> SQ copy (the vendor CopyWqeToSq shape); the source
    // is the channel's single-WQE staging area or a buffer channel's staging buffer.
    __aicore__ inline void CopySqeToSq(uint32_t head, uint32_t num_wqebbs, __ubuf__ uint8_t* src)
    {
        CopyWqesToSq<0U>(head, num_wqebbs, src);
    }

    template <int64_t kTimeoutCycles>
    __aicore__ inline void PollCqUntil(uint32_t target)
    {
        uint32_t tail = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_tail_addr));
        // A target already behind the consumed tail is satisfied; nothing to reclaim
        // and nothing to publish.
        if (!CounterBefore(tail, target)) {
            return;
        }

        const uint32_t cqDepth = info_->cq_depth;
        const uint32_t cqMask = cqDepth - 1U;
        const uint32_t sqMask = info_->sq_depth - 1U;
        const uint32_t cqeBytes = info_->num_cqe_bytes;
        uint32_t released = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->sq_tail_addr));

        __gm__ uint32_t* cqe = nullptr;
        do {
            cqe = reinterpret_cast<__gm__ uint32_t*>(info_->cq_base_addr +
                                                     static_cast<uint64_t>(tail & cqMask) * cqeBytes);

            const uint32_t phase = (tail / cqDepth) & 1U;
            uint32_t header = AscendC::ReadGmBypassDCache(cqe);
            if (((header >> 2U) & 1U) == phase) {
                // Not published yet: only this slow path pays for the cycle timer.
                const int64_t start = get_sys_cnt();
                do {
                    if (get_sys_cnt() - start >= kTimeoutCycles) {
                        pypto_panic("dist.channel PollCq timeout, tail %u, target %u\n", tail, target);
                    }
                    CqRelax();
                    header = AscendC::ReadGmBypassDCache(cqe);
                } while (((header >> 2U) & 1U) == phase);
            }

            if ((header >> 16U) != 0U) {
                pypto_panic("dist.channel CQE failed, status %u, substatus %u\n", header >> 24U,
                            (header >> 16U) & 0xFFU);
            }

            // CQE word 1 is the last completed SQ WQEBB index; CQEs report ordered,
            // cumulative completion, so reclamation matches the SIMT poll_cq_entry
            // release accounting. An unreclaimed occupancy above sq_depth would make
            // the modulo ambiguous.
            const uint32_t completed = AscendC::ReadGmBypassDCache(cqe + 1) & sqMask;
            released += ((completed - released) & sqMask) + 1U;
            ++tail;
        } while (tail != target);

        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_tail_addr), tail);
        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_doorbell_addr), tail & 0xFFFFFFU);
        AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->sq_tail_addr), released);
        dsb(DSB_DDR);
    }

    // Reserve SQ/CQ capacity for one indexed chunk.
    template <int64_t kTimeoutCycles>
    __aicore__ inline void ReserveOrWait(uint32_t wqebbs, uint32_t completions)
    {
        uint32_t sqDepth = info_->sq_depth;
        uint32_t cqLimit = info_->cq_depth - kDistNearFullThreshold - completions;

        uint32_t head = static_cast<uint32_t>(info_->packed_head);
        uint32_t expected = static_cast<uint32_t>(info_->packed_head >> 32U);
        int64_t start = get_sys_cnt();
        bool published = false;

        while (true) {
            uint32_t sqTail = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->sq_tail_addr));
            uint32_t cqTail = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(info_->cq_tail_addr));
            uint32_t usedSq = head - sqTail;
            uint32_t usedCq = expected - cqTail;

            if (usedSq <= sqDepth && wqebbs <= sqDepth - usedSq && usedCq <= cqLimit) {
                return;
            }

            // Capacity pressure: publish earlier pending writes.
            if (!published) {
                wq_.ring_doorbell();
                published = true;
            }
            // No completion left to reclaim (equality), or the CQ counters disagree.
            pypto_assert(CounterBefore(cqTail, expected),
                         "dist.channel: SQ/CQ accounting inconsistent, cqTail %u must be before expected %u\n", cqTail,
                         expected);

            if (get_sys_cnt() - start >= kTimeoutCycles) {
                pypto_panic("dist.channel ReserveOrWait timeout, wqebbs %u, usedSq %u, usedCq %u\n", wqebbs, usedSq,
                            usedCq);
            }

            // Reclaim one completion, then recheck both capacities.
            PollCqUntil<kTimeoutCycles>(cqTail + 1U);
        }
    }

private:
    // URMA-plane address of the byte at `local_ptr`: find the channel buffer containing the
    // local address, then apply the same offset to its exchanged remote address.
    __aicore__ inline GM_ADDR RemoteAddrOf(int64_t local_ptr) const
    {
        auto* channel = entity_;
        if (channel == nullptr) {
            pypto_panic("dist.channel: channel not initialized\n");
        }
        if (channel->localBufferAddr == nullptr || channel->remoteBufferAddr == nullptr) {
            pypto_panic("dist.channel.remote_ptr: channel has no buffer descriptors\n");
        }
        const uint32_t numBuffers = channel->localBufferNum < channel->remoteBufferNum ? channel->localBufferNum :
                                                                                         channel->remoteBufferNum;
        for (uint32_t i = 0; i < numBuffers; ++i) {
            const int64_t base = static_cast<int64_t>(channel->localBufferAddr[i].bufferInfo.rma.addr);
            const int64_t size = static_cast<int64_t>(channel->localBufferAddr[i].bufferInfo.rma.size);
            if (base != 0 && local_ptr >= base && local_ptr - base < size) {
                return reinterpret_cast<GM_ADDR>(channel->remoteBufferAddr[i].bufferInfo.rma.addr +
                                                 static_cast<uint64_t>(local_ptr - base));
            }
        }
        pypto_panic("dist.channel.remote_ptr: pointer 0x%llx is not in a region registered on this channel\n",
                    static_cast<unsigned long long>(local_ptr));
        return nullptr;
    }

private:
    __aicore__ inline static __ubuf__ PeerEntity* PeerEntityOf(__ubuf__ uint8_t* base)
    {
        return reinterpret_cast<__ubuf__ PeerEntity*>(base);
    }

    __aicore__ inline static __ubuf__ WorkQueueInfo* WorkQueueInfoOf(__ubuf__ uint8_t* base)
    {
        return reinterpret_cast<__ubuf__ WorkQueueInfo*>(PeerEntityOf(base) + 1);
    }

    __aicore__ inline static __ubuf__ uint8_t* UbufSqe(__ubuf__ uint8_t* base)
    {
        return reinterpret_cast<__ubuf__ uint8_t*>(WorkQueueInfoOf(base) + 1);
    }
};

__aicore__ inline void InitChannel(Channel& ch, __gm__ AscendC::ChannelEntity* entity, __ubuf__ uint8_t* ubuf)
{
    ch.Init(entity, ubuf);
}

struct BufferChannel {
#if defined(__PYPTO_SANITIZER__)
    Channel* ch_ = nullptr;
    __ubuf__ uint8_t* buf_ = nullptr;
    uint32_t slots_ = 0;    // capacity in WQEBBs (buf_bytes / 64)
    uint32_t pending_ = 0;  // staged WQEBBs since the last Submit
    uint32_t base_seq_ = 0; // free-running SQ seq of buf_ slot 0, checked at submit
    uint32_t last_hdr_ = 0; // slot of the last staged op's WQE header (atomics span 2 slots)
#else
    Channel* ch_;
    __ubuf__ uint8_t* buf_;
    uint32_t slots_;    // capacity in WQEBBs (buf_bytes / 64)
    uint32_t pending_;  // staged WQEBBs since the last Submit
    uint32_t base_seq_; // free-running SQ seq of buf_ slot 0, checked at submit
    uint32_t last_hdr_; // slot of the last staged op's WQE header (atomics span 2 slots)
#endif

    __aicore__ inline BufferChannel() = default;

    // Capacity is a trap, not a flush: size the ring for the largest batch.
    __aicore__ inline BufferChannel(Channel* ch, __ubuf__ uint8_t* buf, uint32_t buf_bytes)
        : ch_(ch), buf_(buf), slots_(buf_bytes / kDistWqebbBytes), pending_(0U), base_seq_(0U), last_hdr_(0U)
    {
        if (ch == nullptr || buf == nullptr || buf_bytes < 2U * kDistWqebbBytes ||
            (buf_bytes % kDistWqebbBytes) != 0U) {
            pypto_panic("dist.buffer_channel: buf_bytes %u must be a 64-byte multiple of at least 128\n", buf_bytes);
        }
        if (slots_ > ch->info_->sq_depth) {
            pypto_panic("dist.buffer_channel: buf_bytes %u needs %u WQEBBs but the work queue SQ holds only %u\n",
                        buf_bytes, slots_, ch->info_->sq_depth);
        }
    }

private:
    template <uint32_t kSqeOption>
    __aicore__ inline __ubuf__ uint64_t* BeginStagedSqe(uint32_t extra_wqebbs)
    {
        CheckStagedSqeOption<kSqeOption>();
        // Keep the capacity trap inline: a pypto_panic call in this per-append path
        // costs several cycles. The message is for sanitizer builds only.
        pypto_assert(pending_ + extra_wqebbs <= slots_, "dist.buffer_channel: ring is full; submit first\n");
        if (pending_ + extra_wqebbs > slots_) {
            trap();
        }
        if (pending_ == 0U) {
            base_seq_ = ch_->PackedHead();
        }
        last_hdr_ = pending_;
        return reinterpret_cast<__ubuf__ uint64_t*>(buf_) + static_cast<uint64_t>(pending_) * kDistWqebbWords;
    }

    template <UrmaOpCode kOpCode, uint32_t kSqeOption, uint64_t kExtraWord0 = 0U, uint64_t kExtraWord4 = 0U>
    __aicore__ inline __ubuf__ uint64_t* BeginSqe(GM_ADDR remote, uint32_t extra_wqebbs, uint32_t sge_num = 1U)
    {
        auto* words = BeginStagedSqe<kSqeOption>(extra_wqebbs);
        FillSqeWords<kOpCode, kSqeFlags<kSqeOption>, kExtraWord0, true, kExtraWord4>(words, base_seq_ + pending_,
                                                                                     ch_->peerInfo_, sge_num, remote);
        return words;
    }

public:
    template <uint32_t kSqeOption>
    __aicore__ inline void Write(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes)
    {
        CheckWqeMaxBytes(num_bytes);
        auto* w = BeginSqe<UrmaOpCode::WRITE, kSqeOption>(dst, 1U);
        w[6] = static_cast<uint64_t>(num_bytes);
        w[7] = reinterpret_cast<uint64_t>(src);
        ++pending_;
    }

    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void WriteValue(GM_ADDR dst, T value)
    {
        auto* w = BeginSqe<UrmaOpCode::WRITE, kSqeOption, kInlineValueBits<T>>(dst, 1U, 0U);
        *reinterpret_cast<__ubuf__ T*>(w + 6U) = value;
        ++pending_;
    }

    template <uint32_t kSqeOption>
    __aicore__ inline void Nop()
    {
        auto* words = BeginStagedSqe<kSqeOption>(1U);
        FillFixedSqeWords<UrmaOpCode::NOP, kSqeFlags<kSqeOption>>(words, base_seq_ + pending_, ch_->peerInfo_);
        ++pending_;
    }

    template <uint32_t kSqeOption>
    __aicore__ inline void WriteNotify(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes, __gm__ uint8_t* notify_addr,
                                       uint64_t val)
    {
        CheckWqeMaxBytes(num_bytes);
        auto* w = BeginSqe<UrmaOpCode::WRITE_WITH_NOTIFY, kSqeOption>(dst, 2U);
        FillNotifyDescriptor(w + 6U, ch_->peerInfo_, notify_addr, val);
        w[10] = static_cast<uint32_t>(num_bytes);
        w[11] = reinterpret_cast<uint64_t>(src);
        for (uint32_t i = 12U; i < 2U * kDistWqebbWords; ++i) {
            w[i] = 0U;
        }
        pending_ += 2U;
    }

    // Mark the final header for completion and copy the batch to the SQ. Submit rings the doorbell.
    template <int64_t kTimeoutCycles>
    __aicore__ inline void Flush()
    {
        if (pending_ == 0U) {
            return;
        }
        // Posting on the base channel would invalidate the staged sequence numbers.
        const uint32_t head = ch_->PackedHead();
        if (head != base_seq_) {
            pypto_panic("dist.buffer_channel: the base channel posted while %u WQEBBs were staged "
                        "(head %u, expected %u); do not interleave ch ops with staged appends\n",
                        pending_, head, base_seq_);
        }
        __ubuf__ uint64_t* last = reinterpret_cast<__ubuf__ uint64_t*>(buf_) +
                                  static_cast<uint64_t>(last_hdr_) * kDistWqebbWords;
        last[0] |= kDistSqePublishFlags;
        ch_->template ReserveOrWait<kTimeoutCycles>(pending_, 1U);
        ch_->CopySqeToSq(head, pending_, buf_);
        ch_->AdvanceSq(pending_);
        pending_ = 0U;
    }

    // Publish the staged batch: one Flush plus one doorbell. Always rings, so it
    // also publishes an engine op posted earlier with submit=false.
    template <int64_t kTimeoutCycles>
    __aicore__ inline void Submit()
    {
        Flush<kTimeoutCycles>();
        ch_->Submit();
    }

    // Same scope as the base channel's; traps if WQEBBs were staged and never submitted.
    template <int64_t kTimeoutCycles>
    __aicore__ inline void Drain()
    {
        if (pending_ != 0U) {
            pypto_panic("dist.buffer_channel: %u staged WQEBBs were never submitted before drain\n", pending_);
        }
        ch_->template Drain<kTimeoutCycles>();
    }

    // Same as Drain(), but waits for the base channel's absolute CQE target.
    template <int64_t kTimeoutCycles>
    __aicore__ inline void Drain(uint32_t target)
    {
        if (pending_ != 0U) {
            pypto_panic("dist.buffer_channel: %u staged WQEBBs were never submitted before drain\n", pending_);
        }
        ch_->template Drain<kTimeoutCycles>(target);
    }

    // Publish any staged batch first (flush to the SQ, then ring the doorbell so the
    // engine can see it), then run the non-blocking test on the base channel.
    __aicore__ inline bool TryDrain()
    {
        if (pending_ != 0U) {
            Flush<INT64_MAX>();
            ch_->Submit();
        }
        return ch_->TryDrain();
    }

    // Engine-written read and atomic results are available after Drain.
    template <uint32_t kSqeOption>
    __aicore__ inline void ReadSqe(GM_ADDR src, __gm__ uint8_t* dst, uint64_t num_bytes)
    {
        auto* w = BeginSqe<UrmaOpCode::READ, kSqeOption>(src, 1U);
        w[6] = num_bytes;
        w[7] = reinterpret_cast<uint64_t>(dst);
        ++pending_;
    }

    // Stage one write-reduce WQEBB: the UDF flag byte rides above the caller's option,
    // the reduce fields sit in word 4 above the remote token (the vendor layout).
    template <uint32_t kSqeOption, typename T, uint32_t kReduceOp>
    __aicore__ inline void WriteReduceSqe(GM_ADDR dst, __gm__ uint8_t* src, uint64_t num_bytes)
    {
        CheckReduceType<T, kReduceOp>();
        auto* w = BeginSqe<UrmaOpCode::WRITE, kSqeOption, kDistSqeUdfFlag, ReduceDescriptorBits<T, kReduceOp>()>(dst,
                                                                                                                 1U);
        w[6] = num_bytes;
        w[7] = reinterpret_cast<uint64_t>(src);
        ++pending_;
    }

    // Stage a reduce-on-read WQE: UDF flag set, reduce fields in word 4.
    template <uint32_t kSqeOption, typename T, uint32_t kReduceOp>
    __aicore__ inline void ReadReduceSqe(GM_ADDR src, __gm__ uint8_t* dst, uint64_t num_bytes)
    {
        CheckReduceType<T, kReduceOp>();
        auto* w = BeginSqe<UrmaOpCode::READ, kSqeOption, kDistSqeUdfFlag, ReduceDescriptorBits<T, kReduceOp>()>(src,
                                                                                                                1U);
        w[6] = num_bytes;
        w[7] = reinterpret_cast<uint64_t>(dst);
        ++pending_;
    }

    // Stage one fetch-add (two WQEBBs: the header + the immediate payload the engine
    // writes the previous remote value into, zero-padded like the plain channel).
    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void AtomicFetchAddSqe(GM_ADDR dst, __gm__ uint8_t* fetch, T value)
    {
        CheckAtomicWord<T>();
        if (reinterpret_cast<uint64_t>(dst) % sizeof(T) != 0U) {
            pypto_panic("dist.buffer_channel.atomic_fetch_add: destination 0x%llx is not %u-byte aligned\n",
                        static_cast<unsigned long long>(reinterpret_cast<uint64_t>(dst)),
                        static_cast<unsigned>(sizeof(T)));
        }
        auto* w = BeginSqe<UrmaOpCode::ATOMIC_FADD, kSqeOption>(dst, 2U);
        w[6] = sizeof(T);
        w[7] = reinterpret_cast<uint64_t>(fetch);
        auto* base = reinterpret_cast<__ubuf__ uint8_t*>(w);
        *reinterpret_cast<__ubuf__ T*>(base + kDistWqebbBytes) = value;
        uint32_t offset = kDistWqebbBytes + sizeof(T);
        if constexpr ((kDistWqebbBytes + sizeof(T)) % sizeof(uint64_t) != 0U) {
            *reinterpret_cast<__ubuf__ uint32_t*>(base + offset) = 0U;
            offset += sizeof(uint32_t);
        }
        for (; offset < 2U * kDistWqebbBytes; offset += sizeof(uint64_t)) {
            *reinterpret_cast<__ubuf__ uint64_t*>(base + offset) = 0U;
        }
        pending_ += 2U;
    }

    // Stage one compare-and-swap (two WQEBBs; vendor payload order: swap value at
    // byte 64, compare value right after it).
    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void AtomicCasSqe(GM_ADDR dst, __gm__ uint8_t* fetch, T expected, T desired)
    {
        CheckAtomicWord<T>();
        if (reinterpret_cast<uint64_t>(dst) % sizeof(T) != 0U) {
            pypto_panic("dist.buffer_channel.atomic_cas: destination 0x%llx is not %u-byte aligned\n",
                        static_cast<unsigned long long>(reinterpret_cast<uint64_t>(dst)),
                        static_cast<unsigned>(sizeof(T)));
        }
        auto* w = BeginSqe<UrmaOpCode::ATOMIC_CAS, kSqeOption>(dst, 2U);
        w[6] = sizeof(T);
        w[7] = reinterpret_cast<uint64_t>(fetch);
        auto* base = reinterpret_cast<__ubuf__ uint8_t*>(w);
        *reinterpret_cast<__ubuf__ T*>(base + kDistWqebbBytes) = desired;
        *reinterpret_cast<__ubuf__ T*>(base + kDistWqebbBytes + sizeof(T)) = expected;
        uint32_t offset = kDistWqebbBytes + 2U * sizeof(T);
        if constexpr ((kDistWqebbBytes + 2U * sizeof(T)) % sizeof(uint64_t) != 0U) {
            *reinterpret_cast<__ubuf__ uint32_t*>(base + offset) = 0U;
            offset += sizeof(uint32_t);
        }
        for (; offset < 2U * kDistWqebbBytes; offset += sizeof(uint64_t)) {
            *reinterpret_cast<__ubuf__ uint64_t*>(base + offset) = 0U;
        }
        pending_ += 2U;
    }

    // Append an engine read (one WQEBB, at most 256 MiB) — staged like Write; the
    // fetched bytes are engine-written and readable only after Drain.
    template <uint32_t kSqeOption>
    __aicore__ inline void Read(GM_ADDR src, __gm__ uint8_t* dst, int64_t num_bytes)
    {
        CheckWqeMaxBytes(num_bytes);
        ReadSqe<kSqeOption>(src, dst, static_cast<uint64_t>(num_bytes));
    }

    // Append an engine-side reduction (one WQEBB, at most 256 MiB).
    template <uint32_t kSqeOption, typename T, uint32_t kReduceOp>
    __aicore__ inline void WriteReduce(GM_ADDR dst, __gm__ uint8_t* src, int64_t num_bytes)
    {
        CheckWqeMaxBytes(num_bytes);
        WriteReduceSqe<kSqeOption, T, kReduceOp>(dst, src, static_cast<uint64_t>(num_bytes));
    }

    // Append a reduce-on-read (one WQEBB, <= 256 MiB); read `dst` after Drain().
    template <uint32_t kSqeOption, typename T, uint32_t kReduceOp>
    __aicore__ inline void ReadReduce(GM_ADDR src, __gm__ uint8_t* dst, int64_t num_bytes)
    {
        CheckWqeMaxBytes(num_bytes);
        ReadReduceSqe<kSqeOption, T, kReduceOp>(src, dst, static_cast<uint64_t>(num_bytes));
    }

    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void AtomicFetchAdd(GM_ADDR dst, __gm__ uint8_t* fetch, T value)
    {
        AtomicFetchAddSqe<kSqeOption, T>(dst, fetch, value);
    }

    template <uint32_t kSqeOption, typename T>
    __aicore__ inline void AtomicCas(GM_ADDR dst, __gm__ uint8_t* fetch, T expected, T desired)
    {
        AtomicCasSqe<kSqeOption, T>(dst, fetch, expected, desired);
    }
};
#endif // defined(PYPTO_DIST_HAVE_URMA_WQ)

} // namespace pypto::dist

#endif // defined(__DAV_VEC__)
