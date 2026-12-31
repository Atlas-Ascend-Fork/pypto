/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#pragma once

#include <dist/common.h>

#if defined(__DAV_VEC__) && defined(PYPTO_DIST_HAVE_HCOMM)
namespace pypto::dist {

// HNS1825 RoCE device-side WQE/CQE encoding.
// WQEs and CQEs live in host-registered GM; AICore writes them through MTE3
// (UB -> GM) and rings the host doorbell entry through the bypassed scalar store.
namespace hns1825 {
constexpr uint32_t kOptionFenceBit = 1U << 3U; // UrmaOption.FENCE bit in the PyPTO option byte
constexpr uint32_t kOptionCqeBit = 1U << 5U;   // UrmaOption.CQE bit in the PyPTO option byte
constexpr uint32_t kCqeMinBytes = 32U;         // minimum CQE stride (sizeof(AscendC::RoceCqeEntry))
constexpr uint32_t kSqIndexMask = 0xFFFFU;
constexpr uint32_t kCqIndexMask = 0xFFFFFFU;
constexpr uint32_t kQpnMask = (1U << 20U) - 1U;
constexpr uint64_t kMaxDataBytes = 1ULL << 30U; // PyPTO single-WQE payload limit

// WQE control section (dw0/dw1) and task section bit layout, mirroring
// CANN's HNS1825 asccomm encoder.
constexpr uint32_t kCtrlValue = 0x40U;
constexpr uint32_t kSqVaBit = 0x20U;
constexpr uint32_t kSqInlineBit = 0x40U;
constexpr uint32_t kSqSignalBit = 0x80U;
constexpr uint32_t kTaskOptypeShift = 24U;
constexpr uint32_t kTaskSignalBit = 1U << 29U;
constexpr uint32_t kTaskFenceBit = 1U << 30U;
constexpr uint32_t kCmpTaskLen1 = 1U;
constexpr uint32_t kCmpTaskLenShift = 28U;
constexpr uint32_t kTaskSegAlign = 8U;
constexpr uint32_t kDataSegShift = 4U;
constexpr uint32_t kSectionAlignShift = 3U;
constexpr uint32_t kReadLastExtLen = 4U;
constexpr uint32_t kNextSgeInvalid = 1U << 31U;
constexpr uint32_t kLocalKeyMask = 0xFFFFFF00U;

// SQ doorbell entry fields.
constexpr uint32_t kSqDbPiShift = 8U;
constexpr uint32_t kSqDbType = 21U;
// CANN 9.3.0 uses the fixed SGID index 1; newer asc-comm derives it from
// dbVendorSpecified[59:53], which this toolkit's host doorbell path leaves unused.
constexpr uint32_t kSqDbSgidIdx = 1U;
constexpr uint32_t kSqDbCosShift = 24U;
constexpr uint32_t kSqDbMtuShift = 50U;
constexpr uint32_t kSqDbVendorMask = 0x7U;

// CQE fields.
constexpr uint32_t kCqeOpcodeShift = 27U;
constexpr uint32_t kCqeInvalid = 0x1FU;
constexpr uint32_t kCqeError = 0x1EU;
constexpr uint32_t kCqeOwnerShift = 31U;
constexpr uint32_t kCqeOwnerBit = 1U << kCqeOwnerShift;
constexpr uint32_t kCqeSyndromeWord = 7U;
constexpr uint32_t kCqeSyndromeMask = 0xFFU;
constexpr uint32_t kCqeWqeCounterShift = 16U;
constexpr uint32_t kCqeErrCodeShift = 20U;
constexpr uint32_t kCqeErrCodeMask = 0xFU;

enum class OperationType : uint32_t {
    WRITE = 4U,
    READ = 8U,
    ATOMIC_CAS = 12U,
    ATOMIC_FAA = 13U,
};

static_assert(sizeof(AscendC::RoceWqeEntry) == kDistWqebbBytes, "HNS1825 WQE must fill one 64-byte WQEBB");
static_assert(sizeof(AscendC::RoceWqeCtrlSeg) + sizeof(AscendC::RoceWqeTaskSeg) + sizeof(AscendC::RoceWqeDataSeg) ==
                  sizeof(AscendC::RoceWqeEntry),
              "HNS1825 WQE sections must occupy the full 64-byte WQEBB");
static_assert(sizeof(AscendC::RoceCqeEntry) == hns1825::kCqeMinBytes,
              "HNS1825 CQE minimum stride must match the wire CQE size");
static_assert(sizeof(AscendC::RoceDbEntry) == 8U, "HNS1825 doorbell entry must be 8 bytes");

// The eight-word copy encoder hard-codes the SDK layout below.
using Wqe = AscendC::RoceWqeEntry;
static_assert(alignof(Wqe) >= alignof(uint64_t), "HNS1825 WQE must support 64-bit word stores");
static_assert(sizeof(AscendC::RoceWqeDataSeg) == 16 && sizeof(AscendC::RoceWqeTaskSeg) == 32 &&
                  offsetof(Wqe, ctrl.owner_sl) == 0 && offsetof(Wqe, ctrl.df_tsl) == 1 &&
                  offsetof(Wqe, ctrl.wf_bdsl) == 2 && offsetof(Wqe, ctrl.cl_pi) == 4 && offsetof(Wqe, ctrl.db) == 8 &&
                  offsetof(Wqe, task.com_task.value) == 16 && offsetof(Wqe, task.data_len) == 20 &&
                  offsetof(Wqe, task.imm_data) == 24 && offsetof(Wqe, task.dw3.value) == 28 &&
                  offsetof(Wqe, task.va_remote) == 32 && offsetof(Wqe, task.r_key) == 40 &&
                  offsetof(Wqe, task.ulp) == 44 && offsetof(Wqe, data.va_local) == 48 &&
                  offsetof(Wqe, data.r_len) == 56 && offsetof(Wqe, data.le_key) == 60,
              "HNS1825 SDK WQE layout does not match the eight-word copy encoder");

// Positive lengths, non-wrapping registrations. If addr < base, the unsigned
// offset is at least 2^64 - base and therefore larger than size - len.
__aicore__ inline bool ContainsRange(uint64_t base, uint64_t size, uint64_t addr, uint64_t len)
{
    return len <= size && addr - base <= size - len;
}

__aicore__ inline uint32_t FindBufferIndex(const AscendC::RegedBufferEntity* buffers, uint32_t count, uint64_t addr,
                                           uint64_t len)
{
    for (uint32_t i = 0U; i < count; ++i) {
        const auto& region = buffers[i].bufferInfo.rma;
        // Cache only regions whose last byte fits in the address space.
        if (region.size - 1ULL <= ~static_cast<uint64_t>(region.addr) &&
            ContainsRange(region.addr, region.size, addr, len)) {
            return i;
        }
    }
    pypto_panic("dist.hns1825: address 0x%llx (len %llu) is not in a registered buffer\n",
                static_cast<unsigned long long>(addr), static_cast<unsigned long long>(len));
    return 0U;
}

struct RegisteredRegion {
    uint64_t base, size;
    uint32_t keyBe, ulpBe; // Final wire fields. Only local transfers use ulpBe.

    __aicore__ inline bool Covers(uint64_t addr, uint64_t len) const { return ContainsRange(base, size, addr, len); }

    __aicore__ inline bool Overlaps(const RegisteredRegion& other) const
    {
        return base <= other.base ? other.base - base < size : base - other.base < other.size;
    }

    template <bool kRemote>
    __aicore__ inline void Load(const AscendC::RegedBufferEntity* buffers, uint32_t count, uint64_t addr, uint64_t len)
    {
        const auto& region = buffers[FindBufferIndex(buffers, count, addr, len)].bufferInfo.rma;
        const auto& keys = region.protectionInfo.memInfo.roce;
        base = region.addr;
        size = region.size;
        if constexpr (kRemote) {
            keyBe = bswap32(keys.rkey);
        } else {
            keyBe = bswap32(keys.lkey | kNextSgeInvalid);
            ulpBe = bswap32(keys.lkey & kLocalKeyMask);
        }
    }
};

__aicore__ inline void CheckCopyBytes(int64_t num_bytes)
{
    if (num_bytes <= 0 || static_cast<uint64_t>(num_bytes) > kMaxDataBytes) {
        pypto_panic("dist.hns1825: transfer length %lld is outside (0, 1GiB]\n", static_cast<long long>(num_bytes));
    }
}

} // namespace hns1825

struct RoceBufferChannel;

struct RoceChannel {
#if defined(__PYPTO_SANITIZER__)
    __gm__ AscendC::ChannelEntity* entity_ = nullptr;
    __ubuf__ uint8_t* scratch_ = nullptr;
#else
    __gm__ AscendC::ChannelEntity* entity_;
    __ubuf__ uint8_t* scratch_;
#endif
    struct QueuePairState {
        uint32_t sqHead, sqTail, cqHead, cqTail, dbHead;
        uint32_t qpn, qpnMasked, sqDepth, cqDepth, cqeSize;
        uint64_t sqVa, cqVa, sqDbHwVa, cqDbSwVa, lockAddr, doorbellBase;
    };
    QueuePairState queue_;
    struct RegionCache {
        hns1825::RegisteredRegion current, alternate;
    };
    RegionCache localRegions_, remoteRegions_;

    __aicore__ inline RoceChannel() = default;

    __aicore__ inline void Init(__gm__ AscendC::ChannelEntity* entity, __ubuf__ uint8_t* ubuf)
    {
        pypto_assert(entity != nullptr && ubuf != nullptr, "dist.channel: null channel entity or scratch buffer\n");
        entity_ = entity;
        scratch_ = ubuf;
        if (entity->protocol != AscendC::COMM_PROTOCOL_ROCE || entity->sqNum == 0U || entity->cqNum == 0U ||
            entity->sqContextAddr == nullptr || entity->cqContextAddr == nullptr) {
            pypto_panic("dist.channel: invalid HNS1825 channel entity\n");
        }
        const auto& sq = entity->sqContextAddr[0].contextInfo.roceSq;
        const auto& cq = entity->cqContextAddr[0].contextInfo.roceCq;
        const bool validSq = sq.sqVa && sq.dbHwVa && sq.qpn && !(sq.dbHwVa & 7ULL) && sq.depth > 1U &&
                             sq.depth <= hns1825::kSqIndexMask && (sq.depth & (sq.depth - 1U)) == 0U;
        // The poller reads the first two CQE words as one aligned 64-bit value.
        const bool validCq = cq.cqVa && cq.dbSwVa && cq.headAddr && cq.cqeSize >= hns1825::kCqeMinBytes &&
                             ((cq.cqVa | cq.cqeSize) & 7U) == 0U && cq.cqDepth > kDistNearFullThreshold &&
                             (cq.cqDepth & (cq.cqDepth - 1U)) == 0U;
        if (!validSq || !validCq) {
            pypto_panic("dist.channel: unsupported HNS1825 queue context\n");
        }
        queue_.qpn = sq.qpn;
        queue_.qpnMasked = sq.qpn & hns1825::kQpnMask;
        queue_.lockAddr = cq.headAddr;
        queue_.sqDepth = sq.depth;
        queue_.cqDepth = cq.cqDepth;
        queue_.cqeSize = cq.cqeSize;
        queue_.sqVa = sq.sqVa;
        queue_.cqVa = cq.cqVa;
        queue_.sqDbHwVa = sq.dbHwVa;
        queue_.cqDbSwVa = cq.dbSwVa;
        queue_.doorbellBase = BuildDoorbellBase(sq.qpn, sq.dbVendorSpecified);
        RefreshQueueState();
        localRegions_ = {};
        remoteRegions_ = {};
    }

    __aicore__ inline uint32_t SqPi() const { return queue_.sqHead; }
    __aicore__ inline uint32_t SqCi() const { return AscendC::ReadGmBypassDCache<uint32_t>(&entity_->sqTail); }
    __aicore__ inline uint32_t SqDepth() const { return queue_.sqDepth; }
    __aicore__ inline uint32_t CqPi() const { return queue_.cqHead; }
    __aicore__ inline uint32_t CqCi() const { return AscendC::ReadGmBypassDCache<uint32_t>(&entity_->cqTail); }
    __aicore__ inline uint32_t CqDepth() const { return queue_.cqDepth; }

    // Another AIV may have advanced either queue while we waited for the lock.
    __aicore__ __noinline void Lock()
    {
        auto* lock = reinterpret_cast<__gm__ uint32_t*>(queue_.lockAddr);
        while (atomicCAS(lock, kDistLockFree, kDistLockHeld) != kDistLockFree) {
            Relax<kDistLockBackoff>();
        }
        RefreshQueueState();
    }

    __aicore__ __noinline void Unlock()
    {
        // Posts and polls already published their cursors. Flush deferred work
        // and order its doorbell before the next AIV acquires the lock.
        RingDoorbellIfPending();
        dsb(DSB_DDR);
        (void)atomicCAS(reinterpret_cast<__gm__ uint32_t*>(queue_.lockAddr), kDistLockHeld, kDistLockFree);
    }

    template <typename T>
    __aicore__ inline __gm__ T* RemoteAddr(int64_t local_ptr) const
    {
        if (entity_ == nullptr || entity_->localBufferAddr == nullptr || entity_->remoteBufferAddr == nullptr) {
            pypto_panic("dist.channel.remote_ptr: channel has no buffer descriptors\n");
        }
        const uint64_t local = static_cast<uint64_t>(local_ptr);
        const uint32_t index = hns1825::FindBufferIndex(entity_->localBufferAddr, entity_->localBufferNum, local, 1U);
        if (index >= entity_->remoteBufferNum) {
            pypto_panic("dist.channel.remote_ptr: pointer 0x%llx is not in a registered region\n",
                        static_cast<unsigned long long>(local));
        }
        const uint64_t offset = local - entity_->localBufferAddr[index].bufferInfo.rma.addr;
        return reinterpret_cast<__gm__ T*>(entity_->remoteBufferAddr[index].bufferInfo.rma.addr + offset);
    }

    // Each direct post advances cqHead by one, so always request its CQE.
    template <int64_t kTimeout, bool kSubmit, uint32_t kOption>
    __aicore__ inline void Write(GM_ADDR dst, __gm__ uint8_t* src, int64_t bytes)
    {
        EncodeCopy<Op::WRITE, kOption | kSignal>(scratch_, SqPi(), dst, src, bytes);
        PostWqes<kTimeout, kSubmit>(scratch_, 1U);
    }

    template <int64_t kTimeout, bool kSubmit, uint32_t kOption>
    __aicore__ inline void Read(GM_ADDR src, __gm__ uint8_t* dst, int64_t bytes)
    {
        EncodeCopy<Op::READ, kOption | kSignal>(scratch_, SqPi(), src, dst, bytes);
        PostWqes<kTimeout, kSubmit>(scratch_, 1U);
    }

    template <int64_t kTimeout, typename T, bool kSubmit, uint32_t kOption>
    __aicore__ inline void WriteValue(GM_ADDR dst, T value)
    {
        EncodeInlineWrite(scratch_, SqPi(), kOption | kSignal, dst, value);
        PostWqes<kTimeout, kSubmit>(scratch_, 1U);
    }

    template <int64_t kTimeout, typename T, bool kSubmit, uint32_t kOption>
    __aicore__ inline void AtomicFetchAdd(GM_ADDR dst, __gm__ uint8_t* fetch, T value)
    {
        EncodeAtomic(scratch_, SqPi(), kOption | kSignal, Op::ATOMIC_FAA, dst, fetch, value);
        PostWqes<kTimeout, kSubmit>(scratch_, 1U);
    }

    template <int64_t kTimeout, typename T, bool kSubmit, uint32_t kOption>
    __aicore__ inline void AtomicCas(GM_ADDR dst, __gm__ uint8_t* fetch, T expected, T desired)
    {
        EncodeAtomic(scratch_, SqPi(), kOption | kSignal, Op::ATOMIC_CAS, dst, fetch, desired, expected);
        PostWqes<kTimeout, kSubmit>(scratch_, 1U);
    }

    __aicore__ inline uint32_t Submit()
    {
        RingDoorbellIfPending();
        return queue_.cqHead;
    }

    __aicore__ inline uint32_t SubmitPositioned(uint32_t num_wqebb, uint32_t num_cqe)
    {
        if (num_cqe > num_wqebb) {
            pypto_panic("dist.channel: num_cqe %u exceeds num_wqebb %u\n", num_cqe, num_wqebb);
        }
        if (num_wqebb == 0U) {
            return Submit();
        }
        const uint32_t used = SqPi() - queue_.sqTail;
        const uint32_t usedCq = CqPi() - queue_.cqTail;
        pypto_assert(usedCq <= CqDepth() && num_cqe <= CqDepth() - usedCq,
                     "dist.channel: num_cqe %u exceeds free CQ space (depth %u, used %u)\n", num_cqe, CqDepth(),
                     usedCq);
        pypto_assert(used < SqDepth() && num_wqebb < SqDepth() - used,
                     "dist.channel: num_wqebb %u exceeds free SQ space (sq_depth %u, used %u)\n", num_wqebb, SqDepth(),
                     used);
        WriteInvalidWqebb(SqPi() + num_wqebb);
        PublishHeads<true>(num_wqebb, num_cqe);
        return CqPi();
    }

    // Drain never publishes deferred work. Call Submit first.
    template <int64_t kTimeout>
    __aicore__ inline void Drain()
    {
        Drain<kTimeout>(CqPi());
    }

    template <int64_t kTimeout>
    __aicore__ inline void Drain(uint32_t target)
    {
        PollCompletions<kTimeout, WaitMode::All>(target);
    }

    __aicore__ inline uint32_t TryDrain(int64_t max = 0)
    {
        pypto_assert(max >= 0 && max <= 0x7FFFFFFFLL, "dist.channel.try_drain: max %lld is outside [0, 2147483647]\n",
                     static_cast<long long>(max));
        return PollCompletions<0, WaitMode::None>(queue_.cqHead, static_cast<uint32_t>(max));
    }

    friend struct RoceBufferChannel;

private:
    using Op = hns1825::OperationType;
    static constexpr uint32_t kSignal = hns1825::kOptionCqeBit;
    enum class WaitMode { All, First, None };

    __aicore__ inline void RefreshQueueState()
    {
        queue_.sqHead = AscendC::ReadGmBypassDCache<uint32_t>(&entity_->sqHead);
        queue_.sqTail = SqCi();
        queue_.cqHead = AscendC::ReadGmBypassDCache<uint32_t>(&entity_->cqHead);
        queue_.cqTail = CqCi();
        // HNS1825 keeps no software doorbell record; the previous lock owner flushes
        // deferred posts before releasing the channel.
        queue_.dbHead = queue_.sqHead;
    }

    template <bool kRemote>
    __aicore__ inline const hns1825::RegisteredRegion& LookupRegion(uint64_t addr, uint64_t len)
    {
        auto& cache = kRemote ? remoteRegions_ : localRegions_;
        if (__builtin_expect(cache.current.Covers(addr, len), 1)) {
            return cache.current;
        }
        if (cache.alternate.Covers(addr, len)) {
            return cache.alternate;
        }
        return LoadRegion<kRemote>(cache, addr, len);
    }

    template <bool kRemote>
    __aicore__ inline __attribute__((cold)) const hns1825::RegisteredRegion& LoadRegion(RegionCache& cache,
                                                                                        uint64_t addr, uint64_t len)
    {
        auto* buffers = kRemote ? entity_->remoteBufferAddr : entity_->localBufferAddr;
        const uint32_t count = kRemote ? entity_->remoteBufferNum : entity_->localBufferNum;
        const auto old = cache.current;
        cache.current.template Load<kRemote>(buffers, count, addr, len);
        // Keep both keys for disjoint double buffers. Overlaps retain the original
        // last-hit selection rule, including when a span crosses a boundary.
        if (count == 2U && old.size != 0U && !old.Overlaps(cache.current)) {
            cache.alternate = old;
        }
        return cache.current;
    }

    __aicore__ inline uint32_t TaskFlagsBe(uint32_t option, Op op) const
    {
        const uint32_t flags = (static_cast<uint32_t>(op) << hns1825::kTaskOptypeShift) |
                               ((option & hns1825::kOptionFenceBit) ? hns1825::kTaskFenceBit : 0U) |
                               ((option & hns1825::kOptionCqeBit) ? hns1825::kTaskSignalBit : 0U);
        return bswap32(flags);
    }

    // Every local builder emits one WQEBB with a single data segment.
    static constexpr uint16_t kDataUnitsBe = bswap16(1U << (hns1825::kDataSegShift - hns1825::kSectionAlignShift));
    static constexpr uint32_t kTaskLengthBe = bswap32(hns1825::kCmpTaskLen1 << hns1825::kCmpTaskLenShift);

    __aicore__ static inline constexpr uint8_t ControlFlags(uint32_t option, bool isInline)
    {
        constexpr uint32_t units = sizeof(AscendC::RoceWqeTaskSeg) / hns1825::kTaskSegAlign;
        return hns1825::kSqVaBit | units | ((option & kSignal) ? hns1825::kSqSignalBit : 0U) |
               (isInline ? hns1825::kSqInlineBit : 0U);
    }

    __aicore__ inline void EncodeControl(__ubuf__ AscendC::RoceWqeEntry* entry, uint32_t head, uint32_t option,
                                         bool isInline) const
    {
        entry->ctrl.owner_sl = static_cast<uint8_t>(hns1825::kCtrlValue | ((head & SqDepth()) ? 0x80U : 0U));
        entry->ctrl.df_tsl = ControlFlags(option, isInline);
        entry->ctrl.wf_bdsl = kDataUnitsBe;
        entry->ctrl.cl_pi = kTaskLengthBe;
        entry->ctrl.db = 0ULL;
    }

    __aicore__ inline void EncodeLocalData(__ubuf__ AscendC::RoceWqeEntry* entry, uint64_t local, uint32_t bytesBe,
                                           uint32_t lkeyBe) const
    {
        entry->data.va_local = bswap64(local);
        entry->data.r_len = bytesBe;
        entry->data.le_key = lkeyBe;
    }

    // Inline writes and registered transfers share the same remote task.
    __aicore__ inline void EncodeTransfer(__ubuf__ AscendC::RoceWqeEntry* entry, uint32_t option, Op op,
                                          uint64_t remote, uint32_t bytesBe, uint32_t rkeyBe, uint32_t ulpBe) const
    {
        entry->task.com_task.value = TaskFlagsBe(option, op);
        entry->task.data_len = bytesBe;
        entry->task.imm_data = 0U;
        entry->task.dw3.value = op == Op::READ ? bswap32(hns1825::kReadLastExtLen) : 0U;
        entry->task.va_remote = bswap64(remote);
        entry->task.r_key = rkeyBe;
        entry->task.ulp = ulpBe;
    }

    struct CopyFields {
        uint32_t bytesBe, rkeyBe, ulpBe, lkeyBe;
    };

    // Deltas are zero for a single WQE. For a regular batch, validate both
    // complete spans once but encode only the per-WQE length.
    __aicore__ inline CopyFields ResolveCopy(uint64_t remote, uint64_t local, int64_t bytes, uint64_t remoteDelta = 0,
                                             uint64_t localDelta = 0)
    {
        hns1825::CheckCopyBytes(bytes);
        const uint64_t remoteSpan = remoteDelta + bytes;
        const uint64_t localSpan = localDelta + bytes;
        const uint32_t bytesBe = bswap32(static_cast<uint32_t>(bytes));
        // Keep the usual pair of hits on a single path with no alternate loads.
        const auto& r = remoteRegions_.current;
        const auto& l = localRegions_.current;
        if (__builtin_expect(r.Covers(remote, remoteSpan) && l.Covers(local, localSpan), 1)) {
            return {bytesBe, r.keyBe, l.ulpBe, l.keyBe};
        }
        const auto& remoteRegion = LookupRegion<true>(remote, remoteSpan);
        const auto& localRegion = LookupRegion<false>(local, localSpan);
        return {bytesBe, remoteRegion.keyBe, localRegion.ulpBe, localRegion.keyBe};
    }

    template <Op kOp, uint32_t kOption>
    __aicore__ inline void StoreCopy(__ubuf__ uint8_t* wqe, uint32_t head, uint64_t remote, uint64_t local,
                                     const CopyFields& fields) const
    {
        // The control word is constant except for the wrap bit in owner_sl.
        constexpr uint32_t ctrl = hns1825::kCtrlValue | (ControlFlags(kOption, false) << 8U) |
                                  (static_cast<uint32_t>(kDataUnitsBe) << 16U);
        constexpr uint32_t ext = kOp == Op::READ ? bswap32(hns1825::kReadLastExtLen) : 0U;
        auto* words = reinterpret_cast<__ubuf__ uint64_t*>(wqe);
        words[0] = PackWords(ctrl, kTaskLengthBe) | ((head & SqDepth()) ? 0x80U : 0U);
        words[1] = 0ULL;
        words[2] = PackWords(TaskFlagsBe(kOption, kOp), fields.bytesBe);
        words[3] = PackWords(0U, ext);
        words[4] = bswap64(remote);
        words[5] = PackWords(fields.rkeyBe, fields.ulpBe);
        words[6] = bswap64(local);
        words[7] = PackWords(fields.bytesBe, fields.lkeyBe);
    }

    template <Op kOp, uint32_t kOption>
    __aicore__ inline void EncodeCopy(__ubuf__ uint8_t* wqe, uint32_t head, GM_ADDR remote, __gm__ uint8_t* local,
                                      int64_t bytes)
    {
        const uint64_t remoteAddr = reinterpret_cast<uint64_t>(remote);
        const uint64_t localAddr = reinterpret_cast<uint64_t>(local);
        const auto fields = ResolveCopy(remoteAddr, localAddr, bytes);
        StoreCopy<kOp, kOption>(wqe, head, remoteAddr, localAddr, fields);
    }

    template <typename T>
    __aicore__ inline void EncodeInlineWrite(__ubuf__ uint8_t* wqe, uint32_t head, uint32_t option, GM_ADDR dst,
                                             T value)
    {
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8,
                      "HNS1825 inline writes support 1/2/4/8-byte scalar values");
        const uint64_t remote = reinterpret_cast<uint64_t>(dst);
        if (remote & (sizeof(T) - 1U)) {
            pypto_panic("dist.roce: inline destination 0x%llx is not naturally aligned\n",
                        static_cast<unsigned long long>(remote));
        }
        const uint32_t rkeyBe = LookupRegion<true>(remote, sizeof(T)).keyBe;
        auto* entry = reinterpret_cast<__ubuf__ AscendC::RoceWqeEntry*>(wqe);
        EncodeControl(entry, head, option, true);
        EncodeTransfer(entry, option, Op::WRITE, remote, bswap32(sizeof(T)), rkeyBe, 0U);
        uint64_t bits = 0;
        __builtin_memcpy(&bits, &value, sizeof(T));
        entry->data.va_local = bits;
        entry->data.r_len = 0U;
        entry->data.le_key = 0U;
    }

    template <typename T>
    __aicore__ inline void EncodeAtomic(__ubuf__ uint8_t* wqe, uint32_t head, uint32_t option, Op op, GM_ADDR dst,
                                        __gm__ uint8_t* fetch, T swapOrAdd, uint64_t compare = 0ULL)
    {
        static_assert(sizeof(T) == 8, "HNS1825 atomics require 64-bit values");
        const uint64_t remote = reinterpret_cast<uint64_t>(dst);
        const uint64_t local = reinterpret_cast<uint64_t>(fetch);
        if ((remote | local) & 7U) {
            pypto_panic("dist.roce: atomic destination and fetch must be 8-byte aligned\n");
        }
        const uint32_t rkeyBe = LookupRegion<true>(remote, sizeof(T)).keyBe;
        const uint32_t lkeyBe = LookupRegion<false>(local, sizeof(T)).keyBe;
        auto* entry = reinterpret_cast<__ubuf__ AscendC::RoceWqeEntry*>(wqe);
        EncodeControl(entry, head, option, false);
        entry->atomic_task.com_task.value = TaskFlagsBe(option, op);
        entry->atomic_task.r_key = rkeyBe;
        entry->atomic_task.va_remote = bswap64(remote);
        entry->atomic_task.swap_add_data = bswap64(static_cast<uint64_t>(swapOrAdd));
        entry->atomic_task.compare_data = bswap64(compare);
        EncodeLocalData(entry, local, bswap32(sizeof(T)), lkeyBe);
    }

    // Event 0 is shared with URMA. Finish DMA before publishing or reusing UB.
    __aicore__ inline void BeginMte3()
    {
        set_flag(PIPE_S, PIPE_MTE3, 0);
        wait_flag(PIPE_S, PIPE_MTE3, 0);
    }

    __aicore__ inline void EndMte3()
    {
        set_flag(PIPE_MTE3, PIPE_S, 0);
        wait_flag(PIPE_MTE3, PIPE_S, 0);
    }

    __aicore__ inline __gm__ uint8_t* SendSlot(uint32_t index) const
    {
        const uint32_t slot = index & (SqDepth() - 1U);
        return reinterpret_cast<__gm__ uint8_t*>(queue_.sqVa) + slot * kDistWqebbBytes;
    }

    __aicore__ inline void CopyToSendQueue(uint32_t index, __ubuf__ uint8_t* src, uint32_t count)
    {
        asc_copy_ub2gm_align(SendSlot(index), src, 1, count * kDistWqebbBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             0, 0);
    }

    // HNS1825 hardware scans WQEs until an invalid owner byte; pre-mark the slot
    // after the last posted WQEBB so the NIC stops there until the next post.
    __aicore__ inline void WriteInvalidWqebb(uint32_t next_index) const
    {
        const uint8_t owner_sl = ((next_index & SqDepth()) == 0U) ? 0xFFU : 0x7FU;
        AscendC::WriteGmBypassDCache<uint8_t>(SendSlot(next_index), owner_sl);
    }

    // A direct post and a staged batch both produce exactly one completion.
    template <int64_t kTimeout, bool kSubmit>
    __aicore__ inline void PostWqes(__ubuf__ uint8_t* src, uint32_t count)
    {
        ReserveSendSpace<kTimeout>(count);
        const uint32_t head = SqPi();
        const uint32_t room = SqDepth() - (head & (SqDepth() - 1U));
        BeginMte3();
        if (count == 1U || count <= room) {
            CopyToSendQueue(head, src, count);
        } else {
            CopyToSendQueue(head, src, room);
            CopyToSendQueue(0U, src + room * kDistWqebbBytes, count - room);
        }
        WriteInvalidWqebb(head + count);
        EndMte3();
        PublishHeads<kSubmit>(count, 1U);
    }

    template <bool kSubmit>
    __aicore__ inline void PublishHeads(uint32_t blocks, uint32_t completions)
    {
        queue_.sqHead += blocks;
        queue_.cqHead += completions;
        AscendC::WriteGmBypassDCache<uint32_t>(&entity_->sqHead, SqPi());
        if (completions != 0U) {
            AscendC::WriteGmBypassDCache<uint32_t>(&entity_->cqHead, CqPi());
        }
        // Order the completed DMA, stop marker and heads before notifying the NIC.
        dsb(DSB_DDR);
        if constexpr (kSubmit) {
            WriteDoorbell();
        }
    }

    // Let the SDK bitfields define the layout. Only the producer index changes.
    __aicore__ inline uint64_t BuildDoorbellBase(uint32_t qpn, uint64_t vendor) const
    {
        AscendC::RoceDbEntry entry;
        entry.dw0.value = 0ULL;
        entry.dw0.bs.ctx_size = 1U;
        entry.dw0.bs.qpn = qpn;
        entry.dw0.bs.cos = (vendor >> hns1825::kSqDbCosShift) & hns1825::kSqDbVendorMask;
        entry.dw0.bs.type = hns1825::kSqDbType;
        entry.dw0.bs.mtu_shift = (vendor >> hns1825::kSqDbMtuShift) & hns1825::kSqDbVendorMask;
        entry.dw0.bs.sgid_idx = hns1825::kSqDbSgidIdx;
        return entry.dw0.value;
    }

    // Both callers issue a DDR barrier immediately before this store.
    __aicore__ inline void WriteDoorbell()
    {
        const uint32_t head = SqPi();
        AscendC::RoceDbEntry entry;
        entry.dw0.value = queue_.doorbellBase;
        entry.dw0.bs.pi = (head >> hns1825::kSqDbPiShift) & 0xFFU;
        auto* doorbells = reinterpret_cast<__gm__ uint64_t*>(queue_.sqDbHwVa);
        AscendC::WriteGmBypassDCache<uint64_t>(doorbells + (head & 0xFFU), entry.dw0.value);
        queue_.dbHead = head;
    }

    __aicore__ inline void RingDoorbellIfPending()
    {
        if (queue_.dbHead != SqPi()) {
            dsb(DSB_DDR);
            WriteDoorbell();
        }
    }

    // Direct posts and staged batches are both smaller than the ring. Keep
    // the slot following the batch free for the invalid owner marker.
    __aicore__ inline bool HasSendSpace(uint32_t count) const
    {
        return SqPi() - queue_.sqTail < SqDepth() - count &&
               CqPi() - queue_.cqTail < CqDepth() - kDistNearFullThreshold;
    }

    // Send-space pressure slow path of ReserveSendSpace. Kept out of line: every op
    // wrapper inlines ReserveSendSpace's fast check, but the wait loop is large and cold.
    template <int64_t kTimeout>
    __aicore__ __noinline void ReserveSendSpaceSlow(uint32_t count)
    {
        const int64_t start = get_sys_cnt();
        RingDoorbellIfPending();
        do {
            if (!CounterBefore(queue_.cqTail, CqPi())) {
                pypto_panic("dist.channel: no completion to reclaim, cqTail %u, cqHead %u\n", queue_.cqTail, CqPi());
            }
            if (get_sys_cnt() - start >= kTimeout) {
                pypto_panic("dist.channel: reserve timeout for %u blocks, used SQ %u, used CQ %u\n", count,
                            SqPi() - queue_.sqTail, CqPi() - queue_.cqTail);
            }
            PollCompletions<kTimeout, WaitMode::First>(CqPi(), kDistReclaimBatch);
        } while (!HasSendSpace(count));
    }

    // Direct posts and staged batches are both smaller than the ring. Keep
    // the slot following the batch free for the invalid owner marker.
    template <int64_t kTimeout>
    __aicore__ inline void ReserveSendSpace(uint32_t count)
    {
        if (HasSendSpace(count)) {
            // The low watermark is a hint. Reclaim ready work without waiting.
            const uint32_t freeSlots = SqDepth() - (SqPi() - queue_.sqTail);
            if (freeSlots <= kDistNearFullThreshold && CounterBefore(queue_.cqTail, CqPi())) {
                RingDoorbellIfPending();
                PollCompletions<0, WaitMode::None>(CqPi(), kDistReclaimBatch);
            }
            return;
        }
        ReserveSendSpaceSlow<kTimeout>(count);
    }

    __aicore__ inline void ReportCqeError(__gm__ uint8_t* cqe, uint32_t ownerQpn) const
    {
        const uint32_t detail = AscendC::ReadGmBypassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t*>(cqe) +
                                                                      hns1825::kCqeSyndromeWord);
        const uint32_t code = (ownerQpn >> hns1825::kCqeErrCodeShift) & hns1825::kCqeErrCodeMask;
        pypto_panic("dist.channel HNS1825 CQE failed, err_code %u, syndrome 0x%x, wqe_counter %u\n", code,
                    detail & hns1825::kCqeSyndromeMask, detail >> hns1825::kCqeWqeCounterShift);
    }

    // One bypass load captures the owner, QPN, opcode and completed SQ index.
    __aicore__ inline bool ReadCompletion(__gm__ uint8_t* cqe, uint32_t expected, uint32_t& index) const
    {
        const uint64_t pair = AscendC::ReadGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(cqe));
        const uint32_t ownerQpn = static_cast<uint32_t>(pair);
        const uint32_t status = static_cast<uint32_t>(pair >> 32U);
        const uint32_t opcode = status >> hns1825::kCqeOpcodeShift;
        constexpr uint32_t identityMask = hns1825::kCqeOwnerBit | hns1825::kQpnMask;
        if ((ownerQpn & identityMask) != expected || opcode == hns1825::kCqeInvalid) {
            return false;
        }
        if (opcode == hns1825::kCqeError) {
            ReportCqeError(cqe, ownerQpn);
        }
        index = status & hns1825::kSqIndexMask;
        return true;
    }

    __aicore__ inline void PublishTails(uint32_t sqTail, uint32_t cqTail)
    {
        queue_.sqTail = sqTail;
        queue_.cqTail = cqTail;
        AscendC::WriteGmBypassDCache<uint32_t>(&entity_->cqTail, cqTail);
        AscendC::WriteGmBypassDCache<uint32_t>(&entity_->sqTail, sqTail);
        auto* record = reinterpret_cast<__gm__ uint32_t*>(queue_.cqDbSwVa);
        AscendC::WriteGmBypassDCache<uint32_t>(record, bswap32(cqTail & hns1825::kCqIndexMask));
        dsb(DSB_DDR);
    }

    template <int64_t kTimeout, WaitMode kWait>
    __aicore__ __noinline uint32_t PollCompletions(uint32_t target, uint32_t max = 0U)
    {
        const uint32_t start = queue_.cqTail;
        if (!CounterBefore(start, target)) {
            return start;
        }
        const uint32_t end = (max != 0U && max < target - start) ? start + max : target;
        auto* cq = reinterpret_cast<__gm__ uint8_t*>(queue_.cqVa);
        uint32_t tail = start;
        uint32_t sqTail = queue_.sqTail;
        while (tail != end) {
            const uint32_t slot = tail & (CqDepth() - 1U);
            auto* cqe = cq + static_cast<uint64_t>(slot) * queue_.cqeSize;
            const uint32_t expected = queue_.qpnMasked | ((tail & CqDepth()) ? hns1825::kCqeOwnerBit : 0U);
            uint32_t index;
            if (!ReadCompletion(cqe, expected, index)) {
                if (kWait == WaitMode::None || (kWait == WaitMode::First && tail != start)) {
                    break;
                }
                const int64_t begin = get_sys_cnt();
                do {
                    if (get_sys_cnt() - begin >= kTimeout) {
                        pypto_panic("dist.channel PollCq timeout, tail %u, target %u\n", tail, target);
                    }
                    Relax<16>();
                } while (!ReadCompletion(cqe, expected, index));
            }
            // The CQE identifies the last completed block, including any unsignaled prefix.
            const uint32_t advance = (index + 1U - sqTail) & hns1825::kSqIndexMask;
            if (advance == 0U || advance > SqPi() - sqTail) {
                pypto_panic("dist.channel: invalid completion, index %u, advance %u, outstanding %u\n", index, advance,
                            SqPi() - sqTail);
            }
            sqTail += advance;
            ++tail;
        }
        if (tail != start) {
            PublishTails(sqTail, tail);
        }
        return tail;
    }
};

struct RoceBufferChannel {
#if defined(__PYPTO_SANITIZER__)
    RoceChannel* ch_ = nullptr;
    __ubuf__ uint8_t* buf_ = nullptr;
    uint32_t slots_ = 0, pending_ = 0, base_head_ = 0, last_count_ = 0;
#else
    RoceChannel* ch_;
    __ubuf__ uint8_t* buf_;
    uint32_t slots_, pending_, base_head_, last_count_;
#endif

    __aicore__ inline RoceBufferChannel() = default;

    __aicore__ inline RoceBufferChannel(RoceChannel* ch, __ubuf__ uint8_t* buf, uint32_t buf_bytes)
        : ch_(ch), buf_(buf), slots_(buf_bytes / kDistWqebbBytes), pending_(0U), base_head_(0U), last_count_(0U)
    {
        if (ch == nullptr || buf == nullptr || buf_bytes < 2U * kDistWqebbBytes ||
            (buf_bytes % kDistWqebbBytes) != 0U) {
            pypto_panic("dist.buffer_channel: buf_bytes %u must be a 64-byte multiple of at least 128\n", buf_bytes);
        }
        if (slots_ >= ch_->SqDepth()) {
            pypto_panic("dist.buffer_channel: buf_bytes %u needs %u WQEBBs but the SQ holds only %u "
                        "(one slot is reserved for the invalid WQEBB marker)\n",
                        buf_bytes, slots_, ch_->SqDepth());
        }
    }

    // All staged indices are relative to the first append's SQ head.
    __aicore__ inline __ubuf__ uint8_t* BeginStagedWqe(uint32_t count = 1U)
    {
        if (count > slots_ - pending_) {
            pypto_panic("dist.buffer_channel: ring is full; submit first\n");
        }
        if (pending_ == 0U) {
            base_head_ = ch_->SqPi();
        }
        return buf_ + static_cast<uint64_t>(pending_) * kDistWqebbBytes;
    }

    // A batch advances cqHead only once. Only Submit signals its final WQE.
    template <uint32_t kOption>
    __aicore__ inline void Write(GM_ADDR dst, __gm__ uint8_t* src, int64_t bytes)
    {
        auto* wqe = BeginStagedWqe();
        ch_->template EncodeCopy<Op::WRITE, kOption & ~kSignal>(wqe, base_head_ + pending_, dst, src, bytes);
        ++pending_;
    }

    template <uint32_t kOption>
    __aicore__ inline void Read(GM_ADDR src, __gm__ uint8_t* dst, int64_t bytes)
    {
        auto* wqe = BeginStagedWqe();
        ch_->template EncodeCopy<Op::READ, kOption & ~kSignal>(wqe, base_head_ + pending_, src, dst, bytes);
        ++pending_;
    }

    // Stage equal-size blocks in one remote and one local registration.
    // Both strides are in bytes, remote first, for either direction.
    template <uint32_t kOption>
    __aicore__ inline void WriteStrided(GM_ADDR dst, __gm__ uint8_t* src, int64_t bytes, uint32_t count,
                                        uint32_t remoteStride, uint32_t localStride)
    {
        StageCopies<Op::WRITE, kOption>(dst, src, bytes, count, remoteStride, localStride);
    }

    template <uint32_t kOption>
    __aicore__ inline void ReadStrided(GM_ADDR src, __gm__ uint8_t* dst, int64_t bytes, uint32_t count,
                                       uint32_t remoteStride, uint32_t localStride)
    {
        StageCopies<Op::READ, kOption>(src, dst, bytes, count, remoteStride, localStride);
    }

    template <uint32_t kOption, typename T>
    __aicore__ inline void WriteValue(GM_ADDR dst, T value)
    {
        auto* wqe = BeginStagedWqe();
        ch_->EncodeInlineWrite(wqe, base_head_ + pending_, kOption & ~kSignal, dst, value);
        ++pending_;
    }

    template <uint32_t kOption, typename T>
    __aicore__ inline void AtomicFetchAdd(GM_ADDR dst, __gm__ uint8_t* fetch, T value)
    {
        auto* wqe = BeginStagedWqe();
        ch_->EncodeAtomic(wqe, base_head_ + pending_, kOption & ~kSignal, Op::ATOMIC_FAA, dst, fetch, value);
        ++pending_;
    }

    template <uint32_t kOption, typename T>
    __aicore__ inline void AtomicCas(GM_ADDR dst, __gm__ uint8_t* fetch, T expected, T desired)
    {
        auto* wqe = BeginStagedWqe();
        ch_->EncodeAtomic(wqe, base_head_ + pending_, kOption & ~kSignal, Op::ATOMIC_CAS, dst, fetch, desired,
                          expected);
        ++pending_;
    }

    template <int64_t kTimeout>
    __aicore__ inline uint32_t Submit()
    {
        if (pending_ == 0U) {
            return ch_->Submit();
        }
        if (ch_->SqPi() != base_head_) {
            pypto_panic("dist.buffer_channel: base channel advanced during staging (head %u, expected %u)\n",
                        ch_->SqPi(), base_head_);
        }
        auto* last = buf_ + (pending_ - 1U) * kDistWqebbBytes;
        // Signal both control and task sections. Preserve the final WQE's fence bit.
        last[offsetof(AscendC::RoceWqeCtrlSeg, df_tsl)] |= hns1825::kSqSignalBit;
        last[sizeof(AscendC::RoceWqeCtrlSeg)] |= static_cast<uint8_t>(hns1825::kTaskSignalBit >> 24U);
        ch_->template PostWqes<kTimeout, true>(buf_, pending_);
        last_count_ = pending_;
        pending_ = 0U;
        return ch_->CqPi();
    }

    // Repost exactly the previous batch, including any inline values or atomics.
    // Keep this UB and its registrations unchanged between submissions.
    template <int64_t kTimeout>
    __aicore__ inline uint32_t Resubmit()
    {
        const uint32_t head = ch_->SqPi();
        if (last_count_ == 0U || pending_ != 0U || head != base_head_ + last_count_) {
            pypto_panic("dist.buffer_channel: resubmit requires an intact previous batch and no intervening posts\n");
        }
        // Only owner_sl depends on the SQ position. If both batches fit in
        // the same lap, the staged WQEs can go straight back to MTE3.
        const uint32_t depth = ch_->SqDepth();
        if ((base_head_ & (depth - 1U)) + 2U * last_count_ > depth) {
            for (uint32_t i = 0; i < last_count_; ++i) {
                const uint32_t owner = ((head + i) & depth) ? 0x80U : 0U;
                buf_[i * kDistWqebbBytes + offsetof(AscendC::RoceWqeCtrlSeg, owner_sl)] = static_cast<uint8_t>(
                    hns1825::kCtrlValue | owner);
            }
        }
        ch_->template PostWqes<kTimeout, true>(buf_, last_count_);
        base_head_ = head;
        return ch_->CqPi();
    }

    template <int64_t kTimeout>
    __aicore__ inline void Drain()
    {
        Drain<kTimeout>(ch_->CqPi());
    }

    template <int64_t kTimeout>
    __aicore__ inline void Drain(uint32_t target)
    {
        if (pending_ != 0U) {
            pypto_panic("dist.buffer_channel: %u staged WQEBBs were never submitted before drain\n", pending_);
        }
        ch_->template Drain<kTimeout>(target);
    }

    __aicore__ inline uint32_t TryDrain(int64_t max = 0) { return ch_->TryDrain(max); }

private:
    using Op = hns1825::OperationType;
    static constexpr uint32_t kSignal = hns1825::kOptionCqeBit;

    template <Op kOp, uint32_t kOption>
    __aicore__ inline void StageCopies(GM_ADDR remote, __gm__ uint8_t* local, int64_t bytes, uint32_t count,
                                       uint32_t remoteStride, uint32_t localStride)
    {
        if (count == 0U) {
            return;
        }
        auto* first = BeginStagedWqe(count);
        const uint64_t r = reinterpret_cast<uint64_t>(remote);
        const uint64_t l = reinterpret_cast<uint64_t>(local);
        // Fewer than 65536 slots, so each span fits in uint64_t.
        const uint64_t steps = count - 1U;
        const auto fields = ch_->ResolveCopy(r, l, bytes, steps * remoteStride, steps * localStride);
        const uint32_t head = base_head_ + pending_;
        for (uint64_t i = 0; i < count; ++i) {
            ch_->template StoreCopy<kOp, kOption & ~kSignal>(first + i * kDistWqebbBytes,
                                                             head + static_cast<uint32_t>(i), r + i * remoteStride,
                                                             l + i * localStride, fields);
        }
        pending_ += count;
    }
};

__aicore__ inline void InitChannel(RoceChannel& ch, __gm__ AscendC::ChannelEntity* entity, __ubuf__ uint8_t* ubuf)
{
    ch.Init(entity, ubuf);
}

} // namespace pypto::dist
#endif
