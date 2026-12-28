/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Host ABI of libpypto_comm.so.
 *
 * Device is always the current ACL device. Spec and Info are append-only;
 * bump PYPTO_COMM_ABI_VERSION on an incompatible layout change.
 * Zero-initialize with PyptoCommWindowSpec spec{}, then set
 * group, opName, rank, rankSize, protocol, and the capacities.
 * A window lives until process exit. There is no release call.
 */

#ifndef PYPTO_COMM_PLD_WINDOW_H
#define PYPTO_COMM_PLD_WINDOW_H

#include <stdint.h>

#ifndef __cplusplus
#error "pypto/comm/pld_window.h requires C++ (Spec/Info use member defaults)."
#endif

/* First public ABI. Bump when the Spec, Info, or export layout changes. */
#define PYPTO_COMM_ABI_VERSION 1

/* protocol bits. UB_MEM is required. OR in URMA to build jetties.
 * ROCE is reserved for the PyPTO JIT window path; the standalone pld window rejects it. */
#define PYPTO_COMM_POLICY_UB_MEM 1
#define PYPTO_COMM_POLICY_URMA 2
#define PYPTO_COMM_POLICY_ROCE 4

#define PYPTO_COMM_REGION_ALIGN 32
#define PYPTO_COMM_MAX_RANKS 256

#define PYPTO_COMM_REGION_BARRIER 0
#define PYPTO_COMM_REGION_PAYLOAD 1
#define PYPTO_COMM_REGION_SIGNAL 2

#define PYPTO_COMM_OK 0
#define PYPTO_COMM_EINVAL 1
#define PYPTO_COMM_EABI 2
#define PYPTO_COMM_ECREATE 3
#define PYPTO_COMM_EALLOC 4
#define PYPTO_COMM_EREGISTER 5
#define PYPTO_COMM_ECONNECT 6
#define PYPTO_COMM_ENOTREADY 7

#if defined(_WIN32)
#define PYPTO_COMM_API
#else
#define PYPTO_COMM_API __attribute__((visibility("default")))
#endif

/*
 * Full window key:
 * (group, opName, rank, rankSize, current device, protocol, layer).
 *
 * The caller's name is (group, opName). Addresses are not part of that name,
 * and QueryByOp finds the window by the name only. One operator has one window
 * on a group. A later Ensure with a different non-zero address returns EINVAL,
 * and QueryByOp still returns the first window.
 *
 * On the first Ensure, payloadAddr selects the payload and signalAddr selects
 * the signal. payloadBytes / signalWords are this call's requirement; a reuse
 * must fit the existing capacity.
 *
 *   payloadAddr    payload buffer
 *   0              domain pool, shared on this group
 *   != 0           caller memory, never freed
 *
 *   signalAddr     signal buffer
 *   0              library malloc, zeroed
 *   != 0           caller memory: zero it first, exclusive to this window
 */
struct PyptoCommWindowSpec {
    uint32_t structSize = static_cast<uint32_t>(sizeof(PyptoCommWindowSpec));
    uint32_t abiVersion = PYPTO_COMM_ABI_VERSION;

    const char* group = nullptr;  /* HCCL comm name (required) */
    const char* opName = nullptr; /* operator name (required) */
    int32_t rank = 0;
    int32_t rankSize = 0;
    int32_t protocol = 0; /* must include PYPTO_COMM_POLICY_UB_MEM */

    /*
     * URMA shared-queue jetty count (multi-issuer writers). 0 selects this
     * device's AIV count. A positive value is clamped to the AIV count.
     * The cap applies only when the topology stays multi-issuer (every peer
     * shares one local endpoint). Otherwise the window falls back to per-peer.
     */
    int32_t jetties = 0;
    int32_t layer = -1; /* < 0 selects the top HCCL rank-graph net layer */

    int64_t payloadBytes = 0;
    int64_t signalWords = 0;
    int64_t payloadAddr = 0;
    int64_t signalAddr = 0;
};

/* Values for PyptoCommWindowInfo.jettyMode. Append-only field. */
#define PYPTO_COMM_JETTY_MODE_PER_PEER 0
#define PYPTO_COMM_JETTY_MODE_MULTI_ISSUER 1

/*
 * What an operator reads back. Window lifetime and whether a domain-pool
 * payload skipped a second HcclCommMemReg stay inside the library.
 * The caller writes PyptoCommWindowInfo info{} so structSize and abiVersion
 * are set. The library fills the address, capacity, and jetty fields.
 */
struct PyptoCommWindowInfo {
    uint32_t structSize = static_cast<uint32_t>(sizeof(PyptoCommWindowInfo));
    uint32_t abiVersion = PYPTO_COMM_ABI_VERSION;
    int64_t descAddr = 0; /* kernel window descriptor */
    int64_t payloadAddr = 0;
    uint64_t payloadBytes = 0; /* capacity of the registered payload */
    int64_t signalAddr = 0;
    uint64_t signalWords = 0;
    /*
     * Append-only. A caller whose structSize stops at signalWords does not
     * receive these.
     */
    int32_t jettyMode = PYPTO_COMM_JETTY_MODE_PER_PEER; /* valid after Connect */
    int32_t numJetties = 0;                             /* multi-issuer: resolved AIV cap; per-peer: rankSize - 1 */
};

extern "C" {

/* Public ABI version of this library. Currently PYPTO_COMM_ABI_VERSION. */
PYPTO_COMM_API int32_t PyptoCommAbiVersion(void);

/*
 * Last error text on this thread. The returned pointer addresses this thread's
 * buffer and stays valid for the thread, but the text does not: the next
 * PyptoComm* call on this thread overwrites it, and a successful call clears it.
 * Do not read a saved pointer after another PyptoComm* call.
 */
PYPTO_COMM_API const char* PyptoCommLastError(void);

/*
 * Create or reuse by the full window key. The key is
 * (group, opName, rank, rankSize, current device, protocol, layer).
 * A miss creates the window and connects it. A hit returns the existing one.
 * (group, opName) identifies the window to the caller. Ensure rejects a
 * second live window with that pair when rank, rankSize, device, protocol,
 * or layer differs. Use another group for another window.
 * aclnn GetWorkspaceSize uses this. The window and its domain pool stay
 * until process exit.
 */
PYPTO_COMM_API int32_t PyptoCommWindowEnsure(const PyptoCommWindowSpec* spec, PyptoCommWindowInfo* out);

/*
 * Read-only lookup by (group, opName). Does not create a window and does not
 * check capacity. Tiling uses this: those two fields are the caller's identity,
 * and Ensure keeps at most one live window for them in this process. A miss
 * returns ENOTREADY. The operator compares payloadBytes and signalWords on the
 * returned Info with what the kernel needs.
 */
PYPTO_COMM_API int32_t PyptoCommWindowQueryByOp(const char* group, const char* opName, PyptoCommWindowInfo* out);

} /* extern "C" */

#endif /* PYPTO_COMM_PLD_WINDOW_H */
