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
 * \file capture_relax_guard.h
 * \brief Raw-ACL RAII relax guard for libpypto_comm only.
 *
 * Semantic twin of npu::tile_fwk::AclModeGuard(RELAXED), but calls
 * aclmdlRICaptureThreadExchangeMode directly so libpypto_comm stays free of the
 * pypto adapter / machine runtime. Framework code must use AclModeGuard instead.
 */

#ifndef PYPTO_COMM_CAPTURE_RELAX_GUARD_H
#define PYPTO_COMM_CAPTURE_RELAX_GUARD_H

// Must stay outside any namespace: acl/acl.h pulls in <stddef.h>, and including
// it inside pypto::pld would declare pypto::pld::size_t instead of ::size_t,
// breaking every later standard header in the same translation unit.
#ifdef BUILD_WITH_CANN
#include "acl/acl.h"
#endif // BUILD_WITH_CANN

namespace pypto {
namespace pld {

#ifdef BUILD_WITH_CANN

// Window build/release may run under ACL graph capture. GLOBAL mode rejects the
// synchronous device calls these paths need; switch this thread to RELAXED for the
// scope and restore the previous mode afterwards.
class CaptureModeRelaxGuard {
public:
    CaptureModeRelaxGuard()
    {
        aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
        if (aclmdlRICaptureThreadExchangeMode(&mode) == ACL_SUCCESS) {
            previous_ = mode;
            active_ = true;
        }
    }

    ~CaptureModeRelaxGuard()
    {
        if (active_) {
            aclmdlRICaptureMode mode = previous_;
            (void)aclmdlRICaptureThreadExchangeMode(&mode);
        }
    }

    CaptureModeRelaxGuard(const CaptureModeRelaxGuard&) = delete;
    CaptureModeRelaxGuard& operator=(const CaptureModeRelaxGuard&) = delete;

private:
    aclmdlRICaptureMode previous_{ACL_MODEL_RI_CAPTURE_MODE_GLOBAL};
    bool active_{false};
};

#else // !BUILD_WITH_CANN
// No-op stub: without CANN SDK there is no ACL capture mode to relax.
class [[maybe_unused]] CaptureModeRelaxGuard {
public:
    CaptureModeRelaxGuard() = default;
    ~CaptureModeRelaxGuard() = default;
    CaptureModeRelaxGuard(const CaptureModeRelaxGuard&) = delete;
    CaptureModeRelaxGuard& operator=(const CaptureModeRelaxGuard&) = delete;
};

#endif // BUILD_WITH_CANN

} // namespace pld
} // namespace pypto

#endif // PYPTO_COMM_CAPTURE_RELAX_GUARD_H
