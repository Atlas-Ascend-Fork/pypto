/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file acl_mode_guard.h
 * \brief RAII guard for aclmdlRICaptureThreadExchangeMode (framework adapter path).
 *
 * Prefer this over hand-rolled CaptureModeRelaxGuard copies. libpypto_comm cannot
 * include this header (no adapter dependency); it keeps a raw-ACL twin under
 * framework/src/pld_window/capture_relax_guard.h.
 */

#pragma once

#include "adapter/api/acl_api.h"

namespace npu::tile_fwk {

// Switches this thread to `mode` for the scope and restores the previous mode on
// exit. AclMdlRICaptureThreadExchangeMode is in-out: after a successful enter call,
// mode_ holds the prior mode used for restore. Restore is skipped if enter failed.
class AclModeGuard {
public:
    explicit AclModeGuard(AclMdlRICaptureMode mode) : mode_(mode)
    {
        active_ = AclMdlRICaptureThreadExchangeMode(&mode_) == ACLRT_SUCCESS;
    }

    ~AclModeGuard()
    {
        if (active_) {
            (void)AclMdlRICaptureThreadExchangeMode(&mode_);
        }
    }

    AclModeGuard(const AclModeGuard&) = delete;
    AclModeGuard& operator=(const AclModeGuard&) = delete;

private:
    AclMdlRICaptureMode mode_;
    bool active_{false};
};

} // namespace npu::tile_fwk
