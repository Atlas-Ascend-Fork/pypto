/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ir/transforms/core_placement.h"

#include <optional>
#include <string>
#include <unordered_map>

#include "backend/backend_cce.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op_attr_types.h"
#include "ir/pipe.h"
#include "ir/scalar_expr.h"
#include "ir/transforms/base/visitor.h"
#include "ir/transforms/passes.h"
#include "pypto_pro/error.h"

namespace pypto::ir {
namespace {
using npu::tile_fwk::ExternalError;

CoreMask Intersect(CoreMask lhs, CoreMask rhs)
{
    return static_cast<CoreMask>(static_cast<unsigned>(lhs) & static_cast<unsigned>(rhs));
}

const char* CoreName(CoreMask cores)
{
    switch (cores) {
        case CoreMask::Cube:
            return "Cube";
        case CoreMask::Vector:
            return "Vector";
        case CoreMask::CV:
            return "Cube and Vector";
        case CoreMask::Aicpu:
            return "AICPU";
        case CoreMask::All:
            return "Cube, Vector and AICPU";
        default:
            return "neither core";
    }
}

std::optional<MemorySpace> TileMemory(const TypePtr& type)
{
    auto tile = As<TileType>(type);
    if (!tile || !tile->memref_)
        return std::nullopt;
    return (*tile->memref_)->GetMemorySpace();
}

std::optional<CoreMask> LocalTileCore(const CallPtr& call, size_t localTile)
{
    if (localTile >= call->args_.size())
        return std::nullopt;
    auto memory = TileMemory(call->args_[localTile]->GetType());
    if (memory == MemorySpace::Vec)
        return CoreMask::Vector;
    if (memory == MemorySpace::Mat || memory == MemorySpace::Acc || memory == MemorySpace::Bias ||
        memory == MemorySpace::Scaling)
        return CoreMask::Cube;
    return std::nullopt;
}

std::optional<CoreMask> ExclusivePipeCore(PipeType pipe)
{
    switch (pipe) {
        case PipeType::M:
        case PipeType::MTE1:
        case PipeType::FIX:
            return CoreMask::Cube;
        case PipeType::V:
            return CoreMask::Vector;
        default:
            return std::nullopt;
    }
}

CoreMask SyncPipeCores(const CallPtr& call, const char* key)
{
    auto pipe = static_cast<PipeType>(call->GetKwarg<int>(key, -1));
    return ExclusivePipeCore(pipe).value_or(CoreMask::CV);
}

std::optional<CoreMask> ScalarAccessCores(const CallPtr& call)
{
    const auto& type = call->args_[0]->GetType();
    if (As<TensorType>(type))
        return CoreMask::CV;
    if (TileMemory(type) == MemorySpace::Vec)
        return CoreMask::Vector;
    return std::nullopt;
}

// GM scalar reads/writes (block.getval/block.setval on a GM Tensor) are the one
// scalar surface the AICPU kernel shares with the AI cores.
std::optional<CoreMask> GmScalarAccessCores(const CallPtr& call)
{
    const auto& type = call->args_[0]->GetType();
    if (As<TensorType>(type))
        return CoreMask::All;
    auto memory = TileMemory(type);
    if (memory == MemorySpace::Vec)
        return CoreMask::Vector;
    return std::nullopt;
}

std::optional<CoreMask> RegisteredPipeCores(const std::string& name)
{
    const auto* info = backend::BackendCCE::Instance().GetOpInfo(name);
    if (info && info->pipe)
        return ExclusivePipeCore(*info->pipe);
    return std::nullopt;
}

std::optional<CoreMask> SyncOpCores(const CallPtr& call)
{
    const auto& name = call->name_;
    if (name == "system.sync_all") {
        switch (static_cast<SyncCoreType>(call->GetKwarg<int>("core_type", static_cast<int>(SyncCoreType::MIX)))) {
            case SyncCoreType::AIC_ONLY:
                return CoreMask::Cube;
            case SyncCoreType::AIV_ONLY:
                return CoreMask::Vector;
            case SyncCoreType::MIX:
                return CoreMask::CV;
            default:
                return std::nullopt;
        }
    }
    if (name == "system.sync_src_dyn" || name == "system.sync_dst_dyn") {
        auto set = SyncPipeCores(call, "set_pipe");
        auto wait = SyncPipeCores(call, "wait_pipe");
        return Intersect(set, wait);
    }
    if (name == "system.set_cross_core" || name == "system.wait_cross_core" || name == "system.set_cross_core_dyn" ||
        name == "system.wait_cross_core_dyn") {
        auto cores = SyncPipeCores(call, "pipe");
        auto mode = static_cast<CrossCoreSyncMode>(call->GetKwarg<int>("sync_mode", -1));
        if (mode == CrossCoreSyncMode::INTER_SUBBLOCK)
            return Intersect(cores, CoreMask::Vector);
        // Only Cube can address both AIV subblocks with a static unicast ID.
        if (mode == CrossCoreSyncMode::UNICAST_BLOCK && call->GetKwarg<int>("event_id", -1) > 15)
            return Intersect(cores, CoreMask::Cube);
        return cores;
    }
    if (name == "system.mutex_lock_dyn" || name == "system.mutex_unlock_dyn" || name == "system.mark_stamp")
        return SyncPipeCores(call, "pipe");
    return std::nullopt;
}

class TargetValidator final : public IRVisitor {
public:
    TargetValidator(CoreMask target, bool explicitSectionsOnly)
        : target_(target), explicitSectionsOnly_(explicitSectionsOnly)
    {}

    void VisitFunction(const FunctionPtr& func) override
    {
        // VF definitions have their own execution context; validate their launch at the call site.
        if (target_ == CoreMask::Cube && IsVectorFunction(func->funcType_))
            return;
        IRVisitor::VisitFunction(func);
    }

private:
    using IRVisitor::VisitExpr_;
    using IRVisitor::VisitStmt_;

    void VisitStmt_(const SectionStmtPtr& section) override
    {
        const bool previous = inExplicitSection_;
        inExplicitSection_ = true;
        IRVisitor::VisitStmt_(section);
        inExplicitSection_ = previous;
    }

    void VisitExpr_(const CallPtr& call) override
    {
        // Defer target selection in common code, but reject an impossible pipe/mode
        // combination now. Otherwise neither candidate would select the operation.
        const auto allowed = GetAllowedCores(call);
        if (!explicitSectionsOnly_ || inExplicitSection_ || allowed == CoreMask::None)
            ValidateCorePlacement(call, allowed, target_);
        IRVisitor::VisitExpr_(call);
    }

    CoreMask target_;
    bool explicitSectionsOnly_;
    bool inExplicitSection_ = false;
};

std::optional<CoreMask> OpSpecificCores(const CallPtr& call)
{
    // The registered pipe alone cannot determine the allowed cores for these operations.
    static const std::unordered_map<std::string, CoreMask> fixedCores{
        // TCI fills a UB tile even though its registered scheduling pipe is S.
        {"block.fill_index", CoreMask::Vector},

        // AICPU kernel surface: pointer construction, local storage and struct
        // creation/writes are target-independent IR bookkeeping that also holds
        // on the control CPU.
        {"ptr.make_ptr", CoreMask::All},
        {"ptr.make_tensor", CoreMask::All},
        {"tensor.data_ptr", CoreMask::All},
        {"tensor.shape", CoreMask::All},
        {"tensor.stride", CoreMask::All},
        {"local.alloc", CoreMask::All},
        {"ptr.field", CoreMask::All},
        {"ptr.index", CoreMask::All},
        {"ptr.load", CoreMask::All},
        {"ptr.store", CoreMask::All},
        {"ptr.copy", CoreMask::All},
        {"struct.create", CoreMask::All},
        {"struct.set", CoreMask::All},

        // Barrier placement follows the pipe being fenced.
        {"system.bar_fix", CoreMask::Cube},
        {"system.bar_m", CoreMask::Cube},
        {"system.bar_mte1", CoreMask::Cube},
        {"system.reset_mask", CoreMask::Vector},
        {"system.set_mask_count", CoreMask::Vector},
        {"system.set_mask_norm", CoreMask::Vector},
        {"system.set_vec_mask", CoreMask::Vector},
    };
    const auto& name = call->name_;
    if (auto known = fixedCores.find(name); known != fixedCores.end())
        return known->second;
    // Window accessors read scalar fields from GM on either core.
    if (name.rfind("dist.", 0) == 0 && name != "dist.window_get")
        return CoreMask::Vector;
    // Channel operations execute on the AIV write engine.
    if (name.rfind("channel.", 0) == 0 || name.rfind("buffer_channel.", 0) == 0)
        return CoreMask::Vector;
    if (name == "block.load" || name == "block.load_extent" || name == "block.expands" || name == "block.fillpad" ||
        name == "debug.dump_tile")
        return LocalTileCore(call, 0);
    if (name == "block.store" || name == "block.move" || name == "block.insert")
        return LocalTileCore(call, 1);
    if (name == "block.getval" || name == "block.setval")
        return GmScalarAccessCores(call);
    if (name == "system.dcci")
        return ScalarAccessCores(call);
    if (name == "system.icache_preload") {
        constexpr int maxVectorLen = 7;
        auto len = As<ConstInt>(call->args_[0]);
        return len && len->value_ > maxVectorLen ? CoreMask::Cube : CoreMask::CV;
    }
    if (name.rfind("simt.", 0) == 0)
        return CoreMask::Vector;
    return SyncOpCores(call);
}
} // namespace

CoreMask GetAllowedCores(const CallPtr& call)
{
    CoreMask allowed = CoreMask::CV;
    if (auto cores = RegisteredPipeCores(call->name_))
        allowed = *cores;
    else if (auto specific = OpSpecificCores(call))
        allowed = *specific;

    if (!call->HasKwarg("execute_on"))
        return allowed;
    const auto requested = call->GetKwarg<std::string>("execute_on") == "cube" ? CoreMask::Cube : CoreMask::Vector;
    return Intersect(allowed, requested);
}

void ValidateCorePlacement(const CallPtr& call, CoreMask allowed, CoreMask required)
{
    auto missing = static_cast<CoreMask>(static_cast<unsigned>(required) & ~static_cast<unsigned>(allowed));
    if (missing == CoreMask::None)
        return;
    pro::SpanScope spanScope(call->span_);
    PRO_IR_THROW(ValueError, ExternalError::INVALID_OPERATION)
        << "This operation cannot execute on " << CoreName(missing)
        << ". Supported cores for this call: " << CoreName(allowed) << "."
        << (call->HasKwarg("execute_on") ? " Check the execute_on argument." : "");
}

Pass pass::ValidateTargetOps(SectionKind target, bool explicitSectionsOnly)
{
    if (target != SectionKind::Cube && target != SectionKind::Vector && target != SectionKind::Aicpu) {
        PRO_IR_THROW(ValueError, ExternalError::INVALID_ARGUMENT)
            << "ValidateTargetOps requires a Cube, Vector or Aicpu target";
    }
    return CreateProgramPass(
        [target, explicitSectionsOnly](const ProgramPtr& program) {
            CoreMask required = CoreMask::Cube;
            if (target == SectionKind::Vector) {
                required = CoreMask::Vector;
            } else if (target == SectionKind::Aicpu) {
                required = CoreMask::Aicpu;
            }
            TargetValidator validator(required, explicitSectionsOnly);
            validator.VisitProgram(program);
            return program;
        },
        "ValidateTargetOps");
}
} // namespace pypto::ir
