/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file system_ops.cpp
 * \brief Synchronization, cache control, register control, and system queries.
 */

#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op/op_common.h"
#include "ir/op_registry.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

namespace {

// Helper to deduce NoneType (for statement ops that produce no value)
TypePtr DeduceNoneType([[maybe_unused]] const std::vector<ExprPtr>& args,
                       [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    (void)args;
    (void)kwargs;
    return GetNoneType();
}

bool IsIntScalar(const ExprPtr& expr)
{
    auto scalarType = As<ScalarType>(expr->GetType());
    return scalarType && scalarType->dtype_.IsInt();
}

TypePtr DeduceMutexDynType(const std::vector<ExprPtr>& args,
                           [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1) << "dynamic mutex requires one scalar mutex ID";
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsIntScalar(args[0])) << "mutex_id must be an integer scalar expression";
    return GetNoneType();
}

bool IsDcciTensorOffset(const ExprPtr& offset)
{
    if (IsIntScalar(offset)) {
        return true;
    }
    auto tuple = As<MakeTuple>(offset);
    if (!tuple) {
        return false;
    }
    for (const auto& element : tuple->elements_) {
        if (!IsIntScalar(element)) {
            return false;
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Registration Function for Sync Operations
// ============================================================================

REGISTER_OP("system.vf_scope_args")
    .set_description("Declare VF scope Tile arguments for InsertSync; generates no runtime code")
    .set_op_category("SyncOp")
    .add_argument("...", "Tile call arguments in parameter order")
    .f_deduce_type([](const std::vector<ExprPtr>&, const std::vector<std::pair<std::string, std::any>>&) {
        return GetNoneType();
    });

// Register system.sync_src_dyn (Set Flag)
REGISTER_OP("system.sync_src_dyn")
    .set_description("Send a synchronization signal with an event_id expression (Set Flag)")
    .set_op_category("SyncOp")
    .add_argument("event_id", "Event ID expression (integer ScalarType)")
    .set_attr<int>("set_pipe")
    .set_attr<int>("wait_pipe")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.sync_dst_dyn (Wait Flag)
REGISTER_OP("system.sync_dst_dyn")
    .set_description("Wait for a synchronization signal with an event_id expression (Wait Flag)")
    .set_op_category("SyncOp")
    .add_argument("event_id", "Event ID expression (integer ScalarType)")
    .set_attr<int>("set_pipe")
    .set_attr<int>("wait_pipe")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_m (Matrix Barrier)
// Attributes: None
REGISTER_OP("system.bar_m")
    .set_description("Matrix unit barrier")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_mte1 (MTE1 Barrier)
// Attributes: None
REGISTER_OP("system.bar_mte1")
    .set_description("MTE1 pipeline barrier")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_mte2 (MTE2 Barrier)
REGISTER_OP("system.bar_mte2")
    .set_description("MTE2 pipeline barrier")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_mte3 (MTE3 Barrier)
REGISTER_OP("system.bar_mte3")
    .set_description("MTE3 pipeline barrier")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_fix (FIX Barrier)
// Attributes: None
REGISTER_OP("system.bar_fix")
    .set_description("FIX pipeline barrier")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

// Register system.bar_all (Global Barrier)
REGISTER_OP("system.bar_all")
    .set_description("Global barrier synchronization")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.set_cross_core (Set Cross Core Flag)
REGISTER_OP("system.set_cross_core")
    .set_description("Set for a synchronization signal (Cross core)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<int>("pipe")
    .set_attr<int>("event_id")
    .set_attr<int>("sync_mode")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.wait_cross_core (Wait Cross Core Flag)
REGISTER_OP("system.wait_cross_core")
    .set_description("Wait for a synchronization signal (Cross core)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<int>("pipe")
    .set_attr<int>("event_id")
    .set_attr<int>("sync_mode")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.set_cross_core_dyn (Set Cross Core Flag, dynamic event_id)
REGISTER_OP("system.set_cross_core_dyn")
    .set_description("Cross-core sync set with dynamic event_id")
    .set_op_category("SyncOp")
    .add_argument("event_id", "Dynamic event ID (ScalarType with integer dtype)")
    .set_attr<int>("pipe")
    .set_attr<int>("sync_mode")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.wait_cross_core_dyn (Wait Cross Core Flag, dynamic event_id)
REGISTER_OP("system.wait_cross_core_dyn")
    .set_description("Cross-core sync wait with dynamic event_id")
    .set_op_category("SyncOp")
    .add_argument("event_id", "Dynamic event ID (ScalarType with integer dtype)")
    .set_attr<int>("pipe")
    .set_attr<int>("sync_mode")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceUnknownType);

// Register system.sync_all (Global Core Synchronization)
// Delegates to pto-isa SYNCALL<SyncCoreType>() / pto.syncall MLIR op.
REGISTER_OP("system.sync_all")
    .set_description("Global core synchronization")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<int>("core_type")
    .f_deduce_type(DeduceUnknownType);

// Register system.wait_pre_task_end (early-start inter-task sync; SK cap bit 1)
// Delegates to AscendC::WaitPreTaskEnd(); under the V3 compile macro it reads the
// block-local g_super_kernel_early_start_config (propagated by the __sk__ entry from
// sysArgs->skTaskSyncCfg) so instructions before the call can overlap the previous
// sub-kernel. Requires -D__ASCENDC_SUPERKERNEL_EARLY_START_V3 at compile time.
REGISTER_OP("system.wait_pre_task_end")
    .set_description("Early-start inter-task sync (overlap with previous sub-kernel)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<bool>("force")
    .f_deduce_type(DeduceNoneType);

// Register system.set_next_task_start (early-start inter-task sync; SK cap bit 2)
// Delegates to AscendC::SetNextTaskStart(); the dual of wait_pre_task_end: instructions
// after the call overlap the *next* sub-kernel. Same V3 macro / sysArgs->skTaskSyncCfg
// propagation as wait_pre_task_end.
REGISTER_OP("system.set_next_task_start")
    .set_description("Early-start inter-task sync (overlap with next sub-kernel)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<bool>("force")
    .f_deduce_type(DeduceNoneType);

// Register system.dsb (Data Synchronization Barrier)
// Attributes:
//   - scope: MemDsb enumerator (ALL / DDR / UB), ALL default.
REGISTER_OP("system.dsb")
    .set_description("Data Synchronization Barrier (memory-ordering barrier)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<int>("scope")
    .f_deduce_type(DeduceUnknownType);

// Register system.nop (NOP instruction padding)
// Arguments:
//   - n: requested delay in cycles; compile-time constant, non-negative.
REGISTER_OP("system.nop")
    .set_description("Delay execution for N cycles")
    .set_op_category("SyncOp")
    .add_argument("n", "Requested delay in cycles (constant integer in [0, INT32_MAX])")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1) << "system.nop requires one argument";
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, kwargs.empty()) << "system.nop does not accept keyword arguments";
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsIntScalar(args[0])) << "system.nop: n must be an integer scalar";
        return GetNoneType();
    });

// Register system.dcci (Data Cache Clean and Invalid)
// Arguments:
//   - target: TensorType for GM or TileType for UB
//   - offset: optional. Tensor target uses MakeTuple offsets or scalar element offset;
//     Tile target uses scalar element offset.
// Attributes:
//   - cache_line: "SINGLE_CACHE_LINE" or "ENTIRE_DATA_CACHE"
//   - dst: "auto", "CACHELINE_OUT", "CACHELINE_UB", "CACHELINE_ALL", or "CACHELINE_ATOMIC"
REGISTER_OP("system.dcci")
    .set_description("Data Cache Clean and Invalid for GM tensor or UB tile")
    .set_op_category("SyncOp")
    .add_argument("target", "GM tensor (TensorType) or UB tile (TileType)")
    .add_argument("offset", "Optional tensor offsets or tile element offset")
    .set_attr<int>("cache_line")
    .set_attr<int>("dst")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        (void)kwargs;
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1 || args.size() == 2)
            << "system.dcci requires 1 or 2 arguments, got " << args.size();
        auto targetType = args[0]->GetType();
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<TensorType>(targetType) || As<TileType>(targetType))
            << "system.dcci: target must be TensorType or TileType, but got " << targetType->TypeName();
        if (As<TensorType>(targetType) && args.size() == 2) {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsDcciTensorOffset(args[1]))
                << "system.dcci: tensor target offset must be a per-dimension list/tuple "
                << "or a scalar integer element offset";
        }
        if (As<TileType>(targetType) && args.size() == 2) {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsIntScalar(args[1]))
                << "system.dcci: tile target offset must be a scalar integer element offset (integer Expr).\n"
                << " Example: dcci(tile, 0) - cache invalidation starting at element offset 0\n"
                << " Note: Use list/tuple offset only for tensor targets";
        }
        return GetUnknownType();
    });

REGISTER_OP("system.icache_preload")
    .set_description("Preload subsequent instructions into ICache through AscendC")
    .set_op_category("SyncOp")
    .add_argument("prefetch_len", "Preload length in 2 KiB units")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1)
            << "system.icache_preload requires one argument";
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsIntScalar(args[0]))
            << "system.icache_preload: prefetch_len must be an integer scalar";
        return GetNoneType();
    });

// ============================================================================
// Mutex (Buffer-ID Token) Ops — A5 only
// ----------------------------------------------------------------------------
// Acquire/release a Mutex buffer-id token for a given pipe. Used as an
// alternative to event-id based sync_src/sync_dst pairs on A5. Lowered to
// pto.get_buf / pto.rls_buf in the PTO backend codegen.
// Semantics:
//   - Lock<pipe>(id): blocks current pipe instruction queue until the token
//     `id` is released.
//   - Unlock<pipe>(id): releases the token after prior instructions on the
//     given pipe drain.
// Valid mutex_id range: 0-31 (per Ascend C Mutex ISASI spec).
// ============================================================================

// Register system.mutex_lock_dyn (Mutex::Lock, A5)
REGISTER_OP("system.mutex_lock_dyn")
    .set_description("Acquire a Mutex buffer-id token (A5)")
    .set_op_category("SyncOp")
    .add_argument("mutex_id", "Integer scalar mutex ID")
    .set_attr<int>("pipe")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceMutexDynType);

// Register system.mutex_unlock_dyn (Mutex::Unlock, A5)
REGISTER_OP("system.mutex_unlock_dyn")
    .set_description("Release a Mutex buffer-id token (A5)")
    .set_op_category("SyncOp")
    .add_argument("mutex_id", "Integer scalar mutex ID")
    .set_attr<int>("pipe")
    .set_attr<std::string>("execute_on")
    .f_deduce_type(DeduceMutexDynType);

TypePtr DeduceBlockGetBlockIdxType([[maybe_unused]] const std::vector<ExprPtr>& args,
                                   [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs,
                                   const std::string& opName)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0)
        << "The operator " << opName << " requires no arguments, but got " << args.size();

    return std::make_shared<ScalarType>(DataType::INT64);
}

REGISTER_OP("get_block_idx")
    .set_op_category("LanguageOp")
    .set_description("Get the current block index")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockGetBlockIdxType(args, kwargs, "get_block_idx");
    });

REGISTER_OP("get_block_num")
    .set_op_category("LanguageOp")
    .set_description("Get the current block number")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockGetBlockIdxType(args, kwargs, "get_block_num");
    });

REGISTER_OP("get_subblock_idx")
    .set_op_category("LanguageOp")
    .set_description("Get the current subblock index")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockGetBlockIdxType(args, kwargs, "get_subblock_idx");
    });

REGISTER_OP("get_subblock_num")
    .set_op_category("LanguageOp")
    .set_description("Get the subblock count per AI Core (task ration)")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockGetBlockIdxType(args, kwargs, "get_subblock_num");
    });

REGISTER_OP("get_spr")
    .set_op_category("LanguageOp")
    .set_description("Read special purpose register value (get_ar instruction). "
                     "Currently only AR register is supported.")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0) << "get_spr requires no arguments";
        return std::make_shared<ScalarType>(DataType::INT64);
    });

REGISTER_OP("get_cycle")
    .set_op_category("LanguageOp")
    .set_description("Read the device system cycle counter (get_sys_cnt instruction). "
                     "Use differences between two reads to measure elapsed cycles; "
                     "counter frequency differs by chip.")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0) << "get_cycle requires no arguments";
        return std::make_shared<ScalarType>(DataType::INT64);
    });

REGISTER_OP("set_ctrl_spr")
    .set_op_category("LanguageOp")
    .set_description("Set a bit range in the CTRL special purpose register.")
    .add_argument("start_bit", "Start bit index (0-63)")
    .add_argument("end_bit", "End bit index (0-63)")
    .add_argument("value", "Value to write into the bit range")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 3)
            << "set_ctrl_spr requires 3 arguments (start_bit, end_bit, value), but got " << args.size();
        return GetNoneType();
    });

REGISTER_OP("get_ctrl_spr")
    .set_op_category("LanguageOp")
    .set_description("Read a bit range from the CTRL special purpose register.")
    .add_argument("start_bit", "Start bit index (0-63)")
    .add_argument("end_bit", "End bit index (0-63)")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "get_ctrl_spr requires 2 arguments (start_bit, end_bit), but got " << args.size();
        return std::make_shared<ScalarType>(DataType::INT64);
    });

REGISTER_OP("reset_ctrl_spr")
    .set_op_category("LanguageOp")
    .set_description("Reset a bit range in the CTRL register to default values.")
    .add_argument("start_bit", "Start bit index (0-63)")
    .add_argument("end_bit", "End bit index (0-63)")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "reset_ctrl_spr requires 2 arguments (start_bit, end_bit), but got " << args.size();
        return GetNoneType();
    });

REGISTER_OP("set_saturation_flag")
    .set_op_category("LanguageOp")
    .set_description("Set saturation flag in CTRL special purpose register.")
    .no_argument()
    .set_attr<int>("mode")
    .set_attr<bool>("enable")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return GetUnknownType();
    });

REGISTER_OP("get_saturation_flag")
    .set_op_category("LanguageOp")
    .set_description("Read saturation flag from CTRL special purpose register.")
    .no_argument()
    .set_attr<int>("mode")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return std::make_shared<ScalarType>(DataType::BOOL);
    });

// ============================================================================
// Mask Control Ops — CCE-mode only
// ----------------------------------------------------------------------------
// These ops directly map to CCE intrinsics for controlling the vector mask
// register. They are NOT lowered through PTO/ISA.
//   - set_mask_count: switch mask register to count mode
//   - set_mask_norm:  switch mask register back to normal (bit) mode
//   - set_vec_mask:   set mask register to (mask_high, mask_low)
//   - reset_mask:     reset mask register to all-ones
// ============================================================================

REGISTER_OP("system.set_mask_count")
    .set_description("Switch vector mask register to count mode")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

REGISTER_OP("system.set_mask_norm")
    .set_description("Switch vector mask register back to normal (bit) mode")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

REGISTER_OP("system.set_vec_mask")
    .set_description("Set vector mask register to (mask_high, mask_low)")
    .set_op_category("SyncOp")
    .add_argument("mask_high", "Upper 64-bit mask value")
    .add_argument("mask_low", "Lower 64-bit mask value")
    .f_deduce_type(DeduceUnknownType);

REGISTER_OP("system.reset_mask")
    .set_description("Reset vector mask register to all-ones")
    .set_op_category("SyncOp")
    .no_argument()
    .f_deduce_type(DeduceUnknownType);

} // namespace ir
} // namespace pypto
