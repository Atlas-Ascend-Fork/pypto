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
 * @file test_cce_simt_codegen.cpp
 * \brief End-to-end CCE codegen tests for SIMT functions, callees, context operations, and launch.
 */

#include "gtest/gtest.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cce_golden.h"
#include "codegen/cce/cce_codegen.h"
#include "core/dtype.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/memref.h"
#include "ir/op_attr_types.h"
#include "ir/op_registry.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/stmt.h"
#include "ir/type.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace codegen {
namespace {

std::vector<ir::ExprPtr> MakeTileOperands(const ir::TypePtr& type)
{
    auto tile = std::dynamic_pointer_cast<const ir::TileType>(type);
    auto empty = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{}, ir::Span::Unknown());
    auto shape = std::make_shared<const ir::MakeTuple>(tile->shape_, ir::Span::Unknown());
    return {shape, empty, empty};
}

using Kwargs = std::vector<std::pair<std::string, std::any>>;

ir::Span Sp() { return ir::Span::Unknown(); }

ir::ExprPtr ConstInt(int64_t value) { return std::make_shared<const ir::ConstInt>(value, ir::DataType::INT64, Sp()); }

ir::ExprPtr ConstInt(int64_t value, ir::DataType dtype)
{
    return std::make_shared<const ir::ConstInt>(value, dtype, Sp());
}

ir::TypePtr Scalar(ir::DataType dtype) { return std::make_shared<const ir::ScalarType>(dtype); }

ir::VarPtr Var(const std::string& name, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Var>(name, type, Sp());
}

ir::TileTypePtr MakeSimtTileType(ir::DataType dtype = ir::DataType::FP32, int64_t address = 0)
{
    auto memref = std::make_shared<const ir::MemRef>(ir::MemorySpace::Vec, ConstInt(address), 1024);
    return std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{1, 256}, dtype, std::optional<ir::MemRefPtr>(memref),
                     std::optional<ir::TileView>(std::nullopt), std::optional<ir::HardwareInfo>(ir::HardwareInfo{})),
        0);
}

ir::TensorTypePtr MakeSimtTensorType(const std::string& name, ir::DataType dtype = ir::DataType::FP32)
{
    auto ptr = Var(name + "_base", std::make_shared<const ir::PtrType>(dtype));
    ir::TensorView view({}, ir::Layout::ND, ptr);
    return std::make_shared<const ir::TensorType>(std::vector<int64_t>{256}, dtype,
                                                  std::optional<ir::MemRefPtr>(std::nullopt),
                                                  std::optional<ir::TensorView>(view));
}

ir::CallPtr Call(const std::string& name, std::vector<ir::ExprPtr> args, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Call>(name, std::move(args), type, Sp());
}

ir::CallPtr Call(const std::string& name, std::vector<ir::ExprPtr> args, Kwargs kwargs, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Call>(name, std::move(args), std::move(kwargs), type, Sp());
}

ir::CallPtr RegisteredCall(const std::string& name, const std::vector<ir::ExprPtr>& args, const Kwargs& kwargs = {})
{
    return ir::OpRegistry::GetInstance().Create(name, args, kwargs, Sp());
}

ir::StmtPtr Eval(const ir::ExprPtr& expr)
{
    return std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, expr, Sp());
}

ir::StmtPtr Assign(const ir::VarPtr& var, const ir::ExprPtr& value)
{
    return std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{var}, value, Sp());
}

ir::StmtPtr Seq(std::vector<ir::StmtPtr> stmts) { return std::make_shared<const ir::SeqStmts>(std::move(stmts), Sp()); }

void AppendRegisteredResult(std::vector<ir::StmtPtr>& stmts, std::size_t& result_index, const std::string& name,
                            const std::vector<ir::ExprPtr>& args, const Kwargs& kwargs = {})
{
    auto call = RegisteredCall(name, args, kwargs);
    auto result = Var("result_" + std::to_string(result_index++), call->GetType());
    stmts.push_back(Assign(result, call));
}

std::string FindLineContaining(const std::string& text, const std::string& needle)
{
    auto pos = text.find(needle);
    if (pos == std::string::npos) {
        return "";
    }
    auto line_begin = text.rfind('\n', pos);
    line_begin = line_begin == std::string::npos ? 0 : line_begin + 1;
    auto line_end = text.find('\n', pos);
    return text.substr(line_begin, line_end - line_begin);
}

std::size_t CountOccurrences(const std::string& text, const std::string& needle)
{
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

ir::FunctionPtr MakeScalarAddCallee(const ir::TypePtr& fp32)
{
    auto value = Var("value", fp32);
    auto delta = Var("delta", fp32);
    auto sum = std::make_shared<const ir::Add>(value, delta, ir::DataType::FP32, Sp());
    auto body = std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{sum}, Sp());
    return std::make_shared<const ir::Function>("add_scalar", std::vector<ir::VarPtr>{value, delta},
                                                std::vector<ir::TypePtr>{fp32}, body, Sp(),
                                                ir::FunctionType::SIMT_CALLEE);
}

ir::FunctionPtr MakeStoreCallee(const ir::TileTypePtr& tile_type, const ir::TypePtr& u32, const ir::TypePtr& fp32)
{
    auto tile = Var("tile", tile_type);
    auto index = Var("index", u32);
    auto value = Var("value", fp32);
    auto store = Call("block.setval", {tile, index, value}, ir::GetUnknownType());
    auto body = Seq({Eval(store), std::make_shared<const ir::ReturnStmt>(Sp())});
    return std::make_shared<const ir::Function>("store_scalar", std::vector<ir::VarPtr>{tile, index, value},
                                                std::vector<ir::TypePtr>{}, body, Sp(), ir::FunctionType::SIMT_CALLEE);
}

ir::FunctionPtr MakeApplyCallee(const ir::TileTypePtr& tile_type, const ir::TypePtr& u32, const ir::TypePtr& fp32)
{
    auto tile = Var("tile", tile_type);
    auto index = Var("index", u32);
    auto delta = Var("delta", fp32);
    auto value = Var("value", fp32);
    auto updated = Var("updated", fp32);
    auto load = Call("block.getval", {tile, index}, fp32);
    auto add = Call("add_scalar", {value, delta}, fp32);
    auto store = Call("store_scalar", {tile, index, updated}, ir::GetUnknownType());
    auto body = Seq({Assign(value, load), Assign(updated, add), Eval(store),
                     std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{updated}, Sp())});
    return std::make_shared<const ir::Function>("apply_scalar", std::vector<ir::VarPtr>{tile, index, delta},
                                                std::vector<ir::TypePtr>{fp32}, body, Sp(),
                                                ir::FunctionType::SIMT_CALLEE);
}

ir::FunctionPtr MakeSimtEntry(const ir::TileTypePtr& tile_type, const ir::TensorTypePtr& tensor_type,
                              const ir::TypePtr& u32, const ir::TypePtr& i32, const ir::TypePtr& fp32)
{
    auto tile = Var("tile", tile_type);
    auto tensor = Var("tensor", tensor_type);
    auto count = Var("count", u32);
    auto delta = Var("delta", fp32);
    auto thread_x = Var("thread_x", u32);
    auto block_y = Var("block_y", u32);
    auto block_z = Var("block_z", u32);
    auto grid_x = Var("grid_x", u32);
    auto tid = Var("tid", u32);
    auto warp = Var("warp", i32);
    auto rows = Var("rows", u32);
    auto cols = Var("cols", u32);
    auto updated = Var("updated", fp32);

    auto context_call = [&](const std::string& name, int axis) { return Call(name, {}, Kwargs{{"axis", axis}}, u32); };
    auto body = Seq({
        Assign(thread_x, context_call("simt.thread_idx", 0)),
        Assign(block_y, context_call("simt.block_dim", 1)),
        Assign(block_z, context_call("simt.block_idx", 2)),
        Assign(grid_x, context_call("simt.grid_dim", 0)),
        Assign(tid, Call("simt.linear_thread_idx", {}, u32)),
        Assign(warp, Call("simt.warp_size", {}, i32)),
        Assign(rows, Call("block.tile_valid_shape", {tile}, Kwargs{{"axis", 0}}, u32)),
        Assign(cols, Call("block.tile_valid_shape", {tile}, Kwargs{{"axis", 1}}, u32)),
        Assign(updated, Call("apply_scalar", {tile, tid, delta}, fp32)),
        Eval(Call("block.setval", {tensor, tid, updated}, ir::GetUnknownType())),
    });
    return std::make_shared<const ir::Function>(
        "simt_entry", std::vector<ir::VarPtr>{tile, tensor, count, delta}, std::vector<ir::TypePtr>{}, body, Sp(),
        ir::FunctionType::SIMT_VF, false, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 256}});
}

ir::ProgramPtr MakeSimtProgram()
{
    auto u32 = Scalar(ir::DataType::UINT32);
    auto i32 = Scalar(ir::DataType::INT32);
    auto fp32 = Scalar(ir::DataType::FP32);
    auto tile_type = MakeSimtTileType();
    auto tensor_type = MakeSimtTensorType("tensor");

    auto tensor = Var("tensor", tensor_type);
    auto count = Var("count", u32);
    auto delta = Var("delta", fp32);
    auto tile = Var("tile", tile_type);
    auto make_tile = Call("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type);
    auto launch = Call("simt.launch", {ConstInt(8), ConstInt(4), ConstInt(8), tile, tensor, count, delta},
                       Kwargs{{"callee", std::string("simt_entry")}, {"max_threads", 256}}, ir::GetUnknownType());
    auto kernel_body = Seq({Assign(tile, make_tile), Eval(launch)});
    auto kernel = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{tensor, count, delta},
                                                       std::vector<ir::TypePtr>{}, kernel_body, Sp(),
                                                       ir::FunctionType::IN_CORE, true);

    std::vector<ir::FunctionPtr> functions = {MakeScalarAddCallee(fp32), MakeStoreCallee(tile_type, u32, fp32),
                                              MakeApplyCallee(tile_type, u32, fp32),
                                              MakeSimtEntry(tile_type, tensor_type, u32, i32, fp32), kernel};
    return std::make_shared<const ir::Program>(std::move(functions), "simt_program", Sp(),
                                               std::make_shared<ir::IRDebugInfo>());
}

ir::ProgramPtr MakeSimtCalleeNameCollisionProgram()
{
    auto i32 = Scalar(ir::DataType::INT32);
    auto callee_body = std::make_shared<const ir::ReturnStmt>(Sp());
    auto callee = std::make_shared<const ir::Function>("get_subblock_idx", std::vector<ir::VarPtr>{},
                                                       std::vector<ir::TypePtr>{}, callee_body, Sp(),
                                                       ir::FunctionType::SIMT_CALLEE);

    auto simt_body = Eval(Call("get_subblock_idx", {}, ir::GetUnknownType()));
    auto simt_entry = std::make_shared<const ir::Function>(
        "collision_entry", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{}, simt_body, Sp(),
        ir::FunctionType::SIMT_VF, false, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 32}});

    auto subblock_idx = Var("subblock_idx", i32);
    auto backend_call = Call("get_subblock_idx", {}, i32);
    auto launch = Call("simt.launch", {ConstInt(32), ConstInt(1), ConstInt(1)},
                       Kwargs{{"callee", std::string("collision_entry")}, {"max_threads", 32}}, ir::GetUnknownType());
    auto kernel_body = Seq({Assign(subblock_idx, backend_call), Eval(backend_call), Eval(launch)});
    auto kernel = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
                                                       kernel_body, Sp(), ir::FunctionType::IN_CORE, true);

    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{callee, simt_entry, kernel},
                                               "simt_callee_name_collision", Sp(), std::make_shared<ir::IRDebugInfo>());
}

ir::ProgramPtr MakeSimtScalarOpsProgram()
{
    auto fp16 = Scalar(ir::DataType::FP16);
    auto bf16 = Scalar(ir::DataType::BF16);
    auto fp32 = Scalar(ir::DataType::FP32);
    auto i32 = Scalar(ir::DataType::INT32);
    auto u32 = Scalar(ir::DataType::UINT32);
    auto i64 = Scalar(ir::DataType::INT64);
    auto u64 = Scalar(ir::DataType::UINT64);

    auto fp16_value = Var("fp16_value", fp16);
    auto bf16_value = Var("bf16_value", bf16);
    auto fp32_value = Var("fp32_value", fp32);
    auto i32_value = Var("i32_value", i32);
    auto u32_value = Var("u32_value", u32);
    auto i64_value = Var("i64_value", i64);
    auto u64_value = Var("u64_value", u64);

    std::vector<ir::StmtPtr> simt_stmts;
    for (const auto& op_name : {"simt.syncthreads", "simt.threadfence_block", "simt.threadfence"}) {
        simt_stmts.push_back(Eval(RegisteredCall(op_name, {})));
    }
    std::size_t result_index = 0;
    const std::vector<std::string> dtype_specific_unary_ops = {
        "simt.abs", "simt.sqrt", "simt.rsqrt", "simt.exp",   "simt.exp2",  "simt.log",   "simt.log2",
        "simt.sin", "simt.cos",  "simt.tanh",  "simt.trunc", "simt.exp10", "simt.log10",
    };
    for (const auto& op_name : dtype_specific_unary_ops) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp16_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {bf16_value});
    }
    for (const auto& op_name : {"simt.rint", "simt.round"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp16_value},
                               Kwargs{{"target_type", ir::DataType::FP16}});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {bf16_value},
                               Kwargs{{"target_type", ir::DataType::BF16}});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value},
                               Kwargs{{"target_type", ir::DataType::FP32}});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value},
                               Kwargs{{"target_type", ir::DataType::INT64}});
    }
    for (const auto& op_name : {"simt.floor", "simt.ceil", "simt.isnan", "simt.isinf"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value});
    }
    AppendRegisteredResult(simt_stmts, result_index, "simt.log1p", {fp32_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.rcp", {fp16_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.rcp", {bf16_value});
    for (const auto& op_name : {"simt.tan", "simt.atan", "simt.expm1", "simt.logb", "simt.cosh", "simt.acos",
                                "simt.sinh", "simt.asin", "simt.cbrt"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value});
    }
    AppendRegisteredResult(simt_stmts, result_index, "simt.abs", {i64_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.isfinite", {fp16_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.isfinite", {fp32_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.popcount", {u32_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.popcount", {u64_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.mul_hi", {i32_value, i32_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.mul_hi", {u32_value, u32_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.mul_hi", {i64_value, i64_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.mul_hi", {u64_value, u64_value});
    AppendRegisteredResult(simt_stmts, result_index, "simt.fmod", {fp32_value, fp32_value});
    for (const auto& op_name : {"simt.max_nan", "simt.min_nan"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp16_value, fp16_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {bf16_value, bf16_value});
    }
    for (const auto& op_name : {"simt.atan2", "simt.copysign", "simt.nextafter"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value, fp32_value});
    }
    for (const auto& op_name : {"simt.tanpi", "simt.atanh", "simt.cospi", "simt.acosh", "simt.sinpi", "simt.asinh",
                                "simt.rcbrt", "simt.ilogb", "simt.signbit"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value});
    }

    for (const auto& op_name : {"simt.min", "simt.max"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value, fp32_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp16_value, fp16_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {bf16_value, bf16_value});
        AppendRegisteredResult(simt_stmts, result_index, op_name, {i64_value, i64_value});
    }
    AppendRegisteredResult(simt_stmts, result_index, "simt.fma", {fp32_value, fp32_value, fp32_value});

    auto append_cast = [&](const ir::ExprPtr& value, ir::DataType target_dtype, ir::RoundMode mode) {
        AppendRegisteredResult(simt_stmts, result_index, "simt.cast", {value},
                               Kwargs{{"target_type", target_dtype}, {"mode", static_cast<int>(mode)}});
    };
    const std::vector<ir::RoundMode> fp16_round_modes = {
        ir::RoundMode::CAST_NONE, ir::RoundMode::CAST_RINT,  ir::RoundMode::CAST_ROUND, ir::RoundMode::CAST_FLOOR,
        ir::RoundMode::CAST_CEIL, ir::RoundMode::CAST_TRUNC, ir::RoundMode::CAST_ODD,
    };
    for (const auto mode : fp16_round_modes) {
        append_cast(fp32_value, ir::DataType::FP16, mode);
    }
    append_cast(fp32_value, ir::DataType::BF16, ir::RoundMode::CAST_ROUND);
    append_cast(u64_value, ir::DataType::BF16, ir::RoundMode::CAST_CEIL);
    append_cast(u64_value, ir::DataType::BF16, ir::RoundMode::CAST_RINT);
    append_cast(u64_value, ir::DataType::BF16, ir::RoundMode::CAST_ROUND);
    append_cast(fp16_value, ir::DataType::FP32, ir::RoundMode::CAST_NONE);
    append_cast(bf16_value, ir::DataType::FP32, ir::RoundMode::CAST_NONE);
    append_cast(fp32_value, ir::DataType::INT32, ir::RoundMode::CAST_RINT);
    append_cast(fp32_value, ir::DataType::UINT32, ir::RoundMode::CAST_ROUND);
    append_cast(fp32_value, ir::DataType::INT64, ir::RoundMode::CAST_FLOOR);
    append_cast(fp32_value, ir::DataType::UINT64, ir::RoundMode::CAST_CEIL);
    append_cast(i32_value, ir::DataType::FP32, ir::RoundMode::CAST_TRUNC);
    append_cast(i64_value, ir::DataType::INT32, ir::RoundMode::CAST_NONE);
    append_cast(fp32_value, ir::DataType::FP32, ir::RoundMode::CAST_NONE);

    std::vector<ir::VarPtr> simt_args = {fp16_value, bf16_value, fp32_value, i32_value,
                                         u32_value,  i64_value,  u64_value};
    auto simt_function = std::make_shared<const ir::Function>(
        "scalar_ops", simt_args, std::vector<ir::TypePtr>{}, Seq(std::move(simt_stmts)), Sp(),
        ir::FunctionType::SIMT_VF, false, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 1}});

    auto kernel_fp16 = Var("fp16_value", fp16);
    auto kernel_bf16 = Var("bf16_value", bf16);
    auto kernel_fp32 = Var("fp32_value", fp32);
    auto kernel_i32 = Var("i32_value", i32);
    auto kernel_u32 = Var("u32_value", u32);
    auto kernel_i64 = Var("i64_value", i64);
    auto kernel_u64 = Var("u64_value", u64);
    std::vector<ir::VarPtr> kernel_args = {kernel_fp16, kernel_bf16, kernel_fp32, kernel_i32,
                                           kernel_u32,  kernel_i64,  kernel_u64};
    auto launch = RegisteredCall("simt.launch",
                                 {ConstInt(1), ConstInt(1), ConstInt(1), kernel_fp16, kernel_bf16, kernel_fp32,
                                  kernel_i32, kernel_u32, kernel_i64, kernel_u64},
                                 Kwargs{{"callee", std::string("scalar_ops")}, {"max_threads", 1}});
    auto kernel = std::make_shared<const ir::Function>("kernel", kernel_args, std::vector<ir::TypePtr>{}, Eval(launch),
                                                       Sp(), ir::FunctionType::IN_CORE, true);

    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{simt_function, kernel}, "simt_scalar_ops",
                                               Sp(), std::make_shared<ir::IRDebugInfo>());
}

ir::ProgramPtr MakeSimtWarpOpsProgram()
{
    auto fp16 = Scalar(ir::DataType::FP16);
    auto fp32 = Scalar(ir::DataType::FP32);
    auto i32 = Scalar(ir::DataType::INT32);
    auto fp16_value = Var("fp16_value", fp16);
    auto fp32_value = Var("fp32_value", fp32);
    auto predicate = Var("predicate", i32);
    auto src_lane = ConstInt(3, ir::DataType::INT32);
    auto delta = ConstInt(1, ir::DataType::UINT32);
    auto width = ConstInt(16, ir::DataType::INT32);

    std::vector<ir::StmtPtr> simt_stmts;
    std::size_t result_index = 0;
    for (const auto& op_name : {"simt.lane_id", "simt.lanemask_eq", "simt.lanemask_le", "simt.lanemask_lt",
                                "simt.lanemask_ge", "simt.lanemask_gt", "simt.warp_active_mask"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {});
    }
    for (const auto& op_name : {"simt.warp_all", "simt.warp_any", "simt.warp_ballot"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {predicate});
    }
    AppendRegisteredResult(simt_stmts, result_index, "simt.warp_shfl", {fp16_value, src_lane, width});
    AppendRegisteredResult(simt_stmts, result_index, "simt.warp_shfl_up", {fp16_value, delta, width});
    AppendRegisteredResult(simt_stmts, result_index, "simt.warp_shfl_down", {fp16_value, delta, width});
    AppendRegisteredResult(simt_stmts, result_index, "simt.warp_shfl_xor", {fp16_value, src_lane, width});
    for (const auto& op_name : {"simt.warp_reduce_add", "simt.warp_reduce_max", "simt.warp_reduce_min"}) {
        AppendRegisteredResult(simt_stmts, result_index, op_name, {fp32_value});
    }

    std::vector<ir::VarPtr> simt_args = {fp16_value, fp32_value, predicate};
    auto simt_function = std::make_shared<const ir::Function>(
        "warp_ops", simt_args, std::vector<ir::TypePtr>{}, Seq(std::move(simt_stmts)), Sp(), ir::FunctionType::SIMT_VF,
        false, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 32}});

    auto kernel_fp16 = Var("fp16_value", fp16);
    auto kernel_fp32 = Var("fp32_value", fp32);
    auto kernel_predicate = Var("predicate", i32);
    auto launch = RegisteredCall("simt.launch",
                                 {ConstInt(32), ConstInt(1), ConstInt(1), kernel_fp16, kernel_fp32, kernel_predicate},
                                 Kwargs{{"callee", std::string("warp_ops")}, {"max_threads", 32}});
    auto kernel = std::make_shared<const ir::Function>(
        "kernel", std::vector<ir::VarPtr>{kernel_fp16, kernel_fp32, kernel_predicate}, std::vector<ir::TypePtr>{},
        Eval(launch), Sp(), ir::FunctionType::IN_CORE, true);

    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{simt_function, kernel}, "simt_warp_ops",
                                               Sp(), std::make_shared<ir::IRDebugInfo>());
}

ir::ProgramPtr MakeSimtAtomicOpsProgram()
{
    auto i32 = Scalar(ir::DataType::INT32);
    auto u32 = Scalar(ir::DataType::UINT32);
    auto u64 = Scalar(ir::DataType::UINT64);
    auto fp16 = Scalar(ir::DataType::FP16);
    auto bf16 = Scalar(ir::DataType::BF16);
    auto i32_tile_type = MakeSimtTileType(ir::DataType::INT32, 0);
    auto fp16_tile_type = MakeSimtTileType(ir::DataType::FP16, 1024);
    auto u64_tensor_type = MakeSimtTensorType("u64_tensor", ir::DataType::UINT64);
    auto bf16_tensor_type = MakeSimtTensorType("bf16_tensor", ir::DataType::BF16);

    auto i32_tile = Var("i32_tile", i32_tile_type);
    auto fp16_tile = Var("fp16_tile", fp16_tile_type);
    auto u64_tensor = Var("u64_tensor", u64_tensor_type);
    auto bf16_tensor = Var("bf16_tensor", bf16_tensor_type);
    auto offset = Var("offset", u32);
    auto i32_value = Var("i32_value", i32);
    auto u64_value = Var("u64_value", u64);
    auto fp16_value = Var("fp16_value", fp16);
    auto bf16_value = Var("bf16_value", bf16);

    std::vector<ir::StmtPtr> simt_stmts;
    auto append_atomic = [&](const std::string& name, const std::vector<ir::ExprPtr>& args) {
        simt_stmts.push_back(Eval(RegisteredCall(name, args)));
    };
    for (const auto& op_name : {"simt.atomic_add", "simt.atomic_sub", "simt.atomic_exch", "simt.atomic_max",
                                "simt.atomic_min", "simt.atomic_and", "simt.atomic_or", "simt.atomic_xor"}) {
        append_atomic(op_name, {i32_tile, offset, i32_value});
    }
    append_atomic("simt.atomic_cas", {i32_tile, offset, i32_value, i32_value});
    append_atomic("simt.atomic_inc", {u64_tensor, offset, u64_value});
    append_atomic("simt.atomic_dec", {u64_tensor, offset, u64_value});
    for (const auto& op_name : {"simt.atomic_add", "simt.atomic_max", "simt.atomic_min"}) {
        append_atomic(op_name, {fp16_tile, offset, fp16_value});
        append_atomic(op_name, {bf16_tensor, offset, bf16_value});
    }

    std::vector<ir::VarPtr> simt_args = {i32_tile,  fp16_tile, u64_tensor, bf16_tensor, offset,
                                         i32_value, u64_value, fp16_value, bf16_value};
    auto simt_function = std::make_shared<const ir::Function>(
        "atomic_ops", simt_args, std::vector<ir::TypePtr>{}, Seq(std::move(simt_stmts)), Sp(),
        ir::FunctionType::SIMT_VF, false, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 32}});

    auto kernel_u64_tensor = Var("u64_tensor", u64_tensor_type);
    auto kernel_bf16_tensor = Var("bf16_tensor", bf16_tensor_type);
    auto kernel_offset = Var("offset", u32);
    auto kernel_i32_value = Var("i32_value", i32);
    auto kernel_u64_value = Var("u64_value", u64);
    auto kernel_fp16_value = Var("fp16_value", fp16);
    auto kernel_bf16_value = Var("bf16_value", bf16);
    auto kernel_i32_tile = Var("i32_tile", i32_tile_type);
    auto kernel_fp16_tile = Var("fp16_tile", fp16_tile_type);
    auto make_i32_tile = Call("block.make_mutex_tile", MakeTileOperands(i32_tile_type), i32_tile_type);
    auto make_fp16_tile = Call("block.make_mutex_tile", MakeTileOperands(fp16_tile_type), fp16_tile_type);
    auto launch = RegisteredCall(
        "simt.launch",
        {ConstInt(32), ConstInt(1), ConstInt(1), kernel_i32_tile, kernel_fp16_tile, kernel_u64_tensor,
         kernel_bf16_tensor, kernel_offset, kernel_i32_value, kernel_u64_value, kernel_fp16_value, kernel_bf16_value},
        Kwargs{{"callee", std::string("atomic_ops")}, {"max_threads", 32}});
    auto kernel_body = Seq(
        {Assign(kernel_i32_tile, make_i32_tile), Assign(kernel_fp16_tile, make_fp16_tile), Eval(launch)});
    std::vector<ir::VarPtr> kernel_args = {kernel_u64_tensor, kernel_bf16_tensor, kernel_offset,    kernel_i32_value,
                                           kernel_u64_value,  kernel_fp16_value,  kernel_bf16_value};
    auto kernel = std::make_shared<const ir::Function>("kernel", kernel_args, std::vector<ir::TypePtr>{}, kernel_body,
                                                       Sp(), ir::FunctionType::IN_CORE, true);

    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{simt_function, kernel}, "simt_atomic_ops",
                                               Sp(), std::make_shared<ir::IRDebugInfo>());
}

ir::ProgramPtr MakeSimtKernelProgram()
{
    auto u32 = Scalar(ir::DataType::UINT32);
    auto fp32 = Scalar(ir::DataType::FP32);
    auto out_type = MakeSimtTensorType("out");
    auto src_type = MakeSimtTensorType("src");
    auto out = Var("out", out_type);
    auto src = Var("src", src_type);
    auto count = Var("count", u32);
    auto tid = Var("tid", u32);
    auto value = Var("value", fp32);
    auto thread_x = Call("simt.thread_idx", {}, Kwargs{{"axis", 0}}, u32);
    auto body = Seq({Assign(tid, thread_x), Assign(value, Call("block.getval", {src, tid}, fp32)),
                     Eval(Call("block.setval", {out, tid, value}, ir::GetUnknownType()))});
    auto kernel = std::make_shared<const ir::Function>(
        "simt_kernel", std::vector<ir::VarPtr>{out, src, count}, std::vector<ir::TypePtr>{}, body, Sp(),
        ir::FunctionType::SIMT_KERNEL, true, std::vector<std::pair<std::string, std::any>>{{ir::kMaxThreadsAttr, 256}});
    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "simt_kernel", Sp(),
                                               std::make_shared<ir::IRDebugInfo>());
}

} // namespace

TEST(CCESimtCodegenTest, BFloat16ScalarExpressionsKeepNativeSimtOperations)
{
    auto bf16 = Scalar(ir::DataType::BF16);
    auto left = Var("left", bf16);
    auto right = Var("right", bf16);
    auto sum = std::make_shared<const ir::Add>(left, right, ir::DataType::BF16, Sp());
    auto body = Assign(Var("result", bf16), sum);
    for (auto kind : {ir::FunctionType::SIMT_VF, ir::FunctionType::SIMT_CALLEE, ir::FunctionType::SIMT_KERNEL}) {
        auto function = std::make_shared<const ir::Function>(
            "bf16_ops", std::vector<ir::VarPtr>{left, right}, std::vector<ir::TypePtr>{}, body, Sp(), kind,
            kind == ir::FunctionType::SIMT_KERNEL, Kwargs{{ir::kMaxThreadsAttr, 32}});
        std::vector<ir::FunctionPtr> functions{function};
        if (kind != ir::FunctionType::SIMT_KERNEL) {
            functions.push_back(std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{},
                                                                     std::vector<ir::TypePtr>{}, Seq({}), Sp(),
                                                                     ir::FunctionType::IN_CORE, true));
        }
        auto program = std::make_shared<const ir::Program>(functions, "bf16_simt", Sp(),
                                                           std::make_shared<ir::IRDebugInfo>());
        CCECodegen codegen(ir::SectionKind::Vector);
        auto generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
        EXPECT_NE(generated.find("result = static_cast<bfloat16_t>((left + right));"), std::string::npos);
        EXPECT_EQ(generated.find("pypto_scalar::"), std::string::npos);
    }
}

TEST(CCESimtCodegenTest, GeneratesContextCalleesMemoryAccessAndLaunch)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    const auto program = MakeSimtProgram();
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(generated, ReadCceGolden("simt_context.pypto.cce", program));

    auto add_pos = generated.find("__simt_callee__ inline float add_scalar(");
    auto store_pos = generated.find("__simt_callee__ inline void store_scalar(");
    auto apply_pos = generated.find("__simt_callee__ inline float apply_scalar(");
    auto entry_pos = generated.find("__simt_vf__ __launch_bounds__(256) inline void simt_entry(");
    ASSERT_NE(add_pos, std::string::npos);
    ASSERT_NE(store_pos, std::string::npos);
    ASSERT_NE(apply_pos, std::string::npos);
    ASSERT_NE(entry_pos, std::string::npos);
    EXPECT_LT(add_pos, apply_pos);
    EXPECT_LT(store_pos, apply_pos);
    EXPECT_LT(apply_pos, entry_pos);

    auto store_signature = FindLineContaining(generated, "__simt_callee__ inline void store_scalar(");
    auto apply_signature = FindLineContaining(generated, "__simt_callee__ inline float apply_scalar(");
    auto entry_signature = FindLineContaining(generated, "__simt_vf__ __launch_bounds__(256) inline void simt_entry(");
    ASSERT_FALSE(store_signature.empty());
    ASSERT_FALSE(apply_signature.empty());
    ASSERT_FALSE(entry_signature.empty());
    EXPECT_NE(store_signature.find("__ubuf__ float*"), std::string::npos);
    EXPECT_NE(store_signature.find("__valid_row"), std::string::npos);
    EXPECT_NE(store_signature.find("__valid_col"), std::string::npos);
    EXPECT_NE(apply_signature.find("__ubuf__ float*"), std::string::npos);
    EXPECT_NE(entry_signature.find("__gm__ float*"), std::string::npos);

    EXPECT_NE(generated.find("threadIdx.x"), std::string::npos);
    EXPECT_NE(generated.find("blockDim.y"), std::string::npos);
    EXPECT_NE(generated.find("blockIdx.z"), std::string::npos);
    EXPECT_NE(generated.find("gridDim.x"), std::string::npos);
    EXPECT_NE(generated.find("warpSize"), std::string::npos);

    auto store_function = generated.substr(store_pos, apply_pos - store_pos);
    auto apply_function = generated.substr(apply_pos, entry_pos - apply_pos);
    auto entry_function_end = generated.find("__aicore__ inline void kernel_impl_vector(", entry_pos);
    ASSERT_NE(entry_function_end, std::string::npos);
    auto entry_function = generated.substr(entry_pos, entry_function_end - entry_pos);
    EXPECT_EQ(store_function.find(".SetValue("), std::string::npos);
    EXPECT_EQ(apply_function.find(".GetValue("), std::string::npos);
    EXPECT_NE(apply_function.find("store_scalar("), std::string::npos);
    EXPECT_NE(entry_function.find("apply_scalar("), std::string::npos);

    auto launch_line = FindLineContaining(generated, "cce::async_invoke<simt_entry>");
    ASSERT_FALSE(launch_line.empty());
    EXPECT_NE(launch_line.find("cce::dim3{8, 4, 8}"), std::string::npos);
    EXPECT_EQ(CountOccurrences(launch_line, "(__ubuf__ float*)"), 1u);
    EXPECT_EQ(CountOccurrences(launch_line, ".data()"), 2u);
    EXPECT_EQ(CountOccurrences(launch_line, ".GetValidRow()"), 1u);
    EXPECT_EQ(CountOccurrences(launch_line, ".GetValidCol()"), 1u);
    EXPECT_EQ(CountOccurrences(launch_line, "(__gm__ float*)"), 1u);
    EXPECT_EQ(generated.find("pipe_barrier(PIPE_ALL);"), std::string::npos);
    EXPECT_NE(generated.find("__aicore__ inline void kernel_impl_vector("), std::string::npos);
}

TEST(CCESimtCodegenTest, RejectsUnsupportedTargetAndArchitecture)
{
    CCECodegen cube_codegen(ir::SectionKind::Cube);
    EXPECT_THROW((void)cube_codegen.GenerateSingle(MakeSimtProgram(), npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);

    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)vector_codegen.GenerateSingle(MakeSimtProgram(), npu::tile_fwk::NPUArch::DAV_3003),
                 npu::tile_fwk::Error);
}

TEST(CCESimtCodegenTest, DoesNotInterceptOrdinaryKernelCallsWithMatchingCalleeName)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeSimtCalleeNameCollisionProgram(),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    auto entry_pos = generated.find("__simt_vf__ __launch_bounds__(32) inline void collision_entry(");
    auto kernel_pos = generated.find("__aicore__ inline void kernel_impl_vector(");
    ASSERT_NE(entry_pos, std::string::npos);
    ASSERT_NE(kernel_pos, std::string::npos);

    auto entry_function = generated.substr(entry_pos, kernel_pos - entry_pos);
    auto kernel_function = generated.substr(kernel_pos);
    EXPECT_NE(entry_function.find("get_subblock_idx()"), std::string::npos);
    EXPECT_NE(kernel_function.find("__pypto_subblock_idx_value()"), std::string::npos);
}

TEST(CCESimtCodegenTest, GeneratesRegisteredSynchronizationScalarCastAndMathOperations)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeSimtScalarOpsProgram(), npu::tile_fwk::NPUArch::DAV_3510);

    const std::vector<std::string> scalar_intrinsics = {
        "__sync_workitems();",
        "__threadfence_block();",
        "__threadfence();",
        "__fabsf(",
        "__sqrtf(",
        "__expf(",
        "__powf(",
        "__logf(",
        "__rintf(",
        "__roundf(",
        "__cvt_int64_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(",
        "__cvt_int64_t<ROUND::A, RoundingSaturation::RS_ENABLE_VALUE>(",
        "__floorf(",
        "__ceilf(",
        "__isnan(",
        "__isinf(",
        "__isfinite(",
        "__popc((unsigned int)(",
        "__popc((unsigned int)(__pop_value >> 32))",
        "__mulhi(",
        "__umulhi(",
        "__mul_high -= __mul_rhs;",
        "__umul64hi(",
        "__fma(",
        "__isnan(__nan_lhs) ? __nan_lhs",
        "__isnan(__nan_rhs) ? __nan_rhs",
        "__min(",
        "__max(",
        "min((int64_t)",
        "max((int64_t)",
        "signbitf(",
    };
    EXPECT_EQ(generated.find("pypto_simt_"), std::string::npos);
    for (const auto& intrinsic : scalar_intrinsics) {
        EXPECT_NE(generated.find(intrinsic), std::string::npos) << intrinsic;
    }
    for (const auto& wrapper : {"__mul64hi(", "__popc((unsigned long long)(", "__hmin_nan(", "__hmax_nan("}) {
        EXPECT_EQ(generated.find(wrapper), std::string::npos) << wrapper;
    }
    const std::vector<std::string> cast_intrinsics = {
        "__cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_half<ROUND::A, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_half<ROUND::F, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_half<ROUND::C, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_half<ROUND::Z, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_half<ROUND::O, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_bfloat16_t<ROUND::A, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_bfloat16_t<ROUND::C, RoundingSaturation::RS_DISABLE_VALUE>(__cvt_float<ROUND::C,",
        "__tail == 0x8000u && (__ceil_value != __trunc_value || (bf16_bits & 1u))",
        "bf16_bits += __tail >= 0x8000u;",
        "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_float<ROUND::Z, RoundingSaturation::RS_DISABLE_VALUE>(",
        "__cvt_int32_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(",
        "__cvt_uint32_t<ROUND::A, RoundingSaturation::RS_ENABLE_VALUE>(",
        "__cvt_int64_t<ROUND::F, RoundingSaturation::RS_ENABLE_VALUE>(",
        "__cvt_uint64_t<ROUND::C, RoundingSaturation::RS_ENABLE_VALUE>(",
        "((int32_t)",
    };
    for (const auto& intrinsic : cast_intrinsics) {
        EXPECT_NE(generated.find(intrinsic), std::string::npos) << intrinsic;
    }
    EXPECT_EQ(generated.find("simt_api/"), std::string::npos);
}

TEST(CCESimtCodegenTest, GeneratesRegisteredWarpOperations)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeSimtWarpOpsProgram(), npu::tile_fwk::NPUArch::DAV_3510);

    const std::vector<std::string> warp_intrinsics = {
        "laneid()",       "lanemask_eq()", "lanemask_le()", "lanemask_lt()", "lanemask_ge()", "lanemask_gt()",
        "__activemask()", "__all(",        "__any(",        "__ballot(",     "__shfl(",       "__shfl_up(",
        "__shfl_down(",   "__shfl_xor(",   "__reduce_add(", "__reduce_max(", "__reduce_min(",
    };
    for (const auto& intrinsic : warp_intrinsics) {
        EXPECT_NE(generated.find(intrinsic), std::string::npos) << intrinsic;
    }
    EXPECT_EQ(generated.find("asc_"), std::string::npos);
}

TEST(CCESimtCodegenTest, GeneratesRegisteredAtomicOperationsForTileAndTensor)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeSimtAtomicOpsProgram(), npu::tile_fwk::NPUArch::DAV_3510);

    for (const auto& intrinsic : {"atomicAdd(", "atomicSub(", "atomicExch(", "atomicMax(", "atomicMin(", "atomicInc(",
                                  "atomicDec(", "atomicCAS(", "atomicAnd(", "atomicOr(", "atomicXOr("}) {
        EXPECT_NE(generated.find(intrinsic), std::string::npos) << intrinsic;
    }
    EXPECT_EQ(CountOccurrences(generated, "atomicAdd("), 3u);
    EXPECT_EQ(CountOccurrences(generated, "atomicMax("), 3u);
    EXPECT_EQ(CountOccurrences(generated, "atomicMin("), 3u);
}

TEST(CCESimtCodegenTest, GeneratesRegisteredAtomicOperationsForSimtKernel)
{
    auto state = Var("state", MakeSimtTensorType("state", ir::DataType::UINT64));
    auto value = ConstInt(3, ir::DataType::UINT64);
    auto compare = ConstInt(7, ir::DataType::UINT64);
    const std::vector<std::pair<std::string, std::string>> intrinsics = {
        {"add", "atomicAdd"}, {"sub", "atomicSub"}, {"exch", "atomicExch"}, {"max", "atomicMax"},
        {"min", "atomicMin"}, {"cas", "atomicCAS"}, {"and", "atomicAnd"},   {"or", "atomicOr"},
        {"xor", "atomicXOr"}, {"inc", "atomicInc"}, {"dec", "atomicDec"},
    };
    std::vector<ir::StmtPtr> stmts;
    std::size_t result_index = 0;
    for (const auto& intrinsic : intrinsics) {
        const auto& name = intrinsic.first;
        std::vector<ir::ExprPtr> args = {state, ConstInt(0), value};
        if (name == "cas") {
            args = {state, ConstInt(0), compare, value};
        }
        AppendRegisteredResult(stmts, result_index, "simt.atomic_" + name, args);
    }
    auto kernel = std::make_shared<const ir::Function>(
        "simt_kernel", std::vector<ir::VarPtr>{state}, std::vector<ir::TypePtr>{}, Seq(std::move(stmts)), Sp(),
        ir::FunctionType::SIMT_KERNEL, true, Kwargs{{ir::kMaxThreadsAttr, 32}});
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "simt_atomic_ops", Sp(),
                                                       std::make_shared<ir::IRDebugInfo>());
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    for (const auto& [name, mixed_intrinsic] : intrinsics) {
        EXPECT_EQ(CountOccurrences(generated, "__atomic_" + name + "("), 1u) << name;
        EXPECT_EQ(generated.find(mixed_intrinsic + "("), std::string::npos) << mixed_intrinsic;
    }
    EXPECT_EQ(CountOccurrences(generated, "#include \"__clang_cce_simt_atomic.h\""), 1u);
    EXPECT_NE(generated.find("#if defined(__DAV_VEC__)\n"
                             "#include \"__clang_cce_simt_atomic.h\"\n"
                             "#endif\n"),
              std::string::npos);
    EXPECT_LT(generated.find("__clang_cce_simt_atomic.h"), generated.find("__aicore__"));
    EXPECT_EQ(codegen.GenerateSingle(MakeSimtKernelProgram(), npu::tile_fwk::NPUArch::DAV_3510)
                  .find("__clang_cce_simt_atomic.h"),
              std::string::npos);
    EXPECT_EQ(codegen.GenerateSingle(MakeSimtAtomicOpsProgram(), npu::tile_fwk::NPUArch::DAV_3510)
                  .find("__clang_cce_simt_atomic.h"),
              std::string::npos);
}

TEST(CCESimtCodegenTest, GeneratesSimtKernelImplementation)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeSimtKernelProgram(), npu::tile_fwk::NPUArch::DAV_3510);

    auto signature = FindLineContaining(generated, "__aicore__ inline void simt_kernel_impl(");
    ASSERT_FALSE(signature.empty());
    EXPECT_NE(signature.find("float* out"), std::string::npos);
    EXPECT_NE(signature.find("float* src"), std::string::npos);
    EXPECT_NE(signature.find("uint32_t count"), std::string::npos);
    EXPECT_NE(generated.find("threadIdx.x"), std::string::npos);
    EXPECT_EQ(generated.find("__gm__"), std::string::npos);
    EXPECT_NE(generated.find("(src)["), std::string::npos);
    EXPECT_NE(generated.find("(out)["), std::string::npos);
    EXPECT_EQ(generated.find("__simt_vf__"), std::string::npos);
    EXPECT_EQ(generated.find("cce::async_invoke"), std::string::npos);
    EXPECT_EQ(generated.find("__global__"), std::string::npos);
    EXPECT_EQ(generated.find("__launch_bounds__"), std::string::npos);
    EXPECT_EQ(generated.find(" AICORE "), std::string::npos);
    EXPECT_EQ(generated.find("#if defined(__DAV_VEC__)"), std::string::npos);
    EXPECT_EQ(generated.find("pypto_dump.h"), std::string::npos);
}

TEST(CCESimtCodegenTest, RejectsSimtKernelUnsupportedTargetAndArchitecture)
{
    CCECodegen cube_codegen(ir::SectionKind::Cube);
    EXPECT_THROW((void)cube_codegen.GenerateSingle(MakeSimtKernelProgram(), npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);

    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)vector_codegen.GenerateSingle(MakeSimtKernelProgram(), npu::tile_fwk::NPUArch::DAV_3003),
                 npu::tile_fwk::Error);
}

TEST(CCESimtCodegenTest, KernelModeControlsHelperSignaturesAndMemoryAccess)
{
    auto tensor = Var("data", MakeSimtTensorType("data", ir::DataType::INT32));
    auto load = RegisteredCall("block.getval", {tensor, ConstInt(0)}, Kwargs{{"preserve_dtype", true}});
    auto body = Eval(RegisteredCall("block.setval", {tensor, ConstInt(1), load}));
    auto callee = std::make_shared<const ir::Function>("helper", std::vector<ir::VarPtr>{tensor},
                                                       std::vector<ir::TypePtr>{}, body, Sp(),
                                                       ir::FunctionType::SIMT_CALLEE);
    auto kernel = std::make_shared<const ir::Function>(
        "simt_kernel", std::vector<ir::VarPtr>{tensor}, std::vector<ir::TypePtr>{},
        Eval(Call("helper", {tensor}, ir::GetNoneType())), Sp(), ir::FunctionType::SIMT_KERNEL, true,
        Kwargs{{ir::kMaxThreadsAttr, 32}});
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{kernel, callee}, "pure_helpers",
                                                       Sp(), std::make_shared<ir::IRDebugInfo>());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    const std::string pure_code = generated;
    EXPECT_NE(generated.find("__aicore__ inline void helper(int32_t* data"), std::string::npos);
    EXPECT_EQ(CountOccurrences(generated, "__aicore__ inline void helper("), 1u);
    EXPECT_EQ(CountOccurrences(generated, "__aicore__ inline void simt_kernel_impl("), 1u);
    EXPECT_EQ(generated.find("__gm__"), std::string::npos);
    EXPECT_EQ(CountOccurrences(generated, "(data)["), 2u);
    EXPECT_EQ(generated.find("__simt_callee__"), std::string::npos);
    EXPECT_LT(generated.find("__aicore__ inline void helper("), generated.find("simt_kernel_impl("));
    EXPECT_EQ(generated.find("#if defined(__DAV_VEC__)"), std::string::npos);
    EXPECT_EQ(generated.find("pypto_dump.h"), std::string::npos);

    auto simt_vf = std::make_shared<const ir::Function>(
        "simt_vf", std::vector<ir::VarPtr>{tensor}, std::vector<ir::TypePtr>{},
        Eval(Call("helper", {tensor}, ir::GetNoneType())), Sp(), ir::FunctionType::SIMT_VF, false,
        Kwargs{{ir::kMaxThreadsAttr, 32}});
    auto launch = RegisteredCall("simt.launch", {ConstInt(32), ConstInt(1), ConstInt(1), tensor},
                                 Kwargs{{"callee", std::string("simt_vf")}, {"max_threads", 32}});
    auto mixed_kernel = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{tensor},
                                                             std::vector<ir::TypePtr>{}, Eval(launch), Sp(),
                                                             ir::FunctionType::IN_CORE, true);
    auto mixed_program = std::make_shared<const ir::Program>(
        std::vector<ir::FunctionPtr>{mixed_kernel, simt_vf, callee}, "mixed_helpers", Sp(),
        std::make_shared<ir::IRDebugInfo>());

    generated = codegen.GenerateSingle(mixed_program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("__simt_callee__ inline void helper(__gm__ int32_t* data"), std::string::npos);
    EXPECT_EQ(CountOccurrences(generated, "__simt_callee__ inline void helper("), 1u);
    auto vf_pos = generated.find("__simt_vf__ __launch_bounds__(32) inline void simt_vf(");
    auto kernel_pos = generated.find("__aicore__ inline void kernel_impl_vector(");
    ASSERT_NE(vf_pos, std::string::npos);
    ASSERT_NE(kernel_pos, std::string::npos);
    EXPECT_LT(generated.find("__simt_callee__"), vf_pos);
    EXPECT_LT(vf_pos, kernel_pos);
    EXPECT_EQ(CountOccurrences(generated, "*((__gm__ int32_t*)data + "), 2u);
    EXPECT_EQ(generated.find("__aicore__ inline void helper("), std::string::npos);
    EXPECT_NE(generated.find("#if defined(__DAV_VEC__)"), std::string::npos);
    EXPECT_NE(generated.find("pypto_dump.h"), std::string::npos);

    EXPECT_EQ(codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510), pure_code);
}

} // namespace codegen
} // namespace pypto
