/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <any>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_cce.h"
#include "cce_golden.h"
#include "codegen/cce/cce_codegen.h"
#include "codegen/codegen_base.h"
#include "ir/debug_info.h"
#include "ir/function.h"
#include "ir/program.h"
#include "ir/stmt.h"
#include "ir/reg_op.h"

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

ir::ExprPtr MakeConstInt(int64_t value)
{
    return std::make_shared<const ir::ConstInt>(value, ir::DataType::INT64, ir::Span::Unknown());
}

ir::VarPtr MakeVar(const std::string& name, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::TileTypePtr MakeTileTypePtr(const std::vector<int64_t>& shape, ir::DataType dtype,
                                const std::vector<int64_t>& validShape)
{
    auto memref = std::make_shared<const ir::MemRef>(ir::MemorySpace::Vec, MakeConstInt(0), 1024, 0);
    std::vector<ir::ExprPtr> valid;
    valid.reserve(validShape.size());
    for (int64_t dim : validShape) {
        valid.push_back(MakeConstInt(dim));
    }
    return std::make_shared<const ir::TileType>(shape, dtype, std::optional<ir::MemRefPtr>(memref), ir::TileView(valid),
                                                ir::HardwareInfo(ir::TileLayout::row_major));
}

ir::StmtPtr MakeEmptyBody()
{
    return std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown());
}

ir::VarPtr MakeTensorVar(const std::string& name, const std::vector<int64_t>& shape, ir::DataType dtype)
{
    auto ptr = MakeVar(name + "_base", std::make_shared<const ir::PtrType>(dtype));
    ir::TensorView view({}, ir::Layout::ND, ptr);
    auto tensor_type = std::make_shared<const ir::TensorType>(shape, dtype, std::optional<ir::MemRefPtr>(std::nullopt),
                                                              std::optional<ir::TensorView>(view));
    return MakeVar(name, tensor_type);
}

ir::ProgramPtr MakeProgram(const ir::StmtPtr& body, const std::vector<ir::VarPtr>& params = {},
                           ir::IRDebugInfoPtr debug_info = nullptr)
{
    if (debug_info == nullptr) {
        debug_info = std::make_shared<ir::IRDebugInfo>();
    }
    auto function = std::make_shared<const ir::Function>("kernel", params, std::vector<ir::TypePtr>{}, body,
                                                         ir::Span::Unknown(), ir::FunctionType::IN_CORE, true);
    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{function}, "test_program",
                                               ir::Span::Unknown(), std::move(debug_info));
}

// One AICPU_KERNEL entry: the program shape the aicpu frontend produces.
ir::ProgramPtr MakeAicpuProgram(const ir::StmtPtr& body)
{
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    auto function = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown(),
                                                         ir::FunctionType::AICPU_KERNEL, true);
    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{function}, "test_program",
                                               ir::Span::Unknown(), std::move(debug_info));
}

// Build a two-function program in the standalone VF model: a SIMD_VF function
// plus the IN_CORE kernel that calls it (the shape the frontend lowers a
// @simd_vf function into; SectionStmt(VF) no longer reaches CCE codegen).
ir::ProgramPtr MakeVfProgram(const std::string& vfName, const ir::StmtPtr& vf_body,
                             const std::vector<ir::VarPtr>& vfParams, const std::vector<ir::ExprPtr>& callArgs,
                             const std::vector<ir::VarPtr>& kernelParams, std::vector<ir::StmtPtr> kernelStmts = {})
{
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    auto vfFunction = std::make_shared<const ir::Function>(vfName, vfParams, std::vector<ir::TypePtr>{}, vf_body,
                                                           ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    auto callExpr = std::make_shared<const ir::Call>(
        "simd.call", callArgs, std::vector<std::pair<std::string, std::any>>{{"callee", vfName}},
        std::make_shared<const ir::ScalarType>(ir::DataType::INT64), ir::Span::Unknown());
    kernelStmts.push_back(
        std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, callExpr, ir::Span::Unknown()));
    auto kernelBody = std::make_shared<const ir::SeqStmts>(std::move(kernelStmts), ir::Span::Unknown());
    auto kernel = std::make_shared<const ir::Function>("kernel", kernelParams, std::vector<ir::TypePtr>{}, kernelBody,
                                                       ir::Span::Unknown(), ir::FunctionType::IN_CORE, true);
    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{vfFunction, kernel}, "test_program",
                                               ir::Span::Unknown(), std::move(debug_info));
}

// Build a three-function program in the standalone VF model: a SIMD_CALLEE
// helper, the SIMD_VF function that calls it, and the IN_CORE kernel entry.
ir::ProgramPtr MakeVfCalleeProgram(const std::string& calleeName, const ir::StmtPtr& calleeBody,
                                   const ir::StmtPtr& vfBody)
{
    auto callee = std::make_shared<const ir::Function>(calleeName, std::vector<ir::VarPtr>{},
                                                       std::vector<ir::TypePtr>{}, calleeBody, ir::Span::Unknown(),
                                                       ir::FunctionType::SIMD_CALLEE, false);
    auto vf = std::make_shared<const ir::Function>("vf_body", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
                                                   vfBody, ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    auto kernel = std::make_shared<const ir::Function>(
        "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
        std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown()), ir::Span::Unknown(),
        ir::FunctionType::IN_CORE, true);
    return std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{callee, vf, kernel}, "test_program",
                                               ir::Span::Unknown(), std::make_shared<ir::IRDebugInfo>());
}

// A void `callee()` call statement, for use inside a SIMD VF body.
ir::StmtPtr MakeVfCalleeCallStmt(const std::string& calleeName)
{
    auto call = std::make_shared<const ir::Call>(calleeName, std::vector<ir::ExprPtr>{}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    return std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown());
}

size_t CountOccurrences(const std::string& text, const std::string& needle)
{
    size_t count = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

} // namespace

TEST(CCECodegenPmuTest, EmitsNativeStampsWithoutBorrowingUserEvents)
{
    const auto* info = backend::BackendCCE::Instance().GetOpInfo("system.mark_stamp");
    ASSERT_NE(info, nullptr);
    ASSERT_TRUE(info->pipe.has_value());
    EXPECT_EQ(*info->pipe, ir::PipeType::S);
    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        const auto pipe = target == ir::SectionKind::Cube ? ir::PipeType::M : ir::PipeType::V;
        auto call = std::make_shared<const ir::Call>(
            "system.mark_stamp", std::vector<ir::ExprPtr>{},
            std::vector<std::pair<std::string, std::any>>{{"pipe", static_cast<int>(pipe)}, {"stamp_id", 4095}},
            std::make_shared<const ir::NoneType>(), ir::Span::Unknown());
        auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown());
        CCECodegen codegen(target);
        auto generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
        EXPECT_EQ(generated.find("__pypto_pmu_selected"), std::string::npos);
        EXPECT_EQ(generated.find("get_block_idx"), std::string::npos);
        EXPECT_EQ(generated.find("get_subblockid"), std::string::npos);
        EXPECT_NE(generated.find("bisheng::cce::mark_stamp<" + codegen.GetTypeConverter().ConvertPipeType(pipe) +
                                 ", 4095>();"),
                  std::string::npos);
        EXPECT_EQ(generated.find("set_flag"), std::string::npos);
        EXPECT_EQ(generated.find("wait_flag"), std::string::npos);
        EXPECT_EQ(CountOccurrences(generated, "pipe_barrier(PIPE_ALL)"), 1U);
        EXPECT_LT(generated.find("mark_stamp<"), generated.find("pipe_barrier(PIPE_ALL)"));
        EXPECT_EQ(CountOccurrences(generated, "asm volatile(\"nop\")"), 1U);
        EXPECT_LT(generated.find("pipe_barrier(PIPE_ALL)"), generated.find("asm volatile(\"nop\")"));

        // Reusing the generator must not carry a stamped function's tail into the next program.
        auto empty = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown());
        const auto plain = codegen.GenerateSingle(MakeProgram(empty), npu::tile_fwk::NPUArch::DAV_3510);
        EXPECT_EQ(plain.find("mark_stamp<"), std::string::npos);
        EXPECT_EQ(plain.find("pipe_barrier(PIPE_ALL)"), std::string::npos);
        EXPECT_EQ(plain.find("__pypto_pmu_pad"), std::string::npos);
        EXPECT_EQ(codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510), generated);
    }
}

TEST(CCECodegenPmuTest, RejectsUnsupportedStampIR)
{
    const auto program = [](ir::PipeType pipe, int id) {
        auto call = std::make_shared<const ir::Call>(
            "system.mark_stamp", std::vector<ir::ExprPtr>{},
            std::vector<std::pair<std::string, std::any>>{{"pipe", static_cast<int>(pipe)}, {"stamp_id", id}},
            std::make_shared<const ir::NoneType>(), ir::Span::Unknown());
        return MakeProgram(
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown()));
    };
    for (auto pipe : {ir::PipeType::M, ir::PipeType::MTE1, ir::PipeType::FIX, static_cast<ir::PipeType>(-1)}) {
        CCECodegen codegen(ir::SectionKind::Vector);
        EXPECT_THROW((void)codegen.GenerateSingle(program(pipe, 0), npu::tile_fwk::NPUArch::DAV_3510),
                     npu::tile_fwk::Error);
    }
    for (int id : {-1, 4096}) {
        CCECodegen codegen(ir::SectionKind::Vector);
        EXPECT_THROW((void)codegen.GenerateSingle(program(ir::PipeType::V, id), npu::tile_fwk::NPUArch::DAV_3510),
                     npu::tile_fwk::Error);
    }
    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)codegen.GenerateSingle(program(ir::PipeType::V, 0), npu::tile_fwk::NPUArch::DAV_9201),
                 npu::tile_fwk::Error);
}

TEST(CCECodegenPmuTest, RejectsStampsInVectorFunctionsAndSimtKernels)
{
    auto stamp = std::make_shared<const ir::Call>(
        "system.mark_stamp", std::vector<ir::ExprPtr>{},
        std::vector<std::pair<std::string, std::any>>{{"pipe", static_cast<int>(ir::PipeType::S)}, {"stamp_id", 0}},
        std::make_shared<const ir::NoneType>(), ir::Span::Unknown());
    auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, stamp, ir::Span::Unknown());
    for (auto type : {ir::FunctionType::SIMD_VF, ir::FunctionType::SIMD_CALLEE, ir::FunctionType::SIMT_VF,
                      ir::FunctionType::SIMT_CALLEE, ir::FunctionType::SIMT_KERNEL}) {
        auto function = std::make_shared<const ir::Function>(
            "invalid_stamp", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{}, body, ir::Span::Unknown(), type,
            type == ir::FunctionType::SIMT_KERNEL, std::vector<std::pair<std::string, std::any>>{{"max_threads", 32}});
        std::vector<ir::FunctionPtr> functions{function};
        if (type != ir::FunctionType::SIMT_KERNEL) {
            functions.push_back(std::make_shared<const ir::Function>(
                "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
                std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown()),
                ir::Span::Unknown(), ir::FunctionType::IN_CORE, true));
        }
        auto program = std::make_shared<const ir::Program>(functions, "test_program", ir::Span::Unknown(),
                                                           std::make_shared<ir::IRDebugInfo>());
        CCECodegen codegen(ir::SectionKind::Vector);
        try {
            (void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
            FAIL() << "Expected rejection for stamp in function type " << static_cast<int>(type);
        } catch (const npu::tile_fwk::Error& error) {
            EXPECT_NE(std::string(error.what()).find("PMU stamps are not supported"), std::string::npos);
        }
    }
}

TEST(CCECodegenHeaderTest, CoversHeaderOnlyStateAccessors)
{
    CCECodegen codegen(ir::SectionKind::Vector);

    EXPECT_TRUE(codegen.GetCurrentResultTarget().empty());
    EXPECT_EQ(codegen.GetArch(), npu::tile_fwk::NPUArch::DAV_UNKNOWN);
    EXPECT_EQ(codegen.GetTarget(), ir::SectionKind::Vector);
    EXPECT_FALSE(codegen.IsInSimdContext());
    EXPECT_FALSE(codegen.IsInSimtContext());
    EXPECT_TRUE(codegen.GetTilingHeaders().empty());
    EXPECT_EQ(codegen.GetTypeConverter().ConvertEventId(3), "EVENT_ID3");

    codegen.Emit("RegTensor<float> reg_tensor;");
    EXPECT_EQ(codegen.GetTileOffsetCounter(), 0);
    EXPECT_EQ(codegen.GetTileOffsetCounter(), 1);
}

TEST(CCECodegenHeaderTest, GeneratesStandaloneTilingHeader)
{
    auto index_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto float_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto offsets_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>(4, index_type));

    auto header = CCECodegen::GenerateTilingHeader("TestTiling", {"rows", "scale", "enabled", "offsets"},
                                                   {index_type, float_type, bool_type, offsets_type});

    EXPECT_NE(header.find("#pragma once"), std::string::npos);
    EXPECT_NE(header.find("class TestTiling"), std::string::npos);
    EXPECT_NE(header.find("int64_t rows;"), std::string::npos);
    EXPECT_NE(header.find("float scale;"), std::string::npos);
    EXPECT_NE(header.find("bool enabled;"), std::string::npos);
    EXPECT_NE(header.find("int64_t offsets[4];"), std::string::npos);
    EXPECT_THROW((void)CCECodegen::GenerateTilingHeader("BadTiling", {"rows"}, {}), npu::tile_fwk::Error);
}

TEST(CCECodegenHeaderTest, RejectsNonCubeOrVectorTarget)
{
    EXPECT_THROW((void)CCECodegen(ir::SectionKind::VF), npu::tile_fwk::Error);
}

TEST(CCECodegenTest, FormatsInt64BoundaryLiterals)
{
    const auto minimum = std::numeric_limits<int64_t>::min();
    EXPECT_EQ(FormatIntCLiteral(minimum, ir::DataType::INT64), "(-9223372036854775807LL - 1LL)");
    EXPECT_EQ(FormatIntCLiteral(minimum + 1, ir::DataType::INT64), "-9223372036854775807");
    EXPECT_EQ(FormatIntCLiteral(std::numeric_limits<int64_t>::max(), ir::DataType::INT64), "9223372036854775807");
    EXPECT_EQ(FormatIntCLiteral(0, ir::DataType::INT64), "0");
    EXPECT_EQ(FormatIntCLiteral(-1, ir::DataType::INT64), "-1");
    EXPECT_EQ(FormatIntCLiteral(minimum, ir::DataType::UINT64), "9223372036854775808uLL");
    EXPECT_EQ(FormatIntCLiteral(-1, ir::DataType::UINT64), "18446744073709551615uLL");
}

TEST(CCECodegenTest, RejectsUnsupportedArchitecturesBeforeGeneratingCode)
{
    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());
    auto program = MakeProgram(body);
    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        for (auto arch : {npu::tile_fwk::NPUArch::DAV_1001, npu::tile_fwk::NPUArch::DAV_2201,
                          npu::tile_fwk::NPUArch::DAV_UNKNOWN}) {
            SCOPED_TRACE(static_cast<int>(arch));
            CCECodegen codegen(target);
            EXPECT_THROW((void)codegen.GenerateSingle(program, arch), npu::tile_fwk::Error);
        }
    }
}

TEST(CCECodegenTest, EmitsTargetSpecificGuardsAndNames)
{
    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());

    CCECodegen cube_codegen(ir::SectionKind::Cube);
    auto cube = cube_codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(cube.find("#if defined(__DAV_CUBE__)"), std::string::npos);
    EXPECT_NE(cube.find("kernel_impl_cube("), std::string::npos);
    EXPECT_EQ(cube.find("set_mask_norm();"), std::string::npos);
    EXPECT_EQ(cube.find("set_vector_mask(-1, -1);"), std::string::npos);

    CCECodegen vector_codegen(ir::SectionKind::Vector);
    auto vector = vector_codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(vector.find("#if defined(__DAV_VEC__)"), std::string::npos);
    EXPECT_NE(vector.find("kernel_impl_vector("), std::string::npos);
    EXPECT_EQ(vector.find("set_mask_norm();"), std::string::npos);
    EXPECT_EQ(vector.find("set_vector_mask(-1, -1);"), std::string::npos);
}

TEST(CCECodegenTest, AicpuTargetEmitsBareBodyAndRejectsMismatchedEntryType)
{
    auto body = MakeEmptyBody();

    // The Aicpu target with an AICPU_KERNEL entry emits the bare body: no
    // device qualifiers, no DAV guard, no CCE scaffolding; the impl keeps the
    // KERNEL_STATUS uint32_t ABI and its own _aicpu suffix.
    CCECodegen aicpu_codegen(ir::SectionKind::Aicpu);
    auto aicpu = aicpu_codegen.GenerateSingle(MakeAicpuProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(aicpu.find("#include \"pypto_tensor_wrapper.h\""), std::string::npos);
    EXPECT_NE(aicpu.find("uint32_t kernel_impl_aicpu("), std::string::npos);
    EXPECT_NE(aicpu.find("return 0;"), std::string::npos);
    EXPECT_EQ(aicpu.find("kernel_impl_vector("), std::string::npos);
    EXPECT_EQ(aicpu.find("__aicore__ "), std::string::npos);
    EXPECT_EQ(aicpu.find("__gm__ "), std::string::npos);
    EXPECT_EQ(aicpu.find("__aicpu__ "), std::string::npos);
    EXPECT_EQ(aicpu.find("#if defined(__DAV"), std::string::npos);
    EXPECT_EQ(aicpu.find("SyncedTile"), std::string::npos);

    // The target and the entry function type are one contract: a Vector target
    // carrying an AICPU_KERNEL entry, or an Aicpu target with an AI-Core entry,
    // is rejected instead of silently generating the wrong ABI.
    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)vector_codegen.GenerateSingle(MakeAicpuProgram(body), npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);
    CCECodegen mismatch_codegen(ir::SectionKind::Aicpu);
    EXPECT_THROW((void)mismatch_codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);
}

TEST(CCECodegenTest, DisabledDumpStillRejectsInvalidTensorRank)
{
    auto tensor = MakeTensorVar("data", {1, 1, 1, 1, 1, 1}, ir::DataType::INT32);
    auto dump = std::make_shared<const ir::Call>("debug.dump_tensor", std::vector<ir::ExprPtr>{tensor},
                                                 std::vector<std::pair<std::string, std::any>>{}, ir::Span::Unknown());
    auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, dump, ir::Span::Unknown());
    for (bool enabled : {false, true}) {
        CCECodegen codegen(ir::SectionKind::Vector, /*debugLineInfo=*/false, enabled);
        EXPECT_THROW((void)codegen.GenerateSingle(MakeProgram(body, {tensor}), npu::tile_fwk::NPUArch::DAV_3510),
                     npu::tile_fwk::Error);
    }
}

TEST(CCECodegenTest, ExpandsDynamicTensorAxesAfterAllParameters)
{
    ir::TensorView view({MakeConstInt(-1), MakeConstInt(32), MakeConstInt(1)}, ir::Layout::ND);
    auto type = std::make_shared<const ir::TensorType>(std::vector<int64_t>{8, -1, 16}, ir::DataType::FP32,
                                                       std::nullopt, view);
    auto x = MakeVar("x", type);
    auto n = MakeVar("n", std::make_shared<const ir::ScalarType>(ir::DataType::INT32));
    auto y = MakeTensorVar("y", {-1, -1}, ir::DataType::FP32);

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(MakeEmptyBody(), {x, n, y}), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("float* x_ptr, int32_t n, __gm__ float* y_ptr, int64_t __pypto_dyn_x_d1, "
                             "int64_t __pypto_dyn_y_d0, int64_t __pypto_dyn_y_d1)"),
              std::string::npos);
    EXPECT_NE(generated.find("static_cast<int64_t>(8), static_cast<int64_t>(__pypto_dyn_x_d1), "
                             "static_cast<int64_t>(16)}, {static_cast<int64_t>(__pypto_dyn_x_d1) * "
                             "static_cast<int64_t>(32), static_cast<int64_t>(32), static_cast<int64_t>(1)}}"),
              std::string::npos);
    EXPECT_EQ(ir::As<ir::ConstInt>(type->shape_[1])->value_, -1);
    EXPECT_EQ(ir::As<ir::ConstInt>(type->tensor_view_.stride[0])->value_, -1);
    EXPECT_EQ(generated.find("static_cast<int64_t>(-1)"), std::string::npos);
}

TEST(CCECodegenTest, EmitsLocalCopyAndDirectReadForTiling)
{
    std::vector<ir::TypePtr> field_types = {
        std::make_shared<const ir::ScalarType>(ir::DataType::INT32),
        std::make_shared<const ir::ScalarType>(ir::DataType::INT64),
    };
    auto tuple_type = std::make_shared<const ir::TupleType>(field_types);
    auto tiling = MakeVar("tiling", tuple_type);
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(tuple_type,
                                      {ir::TupleTypeKind::STRUCT, std::string("TestTiling"), {"rows", "cols"}});
    auto field = std::make_shared<const ir::GetItemExpr>(tiling, MakeConstInt(0), ir::Span::Unknown());
    auto rows = MakeVar("rows", field_types[0]);
    auto read = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{rows}, field, ir::Span::Unknown());
    auto program = MakeProgram(read, {tiling}, debug_info);

    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        CCECodegen direct_codegen(target, false, true, true);
        auto pointer = direct_codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
        EXPECT_NE(pointer.find("PYPTO_ACLNN_CHECK_TILING_SIZE(TestTiling, tiling_constant);"), std::string::npos);
        EXPECT_NE(pointer.find("const auto* tiling = &tiling_constant;"), std::string::npos);
        EXPECT_NE(pointer.find("reinterpret_cast<const __gm__ TestTiling*>(tiling_ptr)"), std::string::npos);
        EXPECT_NE(pointer.find("tiling->rows"), std::string::npos);
        EXPECT_EQ(pointer.find("#include <pypto_tiling_copy.h>"), std::string::npos);
        EXPECT_EQ(pointer.find("pypto::tiling::Load"), std::string::npos);

        CCECodegen copy_codegen(target);
        auto generated = copy_codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
        const auto load = target == ir::SectionKind::Cube ? "LoadCube" : "LoadVector";
        const auto other = target == ir::SectionKind::Cube ? "LoadVector" : "LoadCube";
        const auto copy_pos = generated.find(std::string("pypto::tiling::") + load + "(tiling, tiling_ptr);");
        const auto read_pos = generated.find("tiling.rows");
        ASSERT_NE(copy_pos, std::string::npos);
        ASSERT_NE(read_pos, std::string::npos);
        EXPECT_LT(copy_pos, read_pos);
        EXPECT_NE(generated.find("#include <pypto_tiling_copy.h>"), std::string::npos);
        EXPECT_EQ(generated.find(other), std::string::npos);
    }
}

TEST(CCECodegenTest, StaticTilingBlockIsSharedByEveryCompilationMode)
{
    auto tuple_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<const ir::ScalarType>(ir::DataType::INT64),
                                 std::make_shared<const ir::ScalarType>(ir::DataType::FP32)});
    auto tiling = MakeVar("tiling", tuple_type);
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(tuple_type,
                                      {ir::TupleTypeKind::STRUCT, std::string("TestTiling"), {"rows", "scale"}});
    auto program = MakeProgram(std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown()), {tiling}, debug_info);
    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        CCECodegen codegen(target);
        auto binary = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
        auto static_start = binary.find("#ifdef CONST_TILING");
        auto dynamic_start = binary.find("#else", static_start);
        ASSERT_NE(static_start, std::string::npos);
        ASSERT_NE(dynamic_start, std::string::npos);
        auto static_body = binary.substr(static_start, dynamic_start - static_start);
        EXPECT_NE(static_body.find("GET_TILING_DATA_WITH_STRUCT(TestTiling, tiling_constant, tiling_ptr);"),
                  std::string::npos);
        EXPECT_NE(static_body.find("TestTiling tiling = tiling_constant;"), std::string::npos);
        EXPECT_NE(static_body.find("PYPTO_ACLNN_CHECK_TILING_SIZE(TestTiling, tiling_constant);"), std::string::npos);
        EXPECT_EQ(static_body.find("pypto::tiling::Load"), std::string::npos);
        EXPECT_NE(binary.find("pypto::tiling::Load", dynamic_start), std::string::npos);
        EXPECT_EQ(codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510), binary);
    }
}

TEST(CCECodegenTest, RejectsUnprojectedOrWrongTargetSections)
{
    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());
    auto cube_section = std::make_shared<const ir::SectionStmt>(ir::SectionKind::Cube, body, ir::Span::Unknown());
    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)vector_codegen.GenerateSingle(MakeProgram(cube_section), npu::tile_fwk::NPUArch::DAV_3510),
                 pypto::ir::InternalError);

    auto vf_section = std::make_shared<const ir::SectionStmt>(ir::SectionKind::VF, body, ir::Span::Unknown());
    CCECodegen cube_codegen(ir::SectionKind::Cube);
    EXPECT_THROW((void)cube_codegen.GenerateSingle(MakeProgram(vf_section), npu::tile_fwk::NPUArch::DAV_3510),
                 pypto::ir::InternalError);
}

TEST(CCECodegenTest, RejectsProgramWithoutDebugInfo)
{
    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());
    auto function = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown(),
                                                         ir::FunctionType::IN_CORE, true);
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{function}, "test_program",
                                                       ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510), pypto::ir::InternalError);
}

TEST(CCECodegenHeaderTest, CoversPointerAndBasicCodegenHelpers)
{
    CCECodegen codegen(ir::SectionKind::Vector);

    EXPECT_EQ(codegen.GetTypeString(ir::DataType::FP32), "float");
    EXPECT_EQ(codegen.GetConstIntValue(MakeConstInt(7)), 7);

    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT32);
    auto var = MakeVar("scalar_value", scalar_type);
    EXPECT_EQ(codegen.GetVarName(var), "scalar_value");

    EXPECT_EQ(codegen.GetPointer("tensor"), "tensor.data()");
}

TEST(CCECodegenHeaderTest, TensorValueTypeIncludesRankAndLayout)
{
    auto tensor_type = std::make_shared<const ir::TensorType>(std::vector<int64_t>{32, 32}, ir::DataType::FP16,
                                                              std::optional<ir::MemRefPtr>(std::nullopt));
    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_EQ(codegen.GetGeneratedType(tensor_type), "pypto::TensorWrapper<half, 2>");
}

TEST(CCECodegenTest, PostUpdateAdvancesNamedTileVariable)
{
    CCECodegen codegen(ir::SectionKind::Vector);
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 16}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto tile = MakeVar("tile", tile_type);

    // A named tile variable is a modifiable lvalue: the intrinsic advances its
    // pointer in place, so post_update resolves to the same name.
    std::string base_ptr = codegen.GetOrCreateVFTilePtr(tile);
    EXPECT_EQ(codegen.GetOrCreateVFTilePtr(tile), base_ptr);
    EXPECT_EQ(codegen.GetOrCreateVFTilePtr(tile, true), base_ptr);

    // An unbound tile expression is an rvalue and cannot be advanced in place.
    auto offsetExpr = std::make_shared<const ir::Call>(
        "block.subview", std::vector<ir::ExprPtr>{tile, MakeConstInt(128)}, tile_type, ir::Span::Unknown());
    EXPECT_ANY_THROW(codegen.GetOrCreateVFTilePtr(offsetExpr, true));
}

TEST(CCECodegenTest, GeneratesNativeLoopJumpsAndReturn)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto loop_var = MakeVar("i", scalar_type);
    auto condition = MakeVar("condition", bool_type);

    auto for_loop = std::make_shared<const ir::ForStmt>(
        loop_var, MakeConstInt(0), MakeConstInt(1), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<const ir::ContinueStmt>(ir::Span::Unknown()), std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto while_loop = std::make_shared<const ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{},
                                                            std::make_shared<const ir::BreakStmt>(ir::Span::Unknown()),
                                                            std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{for_loop, while_loop, std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown())},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body, {condition}), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (int64_t i"), std::string::npos);
    EXPECT_NE(generated.find("continue;"), std::string::npos);
    EXPECT_NE(generated.find("while (condition"), std::string::npos);
    EXPECT_NE(generated.find("break;"), std::string::npos);
    EXPECT_NE(generated.find("return;"), std::string::npos);
}

TEST(CCECodegenTest, WritesBackLoopCarriedValueBeforeContinue)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto loop_var = MakeVar("i", scalar_type);
    auto iter_arg = std::make_shared<const ir::IterArg>("acc", scalar_type, MakeConstInt(0), ir::Span::Unknown());
    auto return_var = MakeVar("acc_out", scalar_type);
    auto updated = MakeVar("acc_updated", scalar_type);
    auto update = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{updated}, MakeConstInt(7),
                                                         ir::Span::Unknown());
    auto loop_body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            update, std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{updated}, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto for_loop = std::make_shared<const ir::ForStmt>(loop_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                        std::vector<ir::IterArgPtr>{iter_arg}, loop_body,
                                                        std::vector<ir::VarPtr>{return_var}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(for_loop), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("acc = acc_updated;"), std::string::npos);
    EXPECT_NE(generated.find("continue;"), std::string::npos);
}

TEST(CCECodegenTest, SnapshotsCyclicCarriedValuesBeforeForJump)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    for (bool is_break : {false, true}) {
        SCOPED_TRACE(is_break ? "break" : "continue");
        auto left = std::make_shared<const ir::IterArg>("left", scalar_type, MakeConstInt(1), ir::Span::Unknown());
        auto right = std::make_shared<const ir::IterArg>("right", scalar_type, MakeConstInt(2), ir::Span::Unknown());
        auto alias = MakeVar("old_left", scalar_type);
        auto copy = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{alias}, left->iterVar_,
                                                           ir::Span::Unknown());
        std::vector<ir::ExprPtr> values{right->iterVar_, alias};
        ir::StmtPtr jump;
        if (is_break) {
            jump = std::make_shared<const ir::BreakStmt>(values, ir::Span::Unknown());
        } else {
            jump = std::make_shared<const ir::ContinueStmt>(values, ir::Span::Unknown());
        }
        auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{copy, jump}, ir::Span::Unknown());
        auto loop = std::make_shared<const ir::ForStmt>(
            MakeVar("i", scalar_type), MakeConstInt(0), MakeConstInt(3), MakeConstInt(1),
            std::vector<ir::IterArgPtr>{left, right}, body,
            std::vector<ir::VarPtr>{MakeVar("left_out", scalar_type), MakeVar("right_out", scalar_type)},
            ir::Span::Unknown());

        CCECodegen codegen(ir::SectionKind::Vector);
        auto generated = codegen.GenerateSingle(MakeProgram(loop), npu::tile_fwk::NPUArch::DAV_3510);
        auto save_left = generated.find("int64_t left__next = right;");
        auto save_right = generated.find("int64_t right__next = left;");
        auto write_left = generated.find("left = left__next;");
        auto write_right = generated.find("right = right__next;");
        ASSERT_NE(save_left, std::string::npos);
        ASSERT_NE(save_right, std::string::npos);
        ASSERT_NE(write_left, std::string::npos);
        ASSERT_NE(write_right, std::string::npos);
        EXPECT_LT(save_left, write_left);
        EXPECT_LT(save_right, write_left);
        EXPECT_LT(write_right, generated.find(is_break ? "break;" : "continue;"));
    }
}

TEST(CCECodegenTest, SnapshotsWhileCarriedExpressionsBeforeWritingSlots)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto left = std::make_shared<const ir::IterArg>("left", scalar_type, MakeConstInt(1), ir::Span::Unknown());
    auto right = std::make_shared<const ir::IterArg>("right", scalar_type, MakeConstInt(2), ir::Span::Unknown());
    auto sum = std::make_shared<const ir::Add>(left->iterVar_, right->iterVar_, ir::DataType::INT64,
                                               ir::Span::Unknown());
    auto jump = std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{right->iterVar_, sum},
                                                         ir::Span::Unknown());
    auto loop = std::make_shared<const ir::WhileStmt>(
        std::make_shared<const ir::ConstBool>(true, ir::Span::Unknown()), std::vector<ir::IterArgPtr>{left, right},
        jump, std::vector<ir::VarPtr>{MakeVar("left_out", scalar_type), MakeVar("right_out", scalar_type)},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(loop), npu::tile_fwk::NPUArch::DAV_3510);
    auto save = generated.find("int64_t right__next = static_cast<int64_t>((left + right));");
    auto write = generated.find("left = left__next;");
    ASSERT_NE(save, std::string::npos);
    ASSERT_NE(write, std::string::npos);
    EXPECT_LT(save, write);
}

TEST(CCECodegenTest, SnapshotsCarriedTupleStorageBeforeWritingSlots)
{
    auto left_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                            ir::Span::Unknown());
    auto right_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(3), MakeConstInt(4)},
                                                             ir::Span::Unknown());
    auto type = left_value->GetType();
    auto left_init = MakeVar("left_init", type);
    auto right_init = MakeVar("right_init", type);
    auto left = std::make_shared<const ir::IterArg>("left", type, left_init, ir::Span::Unknown());
    auto right = std::make_shared<const ir::IterArg>("right", type, right_init, ir::Span::Unknown());
    auto jump = std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{right->iterVar_, left->iterVar_},
                                                         ir::Span::Unknown());
    auto loop = std::make_shared<const ir::WhileStmt>(
        std::make_shared<const ir::ConstBool>(true, ir::Span::Unknown()), std::vector<ir::IterArgPtr>{left, right},
        jump, std::vector<ir::VarPtr>{MakeVar("left_out", type), MakeVar("right_out", type)}, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{left_init}, left_value, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{right_init}, right_value,
                                                   ir::Span::Unknown()),
            loop},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
    auto save = generated.find("right__next[1] = left[1];");
    auto write = generated.find("left[0] = left__next[0];");
    ASSERT_NE(save, std::string::npos);
    ASSERT_NE(write, std::string::npos);
    EXPECT_LT(save, write);
    EXPECT_NE(generated.find("right[1] = right__next[1];"), std::string::npos);
}

TEST(CCECodegenTest, SnapshotsSingleAggregateBeforePermutingItsLeaves)
{
    auto initial = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                         ir::Span::Unknown());
    auto type = ir::As<ir::TupleType>(initial->GetType());
    auto init = MakeVar("init", type);
    auto state = std::make_shared<const ir::IterArg>("state", type, init, ir::Span::Unknown());
    auto first = std::make_shared<const ir::GetItemExpr>(state->iterVar_, MakeConstInt(0), ir::Span::Unknown());
    auto second = std::make_shared<const ir::GetItemExpr>(state->iterVar_, MakeConstInt(1), ir::Span::Unknown());
    auto swapped = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{second, first}, ir::Span::Unknown());
    auto next = MakeVar("next", type);
    auto jump = std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{next}, ir::Span::Unknown());
    auto loop_body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{next}, swapped, ir::Span::Unknown()), jump},
        ir::Span::Unknown());
    auto loop = std::make_shared<const ir::WhileStmt>(
        std::make_shared<const ir::ConstBool>(true, ir::Span::Unknown()), std::vector<ir::IterArgPtr>{state}, loop_body,
        std::vector<ir::VarPtr>{MakeVar("result", type)}, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{init}, initial, ir::Span::Unknown()), loop},
        ir::Span::Unknown());
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(type, {ir::TupleTypeKind::NAMED_TUPLE, std::nullopt, {"first", "second"}});

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(body, {}, debug_info), npu::tile_fwk::NPUArch::DAV_3510);
    auto save = generated.find("int64_t state__next__item_1 = state__item_0;");
    auto write = generated.find("state__item_0 = state__next__item_0;");
    ASSERT_NE(save, std::string::npos);
    ASSERT_NE(write, std::string::npos);
    EXPECT_LT(save, write);
    EXPECT_NE(generated.find("state__item_1 = state__next__item_1;"), std::string::npos);
}

TEST(CCECodegenTest, PreservesSingleIterationLoopForAddrReg)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto loop_var = MakeVar("i", scalar_type);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG, std::vector<ir::ExprPtr>{MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto for_loop = std::make_shared<const ir::ForStmt>(loop_var, MakeConstInt(0), MakeConstInt(1), MakeConstInt(1),
                                                        std::vector<ir::IterArgPtr>{}, assign,
                                                        std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(for_loop), npu::tile_fwk::NPUArch::DAV_3510);

    // AddrReg loops are VAG hardware loops: the induction variable must use ++.
    EXPECT_NE(generated.find("for (int64_t i = 0; i < 1; ++i)"), std::string::npos);
    EXPECT_NE(generated.find("AddrReg addr"), std::string::npos);
    EXPECT_NE(generated.find("_vag_b32_1(1)"), std::string::npos);
}

TEST(CCECodegenTest, RejectsNonUnitStepLoopForAddrReg)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto loop_var = MakeVar("i", scalar_type);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>("vf.create_addr_reg", std::vector<ir::ExprPtr>{MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto for_loop = std::make_shared<const ir::ForStmt>(loop_var, MakeConstInt(0), MakeConstInt(4), MakeConstInt(2),
                                                        std::vector<ir::IterArgPtr>{}, assign,
                                                        std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(MakeProgram(for_loop), npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected an AddrReg loop with step != 1 to fail code generation";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("single-step"), std::string::npos);
    }
}

TEST(CCECodegenTest, ForcesSingleStepOnLoopsBoundByAddrRegAxes)
{
    // A 2-axis AddrReg reads the two innermost loop counters, so both nested
    // loops must use ++.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto outer_var = MakeVar("i", scalar_type);
    auto inner_var = MakeVar("j", scalar_type);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG,
                                                        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto inner_loop = std::make_shared<const ir::ForStmt>(inner_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                          std::vector<ir::IterArgPtr>{}, assign,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto outer_loop = std::make_shared<const ir::ForStmt>(outer_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                          std::vector<ir::IterArgPtr>{}, inner_loop,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(outer_loop), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (int64_t i = 0; i < 2; ++i)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t j = 0; j < 2; ++j)"), std::string::npos);
}

TEST(CCECodegenTest, KeepsStepOfLoopOutsideAddrRegAxes)
{
    // The 2-axis AddrReg binds only the two innermost loops; the third loop is
    // outside the axes and keeps its explicit step.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto outer_var = MakeVar("i", scalar_type);
    auto middle_var = MakeVar("j", scalar_type);
    auto inner_var = MakeVar("k", scalar_type);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG,
                                                        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto inner_loop = std::make_shared<const ir::ForStmt>(inner_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                          std::vector<ir::IterArgPtr>{}, assign,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto middle_loop = std::make_shared<const ir::ForStmt>(middle_var, MakeConstInt(0), MakeConstInt(2),
                                                           MakeConstInt(1), std::vector<ir::IterArgPtr>{}, inner_loop,
                                                           std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto outer_loop = std::make_shared<const ir::ForStmt>(outer_var, MakeConstInt(0), MakeConstInt(3), MakeConstInt(3),
                                                          std::vector<ir::IterArgPtr>{}, middle_loop,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(outer_loop), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (int64_t i = 0; i < 3; i += 3)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t j = 0; j < 2; ++j)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t k = 0; k < 2; ++k)"), std::string::npos);
}

TEST(CCECodegenTest, RejectsNonUnitStepLoopBoundByAddrRegAxes)
{
    // The AddrReg has two axes, so the outer loop carries an axis and must
    // reject a non-unit step even though the call is written in the inner loop.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto outer_var = MakeVar("i", scalar_type);
    auto inner_var = MakeVar("j", scalar_type);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG,
                                                        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto inner_loop = std::make_shared<const ir::ForStmt>(inner_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                          std::vector<ir::IterArgPtr>{}, assign,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto outer_loop = std::make_shared<const ir::ForStmt>(outer_var, MakeConstInt(0), MakeConstInt(4), MakeConstInt(2),
                                                          std::vector<ir::IterArgPtr>{}, inner_loop,
                                                          std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(MakeProgram(outer_loop), npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected an outer loop bound by an AddrReg axis with step != 1 to fail code generation";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("single-step"), std::string::npos);
    }
}

TEST(CCECodegenTest, ForcesSingleStepThroughNestedAddrRegCallee)
{
    // The VF callee is inlined, so its own loop adds one nesting level: a
    // 2-axis AddrReg inside the callee binds both the callee loop and the
    // caller loop.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG,
                                                        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto callee_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("j", scalar_type), MakeConstInt(0), MakeConstInt(2), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr, ir::Span::Unknown()),
        std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto caller_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("i", scalar_type), MakeConstInt(0), MakeConstInt(2), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        MakeVfCalleeCallStmt("addr_reg_helper"), std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeVfCalleeProgram("addr_reg_helper", callee_loop, caller_loop),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (uint16_t i = 0; i < (uint16_t)(2); ++i)"), std::string::npos);
    EXPECT_NE(generated.find("for (uint16_t j = 0; j < (uint16_t)(2); ++j)"), std::string::npos);
}

TEST(CCECodegenTest, KeepsStepOfCallerLoopOutsideCalleeAddrRegAxes)
{
    // The callee's single-axis AddrReg binds only the callee's own loop; the
    // caller loop is outside the axis and keeps its explicit step.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG, std::vector<ir::ExprPtr>{MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto callee_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("j", scalar_type), MakeConstInt(0), MakeConstInt(2), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr, ir::Span::Unknown()),
        std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto caller_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("i", scalar_type), MakeConstInt(0), MakeConstInt(4), MakeConstInt(2), std::vector<ir::IterArgPtr>{},
        MakeVfCalleeCallStmt("addr_reg_helper"), std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeVfCalleeProgram("addr_reg_helper", callee_loop, caller_loop),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (uint16_t i = 0; i < (uint16_t)(4); i += 2)"), std::string::npos);
    EXPECT_NE(generated.find("for (uint16_t j = 0; j < (uint16_t)(2); ++j)"), std::string::npos);
}

TEST(CCECodegenTest, RejectsNonUnitStepCallerOfMultiAxisAddrRegCallee)
{
    // Inlining the callee puts its 2-axis AddrReg two loops deep, so the caller
    // loop carries an axis and must reject a non-unit step.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG,
                                                        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto callee_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("j", scalar_type), MakeConstInt(0), MakeConstInt(2), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr, ir::Span::Unknown()),
        std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto caller_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("i", scalar_type), MakeConstInt(0), MakeConstInt(4), MakeConstInt(2), std::vector<ir::IterArgPtr>{},
        MakeVfCalleeCallStmt("addr_reg_helper"), std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(MakeVfCalleeProgram("addr_reg_helper", callee_loop, caller_loop),
                                     npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected a caller loop bound by a callee AddrReg axis with step != 1 to fail code generation";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("single-step"), std::string::npos);
    }
}

TEST(CCECodegenTest, RescansAddrRegCalleeAtEachCallDepth)
{
    // The same callee is called first inside a nested loop (not binding the
    // caller loop) and then directly in the caller body (binding it). The
    // second call must still be scanned, so the caller's non-unit step fails.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(VF_CREATE_ADDR_REG, std::vector<ir::ExprPtr>{MakeConstInt(1)},
                                                        addrRegType, ir::Span::Unknown());
    auto callee_body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                              ir::Span::Unknown());
    auto nested_loop = std::make_shared<const ir::ForStmt>(
        MakeVar("m", scalar_type), MakeConstInt(0), MakeConstInt(2), MakeConstInt(1), std::vector<ir::IterArgPtr>{},
        MakeVfCalleeCallStmt("addr_reg_helper"), std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto caller_body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{nested_loop, MakeVfCalleeCallStmt("addr_reg_helper")}, ir::Span::Unknown());
    auto caller_loop = std::make_shared<const ir::ForStmt>(MakeVar("i", scalar_type), MakeConstInt(0), MakeConstInt(4),
                                                           MakeConstInt(2), std::vector<ir::IterArgPtr>{}, caller_body,
                                                           std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(MakeVfCalleeProgram("addr_reg_helper", callee_body, caller_loop),
                                     npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected the direct callee call to bind the caller AddrReg loop and reject step != 1";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("single-step"), std::string::npos);
    }
}

TEST(CCECodegenTest, KeepsStepOfOutermostLoopBeyondFourAddrRegAxes)
{
    // A 4-axis AddrReg binds the four innermost loops; the fifth loop is
    // outside the axes and keeps its explicit step.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto addrRegType = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::UINT32);
    auto addr_reg = MakeVar("addr", addrRegType);
    auto create_addr = std::make_shared<const ir::Call>(
        VF_CREATE_ADDR_REG,
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(1), MakeConstInt(1), MakeConstInt(1)}, addrRegType,
        ir::Span::Unknown());
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{addr_reg}, create_addr,
                                                         ir::Span::Unknown());
    auto e_loop = std::make_shared<const ir::ForStmt>(MakeVar("e", scalar_type), MakeConstInt(0), MakeConstInt(2),
                                                      MakeConstInt(1), std::vector<ir::IterArgPtr>{}, assign,
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto d_loop = std::make_shared<const ir::ForStmt>(MakeVar("d", scalar_type), MakeConstInt(0), MakeConstInt(2),
                                                      MakeConstInt(1), std::vector<ir::IterArgPtr>{}, e_loop,
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto c_loop = std::make_shared<const ir::ForStmt>(MakeVar("c", scalar_type), MakeConstInt(0), MakeConstInt(2),
                                                      MakeConstInt(1), std::vector<ir::IterArgPtr>{}, d_loop,
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto b_loop = std::make_shared<const ir::ForStmt>(MakeVar("b", scalar_type), MakeConstInt(0), MakeConstInt(2),
                                                      MakeConstInt(1), std::vector<ir::IterArgPtr>{}, c_loop,
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto a_loop = std::make_shared<const ir::ForStmt>(MakeVar("a", scalar_type), MakeConstInt(0), MakeConstInt(4),
                                                      MakeConstInt(2), std::vector<ir::IterArgPtr>{}, b_loop,
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(a_loop), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (int64_t a = 0; a < 4; a += 2)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t b = 0; b < 2; ++b)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t c = 0; c < 2; ++c)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t d = 0; d < 2; ++d)"), std::string::npos);
    EXPECT_NE(generated.find("for (int64_t e = 0; e < 2; ++e)"), std::string::npos);
}

TEST(CCECodegenTest, KeepsExplicitStepForNonAddrRegLoop)
{
    // The single-step restriction only applies to AddrReg loops: a plain loop
    // keeps its explicit step.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto loop_var = MakeVar("i", scalar_type);
    auto for_loop = std::make_shared<const ir::ForStmt>(
        loop_var, MakeConstInt(0), MakeConstInt(8), MakeConstInt(2), std::vector<ir::IterArgPtr>{},
        std::make_shared<const ir::ContinueStmt>(ir::Span::Unknown()), std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(for_loop), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("for (int64_t i = 0; i < 8; i += 2)"), std::string::npos);
}

TEST(CCECodegenTest, UsesOneBackingArrayForDynamicAndStaticTupleReads)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto index = MakeVar("index", scalar_type);
    auto values = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(11), MakeConstInt(22)},
                                                        ir::Span::Unknown());
    auto tuple_var = MakeVar("values", values->GetType());
    auto dynamic_value = MakeVar("dynamic_value", scalar_type);
    auto static_value = MakeVar("static_value", scalar_type);

    auto tuple_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tuple_var}, values,
                                                               ir::Span::Unknown());
    auto dynamic_read = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{dynamic_value},
        std::make_shared<const ir::GetItemExpr>(tuple_var, index, ir::Span::Unknown()), ir::Span::Unknown());
    auto static_read = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{static_value},
        std::make_shared<const ir::GetItemExpr>(tuple_var, MakeConstInt(0), ir::Span::Unknown()), ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{tuple_assign, dynamic_read, static_read},
                                                     ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body, {index}), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(generated.find("const int64_t values"), std::string::npos);
    EXPECT_NE(generated.find("int64_t values"), std::string::npos);
    EXPECT_NE(generated.find("static_cast<int64_t>(11)"), std::string::npos);
    EXPECT_NE(generated.find("[index"), std::string::npos);
    EXPECT_NE(generated.find("[0]"), std::string::npos);
}

TEST(CCECodegenTest, ValuelessTupleNeedsNoBackingArray)
{
    auto none = MakeVar("none", ir::GetNoneType());
    auto values = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{none, none}, ir::Span::Unknown());
    auto tuple_var = MakeVar("values", values->GetType());
    auto selected = MakeVar("selected", ir::GetNoneType());
    auto tuple_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tuple_var}, values,
                                                               ir::Span::Unknown());
    auto read = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{selected},
        std::make_shared<const ir::GetItemExpr>(tuple_var, MakeConstInt(0), ir::Span::Unknown()), ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{tuple_assign, read}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(generated.find("values["), std::string::npos);
    EXPECT_EQ(generated.find("selected ="), std::string::npos);
}

TEST(CCECodegenTest, SharesBackingArrayAcrossTupleAliases)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto index = MakeVar("index", scalar_type);
    auto values = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(11), MakeConstInt(22)},
                                                        ir::Span::Unknown());
    auto first = MakeVar("first", values->GetType());
    auto second = MakeVar("second", values->GetType());
    auto selected = MakeVar("selected", scalar_type);

    auto first_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{first}, values,
                                                               ir::Span::Unknown());
    auto second_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{second}, first,
                                                                ir::Span::Unknown());
    auto read = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{selected}, std::make_shared<const ir::GetItemExpr>(second, index, ir::Span::Unknown()),
        ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{first_assign, second_assign, read},
                                                     ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(body, {index}), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(generated.find("const int64_t first"), std::string::npos);
    EXPECT_EQ(CountOccurrences(generated, "int64_t first"), 1);
    EXPECT_EQ(generated.find("int64_t second"), std::string::npos);
    EXPECT_NE(generated.find("first"), std::string::npos);
    EXPECT_NE(generated.find("[index"), std::string::npos);
}

TEST(CCECodegenTest, ClearsTupleBackingArraysBetweenGenerations)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto index = MakeVar("index", scalar_type);
    auto values = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                        ir::Span::Unknown());
    auto tuple_var = MakeVar("values", values->GetType());
    auto selected = MakeVar("selected", scalar_type);
    auto tuple_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tuple_var}, values,
                                                               ir::Span::Unknown());
    auto read = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{selected},
        std::make_shared<const ir::GetItemExpr>(tuple_var, index, ir::Span::Unknown()), ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{tuple_assign, read}, ir::Span::Unknown());
    auto program = MakeProgram(body, {index});

    CCECodegen codegen(ir::SectionKind::Vector);
    auto first = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    auto second = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(first.find("const int64_t values"), std::string::npos);
    EXPECT_EQ(second.find("const int64_t values"), std::string::npos);
    EXPECT_NE(first.find("int64_t values"), std::string::npos);
    EXPECT_NE(second.find("int64_t values"), std::string::npos);
}

TEST(CCECodegenTest, ClearsTileTypeStateBetweenGenerations)
{
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 16}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto tile = MakeVar("tile", tile_type);
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                      ir::Span::Unknown());
    auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile, ir::Span::Unknown());
    auto program = MakeProgram(body);

    CCECodegen codegen(ir::SectionKind::Vector);
    auto first = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    auto second = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    constexpr const char* tile_type_declaration = "using tile_Type = ";
    EXPECT_NE(first.find(tile_type_declaration), std::string::npos);
    EXPECT_NE(second.find(tile_type_declaration), std::string::npos);
}

TEST(CCECodegenTest, MaterializesHomogeneousTileTuple)
{
    auto index_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto index = MakeVar("index", index_type);
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 16}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto tile0 = MakeVar("tile0", tile_type);
    auto tile1 = MakeVar("tile1", tile_type);
    auto make_tile0 = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                       ir::Span::Unknown());
    auto make_tile1 = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                       ir::Span::Unknown());
    auto values = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{tile0, tile1}, ir::Span::Unknown());
    auto tiles = MakeVar("tiles", values->GetType());
    auto selected = MakeVar("selected", tile_type);

    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile0}, make_tile0, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile1}, make_tile1, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tiles}, values, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(
                std::vector<ir::VarPtr>{selected},
                std::make_shared<const ir::GetItemExpr>(tiles, index, ir::Span::Unknown()), ir::Span::Unknown()),
        },
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(body, {index}), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("tiles"), std::string::npos);
    EXPECT_NE(generated.find("tiles[] = {static_cast<"), std::string::npos);
}

TEST(CCECodegenTest, HandlesStaticTupleGetItemWithoutBackingArray)
{
    auto tuple = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(11), MakeConstInt(22)},
                                                       ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);

    auto item = std::make_shared<const ir::GetItemExpr>(tuple, MakeConstInt(1), ir::Span::Unknown());
    EXPECT_EQ(codegen.GetExprAsCode(item), "22");
}

static ir::StmtPtr LowerScalarStatement(const ir::StmtPtr& stmt)
{
    auto span = ir::Span::Unknown();
    auto function = std::make_shared<const ir::Function>(
        "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{}, stmt, span, ir::FunctionType::IN_CORE, true);
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{function}, "test", span,
                                                       std::make_shared<ir::IRDebugInfo>());
    return LowerScalarExpressionsForCCE()(program)->functions_.at("kernel")->body_->stmts_[0];
}

TEST(CCECodegenTest, CastsPointerAddressesWithoutScalarConversion)
{
    auto span = ir::Span::Unknown();
    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        for (auto dtype : {ir::DataType::UINT8, ir::DataType::BF16}) {
            auto ptr = MakeVar("ptr", std::make_shared<const ir::PtrType>(dtype));
            auto address = std::make_shared<const ir::Cast>(ptr, ir::DataType::UINT64, span);
            auto result = MakeVar("address", std::make_shared<const ir::ScalarType>(ir::DataType::UINT64));
            auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{result}, address, span);
            CCECodegen codegen(target);
            auto cpp = codegen.GenerateSingle(MakeProgram(body, {ptr}), npu::tile_fwk::NPUArch::DAV_3510);
            EXPECT_NE(cpp.find("((uint64_t)ptr)"), std::string::npos);
            EXPECT_EQ(cpp.find("pypto_scalar::Cast"), std::string::npos);
            EXPECT_EQ(cpp.find("#include <pypto_scalar.h>"), std::string::npos);
        }
    }
}

TEST(CCECodegenTest, NormalizesNestedScalarConditionsToBool)
{
    const ir::Span span("condition.py", 7, 3);
    auto body = std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, span);
    for (auto dtype : {ir::DataType::BOOL, ir::DataType::INT32, ir::DataType::UINT64, ir::DataType::INT64,
                       ir::DataType::FP16, ir::DataType::BF16, ir::DataType::FP32}) {
        SCOPED_TRACE(dtype.ToString());
        auto condition = std::make_shared<ir::Var>("condition", std::make_shared<ir::ScalarType>(dtype), span);
        auto loop = std::make_shared<ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{}, body,
                                                    std::vector<ir::VarPtr>{}, span);
        auto branch = std::make_shared<ir::IfStmt>(condition, loop, loop, std::vector<ir::VarPtr>{}, span);
        auto normalized = ir::As<ir::IfStmt>(LowerScalarStatement(branch));
        auto then_loop = ir::As<ir::WhileStmt>(normalized->thenBody_->stmts_[0]);
        auto else_loop = ir::As<ir::WhileStmt>((*normalized->elseBody_)->stmts_[0]);
        for (const auto& result : {normalized->condition_, then_loop->condition_, else_loop->condition_}) {
            ASSERT_EQ(ir::As<ir::ScalarType>(result->GetType())->dtype_, ir::DataType::BOOL);
            if (dtype == ir::DataType::BOOL) {
                EXPECT_EQ(result, condition);
            } else {
                auto cast = ir::As<ir::Cast>(result);
                ASSERT_NE(cast, nullptr);
                EXPECT_EQ(cast->operand_, condition);
                EXPECT_EQ(cast->span_.ToString(), span.ToString());
            }
        }
        // Lowering is idempotent and does not mutate the input shared IR.
        EXPECT_EQ(LowerScalarStatement(normalized), normalized);
        EXPECT_EQ(branch->condition_, condition);
        EXPECT_EQ(loop->condition_, condition);
    }
}

TEST(CCECodegenTest, PreservesBooleanConstantConditions)
{
    auto span = ir::Span::Unknown();
    auto body = std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, span);
    for (bool value : {false, true}) {
        auto condition = std::make_shared<ir::ConstBool>(value, span);
        auto branch = std::make_shared<ir::IfStmt>(condition, body, std::nullopt, std::vector<ir::VarPtr>{}, span);
        auto loop = std::make_shared<ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{}, body,
                                                    std::vector<ir::VarPtr>{}, span);
        EXPECT_EQ(LowerScalarStatement(branch), branch);
        EXPECT_EQ(LowerScalarStatement(loop), loop);
    }
}

TEST(CCECodegenTest, EmitsBooleanCastsForBFloat16Conditions)
{
    auto condition = MakeVar("condition", std::make_shared<const ir::ScalarType>(ir::DataType::BF16));
    auto branch = std::make_shared<const ir::IfStmt>(condition,
                                                     std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown()),
                                                     std::nullopt, std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto loop = std::make_shared<const ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{},
                                                      std::make_shared<const ir::BreakStmt>(ir::Span::Unknown()),
                                                      std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{branch, loop}, ir::Span::Unknown());
    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        CCECodegen codegen(target);
        auto generated = codegen.GenerateSingle(MakeProgram(body, {condition}), npu::tile_fwk::NPUArch::DAV_3510);
        EXPECT_NE(generated.find("if (pypto_scalar::Cast<bool>(condition)) {"), std::string::npos);
        EXPECT_NE(generated.find("while (pypto_scalar::Cast<bool>(condition)) {"), std::string::npos);
        EXPECT_EQ(generated.find("pypto_scalar::Cast<float>(condition)"), std::string::npos);
    }
}

TEST(CCECodegenTest, EmitsBFloat16ScalarHelpersInVFSection)
{
    auto bf16_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto lhs = MakeVar("lhs", bf16_type);
    auto rhs = MakeVar("rhs", bf16_type);
    auto converted = MakeVar("converted", std::make_shared<const ir::ScalarType>(ir::DataType::FP32));
    auto equal = MakeVar("equal", std::make_shared<const ir::ScalarType>(ir::DataType::BOOL));
    auto negative = MakeVar("negative", bf16_type);
    auto cast = std::make_shared<const ir::Cast>(lhs, ir::DataType::FP32, ir::Span::Unknown());
    auto comparison = std::make_shared<const ir::Eq>(lhs, rhs, ir::DataType::BOOL, ir::Span::Unknown());
    auto negation = std::make_shared<const ir::Neg>(rhs, ir::DataType::BF16, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{converted}, cast, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{equal}, comparison, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{negative}, negation, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto program = MakeVfProgram("vf_body", body, {lhs, rhs}, {lhs, rhs}, {lhs, rhs});

    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("#include <pypto_scalar.h>"), std::string::npos);
    EXPECT_NE(generated.find("__simd_vf__ inline void vf_body"), std::string::npos);
    EXPECT_NE(generated.find("converted = pypto_scalar::Cast<float>(lhs);"), std::string::npos);
    EXPECT_NE(generated.find("equal = static_cast<bool>((pypto_scalar::Cast<float>(lhs) == "
                             "pypto_scalar::Cast<float>(rhs)));"),
              std::string::npos);
    EXPECT_NE(generated.find("negative = pypto_scalar::ChangeSign<false>(rhs);"), std::string::npos);
}

TEST(CCECodegenTest, EmitsBFloat16MinMaxInScalarRegisters)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto lhs = MakeVar("lhs", scalar_type);
    auto rhs = MakeVar("rhs", scalar_type);
    auto minimum = std::make_shared<const ir::Min>(lhs, rhs, ir::DataType::BF16, ir::Span::Unknown());
    auto maximum = std::make_shared<const ir::Max>(lhs, rhs, ir::DataType::BF16, ir::Span::Unknown());
    auto nested = std::make_shared<const ir::Max>(minimum, rhs, ir::DataType::BF16, ir::Span::Unknown());

    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        CCECodegen codegen(target);
        const std::string min_code = codegen.GetExprAsCode(minimum);
        const std::string max_code = codegen.GetExprAsCode(maximum);
        EXPECT_NE(min_code.find("asm(\"min.f32 %0, %1, %2\""), std::string::npos);
        EXPECT_NE(max_code.find("asm(\"max.f32 %0, %1, %2\""), std::string::npos);
        for (const auto& code : {min_code, max_code}) {
            EXPECT_EQ(CountOccurrences(code, "bfloat16_t __pypto_lhs = lhs;"), 1U);
            EXPECT_EQ(CountOccurrences(code, "bfloat16_t __pypto_rhs = rhs;"), 1U);
            EXPECT_NE(code.find("reinterpret_cast<uint16_t&>(__pypto_lhs) << 16"), std::string::npos);
            EXPECT_NE(code.find("reinterpret_cast<uint16_t&>(__pypto_rhs) << 16"), std::string::npos);
            EXPECT_NE(code.find("uint64_t __pypto_lhs_bits"), std::string::npos);
            EXPECT_NE(code.find("uint64_t __pypto_rhs_bits"), std::string::npos);
            EXPECT_NE(code.find("\"=l\"(__pypto_result)"), std::string::npos);
            EXPECT_NE(code.find("\"l\"(__pypto_lhs_bits), \"l\"(__pypto_rhs_bits)"), std::string::npos);
            EXPECT_NE(code.find("uint16_t __pypto_result_bits = __pypto_result >> 16"), std::string::npos);
            EXPECT_EQ(code.find("reinterpret_cast<float&>"), std::string::npos);
            EXPECT_NE(code.find("reinterpret_cast<bfloat16_t&>(__pypto_result_bits);})"), std::string::npos);
        }
        const std::string nested_code = codegen.GetExprAsCode(nested);
        EXPECT_NE(nested_code.find(min_code), std::string::npos);
        EXPECT_EQ(CountOccurrences(nested_code, "reinterpret_cast<bfloat16_t&>(__pypto_result_bits)"), 2U);
    }
}

TEST(CCECodegenTest, KeepsNativeMinMaxForOtherScalarTypes)
{
    for (auto dtype : {ir::DataType::FP16, ir::DataType::FP32, ir::DataType::INT32, ir::DataType::INT64}) {
        auto scalar_type = std::make_shared<const ir::ScalarType>(dtype);
        auto lhs = MakeVar("lhs", scalar_type);
        auto rhs = MakeVar("rhs", scalar_type);
        auto minimum = std::make_shared<const ir::Min>(lhs, rhs, dtype, ir::Span::Unknown());
        auto maximum = std::make_shared<const ir::Max>(lhs, rhs, dtype, ir::Span::Unknown());
        CCECodegen codegen(ir::SectionKind::Vector);
        const std::string cpp_type = dtype.ToCTypeString();
        EXPECT_EQ(codegen.GetExprAsCode(minimum), "min((" + cpp_type + ")(lhs), (" + cpp_type + ")(rhs))");
        EXPECT_EQ(codegen.GetExprAsCode(maximum), "max((" + cpp_type + ")(lhs), (" + cpp_type + ")(rhs))");
    }
}

TEST(CCECodegenTest, LowersScalarAbsFor16BitFloats)
{
    auto fp16_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP16);
    auto bf16_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto lhs = MakeVar("lhs", fp16_type);
    auto rhs = MakeVar("rhs", bf16_type);
    auto fp16_abs = std::make_shared<const ir::Abs>(lhs, ir::DataType::FP16, ir::Span::Unknown());
    auto bf16_abs = std::make_shared<const ir::Abs>(rhs, ir::DataType::BF16, ir::Span::Unknown());

    for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
        CCECodegen codegen(target);
        // FP16 has no device abs() overload; clear only the sign bit.
        const std::string fp16_code = codegen.GetExprAsCode(fp16_abs);
        EXPECT_NE(fp16_code.find("({half __pypto_abs_value = (lhs);"), std::string::npos);
        EXPECT_NE(fp16_code.find("uint16_t __pypto_abs_bits = reinterpret_cast<uint16_t&>(__pypto_abs_value);"),
                  std::string::npos);
        EXPECT_NE(fp16_code.find("__pypto_abs_bits &= 0x7FFFu;"), std::string::npos);
        EXPECT_NE(fp16_code.find("reinterpret_cast<half&>(__pypto_abs_bits);})"), std::string::npos);
        EXPECT_EQ(fp16_code.find("abs(lhs)"), std::string::npos);
    }

    // A non-SIMT function with BF16 abs pulls in the pypto_scalar include.
    auto result = MakeVar("result", bf16_type);
    auto assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{result}, bf16_abs,
                                                         ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{assign}, ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body, {rhs}), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("#include <pypto_scalar.h>"), std::string::npos);
    EXPECT_NE(generated.find("pypto_scalar::ChangeSign<true>(rhs)"), std::string::npos);

    // Signed integers and FP32 keep the native abs() spelling.
    for (auto dtype : {ir::DataType::INT32, ir::DataType::INT64, ir::DataType::FP32}) {
        auto var_type = std::make_shared<const ir::ScalarType>(dtype);
        auto var = MakeVar("value", var_type);
        CCECodegen abs_codegen(ir::SectionKind::Vector);
        const std::string code = abs_codegen.GetExprAsCode(
            std::make_shared<const ir::Abs>(var, dtype, ir::Span::Unknown()));
        EXPECT_EQ(code, "abs(value)");
    }
}

TEST(CCECodegenTest, LowersScalarCeilAndFloorThroughFP32For16BitFloats)
{
    auto fp32_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto fp16_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP16);
    auto int64_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto fp32 = MakeVar("value", fp32_type);
    auto fp16 = MakeVar("half_value", fp16_type);
    auto int64 = MakeVar("count", int64_type);

    CCECodegen codegen(ir::SectionKind::Vector);
    // FP32 uses the bit-level floor and ceil helpers directly.
    const std::string fp32_floor = codegen.GetExprAsCode(
        std::make_shared<const ir::Floor>(fp32, ir::DataType::FP32, ir::Span::Unknown()));
    EXPECT_NE(fp32_floor.find("__pypto_floor_frac_mask"), std::string::npos);
    const std::string fp32_ceil = codegen.GetExprAsCode(
        std::make_shared<const ir::Ceil>(fp32, ir::DataType::FP32, ir::Span::Unknown()));
    EXPECT_NE(fp32_ceil.find("__pypto_ceil_input = (value)"), std::string::npos);
    EXPECT_NE(fp32_ceil.find("__pypto_ceil_frac_mask"), std::string::npos);

    // FP16 has no device floor/ceil overload: round-trip through the FP32 bit-level path.
    const std::string fp16_floor = codegen.GetExprAsCode(
        std::make_shared<const ir::Floor>(fp16, ir::DataType::FP16, ir::Span::Unknown()));
    EXPECT_NE(fp16_floor.find("(float)half_value"), std::string::npos);
    EXPECT_NE(fp16_floor.find("__pypto_floor_frac_mask"), std::string::npos);
    EXPECT_NE(fp16_floor.find("((half)"), std::string::npos);
    const std::string fp16_ceil = codegen.GetExprAsCode(
        std::make_shared<const ir::Ceil>(fp16, ir::DataType::FP16, ir::Span::Unknown()));
    EXPECT_NE(fp16_ceil.find("(float)half_value"), std::string::npos);
    EXPECT_NE(fp16_ceil.find("((half)"), std::string::npos);

    // Integer ceil/floor are identities.
    EXPECT_EQ(codegen.GetExprAsCode(std::make_shared<const ir::Ceil>(int64, ir::DataType::INT64, ir::Span::Unknown())),
              "count");
    EXPECT_EQ(codegen.GetExprAsCode(std::make_shared<const ir::Floor>(int64, ir::DataType::INT64, ir::Span::Unknown())),
              "count");
}

TEST(CCECodegenTest, LowersScalarCeilDivForEveryScalarFamily)
{
    auto fp32_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto int64_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto uint64_type = std::make_shared<const ir::ScalarType>(ir::DataType::UINT64);
    auto fp32_operand = MakeVar("value", fp32_type);
    auto int64_operand = MakeVar("dividend", int64_type);
    auto uint64_operand = MakeVar("unsigned_dividend", uint64_type);
    auto divisor = MakeVar("divisor", int64_type);

    CCECodegen codegen(ir::SectionKind::Vector);
    // Floating point uses the truncating quotient plus a same-sign remainder correction.
    const std::string fp32_code = codegen.GetExprAsCode(
        std::make_shared<const ir::CeilDiv>(fp32_operand, fp32_operand, ir::DataType::FP32, ir::Span::Unknown()));
    EXPECT_NE(fp32_code.find("__pypto_ceil_div"), std::string::npos);
    EXPECT_EQ(fp32_code.find("__pypto_floor_div"), std::string::npos);

    // Signed integers use the truncating quotient plus a sign-aware remainder correction.
    const std::string int64_code = codegen.GetExprAsCode(
        std::make_shared<const ir::CeilDiv>(int64_operand, divisor, ir::DataType::INT64, ir::Span::Unknown()));
    EXPECT_NE(int64_code.find("__pypto_quot"), std::string::npos);
    EXPECT_NE(int64_code.find("__pypto_lhs < 0"), std::string::npos);

    // Unsigned integers need no sign correction; negating them would be wrong.
    const std::string uint64_code = codegen.GetExprAsCode(
        std::make_shared<const ir::CeilDiv>(uint64_operand, uint64_operand, ir::DataType::UINT64, ir::Span::Unknown()));
    EXPECT_NE(uint64_code.find("__pypto_quot"), std::string::npos);
    EXPECT_EQ(uint64_code.find("__pypto_lhs < 0"), std::string::npos);
}

TEST(CCECodegenTest, LowersScalarFloorForBF16ThroughTheScalarHelpers)
{
    auto bf16_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto bf16 = MakeVar("half_value", bf16_type);
    auto result = MakeVar("result", bf16_type);
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{std::make_shared<const ir::AssignStmt>(
            std::vector<ir::VarPtr>{result},
            std::make_shared<const ir::Floor>(bf16, ir::DataType::BF16, ir::Span::Unknown()), ir::Span::Unknown())},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSingle(MakeProgram(body, {bf16}), npu::tile_fwk::NPUArch::DAV_3510);
    // Non-SIMT BF16 conversions cannot use plain C casts: they route through pypto_scalar.
    EXPECT_NE(generated.find("#include <pypto_scalar.h>"), std::string::npos);
    EXPECT_NE(generated.find("pypto_scalar::Cast<float>"), std::string::npos);
    EXPECT_NE(generated.find("pypto_scalar::Cast<bfloat16_t>"), std::string::npos);
}

TEST(CCECodegenTest, LowersScalarCeilDivForBF16ThroughTheScalarHelpers)
{
    auto bf16_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto bf16 = MakeVar("half_value", bf16_type);
    auto result = MakeVar("result", bf16_type);
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{std::make_shared<const ir::AssignStmt>(
            std::vector<ir::VarPtr>{result},
            std::make_shared<const ir::CeilDiv>(bf16, bf16, ir::DataType::BF16, ir::Span::Unknown()),
            ir::Span::Unknown())},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSingle(MakeProgram(body, {bf16}), npu::tile_fwk::NPUArch::DAV_3510);
    // The lowering pass promotes the division to FP32 before codegen, so both the widening and the
    // narrowing still route through pypto_scalar rather than a plain C cast.
    EXPECT_NE(generated.find("pypto_scalar::Cast<float>"), std::string::npos);
    EXPECT_NE(generated.find("__pypto_ceil_div"), std::string::npos);
    EXPECT_NE(generated.find("pypto_scalar::Cast<bfloat16_t>"), std::string::npos);
}

TEST(CCECodegenTest, LowersScalarCeilFloorAndCeilDivFor16BitFloats)
{
    auto fp16_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP16);
    auto bf16_type = std::make_shared<const ir::ScalarType>(ir::DataType::BF16);
    auto lhs = MakeVar("lhs", fp16_type);
    auto rhs = MakeVar("rhs", bf16_type);
    CCECodegen codegen(ir::SectionKind::Vector);

    // FP16 has no device ceil()/floor() overload: round in FP32 and narrow back.
    const std::string fp16_ceil = codegen.GetExprAsCode(
        std::make_shared<const ir::Ceil>(lhs, ir::DataType::FP16, ir::Span::Unknown()));
    EXPECT_NE(fp16_ceil.find("__pypto_ceil_input"), std::string::npos);
    EXPECT_NE(fp16_ceil.find("((half)"), std::string::npos);
    EXPECT_EQ(fp16_ceil.find("__ceilf("), std::string::npos);

    const std::string fp16_floor = codegen.GetExprAsCode(
        std::make_shared<const ir::Floor>(lhs, ir::DataType::FP16, ir::Span::Unknown()));
    EXPECT_NE(fp16_floor.find("__pypto_floor_input"), std::string::npos);
    EXPECT_NE(fp16_floor.find("((half)"), std::string::npos);
    EXPECT_EQ(fp16_floor.find("__floorf("), std::string::npos);

    // BF16 conversions go through the pypto_scalar helpers in both directions.
    const std::string bf16_ceil = codegen.GetExprAsCode(
        std::make_shared<const ir::Ceil>(rhs, ir::DataType::BF16, ir::Span::Unknown()));
    EXPECT_NE(bf16_ceil.find("pypto_scalar::Cast<float>(rhs)"), std::string::npos);
    EXPECT_NE(bf16_ceil.find("__pypto_ceil_input"), std::string::npos);
    EXPECT_NE(bf16_ceil.find("pypto_scalar::Cast<bfloat16_t>"), std::string::npos);

    const std::string bf16_floor = codegen.GetExprAsCode(
        std::make_shared<const ir::Floor>(rhs, ir::DataType::BF16, ir::Span::Unknown()));
    EXPECT_NE(bf16_floor.find("__pypto_floor_input"), std::string::npos);
    EXPECT_NE(bf16_floor.find("pypto_scalar::Cast<bfloat16_t>"), std::string::npos);

    // CeilDiv widens the half operands to FP32, corrects the truncating quotient and narrows the
    // result back through the same casts.
    const std::string fp16_ceildiv = codegen.GetExprAsCode(
        std::make_shared<const ir::CeilDiv>(lhs, lhs, ir::DataType::FP16, ir::Span::Unknown()));
    EXPECT_NE(fp16_ceildiv.find("({float __pypto_lhs = ((float)lhs"), std::string::npos);
    EXPECT_NE(fp16_ceildiv.find("__pypto_ceil_div"), std::string::npos);
    EXPECT_EQ(fp16_ceildiv.find("pypto_scalar::"), std::string::npos);
    EXPECT_NE(fp16_ceildiv.find("((half)({"), std::string::npos);

    const std::string bf16_ceildiv = codegen.GetExprAsCode(
        std::make_shared<const ir::CeilDiv>(rhs, rhs, ir::DataType::BF16, ir::Span::Unknown()));
    EXPECT_NE(bf16_ceildiv.find("({float __pypto_lhs = pypto_scalar::Cast<float>(rhs)"), std::string::npos);
    EXPECT_NE(bf16_ceildiv.find("__pypto_ceil_div"), std::string::npos);
    EXPECT_NE(bf16_ceildiv.find("pypto_scalar::Cast<bfloat16_t>("), std::string::npos);
}

TEST(CCECodegenTest, EmitsPythonSemanticsForFloorDivAndMod)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto dividend = MakeVar("dividend", scalar_type);
    auto divisor = MakeVar("divisor", scalar_type);
    auto floor_div = std::make_shared<const ir::FloorDiv>(dividend, divisor, ir::DataType::INT64, ir::Span::Unknown());
    auto floor_mod = std::make_shared<const ir::FloorMod>(dividend, divisor, ir::DataType::INT64, ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);

    const std::string div_code = codegen.GetExprAsCode(floor_div);
    EXPECT_NE(div_code.find("__pypto_quot = __pypto_lhs / __pypto_rhs"), std::string::npos);
    EXPECT_NE(div_code.find("((__pypto_lhs < 0) != (__pypto_rhs < 0)) &&"), std::string::npos);
    EXPECT_NE(div_code.find("(__pypto_lhs % __pypto_rhs != 0)"), std::string::npos);
    EXPECT_EQ(div_code.find("__pypto_rem ="), std::string::npos);
    EXPECT_EQ(CountOccurrences(div_code, "(dividend)"), 1U);
    EXPECT_EQ(CountOccurrences(div_code, "(divisor)"), 1U);

    const std::string mod_code = codegen.GetExprAsCode(floor_mod);
    EXPECT_NE(mod_code.find("__pypto_rem +"), std::string::npos);
    EXPECT_NE(mod_code.find("(__pypto_rem < 0) != (__pypto_rhs < 0)"), std::string::npos);
    EXPECT_EQ(CountOccurrences(mod_code, "(dividend)"), 1U);
    EXPECT_EQ(CountOccurrences(mod_code, "(divisor)"), 1U);

    auto float_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto float_dividend = MakeVar("float_dividend", float_type);
    auto float_divisor = MakeVar("float_divisor", float_type);
    auto float_floor_div = std::make_shared<const ir::FloorDiv>(float_dividend, float_divisor, ir::DataType::FP32,
                                                                ir::Span::Unknown());
    auto float_floor_mod = std::make_shared<const ir::FloorMod>(float_dividend, float_divisor, ir::DataType::FP32,
                                                                ir::Span::Unknown());

    const std::string float_div_code = codegen.GetExprAsCode(float_floor_div);
    EXPECT_NE(float_div_code.find("__pypto_div = (__pypto_lhs - __pypto_mod) / __pypto_rhs"), std::string::npos);
    EXPECT_NE(float_div_code.find("__pypto_floor_result = __pypto_floor_input"), std::string::npos);
    EXPECT_NE(float_div_code.find("__pypto_floor_exp = __pypto_floor_abs >> 23"), std::string::npos);
    EXPECT_NE(float_div_code.find("__pypto_floor_frac_mask = (1u << (150u - __pypto_floor_exp)) - 1u"),
              std::string::npos);
    EXPECT_EQ(float_div_code.find("__pypto_floor_exp == 0xffu"), std::string::npos);
    EXPECT_EQ(float_div_code.find("__pypto_div_mod"), std::string::npos);
    EXPECT_EQ(CountOccurrences(float_div_code, "while (__ex > __ey)"), 1U);
    EXPECT_EQ(float_div_code.find("__floorf("), std::string::npos);
    EXPECT_NE(float_div_code.find("__pypto_div -= 1.0f"), std::string::npos);
    EXPECT_EQ(float_div_code.find("__pypto_mod += __pypto_rhs"), std::string::npos);
    EXPECT_EQ(CountOccurrences(float_div_code, "(float_dividend)"), 1U);
    EXPECT_EQ(CountOccurrences(float_div_code, "(float_divisor)"), 1U);

    const std::string float_mod_code = codegen.GetExprAsCode(float_floor_mod);
    EXPECT_NE(float_mod_code.find("__pypto_mod += __pypto_rhs"), std::string::npos);
    EXPECT_NE(float_mod_code.find("reinterpret_cast<float&>(__result)"), std::string::npos);
    EXPECT_EQ(CountOccurrences(float_mod_code, "(float_dividend)"), 1U);
    EXPECT_EQ(CountOccurrences(float_mod_code, "(float_divisor)"), 1U);
}

TEST(CCECodegenTest, KeepsNativeFloorDivAndModForUnsignedIntegers)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::UINT64);
    auto dividend = MakeVar("dividend", scalar_type);
    auto divisor = MakeVar("divisor", scalar_type);
    auto floor_div = std::make_shared<const ir::FloorDiv>(dividend, divisor, ir::DataType::UINT64, ir::Span::Unknown());
    auto floor_mod = std::make_shared<const ir::FloorMod>(dividend, divisor, ir::DataType::UINT64, ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);

    EXPECT_EQ(codegen.GetExprAsCode(floor_div), "static_cast<uint64_t>((dividend / divisor))");
    EXPECT_EQ(codegen.GetExprAsCode(floor_mod), "static_cast<uint64_t>((dividend % divisor))");
}

TEST(CCECodegenTest, PreservesNarrowIntegerResultsInScalarExpressions)
{
    const auto span = ir::Span::Unknown();
    const auto u8 = MakeVar("u8", std::make_shared<const ir::ScalarType>(ir::DataType::UINT8));
    const auto u16 = MakeVar("u16", std::make_shared<const ir::ScalarType>(ir::DataType::UINT16));
    const auto ten = std::make_shared<const ir::ConstInt>(10, ir::DataType::UINT8, span);
    const auto four = std::make_shared<const ir::ConstInt>(4, ir::DataType::UINT8, span);
    const auto sum = std::make_shared<const ir::Add>(u8, ten, ir::DataType::UINT8, span);
    const auto comparison = std::make_shared<const ir::Eq>(sum, four, ir::DataType::BOOL, span);
    const auto product = std::make_shared<const ir::Mul>(u16, u16, ir::DataType::UINT16, span);
    const auto complement = std::make_shared<const ir::BitNot>(u8, ir::DataType::UINT8, span);
    CCECodegen codegen(ir::SectionKind::Vector);

    EXPECT_EQ(codegen.GetExprAsCode(comparison), "static_cast<bool>((static_cast<uint8_t>((u8 + 10)) == 4))");
    EXPECT_EQ(codegen.GetExprAsCode(product), "static_cast<uint16_t>((u16 * u16))");
    EXPECT_EQ(codegen.GetExprAsCode(complement), "static_cast<uint8_t>((~u8))");
}

TEST(CCECodegenTest, EmitsArrayAccessForUnmaterializedTupleVar)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto tuple_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{scalar_type, scalar_type, scalar_type});
    auto tuple_var = MakeVar("values", tuple_type);
    auto item = std::make_shared<const ir::GetItemExpr>(tuple_var, MakeConstInt(1), ir::Span::Unknown());

    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());
    auto program = MakeProgram(body);
    CCECodegen codegen(ir::SectionKind::Vector);
    (void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(codegen.GetExprAsCode(item), "values[1]");
}

TEST(CCECodegenTest, EmitsFieldAccessForUnmaterializedStructVar)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar_type, scalar_type});
    auto tuple_var = MakeVar("config", tuple_type);
    auto item = std::make_shared<const ir::GetItemExpr>(tuple_var, MakeConstInt(1), ir::Span::Unknown());
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(tuple_type, {ir::TupleTypeKind::STRUCT, std::string("Config"), {"rows", "cols"}});

    auto body = std::make_shared<const ir::ReturnStmt>(ir::Span::Unknown());
    auto program = MakeProgram(body, {}, debug_info);
    CCECodegen codegen(ir::SectionKind::Vector);
    (void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(codegen.GetExprAsCode(item), "config.cols");
}

TEST(CCECodegenTest, RejectsDynamicTupleWithoutBackingArray)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto index = MakeVar("index", scalar_type);
    auto tuple = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                       ir::Span::Unknown());
    auto unowned = std::make_shared<const ir::GetItemExpr>(tuple, index, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)codegen.GetExprAsCode(unowned), std::exception);
}

TEST(CCECodegenTest, EmitsUnusedIfPhiWithoutDce)
{
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto condition = MakeVar("condition", bool_type);
    auto unused_phi = MakeVar("unused_phi", scalar_type);
    auto then_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{MakeConstInt(1)},
                                                            ir::Span::Unknown());
    auto else_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{MakeConstInt(2)},
                                                            ir::Span::Unknown());
    auto if_stmt = std::make_shared<const ir::IfStmt>(condition, then_yield, std::optional<ir::StmtPtr>(else_yield),
                                                      std::vector<ir::VarPtr>{unused_phi}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(if_stmt, {condition}), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("if (condition"), std::string::npos);
    EXPECT_NE(generated.find("unused_phi"), std::string::npos);
    EXPECT_NE(generated.find("} else {"), std::string::npos);
}

TEST(CCECodegenTest, MergesArrayTuplePhiThroughOneBackingArray)
{
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto condition = MakeVar("condition", bool_type);
    auto index = MakeVar("index", scalar_type);
    auto left_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                            ir::Span::Unknown());
    auto right_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(3), MakeConstInt(4)},
                                                             ir::Span::Unknown());
    auto left = MakeVar("left", left_value->GetType());
    auto right = MakeVar("right", right_value->GetType());
    auto selected = MakeVar("selected", left_value->GetType());
    auto picked = MakeVar("picked", scalar_type);
    auto then_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{left}, ir::Span::Unknown());
    auto else_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{right}, ir::Span::Unknown());
    auto if_stmt = std::make_shared<const ir::IfStmt>(condition, then_yield, std::optional<ir::StmtPtr>(else_yield),
                                                      std::vector<ir::VarPtr>{selected}, ir::Span::Unknown());
    auto read_selected = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{picked}, std::make_shared<const ir::GetItemExpr>(selected, index, ir::Span::Unknown()),
        ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{left}, left_value, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{right}, right_value, ir::Span::Unknown()),
            if_stmt, read_selected},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body, {condition, index}),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(CountOccurrences(generated, "int64_t selected[2];"), 1);
    EXPECT_NE(generated.find("selected[0] = left[0];"), std::string::npos);
    EXPECT_NE(generated.find("selected[1] = left[1];"), std::string::npos);
    EXPECT_NE(generated.find("selected[0] = right[0];"), std::string::npos);
    EXPECT_NE(generated.find("selected[1] = right[1];"), std::string::npos);
    EXPECT_NE(generated.find("selected[index]"), std::string::npos);
    EXPECT_EQ(generated.find("selected__item_0"), std::string::npos);
}

TEST(CCECodegenTest, DoesNotMaterializeHomogeneousTupleOfTuples)
{
    auto inner_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                             ir::Span::Unknown());
    auto outer_value = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{inner_value, inner_value},
                                                             ir::Span::Unknown());
    auto nested = MakeVar("nested", outer_value->GetType());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{nested}, outer_value, ir::Span::Unknown())},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(generated.find("nested[]"), std::string::npos);
    EXPECT_EQ(generated.find("nested[2]"), std::string::npos);
}

TEST(CCECodegenTest, FlattensAggregateTuplePhiIntoLeafSlots)
{
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto condition = MakeVar("condition", bool_type);
    auto aggregate_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar_type, bool_type});
    auto left_value = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), std::make_shared<const ir::ConstBool>(true, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto right_value = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(3), std::make_shared<const ir::ConstBool>(false, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto left = MakeVar("left", aggregate_type);
    auto right = MakeVar("right", aggregate_type);
    auto selected = MakeVar("selected", aggregate_type);
    auto picked = MakeVar("picked", bool_type);
    auto then_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{left}, ir::Span::Unknown());
    auto else_yield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{right}, ir::Span::Unknown());
    auto if_stmt = std::make_shared<const ir::IfStmt>(condition, then_yield, std::optional<ir::StmtPtr>(else_yield),
                                                      std::vector<ir::VarPtr>{selected}, ir::Span::Unknown());
    auto read_selected = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{picked},
        std::make_shared<const ir::GetItemExpr>(selected, MakeConstInt(1), ir::Span::Unknown()), ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{left}, left_value, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{right}, right_value, ir::Span::Unknown()),
            if_stmt, read_selected},
        ir::Span::Unknown());
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(aggregate_type,
                                      {ir::TupleTypeKind::NAMED_TUPLE, std::nullopt, {"first", "second"}});

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body, {condition}, debug_info),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(generated.find("selected[2]"), std::string::npos);
    EXPECT_NE(generated.find("int64_t selected__item_0;"), std::string::npos);
    EXPECT_NE(generated.find("bool selected__item_1;"), std::string::npos);
    EXPECT_NE(generated.find("selected__item_0 = 1;"), std::string::npos);
    EXPECT_NE(generated.find("selected__item_1 = false;"), std::string::npos);
}

TEST(CCECodegenTest, WritesBackWhileCarriedValueBeforeBreak)
{
    auto bool_type = std::make_shared<const ir::ScalarType>(ir::DataType::BOOL);
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto condition = MakeVar("condition", bool_type);
    auto iter_arg = std::make_shared<const ir::IterArg>("acc", scalar_type, MakeConstInt(0), ir::Span::Unknown());
    auto return_var = MakeVar("acc_out", scalar_type);
    auto updated = MakeVar("acc_updated", scalar_type);
    auto update = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{updated}, MakeConstInt(9),
                                                         ir::Span::Unknown());
    auto break_stmt = std::make_shared<const ir::BreakStmt>(std::vector<ir::ExprPtr>{updated}, ir::Span::Unknown());
    auto loop_body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{update, break_stmt},
                                                          ir::Span::Unknown());
    auto while_loop = std::make_shared<const ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{iter_arg}, loop_body,
                                                            std::vector<ir::VarPtr>{return_var}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(while_loop, {condition}),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("int64_t acc = 0;"), std::string::npos);
    EXPECT_NE(generated.find("while (condition"), std::string::npos);
    size_t writeback = generated.find("acc_out = acc_updated;");
    size_t jump = generated.find("break;");
    ASSERT_NE(writeback, std::string::npos);
    ASSERT_NE(jump, std::string::npos);
    EXPECT_LT(writeback, jump);
}

TEST(CCECodegenTest, GeneratesTensorDescriptorAndLoadFromAccessShape)
{
    auto input = MakeTensorVar("input", {64, 128}, ir::DataType::FP16);
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 32}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto tile = MakeVar("tile", tile_type);
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                      ir::Span::Unknown());
    auto tile_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile,
                                                              ir::Span::Unknown());
    auto offsets = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(0), MakeConstInt(0)},
                                                         ir::Span::Unknown());
    auto load = std::make_shared<const ir::Call>("block.load", std::vector<ir::ExprPtr>{tile, input, offsets},
                                                 tile_type, ir::Span::Unknown());
    auto load_stmt = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{tile_assign, load_stmt},
                                                     ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    const auto program = MakeProgram(body, {input});
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(generated, ReadCceGolden("descriptor_load.pypto.cce", program));

    EXPECT_NE(generated.find("TensorWrapper<half, 2>{input_ptr,"), std::string::npos);
    EXPECT_NE(generated.find("pto::TileShape2D<half, pto::DYNAMIC, pto::DYNAMIC, Layout::ND>"), std::string::npos);
    EXPECT_NE(generated.find("pto::Stride<1, 1, 1, -1, -1>"), std::string::npos);
    EXPECT_NE(generated.find("__transfer0.SetShape<3, 4>("), std::string::npos);
    EXPECT_NE(generated.find("__transfer0.SetStride<3, 4>(input.GetStride(0), input.GetStride(1))"), std::string::npos);
    EXPECT_NE(generated.find("TASSIGN(__transfer0, input.data()"), std::string::npos);
    EXPECT_NE(generated.find("TLOAD(tile.tile, __transfer0);"), std::string::npos);
}

TEST(CCECodegenTest, ResolvesTensorAliasAndTransposeLayout)
{
    auto input = MakeTensorVar("input", {64, 128}, ir::DataType::FP16);
    auto alias = MakeVar("alias", input->GetType());
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 32}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto tile = MakeVar("tile", tile_type);
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                      ir::Span::Unknown());
    auto alias_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{alias}, input,
                                                               ir::Span::Unknown());
    auto tile_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile,
                                                              ir::Span::Unknown());
    auto offsets = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(0), MakeConstInt(0)},
                                                         ir::Span::Unknown());
    std::vector<std::pair<std::string, std::any>> kwargs{{"is_transpose", true}};
    auto load = std::make_shared<const ir::Call>("block.load", std::vector<ir::ExprPtr>{tile, alias, offsets}, kwargs,
                                                 tile_type, ir::Span::Unknown());
    auto load_stmt = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{alias_assign, tile_assign, load_stmt},
                                                     ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    const auto program = MakeProgram(body, {input});
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(generated, ReadCceGolden("tensor_alias_transpose.pypto.cce", program));

    EXPECT_NE(generated.find("pto::DYNAMIC, Layout::DN>"), std::string::npos);
    EXPECT_NE(generated.find("__transfer0.SetStride<3, 4>(input.GetStride(1), input.GetStride(0))"), std::string::npos);
    EXPECT_NE(generated.find("TLOAD(tile.tile, __transfer0);"), std::string::npos);
}

TEST(CCECodegenTest, HoistsAutoDeclaredVFDestinations)
{
    // Value-form SSA: the call carries its SOURCES only — the destination is
    // the assign target (LHS). Codegen declares the destination register from
    // the assign target and patches it in as the leading argument before the
    // backend sees the call (decl-before-first-use is what bisheng requires
    // in __simd_vf__ bodies).
    auto regFp32 = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32);
    auto regMask = std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::INT32);
    auto src0 = MakeVar("src0", regFp32);
    auto src1 = MakeVar("src1", regFp32);
    auto mask = MakeVar("mask", regMask);
    auto dst0 = MakeVar("dst0", regFp32);
    auto dst1 = MakeVar("dst1", regFp32);
    auto add0 = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{dst0},
        std::make_shared<const ir::Call>(VF_ADD, std::vector<ir::ExprPtr>{src0, src1, mask}, regFp32,
                                         ir::Span::Unknown()),
        ir::Span::Unknown());
    auto add1 = std::make_shared<const ir::AssignStmt>(
        std::vector<ir::VarPtr>{dst1},
        std::make_shared<const ir::Call>(VF_ADD, std::vector<ir::ExprPtr>{src0, src1, mask}, regFp32,
                                         ir::Span::Unknown()),
        ir::Span::Unknown());
    auto vf_body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{add0, add1}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(
        MakeVfProgram("vf_body", vf_body, {src0, src1, mask}, {src0, src1, mask}, {src0, src1, mask}),
        npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_EQ(CountOccurrences(generated, "RtWrap<float> "), 2);
    size_t first_decl = generated.find("RtWrap<float>");
    size_t firstAdd = generated.find("vadd(");
    ASSERT_NE(first_decl, std::string::npos);
    ASSERT_NE(firstAdd, std::string::npos);
    EXPECT_LT(first_decl, firstAdd);
}

TEST(CCECodegenTest, RejectsTilePhiInVfIf)
{
    // Kernel codegen represents a Tile phi as SyncedTile while a __simd_vf__
    // body uses raw __ubuf__ pointers, so a Tile merged across if/else cannot
    // be emitted. The rejection belongs to codegen, next to the scalar-phi check.
    auto tileType = std::make_shared<const ir::TileType>(std::vector<int64_t>{16, 16}, ir::DataType::FP16,
                                                         std::optional<ir::MemRefPtr>(std::nullopt),
                                                         std::optional<ir::TileView>(std::nullopt));
    auto tile0 = MakeVar("tile0", tileType);
    auto tile1 = MakeVar("tile1", tileType);
    auto phi = MakeVar("tile_phi", tileType);
    auto condition = MakeVar("condition", std::make_shared<const ir::ScalarType>(ir::DataType::BOOL));
    auto thenYield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{tile0}, ir::Span::Unknown());
    auto elseYield = std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{tile1}, ir::Span::Unknown());
    auto ifStmt = std::make_shared<const ir::IfStmt>(condition, thenYield, std::optional<ir::StmtPtr>(elseYield),
                                                     std::vector<ir::VarPtr>{phi}, ir::Span::Unknown());
    auto vfBody = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{ifStmt}, ir::Span::Unknown());
    auto program = MakeVfProgram("vf_body", vfBody, {tile0, tile1, condition}, {tile0, tile1, condition},
                                 {tile0, tile1, condition});

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected a Tile phi inside a VF body to fail code generation";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("Tile phi"), std::string::npos);
    }
}

TEST(CCECodegenTest, EmitsRegisterParametersInVfSignature)
{
    // SIMD VF/callee register parameters are passed through the caller's
    // register storage by reference (RtWrap<T>&), not copied into UB.
    auto regType = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32);
    auto calleeReg = MakeVar("callee_reg", regType);
    auto vfReg = MakeVar("vf_reg", regType);
    auto calleeBody = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown());
    auto call = std::make_shared<const ir::Call>("callee", std::vector<ir::ExprPtr>{vfReg}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto vfBody = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{std::make_shared<const ir::AssignStmt>(
                                                           std::vector<ir::VarPtr>{}, call, ir::Span::Unknown())},
                                                       ir::Span::Unknown());
    auto calleeFunc = std::make_shared<const ir::Function>("callee", std::vector<ir::VarPtr>{calleeReg},
                                                           std::vector<ir::TypePtr>{}, calleeBody, ir::Span::Unknown(),
                                                           ir::FunctionType::SIMD_CALLEE, false);
    auto vfFunc = std::make_shared<const ir::Function>("vf_body", std::vector<ir::VarPtr>{vfReg},
                                                       std::vector<ir::TypePtr>{}, vfBody, ir::Span::Unknown(),
                                                       ir::FunctionType::SIMD_VF, false);
    auto kernelFunc = std::make_shared<const ir::Function>(
        "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
        std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown()), ir::Span::Unknown(),
        ir::FunctionType::IN_CORE, true);
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{calleeFunc, vfFunc, kernelFunc},
                                                       "test_program", ir::Span::Unknown(),
                                                       std::make_shared<ir::IRDebugInfo>());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("__simd_callee__ inline void callee(RtWrap<float>& callee_reg)"), std::string::npos);
    EXPECT_NE(generated.find("__simd_vf__ inline void vf_body(RtWrap<float>& vf_reg)"), std::string::npos);
    EXPECT_NE(generated.find("callee(vf_reg);"), std::string::npos);
}

TEST(CCECodegenTest, PassesStoreSiblingForUnalignRegisterParameter)
{
    // The store side of an unaligned register lives in a sibling variable
    // (<name>__st). A callee taking such a register must also receive the
    // sibling so its store ops update the caller's register.
    auto unalignType = std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32);
    auto calleeReg = MakeVar("callee_reg", unalignType);
    auto vfReg = MakeVar("vf_reg", unalignType);
    auto calleeBody = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown());
    auto call = std::make_shared<const ir::Call>("callee", std::vector<ir::ExprPtr>{vfReg}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto vfBody = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{std::make_shared<const ir::AssignStmt>(
                                                           std::vector<ir::VarPtr>{}, call, ir::Span::Unknown())},
                                                       ir::Span::Unknown());
    auto calleeFunc = std::make_shared<const ir::Function>("callee", std::vector<ir::VarPtr>{calleeReg},
                                                           std::vector<ir::TypePtr>{}, calleeBody, ir::Span::Unknown(),
                                                           ir::FunctionType::SIMD_CALLEE, false);
    auto vfFunc = std::make_shared<const ir::Function>("vf_body", std::vector<ir::VarPtr>{vfReg},
                                                       std::vector<ir::TypePtr>{}, vfBody, ir::Span::Unknown(),
                                                       ir::FunctionType::SIMD_VF, false);
    auto kernelFunc = std::make_shared<const ir::Function>(
        "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
        std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown()), ir::Span::Unknown(),
        ir::FunctionType::IN_CORE, true);
    auto program = std::make_shared<const ir::Program>(std::vector<ir::FunctionPtr>{calleeFunc, vfFunc, kernelFunc},
                                                       "test_program", ir::Span::Unknown(),
                                                       std::make_shared<ir::IRDebugInfo>());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("__simd_callee__ inline void callee(UnalignReg& callee_reg, UnalignReg& callee_reg__st)"),
              std::string::npos);
    EXPECT_NE(generated.find("callee(vf_reg, vf_reg__st);"), std::string::npos);
}

TEST(CCECodegenTest, PassesStoreSiblingForUnalignRegisterVfArgument)
{
    auto unalignType = std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32);
    auto vfReg = MakeVar("vf_reg", unalignType);
    auto kernelReg = MakeVar("kernel_reg", unalignType);
    auto init = std::make_shared<const ir::Call>(VF_UNALIGN_REG_FOR_STORE, std::vector<ir::ExprPtr>{}, unalignType,
                                                 ir::Span::Unknown());
    auto decl = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{kernelReg}, init, ir::Span::Unknown());
    auto program = MakeVfProgram("vf_func", MakeEmptyBody(), {vfReg}, {kernelReg}, {}, {decl});

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("__simd_vf__ inline void vf_func(UnalignReg& vf_reg, UnalignReg& vf_reg__st)"),
              std::string::npos);
    const auto call = generated.find("vf_func(kernel_reg, kernel_reg__st);");
    ASSERT_NE(call, std::string::npos);
    EXPECT_LT(generated.find("UnalignReg kernel_reg;"), call);
    EXPECT_LT(generated.find("UnalignReg kernel_reg__st;"), call);
}

TEST(CCECodegenTest, RejectsInvalidUnalignRegisterVfArguments)
{
    auto type = std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32);
    auto reg = MakeVar("reg", type);
    auto init = std::make_shared<const ir::Call>(VF_UNALIGN_REG_FOR_STORE, std::vector<ir::ExprPtr>{}, type,
                                                 ir::Span::Unknown());
    auto decl = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{reg}, init, ir::Span::Unknown());
    auto scalar = MakeVar("scalar", std::make_shared<const ir::ScalarType>(ir::DataType::INT64));
    auto expectError = [](const ir::ProgramPtr& program, const std::string& message) {
        CCECodegen codegen(ir::SectionKind::Vector);
        try {
            (void)codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
            FAIL() << "Expected simd.call to report " << message;
        } catch (const npu::tile_fwk::Error& error) {
            EXPECT_NE(std::string(error.what()).find(message), std::string::npos);
        }
    };
    expectError(MakeVfProgram("vf_func", MakeEmptyBody(), {reg}, {init}, {}), "operand must be a variable");
    expectError(MakeVfProgram("vf_func", MakeEmptyBody(), {reg}, {scalar}, {scalar}),
                "unaligned-register type mismatch");
    expectError(MakeVfProgram("vf_func", MakeEmptyBody(), {scalar}, {reg}, {}, {decl}),
                "unaligned-register type mismatch");
    expectError(MakeVfProgram("vf_func", MakeEmptyBody(), {reg}, {}, {}), "arguments, got 0");
}

TEST(CCECodegenTest, HoistsDynamicVFLoopBoundAsUint16)
{
    // In a __simd_vf__ body a non-constant loop bound is hoisted into a const
    // uint16_t local so the bisheng VF compiler can treat the trip count as
    // loop-invariant (enabling unrolling / vectorization).
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto loop_var = MakeVar("i", scalar_type);
    auto limit = MakeVar("limit", scalar_type);
    auto loop_body = std::make_shared<const ir::ContinueStmt>(ir::Span::Unknown());
    auto for_loop = std::make_shared<const ir::ForStmt>(loop_var, MakeConstInt(0), limit, MakeConstInt(1),
                                                        std::vector<ir::IterArgPtr>{}, loop_body,
                                                        std::vector<ir::VarPtr>{}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeVfProgram("vf_loop", for_loop, {limit}, {limit}, {limit}),
                                                   npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_NE(generated.find("const uint16_t i_ub = (uint16_t)(limit)"), std::string::npos);
    EXPECT_NE(generated.find("for (uint16_t i = 0; i < i_ub; i += 1)"), std::string::npos);
}

TEST(CCECodegenTest, EmitsKernelTileValidShapeGetters)
{
    auto tile_type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 32}, ir::DataType::FP16, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    auto int64_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto tile = MakeVar("tile", tile_type);
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                      ir::Span::Unknown());
    auto valid_shape = [&](int axis) {
        return std::make_shared<const ir::Call>("block.tile_valid_shape", std::vector<ir::ExprPtr>{tile},
                                                std::vector<std::pair<std::string, std::any>>{{"axis", axis}},
                                                int64_type, ir::Span::Unknown());
    };
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{MakeVar("rows", int64_type)}, valid_shape(0),
                                                   ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{MakeVar("cols", int64_type)}, valid_shape(1),
                                                   ir::Span::Unknown()),
        },
        ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("(int64_t)(tile.tile.GetValidRow())"), std::string::npos);
    EXPECT_NE(generated.find("(int64_t)(tile.tile.GetValidCol())"), std::string::npos);
}

TEST(CCECodegenTest, ComputesTensorOffsetAndRejectsRankMismatch)
{
    auto tensor_type = std::make_shared<const ir::TensorType>(std::vector<int64_t>{2, 3, 4}, ir::DataType::FP16,
                                                              std::optional<ir::MemRefPtr>(std::nullopt));
    auto offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2), MakeConstInt(3)}, ir::Span::Unknown());
    auto short_offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)}, ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);

    auto tensor = MakeVar("tensor", tensor_type);
    EXPECT_EQ(codegen.ComputeTensorOffset(tensor, offsets),
              "(1 * (tensor.GetStride(0)) + 2 * (tensor.GetStride(1)) + 3 * (tensor.GetStride(2)))");
    EXPECT_THROW((void)codegen.ComputeTensorOffset(tensor, short_offsets), std::exception);
}

TEST(CCECodegenTest, ComputesNzTensorOffsetsFor2DAndHighDimensionalShapes)
{
    auto make_nz_tensor = [](const std::vector<int64_t>& shape, ir::DataType dtype = ir::DataType::FP16) {
        auto ptr = MakeVar("nz_base", std::make_shared<const ir::PtrType>(dtype));
        ir::TensorView view({}, ir::Layout::NZ, ptr);
        auto type = std::make_shared<const ir::TensorType>(shape, dtype, std::optional<ir::MemRefPtr>(std::nullopt),
                                                           std::optional<ir::TensorView>(view));
        return MakeVar("nz", type);
    };

    auto offsets_2d = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(16), MakeConstInt(32)}, ir::Span::Unknown());
    auto offsets_2d_fp4 = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(16), MakeConstInt(64)}, ir::Span::Unknown());
    auto offsets_4d = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2), MakeConstInt(16), MakeConstInt(32)},
        ir::Span::Unknown());
    auto offsets_4d_fp4 = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2), MakeConstInt(16), MakeConstInt(64)},
        ir::Span::Unknown());

    CCECodegen codegen(ir::SectionKind::Vector);

    const std::string rows = "((nz.GetShape(0) + 15) / 16 * 16)";
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({64, 64}), offsets_2d),
              "((32 / 16) * " + rows + " * 16 + 16 * 16 + 32 % 16)");
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({64, 64}, ir::DataType::FP8E4M3FN), offsets_2d),
              "((32 / 32) * " + rows + " * 32 + 16 * 32 + 32 % 32)");
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({64, 128}, ir::DataType::FP4E2M1), offsets_2d_fp4),
              "(((64 / 64) * " + rows + " * 64 + 16 * 64 + 64 % 64) / 2)");
    const std::string matrixRows = "((nz.GetShape(2) + 15) / 16 * 16)";
    const auto fp16Size = matrixRows + " * ((nz.GetShape(3) + 15) / 16 * 16)";
    const auto fp4Size = matrixRows + " * ((nz.GetShape(3) + 63) / 64 * 64)";
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({2, 3, 64, 64}), offsets_4d),
              "(1 * nz.GetShape(1) * " + fp16Size + " + 2 * " + fp16Size + " + (32 / 16) * " + matrixRows +
                  " * 16 + 16 * 16 + 32 % 16)");
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({2, 3, 64, 128}, ir::DataType::FP4E2M1), offsets_4d_fp4),
              "((1 * nz.GetShape(1) * " + fp4Size + " + 2 * " + fp4Size + " + (64 / 64) * " + matrixRows +
                  " * 64 + 16 * 64 + 64 % 64) / 2)");

    auto scalar_offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2), MakeConstInt(1), MakeConstInt(17)},
        ir::Span::Unknown());
    EXPECT_EQ(codegen.ComputeTensorOffset(make_nz_tensor({2, 3, 17, 19}), scalar_offsets),
              "(1 * nz.GetShape(1) * " + fp16Size + " + 2 * " + fp16Size + " + (17 / 16) * " + matrixRows +
                  " * 16 + 1 * 16 + 17 % 16)");
}

TEST(CCECodegenTest, AddsExpressionSpanToCodegenErrors)
{
    ir::Span call_span("kernel.py", 42, 7);
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto unknown_call = std::make_shared<const ir::Call>("unknown.codegen.op", std::vector<ir::ExprPtr>{}, scalar_type,
                                                         call_span);
    auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, unknown_call, call_span);

    CCECodegen codegen(ir::SectionKind::Vector);
    try {
        (void)codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);
        FAIL() << "Expected an unknown backend operation to fail code generation";
    } catch (const std::exception& error) {
        std::string message = error.what();
        EXPECT_NE(message.find("Unknown call 'unknown.codegen.op'"), std::string::npos);
        EXPECT_NE(message.find("kernel.py"), std::string::npos);
        EXPECT_NE(message.find("42"), std::string::npos);
    }
}

TEST(CCECodegenTest, GlobalSynchronizationPreservesCoreScope)
{
    for (const auto& [coreType, expected] : std::vector<std::pair<int, std::string>>{
             {0, "AscendC::SyncAll();"}, {1, "SYNCALL<SyncCoreType::AICOnly>();"}, {2, "AscendC::SyncAll<false>();"}}) {
        auto call = std::make_shared<const ir::Call>(
            "system.sync_all", std::vector<ir::ExprPtr>{},
            std::vector<std::pair<std::string, std::any>>{{"core_type", coreType}}, ir::Span::Unknown());
        auto body = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown());
        auto program = MakeProgram(body);
        for (auto arch : {npu::tile_fwk::NPUArch::DAV_3510, npu::tile_fwk::NPUArch::DAV_9201}) {
            for (auto target : {ir::SectionKind::Cube, ir::SectionKind::Vector}) {
                CCECodegen codegen(target);
                auto generated = codegen.GenerateSingle(program, arch);
                EXPECT_NE(generated.find(expected), std::string::npos);
                if (coreType == 1) {
                    EXPECT_EQ(generated.find("AscendC::SyncAll"), std::string::npos);
                } else {
                    EXPECT_EQ(generated.find("SYNCALL<"), std::string::npos);
                }
            }
        }
    }
}

TEST(CCECodegenTest, GeneratesStandaloneSimdVfFunctionWithRequestedQualifier)
{
    // PGO profiling emits one standalone SIMD function per candidate and picks the
    // qualifier from the requested emit type, without mutating the IR function.
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto value = MakeVar("value", scalar_type);
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{}, ir::Span::Unknown());
    auto function = std::make_shared<const ir::Function>("vf_only", std::vector<ir::VarPtr>{value},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown(),
                                                         ir::FunctionType::SIMD_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string calleeCode = codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510,
                                                                  ir::FunctionType::SIMD_CALLEE);
    EXPECT_NE(calleeCode.find("__simd_callee__ inline void vf_only(float value)"), std::string::npos);
    EXPECT_NE(calleeCode.find("#include <pypto_vf_support.h>"), std::string::npos);

    const std::string vfCode = codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510,
                                                              ir::FunctionType::SIMD_VF);
    EXPECT_NE(vfCode.find("__simd_vf__ inline void vf_only(float value)"), std::string::npos);
}

TEST(CCECodegenTest, GeneratesSimdVfFunctionForTileEmitTypes)
{
    auto tile_type = MakeTileTypePtr({16, 16}, ir::DataType::FP32, {16, 16});
    auto tile = MakeVar("tile", tile_type);
    auto scalar = MakeVar("value", std::make_shared<const ir::ScalarType>(ir::DataType::FP32));
    auto function = std::make_shared<const ir::Function>("tile_vf", std::vector<ir::VarPtr>{tile, scalar},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    for (auto emit_type : {ir::FunctionType::SIMD_TILE_VF, ir::FunctionType::SIMD_TILE_CALLEE}) {
        SCOPED_TRACE(static_cast<int>(emit_type));
        const std::string generated = codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510,
                                                                     emit_type);
        EXPECT_NE(generated.find("__aicore__ inline void tile_vf(__ubuf__ float* tile, float value)"),
                  std::string::npos);
        EXPECT_NE(generated.find("#include <pypto_vf_support.h>"), std::string::npos);
    }
}

TEST(CCECodegenTest, GeneratesSimdVfFunctionWithEveryParameterKind)
{
    auto scalar = MakeVar("flag", std::make_shared<const ir::ScalarType>(ir::DataType::INT32));
    auto ptr = MakeVar("addr", std::make_shared<const ir::PtrType>(ir::DataType::FP32));
    auto tile = MakeVar("tile", MakeTileTypePtr({8, 8}, ir::DataType::FP32, {-1, -1}));
    auto reg = MakeVar("reg", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto function = std::make_shared<const ir::Function>("vf_params", std::vector<ir::VarPtr>{scalar, ptr, tile, reg},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510,
                                                                 ir::FunctionType::SIMD_VF);
    EXPECT_NE(generated.find("__simd_vf__ inline void vf_params(int32_t flag, __gm__ float* addr, "
                             "__ubuf__ float* tile, uint32_t tile__valid_row, uint32_t tile__valid_col, "
                             "RtWrap<float>& reg)"),
              std::string::npos);

    // TensorType parameters are only accepted in the SIMT kernel path; a standalone SIMD VF rejects them.
    auto tensor = MakeTensorVar("input", {8, 8}, ir::DataType::FP16);
    auto tensor_function = std::make_shared<const ir::Function>("vf_tensor", std::vector<ir::VarPtr>{tensor},
                                                                std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                                ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdVFFunction(tensor_function, npu::tile_fwk::NPUArch::DAV_3510,
                                                      ir::FunctionType::SIMD_VF),
                 npu::tile_fwk::Error);
}

TEST(CCECodegenTest, RejectsInvalidInputsForSimdVfFunction)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    auto scalar = MakeVar("value", scalar_type);
    auto function = std::make_shared<const ir::Function>("vf_invalid", std::vector<ir::VarPtr>{scalar},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_THROW(
        (void)codegen.GenerateSimdVFFunction(nullptr, npu::tile_fwk::NPUArch::DAV_3510, ir::FunctionType::SIMD_VF),
        npu::tile_fwk::Error);
    EXPECT_THROW(
        (void)codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510, ir::FunctionType::OPAQUE),
        npu::tile_fwk::Error);
    for (auto arch : {npu::tile_fwk::NPUArch::DAV_UNKNOWN, npu::tile_fwk::NPUArch::DAV_2201}) {
        SCOPED_TRACE(static_cast<int>(arch));
        EXPECT_THROW((void)codegen.GenerateSimdVFFunction(function, arch, ir::FunctionType::SIMD_VF),
                     npu::tile_fwk::Error);
    }

    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar_type});
    auto tuple_param = MakeVar("tuple", tuple_type);
    auto tuple_function = std::make_shared<const ir::Function>("vf_tuple", std::vector<ir::VarPtr>{tuple_param},
                                                               std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                               ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdVFFunction(tuple_function, npu::tile_fwk::NPUArch::DAV_3510,
                                                      ir::FunctionType::SIMD_VF),
                 npu::tile_fwk::Error);

    // A VF parameter must be an ordinary pointer; pointer-to-array is not supported by bisheng.
    auto array_type = std::make_shared<const ir::ArrayType>(scalar_type, 4);
    auto array_ptr_param = MakeVar("array_ptr", std::make_shared<const ir::PtrType>(array_type));
    auto array_ptr_function = std::make_shared<const ir::Function>(
        "vf_array_ptr", std::vector<ir::VarPtr>{array_ptr_param}, std::vector<ir::TypePtr>{}, MakeEmptyBody(),
        ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdVFFunction(array_ptr_function, npu::tile_fwk::NPUArch::DAV_3510,
                                                      ir::FunctionType::SIMD_VF),
                 npu::tile_fwk::Error);

    // Aggregate references are not supported as SIMD VF parameters.
    auto struct_type = std::make_shared<const ir::StructType>(
        "VfParamStruct", std::vector<ir::StructField>{ir::StructField{"x", scalar_type}});
    auto struct_ptr_param = MakeVar("struct_ptr", std::make_shared<const ir::PtrType>(struct_type));
    auto struct_ptr_function = std::make_shared<const ir::Function>(
        "vf_struct_ptr", std::vector<ir::VarPtr>{struct_ptr_param}, std::vector<ir::TypePtr>{}, MakeEmptyBody(),
        ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdVFFunction(struct_ptr_function, npu::tile_fwk::NPUArch::DAV_3510,
                                                      ir::FunctionType::SIMD_VF),
                 npu::tile_fwk::Error);
}

TEST(CCECodegenTest, EmitsTargetGuardForStandaloneSimdVfFunction)
{
    auto scalar = MakeVar("value", std::make_shared<const ir::ScalarType>(ir::DataType::FP32));
    auto function = std::make_shared<const ir::Function>("vf_guard", std::vector<ir::VarPtr>{scalar},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_VF, false);
    CCECodegen cube_codegen(ir::SectionKind::Cube);
    EXPECT_NE(cube_codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510, ir::FunctionType::SIMD_VF)
                  .find("#if defined(__DAV_CUBE__)"),
              std::string::npos);
    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_NE(
        vector_codegen.GenerateSimdVFFunction(function, npu::tile_fwk::NPUArch::DAV_3510, ir::FunctionType::SIMD_VF)
            .find("#if defined(__DAV_VEC__)"),
        std::string::npos);
}

TEST(CCECodegenTest, GeneratesSimdTileFunctionForPlainTiles)
{
    auto static_tile = MakeVar("st", MakeTileTypePtr({16, 16}, ir::DataType::FP32, {16, 16}));
    auto dynamic_tile = MakeVar("dt", MakeTileTypePtr({16, 16}, ir::DataType::FP32, {-1, -1}));
    auto function = std::make_shared<const ir::Function>("tile_fn", std::vector<ir::VarPtr>{static_tile, dynamic_tile},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSimdTileFunction(function, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("__aicore__ inline void tile_fn(__ubuf__ float* st_ptr, __ubuf__ float* dt_ptr, "
                             "uint32_t dt__valid_row, uint32_t dt__valid_col)"),
              std::string::npos);
    EXPECT_NE(generated.find("using st_Type = Tile<TileType::Vec, float"), std::string::npos);
    EXPECT_NE(generated.find("st_Type st;"), std::string::npos);
    EXPECT_NE(generated.find("TASSIGN(st, (uint64_t)st_ptr);"), std::string::npos);
    EXPECT_NE(generated.find("dt_Type dt(16, 16);"), std::string::npos);
    EXPECT_NE(generated.find("dt.SetValidShape(dt__valid_row, dt__valid_col);"), std::string::npos);
}

TEST(CCECodegenTest, GeneratesSimdTileFunctionForMutexTiles)
{
    auto base_type = MakeTileTypePtr({8, 8}, ir::DataType::FP32, {-1, -1});
    auto mutex_type = std::make_shared<const ir::MutexTileType>(*base_type, 0);
    auto dst = MakeVar("dst", mutex_type);
    auto lhs = MakeVar("a", mutex_type);
    auto rhs = MakeVar("b", mutex_type);
    auto add = std::make_shared<const ir::Call>("block.add", std::vector<ir::ExprPtr>{dst, lhs, rhs}, ir::GetNoneType(),
                                                ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(std::vector<ir::StmtPtr>{std::make_shared<const ir::AssignStmt>(
                                                         std::vector<ir::VarPtr>{}, add, ir::Span::Unknown())},
                                                     ir::Span::Unknown());
    auto function = std::make_shared<const ir::Function>("mutex_fn", std::vector<ir::VarPtr>{dst, lhs, rhs},
                                                         std::vector<ir::TypePtr>{}, body, ir::Span::Unknown(),
                                                         ir::FunctionType::SIMD_TILE_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSimdTileFunction(function, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("using a_Type = SyncedTile<"), std::string::npos);
    EXPECT_NE(generated.find("a_Type a{a_Type::PtoTile(8, 8), {}};"), std::string::npos);
    EXPECT_NE(generated.find("TASSIGN(a.tile, (uint64_t)a_ptr);"), std::string::npos);
    EXPECT_NE(generated.find("a.tile.SetValidShape(a__valid_row, a__valid_col);"), std::string::npos);
    EXPECT_NE(generated.find("TADD(dst.tile, a.tile, b.tile);"), std::string::npos);
}

TEST(CCECodegenTest, GeneratesSimdTileFunctionWithScalarAndPtrParameters)
{
    auto tile = MakeVar("tile", MakeTileTypePtr({4, 4}, ir::DataType::FP32, {4, 4}));
    auto scalar = MakeVar("value", std::make_shared<const ir::ScalarType>(ir::DataType::INT32));
    auto ptr = MakeVar("addr", std::make_shared<const ir::PtrType>(ir::DataType::FP32));
    auto function = std::make_shared<const ir::Function>("mixed_fn", std::vector<ir::VarPtr>{tile, scalar, ptr},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);

    CCECodegen codegen(ir::SectionKind::Vector);
    const std::string generated = codegen.GenerateSimdTileFunction(function, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("__aicore__ inline void mixed_fn(__ubuf__ float* tile_ptr, int32_t value, "
                             "__gm__ float* addr)"),
              std::string::npos);
}

TEST(CCECodegenTest, RejectsInvalidInputsForSimdTileFunction)
{
    auto tile = MakeVar("tile", MakeTileTypePtr({8, 8}, ir::DataType::FP32, {8, 8}));
    auto function = std::make_shared<const ir::Function>("tile_invalid", std::vector<ir::VarPtr>{tile},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);
    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)codegen.GenerateSimdTileFunction(nullptr, npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);
    for (auto arch : {npu::tile_fwk::NPUArch::DAV_UNKNOWN, npu::tile_fwk::NPUArch::DAV_2201}) {
        SCOPED_TRACE(static_cast<int>(arch));
        EXPECT_THROW((void)codegen.GenerateSimdTileFunction(function, arch), npu::tile_fwk::Error);
    }

    auto rank1_tile = MakeVar("rank1", MakeTileTypePtr({16}, ir::DataType::FP32, {16}));
    auto rank1_function = std::make_shared<const ir::Function>(
        "tile_rank1", std::vector<ir::VarPtr>{rank1_tile}, std::vector<ir::TypePtr>{}, MakeEmptyBody(),
        ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdTileFunction(rank1_function, npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);

    auto dynamic_dim = MakeVar("dim", std::make_shared<const ir::ScalarType>(ir::DataType::INT64));
    auto memref = std::make_shared<const ir::MemRef>(ir::MemorySpace::Vec, MakeConstInt(0), 1024, 0);
    auto dynamic_shape_type = std::make_shared<const ir::TileType>(
        std::vector<ir::ExprPtr>{dynamic_dim, MakeConstInt(16)}, ir::DataType::FP32,
        std::optional<ir::MemRefPtr>(memref),
        std::optional<ir::TileView>(ir::TileView({MakeConstInt(-1), MakeConstInt(-1)})),
        std::optional<ir::HardwareInfo>(ir::HardwareInfo(ir::TileLayout::row_major)));
    auto dynamic_shape_function = std::make_shared<const ir::Function>(
        "tile_dynamic", std::vector<ir::VarPtr>{MakeVar("dyn", dynamic_shape_type)}, std::vector<ir::TypePtr>{},
        MakeEmptyBody(), ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdTileFunction(dynamic_shape_function, npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);

    auto tuple_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<const ir::ScalarType>(ir::DataType::FP32)});
    auto tuple_function = std::make_shared<const ir::Function>(
        "tile_tuple", std::vector<ir::VarPtr>{MakeVar("tuple", tuple_type)}, std::vector<ir::TypePtr>{},
        MakeEmptyBody(), ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);
    EXPECT_THROW((void)codegen.GenerateSimdTileFunction(tuple_function, npu::tile_fwk::NPUArch::DAV_3510),
                 npu::tile_fwk::Error);
}

TEST(CCECodegenTest, EmitsTargetGuardForStandaloneSimdTileFunction)
{
    auto tile = MakeVar("tile", MakeTileTypePtr({4, 4}, ir::DataType::FP32, {4, 4}));
    auto function = std::make_shared<const ir::Function>("tile_guard", std::vector<ir::VarPtr>{tile},
                                                         std::vector<ir::TypePtr>{}, MakeEmptyBody(),
                                                         ir::Span::Unknown(), ir::FunctionType::SIMD_TILE_VF, false);
    CCECodegen cube_codegen(ir::SectionKind::Cube);
    EXPECT_NE(cube_codegen.GenerateSimdTileFunction(function, npu::tile_fwk::NPUArch::DAV_3510)
                  .find("#if defined(__DAV_CUBE__)"),
              std::string::npos);
    CCECodegen vector_codegen(ir::SectionKind::Vector);
    EXPECT_NE(vector_codegen.GenerateSimdTileFunction(function, npu::tile_fwk::NPUArch::DAV_3510)
                  .find("#if defined(__DAV_VEC__)"),
              std::string::npos);
}

TEST(CCECodegenTest, DeclaresStoreSiblingForUnalignRegister)
{
    auto unalign_type = std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32);
    auto loop_var = MakeVar("i", std::make_shared<const ir::ScalarType>(ir::DataType::INT64));
    auto iter_arg = std::make_shared<const ir::IterArg>("acc", unalign_type, MakeConstInt(0), ir::Span::Unknown());
    auto return_var = MakeVar("acc_out", unalign_type);
    auto updated = MakeVar("acc_updated", unalign_type);
    auto update = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{updated}, MakeConstInt(7),
                                                         ir::Span::Unknown());
    auto loop_body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            update, std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{updated}, ir::Span::Unknown())},
        ir::Span::Unknown());
    auto for_loop = std::make_shared<const ir::ForStmt>(loop_var, MakeConstInt(0), MakeConstInt(2), MakeConstInt(1),
                                                        std::vector<ir::IterArgPtr>{iter_arg}, loop_body,
                                                        std::vector<ir::VarPtr>{return_var}, ir::Span::Unknown());
    CCECodegen codegen(ir::SectionKind::Vector);
    std::string generated = codegen.GenerateSingle(MakeProgram(for_loop), npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("UnalignReg acc"), std::string::npos);
    EXPECT_NE(generated.find("UnalignReg acc__st;"), std::string::npos);
}

TEST(CCECodegenTest, CppDeclarator)
{
    const auto scalar = std::make_shared<const ir::ScalarType>(ir::DataType::INT32);
    EXPECT_EQ(CppDeclarator(scalar, "x"), "int32_t x");

    const auto structType = std::make_shared<const ir::StructType>(
        "Point", std::vector<ir::StructField>{ir::StructField{"x", scalar}});
    EXPECT_EQ(CppDeclarator(structType, "point"), "Point point");

    const auto externalStruct = std::make_shared<const ir::StructType>("Channel", std::vector<ir::StructField>{},
                                                                       ir::Span::Unknown(), true);
    EXPECT_EQ(CppDeclarator(externalStruct, "ch"), "pypto::dist::Channel ch");
    const auto unknownExternal = std::make_shared<const ir::StructType>(
        "UnknownExternal", std::vector<ir::StructField>{}, ir::Span::Unknown(), true);
    EXPECT_THROW((void)CppDeclarator(unknownExternal, "u"), ir::ValueError);

    const auto row = std::make_shared<const ir::ArrayType>(scalar, 4);
    EXPECT_EQ(CppDeclarator(row, "v"), "int32_t v[4]");
    const auto matrix = std::make_shared<const ir::ArrayType>(row, 3);
    EXPECT_EQ(CppDeclarator(matrix, "m"), "int32_t m[3][4]");

    const auto floatScalar = std::make_shared<const ir::ScalarType>(ir::DataType::FP32);
    EXPECT_EQ(CppDeclarator(std::make_shared<const ir::PtrType>(floatScalar), "p"), "float *p");
    EXPECT_EQ(CppDeclarator(std::make_shared<const ir::PtrType>(row), "rows"), "int32_t (*rows)[4]");

    // A dtype with no C++ spelling, a non-positive array length, and a value type that is
    // not a scalar/struct/array/pointer cannot be declared.
    EXPECT_THROW((void)CppDeclarator(std::make_shared<const ir::ScalarType>(ir::DataType::FP4), "x"), ir::ValueError);
    EXPECT_THROW((void)CppDeclarator(std::make_shared<const ir::ArrayType>(scalar, 0), "x"), ir::ValueError);
    EXPECT_THROW((void)CppDeclarator(std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar}), "x"),
                 ir::ValueError);
}

TEST(CCECodegenTest, ExternalStructTypeMapping)
{
    const auto scalar = std::make_shared<const ir::ScalarType>(ir::DataType::INT32);
    const auto internal = std::make_shared<const ir::StructType>(
        "Point", std::vector<ir::StructField>{ir::StructField{"x", scalar}});
    const auto channel = std::make_shared<const ir::StructType>("Channel", std::vector<ir::StructField>{},
                                                                ir::Span::Unknown(), true);
    const auto unknown = std::make_shared<const ir::StructType>("UnknownExternal", std::vector<ir::StructField>{},
                                                                ir::Span::Unknown(), true);
    const auto channelPtr = std::make_shared<const ir::PtrType>(channel, ir::MemorySpace::Local);

    CCECodegen codegen(ir::SectionKind::Vector);
    EXPECT_EQ(codegen.GetGeneratedType(internal), "Point");
    EXPECT_EQ(codegen.GetGeneratedType(channel), "pypto::dist::Channel");
    EXPECT_EQ(codegen.GetGeneratedType(channelPtr), "pypto::dist::Channel*");
    EXPECT_EQ(codegen.MarkStructVolatile(channelPtr), "pypto::dist::Channel");
    EXPECT_THROW((void)codegen.GetGeneratedType(unknown), npu::tile_fwk::Error);
}

TEST(CCECodegenTest, EmitNewStructTypesExternalStruct)
{
    const auto scalar = std::make_shared<const ir::ScalarType>(ir::DataType::INT32);
    const auto internal = std::make_shared<const ir::StructType>(
        "Point", std::vector<ir::StructField>{ir::StructField{"x", scalar}});
    const auto channel = std::make_shared<const ir::StructType>("Channel", std::vector<ir::StructField>{},
                                                                ir::Span::Unknown(), true);
    auto kernel = std::make_shared<const ir::Function>("kernel", std::vector<ir::VarPtr>{}, std::vector<ir::TypePtr>{},
                                                       MakeEmptyBody(), ir::Span::Unknown(), ir::FunctionType::IN_CORE,
                                                       true);
    auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "test_program",
                                                 ir::Span::Unknown(), std::make_shared<ir::IRDebugInfo>());
    program->structTypes_["Point"] = internal;
    program->structTypes_["Channel"] = channel;
    CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_NE(generated.find("#include <pypto_distribute.h>"), std::string::npos);
    EXPECT_EQ(generated.find("struct Channel {"), std::string::npos);

    const auto unknown = std::make_shared<const ir::StructType>("UnknownExternal", std::vector<ir::StructField>{},
                                                                ir::Span::Unknown(), true);
    auto badProgram = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "test_program",
                                                    ir::Span::Unknown(), std::make_shared<ir::IRDebugInfo>());
    badProgram->structTypes_["UnknownExternal"] = unknown;
    CCECodegen badCodegen(ir::SectionKind::Vector);
    EXPECT_THROW((void)badCodegen.GenerateSingle(badProgram, npu::tile_fwk::NPUArch::DAV_3510), npu::tile_fwk::Error);
}

} // namespace codegen
} // namespace pypto
