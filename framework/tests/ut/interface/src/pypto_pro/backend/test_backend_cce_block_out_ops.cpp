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
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_cce.h"
#include "backend/common/backend.h"
#include "backend/common/backend_utils.h"
#include "codegen/cce/cce_codegen.h"
#include "core/ir_error.h"
#include "ir/debug_info.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/memref.h"
#include "ir/memory_space.h"
#include "ir/op_attr_types.h"
#include "ir/op_registry.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/stmt.h"
#include "ir/type.h"
#include "pypto_pro/codegen/cce/cce_golden.h"

namespace pypto {
namespace backend {

TEST(BackendCceBlockOutOpsTest, ArgumentDependentPipesKeepTheirCodegenRegistration)
{
    for (const auto* name :
         {"block.move", "block.insert", "block.store", "block.expands", "block.full", "block.fillpad"}) {
        const auto* info = BackendCCE::Instance().GetOpInfo(name);
        ASSERT_NE(info, nullptr) << name;
        EXPECT_FALSE(info->pipe.has_value()) << name;
        EXPECT_TRUE(static_cast<bool>(info->codegenFunc)) << name;
    }
}

namespace {

std::vector<ir::ExprPtr> MakeTileOperands(const ir::TypePtr& type)
{
    auto tile = std::dynamic_pointer_cast<const ir::TileType>(type);
    auto empty = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{}, ir::Span::Unknown());
    auto shape = std::make_shared<const ir::MakeTuple>(tile->shape_, ir::Span::Unknown());
    return {shape, empty, empty};
}

class TestableCCECodegen : public codegen::CCECodegen {
public:
    explicit TestableCCECodegen(ir::SectionKind target, npu::tile_fwk::NPUArch arch = npu::tile_fwk::NPUArch::DAV_3510,
                                bool debugLineInfo = false)
        : codegen::CCECodegen(target, debugLineInfo)
    {
        arch_ = arch;
    }
    std::string GetEmittedCode() { return emitter_.GetCode(); }
    void SetCurrentTargetVar(const std::string& var) { currentTargetVar_ = var; }
};

ir::ExprPtr MakeConstInt(int64_t value)
{
    return std::make_shared<const ir::ConstInt>(value, ir::DataType::INT64, ir::Span::Unknown());
}

ir::VarPtr MakeVar(const std::string& name, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::TypePtr MakeTileType(std::vector<int64_t> shape = {16, 16}, ir::DataType dtype = ir::DataType::FP16,
                         std::optional<ir::MemRefPtr> memref = std::nullopt,
                         std::optional<ir::HardwareInfo> hw = std::nullopt)
{
    return std::make_shared<const ir::MutexTileType>(ir::TileType(shape, dtype, memref, std::nullopt, hw), 0);
}

ir::TypePtr MakeConvTileType(const std::vector<int64_t>& shape, ir::Layout layout = ir::Layout::NC1HWC0,
                             ir::DataType dtype = ir::DataType::FP16)
{
    ir::HardwareInfo hw;
    hw.convLayout = static_cast<int>(layout);
    return std::make_shared<const ir::MutexTileType>(ir::TileType(shape, dtype, std::nullopt, std::nullopt, hw), 0);
}

ir::TypePtr MakeTensorType(std::vector<int64_t> shape = {32, 32}, ir::DataType dtype = ir::DataType::FP16)
{
    return std::make_shared<const ir::TensorType>(shape, dtype, std::nullopt);
}

ir::VarPtr MakeTensorVar(const std::string& name, const std::vector<int64_t>& shape, ir::DataType dtype,
                         ir::Layout layout = ir::Layout::ND)
{
    auto ptr = MakeVar(name + "_base", std::make_shared<const ir::PtrType>(dtype));
    ir::TensorView view({}, layout, ptr);
    auto tensor_type = std::make_shared<const ir::TensorType>(shape, dtype, std::optional<ir::MemRefPtr>(std::nullopt),
                                                              std::optional<ir::TensorView>(view));
    return MakeVar(name, tensor_type);
}

ir::TypePtr MakeScalarType(ir::DataType dtype = ir::DataType::INT32)
{
    return std::make_shared<const ir::ScalarType>(dtype);
}

ir::ExprPtr MakeOffsets(int64_t m, int64_t k)
{
    return std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(m), MakeConstInt(k)},
                                                 ir::Span::Unknown());
}

ir::ExprPtr MakeOffsets(const std::vector<int64_t>& values)
{
    std::vector<ir::ExprPtr> offsets;
    offsets.reserve(values.size());
    for (int64_t value : values) {
        offsets.push_back(MakeConstInt(value));
    }
    return std::make_shared<const ir::MakeTuple>(offsets, ir::Span::Unknown());
}

ir::CallPtr MakeCall(const std::string& name, std::vector<ir::ExprPtr> args)
{
    return std::make_shared<const ir::Call>(name, args, ir::Span::Unknown());
}

ir::CallPtr MakeCallWithKwargs(const std::string& name, std::vector<ir::ExprPtr> args,
                               std::vector<std::pair<std::string, std::any>> kwargs)
{
    return std::make_shared<const ir::Call>(name, args, kwargs, ir::Span::Unknown());
}

ir::MemRefPtr MakeMemRef(ir::MemorySpace space)
{
    return std::make_shared<const ir::MemRef>(space, MakeConstInt(0), 1024, ir::Span::Unknown());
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

std::string RunCodegen(const std::string& op_name, const ir::CallPtr& call)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto* info = BackendCCE::Instance().GetOpInfo(op_name);
    EXPECT_NE(info, nullptr);
    if (info != nullptr) {
        info->codegenFunc(call, codegen);
    }
    return codegen.GetEmittedCode();
}

std::string ReadCodegenGolden(const std::string& filename, std::initializer_list<ir::IRNodePtr> inputs)
{
    namespace fs = std::filesystem;
    const fs::path relative_path = fs::path("framework/tests/ut/interface/src/pypto_pro/backend") /
                                   "test_backend_cce_block_out_ops" / filename;
    fs::path path = fs::path(__FILE__).parent_path() / "test_backend_cce_block_out_ops" / filename;
    for (fs::path dir = fs::current_path(); !fs::exists(path) && dir != dir.root_path(); dir = dir.parent_path()) {
        path = dir / relative_path;
    }
    return codegen::CheckIrAndReadCce(path, inputs);
}

void AppendCodegenSection(std::string& generated, const std::string& name, const std::string& code)
{
    generated += "// " + name + "\n" + code;
}

std::pair<ir::ProgramPtr, std::string> RunSsbufCodegen(const std::string& op_name)
{
    auto scalar = MakeScalarType();
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar});
    // What makes this tuple a struct is the parser's side table, which codegen reads to resolve
    // the C++ type name. A hand-built program has to supply it the same way the parser does.
    auto debug_info = std::make_shared<ir::IRDebugInfo>();
    debug_info->RegisterTupleTypeInfo(tuple_type, {ir::TupleTypeKind::STRUCT, std::string("SsbufStruct"), {"value"}});
    auto struct_var = MakeVar("struct_var", tuple_type);
    auto create = std::make_shared<const ir::Call>("struct.create", std::vector<ir::ExprPtr>{MakeVar("value", scalar)},
                                                   std::vector<std::pair<std::string, std::any>>{
                                                       {"name", std::string("SsbufStruct")},
                                                       {"fields", std::vector<std::string>{"value"}},
                                                   },
                                                   tuple_type, ir::Span::Unknown());
    auto create_stmt = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{struct_var}, create,
                                                              ir::Span::Unknown());
    auto ssbuf = MakeCall(op_name, {struct_var, MakeConstInt(0)});
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            create_stmt, std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, ssbuf, ir::Span::Unknown())},
        ir::Span::Unknown());

    codegen::CCECodegen codegen(ir::SectionKind::Vector);
    const auto program = MakeProgram(body, {}, debug_info);
    return {program, codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510)};
}

// A `tile = block.make_mutex_tile()` statement, which is what declares *tile* in the generated code.
ir::StmtPtr MakeTileAssign(const ir::VarPtr& tile)
{
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile->GetType()),
                                                      tile->GetType(), ir::Span::Unknown());
    return std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile, ir::Span::Unknown());
}

// Full codegen over a kernel whose body is *stmts* and whose parameters are *params*.
std::pair<ir::ProgramPtr, std::string> GenerateKernel(const std::vector<ir::StmtPtr>& stmts,
                                                      const std::vector<ir::VarPtr>& params, ir::SectionKind section)
{
    auto body = std::make_shared<const ir::SeqStmts>(stmts, ir::Span::Unknown());
    codegen::CCECodegen codegen(section);
    const auto program = MakeProgram(body, params);
    return {program, codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510)};
}

// One MX scale load, run through full codegen: declare *tile*, then load it from tensor *scale*.
// An MX load emits no declaration of its own -- the prologue prescan records one GlobalTensor
// per (tensor, layout) and the load binds the one matching its own layout -- so the inferred
// layout is only observable over a whole function.
std::pair<ir::ProgramPtr, std::string> GenerateMxLoadKernel(const ir::VarPtr& scale, const ir::VarPtr& tile,
                                                            const std::vector<int64_t>& offsets,
                                                            std::vector<std::pair<std::string, std::any>> kwargs = {})
{
    auto load = MakeCallWithKwargs("block.load", {tile, scale, MakeOffsets(offsets)}, std::move(kwargs));
    return GenerateKernel({MakeTileAssign(tile), std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load,
                                                                                        ir::Span::Unknown())},
                          {scale}, ir::SectionKind::Cube);
}

#define EXPECT_CONTAINS(haystack, needle)                                                                          \
    do {                                                                                                           \
        const auto& haystack_value = (haystack);                                                                   \
        const auto needle_value = (needle);                                                                        \
        EXPECT_NE(haystack_value.find(needle_value), std::string::npos) << needle_value << "\n" << haystack_value; \
    } while (false)

#define EXPECT_NOT_CONTAINS(haystack, needle)                                                                      \
    do {                                                                                                           \
        const auto& haystack_value = (haystack);                                                                   \
        const auto needle_value = (needle);                                                                        \
        EXPECT_EQ(haystack_value.find(needle_value), std::string::npos) << needle_value << "\n" << haystack_value; \
    } while (false)

struct SimpleOpParam {
    std::string op_name;
    std::string cce_op;
    // Optional argument appended after the standard operands, for intrinsics
    // whose 3510 signature carries a trailing scratch tile that codegen fills by
    // reusing an existing operand (e.g. TREM/TREMS reuse the rhs/tile).
    std::string trailing_arg;
    // User-provided ctor so the two-argument entries stay legal under
    // -Werror=missing-field-initializers (aggregate init would warn for every
    // entry that leaves trailing_arg out).
    SimpleOpParam(std::string name, std::string op, std::string trailing = "")
        : op_name(std::move(name)), cce_op(std::move(op)), trailing_arg(std::move(trailing))
    {}
};

class BinaryOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(BinaryOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, lhs.tile, rhs.tile" + p.trailing_arg + ");");
}
INSTANTIATE_TEST_SUITE_P(
    BlockOutBinaryOps, BinaryOpTest,
    ::testing::Values(SimpleOpParam{"block.add", "TADD"}, SimpleOpParam{"block.sub", "TSUB"},
                      SimpleOpParam{"block.mul", "TMUL"}, SimpleOpParam{"block.div", "TDIV"},
                      SimpleOpParam{"block.rem", "TREM", ", rhs.tile"}, SimpleOpParam{"block.maximum", "TMAX"},
                      SimpleOpParam{"block.minimum", "TMIN"}, SimpleOpParam{"block.and", "TAND"},
                      SimpleOpParam{"block.or", "TOR"}, SimpleOpParam{"block.shl", "TSHL"},
                      SimpleOpParam{"block.shr", "TSHR"}, SimpleOpParam{"block.gatherb", "TGATHERB"},
                      SimpleOpParam{"block.scatter", "TSCATTER"}, SimpleOpParam{"block.gemv", "TGEMV"},
                      SimpleOpParam{"block.partadd", "TPARTADD"}, SimpleOpParam{"block.partmax", "TPARTMAX"},
                      SimpleOpParam{"block.partmin", "TPARTMIN"}, SimpleOpParam{"block.partmul", "TPARTMUL"}));

class UnaryOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(UnaryOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("src", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, src.tile);");
}
INSTANTIATE_TEST_SUITE_P(BlockOutUnaryOps, UnaryOpTest,
                         ::testing::Values(SimpleOpParam{"block.neg", "TNEG"}, SimpleOpParam{"block.exp", "TEXP"},
                                           SimpleOpParam{"block.sqrt", "TSQRT"}, SimpleOpParam{"block.rsqrt", "TRSQRT"},
                                           SimpleOpParam{"block.recip", "TRECIP"}, SimpleOpParam{"block.log", "TLOG"},
                                           SimpleOpParam{"block.abs", "TABS"}, SimpleOpParam{"block.relu", "TRELU"},
                                           SimpleOpParam{"block.not", "TNOT"}));

class ScalarOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(ScalarOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto scal = MakeScalarType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("scalar", scal)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, tile.tile, scalar" + p.trailing_arg + ");");
}
INSTANTIATE_TEST_SUITE_P(BlockOutScalarOps, ScalarOpTest,
                         ::testing::Values(SimpleOpParam{"block.adds", "TADDS"}, SimpleOpParam{"block.subs", "TSUBS"},
                                           SimpleOpParam{"block.muls", "TMULS"}, SimpleOpParam{"block.divs", "TDIVS"},
                                           SimpleOpParam{"block.rems", "TREMS", ", tile.tile"},
                                           SimpleOpParam{"block.ands", "TANDS"}, SimpleOpParam{"block.ors", "TORS"},
                                           SimpleOpParam{"block.shls", "TSHLS"}, SimpleOpParam{"block.shrs", "TSHRS"},
                                           SimpleOpParam{"block.maxs", "TMAXS"}, SimpleOpParam{"block.mins", "TMINS"},
                                           SimpleOpParam{"block.axpy", "TAXPY"}));

class RowReductionOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(RowReductionOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, tile.tile, tmp.tile);");
}
INSTANTIATE_TEST_SUITE_P(BlockOutRowReductionOps, RowReductionOpTest,
                         ::testing::Values(SimpleOpParam{"block.row_sum", "TROWSUM"},
                                           SimpleOpParam{"block.row_max", "TROWMAX"},
                                           SimpleOpParam{"block.row_min", "TROWMIN"},
                                           SimpleOpParam{"block.row_prod", "TROWPROD"}));

class ArgReductionOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(ArgReductionOpTest, ReusesSrcAsTmp)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("tile", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, tile.tile, tile.tile);");
}
INSTANTIATE_TEST_SUITE_P(BlockOutArgReductionOps, ArgReductionOpTest,
                         ::testing::Values(SimpleOpParam{"block.row_argmax", "TROWARGMAX"},
                                           SimpleOpParam{"block.row_argmin", "TROWARGMIN"},
                                           SimpleOpParam{"block.col_argmax", "TCOLARGMAX"},
                                           SimpleOpParam{"block.col_argmin", "TCOLARGMIN"}));

class RowColExpandOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(RowColExpandOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("red", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, tile.tile, red.tile);");
}
INSTANTIATE_TEST_SUITE_P(
    BlockOutExpandOps, RowColExpandOpTest,
    ::testing::Values(
        SimpleOpParam{"block.row_expand_add", "TROWEXPANDADD"}, SimpleOpParam{"block.row_expand_sub", "TROWEXPANDSUB"},
        SimpleOpParam{"block.row_expand_mul", "TROWEXPANDMUL"}, SimpleOpParam{"block.row_expand_div", "TROWEXPANDDIV"},
        SimpleOpParam{"block.row_expand_max", "TROWEXPANDMAX"}, SimpleOpParam{"block.row_expand_min", "TROWEXPANDMIN"},
        SimpleOpParam{"block.row_expand_expdif", "TROWEXPANDEXPDIF"},
        SimpleOpParam{"block.col_expand_add", "TCOLEXPANDADD"}, SimpleOpParam{"block.col_expand_sub", "TCOLEXPANDSUB"},
        SimpleOpParam{"block.col_expand_mul", "TCOLEXPANDMUL"}, SimpleOpParam{"block.col_expand_div", "TCOLEXPANDDIV"},
        SimpleOpParam{"block.col_expand_max", "TCOLEXPANDMAX"}, SimpleOpParam{"block.col_expand_min", "TCOLEXPANDMIN"},
        SimpleOpParam{"block.col_expand_expdif", "TCOLEXPANDEXPDIF"}));

class TernaryOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(TernaryOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("a", tile), MakeVar("b", tile), MakeVar("c", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, a.tile, b.tile, c.tile);");
}
INSTANTIATE_TEST_SUITE_P(BlockOutTernaryOps, TernaryOpTest,
                         ::testing::Values(SimpleOpParam{"block.xor", "TXOR"}, SimpleOpParam{"block.xors", "TXORS"},
                                           SimpleOpParam{"block.gemv_acc", "TGEMV_ACC"},
                                           SimpleOpParam{"block.gemv_bias", "TGEMV_BIAS"}));

class QuaternaryOpTest : public ::testing::TestWithParam<SimpleOpParam> {};
TEST_P(QuaternaryOpTest, EmitsCorrectCode)
{
    auto& p = GetParam();
    auto tile = MakeTileType();
    auto call = MakeCall(p.op_name, {MakeVar("dst", tile), MakeVar("a", tile), MakeVar("b", tile), MakeVar("c", tile),
                                     MakeVar("d", tile)});
    auto code = RunCodegen(p.op_name, call);
    EXPECT_CONTAINS(code, p.cce_op + "(dst.tile, a.tile, b.tile, c.tile, d.tile);");
}
INSTANTIATE_TEST_SUITE_P(BlockOutQuaternaryOps, QuaternaryOpTest,
                         ::testing::Values(SimpleOpParam{"block.sel", "TSEL"}, SimpleOpParam{"block.sels", "TSELS"}));

// maximum/minimum lower to TMAX/TMIN over UB tiles; the Vec memspace contract
// is enforced at deduce time (elementwise_ops.cpp).

TEST(BackendCCEBlockOutOps, Maximum_VecMemref_EmitsTmax)
{
    auto tile = MakeTileType({16, 16}, ir::DataType::FP16, std::make_optional(MakeMemRef(ir::MemorySpace::Vec)));
    auto call = MakeCall("block.maximum", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    EXPECT_CONTAINS(RunCodegen("block.maximum", call), "TMAX(dst.tile, lhs.tile, rhs.tile);");
}

TEST(BackendCCEBlockOutOps, ColMax)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.col_max", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.col_max", call), "TCOLMAX(dst.tile, tile.tile);");
}

TEST(BackendCCEBlockOutOps, ColMin)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.col_min", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.col_min", call), "TCOLMIN(dst.tile, tile.tile);");
}

TEST(BackendCCEBlockOutOps, ColProd)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.col_prod", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.col_prod", call), "TCOLPROD(dst.tile, tile.tile);");
}

TEST(BackendCCEBlockOutOps, ColSum)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.col_sum", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.col_sum", call), "TCOLSUM(dst.tile, tile.tile, tmp.tile, false);");
}

TEST(BackendCCEBlockOutOps, RowExpandUnary)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.row_expand", {MakeVar("dst", tile), MakeVar("src", tile)});
    EXPECT_CONTAINS(RunCodegen("block.row_expand", call), "TROWEXPAND(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, ColExpandUnary)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.col_expand", {MakeVar("dst", tile), MakeVar("src", tile)});
    EXPECT_CONTAINS(RunCodegen("block.col_expand", call), "TCOLEXPAND(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, ExpandBinop)
{
    auto tile = MakeTileType();
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"block.row_expand_binop", "TROWEXPANDADD"}, {"block.row_expand_binop", "TROWEXPANDSUB"},
        {"block.row_expand_binop", "TROWEXPANDMUL"}, {"block.row_expand_binop", "TROWEXPANDDIV"},
        {"block.row_expand_binop", "TROWEXPANDMAX"}, {"block.row_expand_binop", "TROWEXPANDMIN"},
        {"block.col_expand_binop", "TCOLEXPANDADD"}, {"block.col_expand_binop", "TCOLEXPANDSUB"},
        {"block.col_expand_binop", "TCOLEXPANDMUL"}, {"block.col_expand_binop", "TCOLEXPANDDIV"},
        {"block.col_expand_binop", "TCOLEXPANDMAX"}, {"block.col_expand_binop", "TCOLEXPANDMIN"},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        auto call = MakeCallWithKwargs(cases[i].first,
                                       {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("red", tile)},
                                       {{"op_type", static_cast<int>(i % 6)}});
        EXPECT_CONTAINS(RunCodegen(cases[i].first, call), cases[i].second + "(dst.tile, tile.tile, red.tile);");
    }
}

TEST(BackendCCEBlockOutOps, BinaryRelu)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.add_relu", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code = RunCodegen("block.add_relu", call);
    EXPECT_CONTAINS(code, "TADD(lhs.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code, "TRELU(dst.tile, lhs.tile);");

    auto call2 = MakeCall("block.sub_relu", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code2 = RunCodegen("block.sub_relu", call2);
    EXPECT_CONTAINS(code2, "TSUB(lhs.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code2, "TRELU(dst.tile, lhs.tile);");
}

TEST(BackendCCEBlockOutOps, BinaryReluCast)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.add_relu_cast",
                                   {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)}, {{"mode", 1}});
    auto code = RunCodegen("block.add_relu_cast", call);
    EXPECT_CONTAINS(code, "TADD(lhs.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code, "TRELU(lhs.tile, lhs.tile);");
    EXPECT_CONTAINS(code, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_RINT);");

    auto call2 = MakeCallWithKwargs("block.sub_relu_cast",
                                    {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)}, {{"mode", 2}});
    auto code2 = RunCodegen("block.sub_relu_cast", call2);
    EXPECT_CONTAINS(code2, "TSUB(lhs.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code2, "RoundMode::CAST_ROUND");

    // An explicit satmode extends the final TCVT to its 4-argument form.
    auto call3 = MakeCallWithKwargs("block.add_relu_cast",
                                    {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                    {{"mode", 1}, {"satmode", 1}});
    auto code3 = RunCodegen("block.add_relu_cast", call3);
    EXPECT_CONTAINS(code3, "TRELU(lhs.tile, lhs.tile);");
    EXPECT_CONTAINS(code3, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_RINT, SaturationMode::ON);");

    auto call4 = MakeCallWithKwargs("block.sub_relu_cast",
                                    {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                    {{"mode", 2}, {"satmode", 0}});
    auto code4 = RunCodegen("block.sub_relu_cast", call4);
    EXPECT_CONTAINS(code4, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_ROUND, SaturationMode::OFF);");

    // Without satmode the 3-argument TCVT keeps pto-isa's per-path default saturation.
    EXPECT_CONTAINS(code2, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_ROUND);");
}

TEST(BackendCCEBlockOutOps, MathAlgorithmTemplateArgs)
{
    auto tile = MakeTileType();

    // Every algorithm-selectable op keeps the plain form when "algo" is absent ...
    auto plainExp = MakeCall("block.exp", {MakeVar("dst", tile), MakeVar("src", tile)});
    EXPECT_CONTAINS(RunCodegen("block.exp", plainExp), "TEXP(dst.tile, src.tile);");
    auto plainDiv = MakeCall("block.div", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    EXPECT_CONTAINS(RunCodegen("block.div", plainDiv), "TDIV(dst.tile, lhs.tile, rhs.tile);");

    // ... and gains the pto-isa algorithm template argument when it is requested.
    struct UnaryAlgoCase {
        const char* op_name;
        const char* cce_op;
        const char* enum_name;
    };
    for (const auto& c :
         {UnaryAlgoCase{"block.exp", "TEXP", "ExpAlgorithm"}, UnaryAlgoCase{"block.log", "TLOG", "LogAlgorithm"},
          UnaryAlgoCase{"block.sqrt", "TSQRT", "SqrtAlgorithm"},
          UnaryAlgoCase{"block.rsqrt", "TRSQRT", "RsqrtAlgorithm"},
          UnaryAlgoCase{"block.recip", "TRECIP", "RecipAlgorithm"}}) {
        auto call = MakeCallWithKwargs(c.op_name, {MakeVar("dst", tile), MakeVar("src", tile)}, {{"algo", 1}});
        auto code = RunCodegen(c.op_name, call);
        SCOPED_TRACE(c.op_name);
        EXPECT_CONTAINS(code, std::string(c.cce_op) + "<" + c.enum_name + "::HIGH_PRECISION>(dst.tile, src.tile);");
    }

    auto div = MakeCallWithKwargs("block.div", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                  {{"algo", 0}});
    EXPECT_CONTAINS(RunCodegen("block.div", div), "TDIV<DivAlgorithm::DEFAULT>(dst.tile, lhs.tile, rhs.tile);");

    auto divs = MakeCallWithKwargs("block.divs",
                                   {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("scalar", MakeScalarType())},
                                   {{"algo", 1}});
    EXPECT_CONTAINS(RunCodegen("block.divs", divs),
                    "TDIVS<DivAlgorithm::HIGH_PRECISION>(dst.tile, tile.tile, scalar);");

    auto rowDiv = MakeCallWithKwargs(
        "block.row_expand_div", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("red", tile)}, {{"algo", 1}});
    EXPECT_CONTAINS(RunCodegen("block.row_expand_div", rowDiv),
                    "TROWEXPANDDIV<DivAlgorithm::HIGH_PRECISION>(dst.tile, tile.tile, red.tile);");

    auto colDiv = MakeCallWithKwargs(
        "block.col_expand_div", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("red", tile)}, {{"algo", 1}});
    EXPECT_CONTAINS(RunCodegen("block.col_expand_div", colDiv),
                    "TCOLEXPANDDIV<DivAlgorithm::HIGH_PRECISION>(dst.tile, tile.tile, red.tile);");

    auto badAlgo = MakeCallWithKwargs("block.exp", {MakeVar("dst", tile), MakeVar("src", tile)}, {{"algo", 2}});
    EXPECT_THROW(RunCodegen("block.exp", badAlgo), ir::ValueError);
}

TEST(BackendCCEBlockOutOps, BinaryCast)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.mul_cast", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                   {{"mode", 0}});
    auto code = RunCodegen("block.mul_cast", call);
    EXPECT_CONTAINS(code, "TMUL(lhs.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_NONE);");

    auto call2 = MakeCallWithKwargs("block.mul_cast",
                                    {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                    {{"mode", 0}, {"satmode", 1}});
    auto code2 = RunCodegen("block.mul_cast", call2);
    EXPECT_CONTAINS(code2, "TCVT(dst.tile, lhs.tile, RoundMode::CAST_NONE, SaturationMode::ON);");

    auto callBadSat = MakeCallWithKwargs("block.mul_cast",
                                         {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                         {{"mode", 0}, {"satmode", 2}});
    EXPECT_THROW(RunCodegen("block.mul_cast", callBadSat), ir::ValueError);
}

TEST(BackendCCEBlockOutOps, FusedOps)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.mul_add_dst", {MakeVar("out", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code = RunCodegen("block.mul_add_dst", call);
    EXPECT_CONTAINS(code, "TMULA(out.tile, lhs.tile, rhs.tile);");

    auto call2 = MakeCall("block.fused_mul_add", {MakeVar("out", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code2 = RunCodegen("block.fused_mul_add", call2);
    EXPECT_CONTAINS(code2, "TMADD(out.tile, lhs.tile, rhs.tile);");

    auto call3 = MakeCall("block.fused_mul_add_relu",
                          {MakeVar("out", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)});
    auto code3 = RunCodegen("block.fused_mul_add_relu", call3);
    EXPECT_CONTAINS(code3, "TMADD(out.tile, lhs.tile, rhs.tile);");
    EXPECT_CONTAINS(code3, "TRELU(out.tile, out.tile);");
}

TEST(BackendCCEBlockOutOps, Matmul)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.matmul", {MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile)});
    EXPECT_CONTAINS(RunCodegen("block.matmul", call), "TMATMUL(dst.tile, left.tile, right.tile);");

    auto callPhase = MakeCallWithKwargs(
        "block.matmul", {MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile)}, {{"phase", 1}});
    EXPECT_CONTAINS(RunCodegen("block.matmul", callPhase),
                    "TMATMUL<AccPhase::Partial>(dst.tile, left.tile, right.tile);");
}

TEST(BackendCCEBlockOutOps, MatmulAcc)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.matmul_acc",
                         {MakeVar("dst", tile), MakeVar("acc", tile), MakeVar("left", tile), MakeVar("right", tile)});
    EXPECT_CONTAINS(RunCodegen("block.matmul_acc", call), "TMATMUL_ACC(dst.tile, acc.tile, left.tile, right.tile);");

    auto callPhase = MakeCallWithKwargs(
        "block.matmul_acc", {MakeVar("dst", tile), MakeVar("acc", tile), MakeVar("left", tile), MakeVar("right", tile)},
        {{"phase", 2}});
    EXPECT_CONTAINS(RunCodegen("block.matmul_acc", callPhase),
                    "TMATMUL_ACC<AccPhase::Final>(dst.tile, acc.tile, left.tile, right.tile);");
}

TEST(BackendCCEBlockOutOps, MatmulBias)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.matmul",
                         {MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile), MakeVar("bias", tile)});
    EXPECT_CONTAINS(RunCodegen("block.matmul", call), "TMATMUL_BIAS(dst.tile, left.tile, right.tile, bias.tile);");

    auto callPartial = MakeCallWithKwargs(
        "block.matmul", {MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile), MakeVar("bias", tile)},
        {{"phase", 1}});
    EXPECT_CONTAINS(RunCodegen("block.matmul", callPartial),
                    "TMATMUL_BIAS<AccPhase::Partial>(dst.tile, left.tile, right.tile, bias.tile);");

    auto callFinal = MakeCallWithKwargs(
        "block.matmul", {MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile), MakeVar("bias", tile)},
        {{"phase", 2}});
    EXPECT_CONTAINS(RunCodegen("block.matmul", callFinal),
                    "TMATMUL_BIAS<AccPhase::Final>(dst.tile, left.tile, right.tile, bias.tile);");
}

class KirinMatmulTest : public testing::Test {
protected:
    using Arch = npu::tile_fwk::NPUArch;
    using Space = ir::MemorySpace;
    using Dtype = ir::DataType;

    static ir::VarPtr Tile(const std::string& name, Space space, Dtype dtype, int64_t addr = 0)
    {
        const bool vector = space == Space::Bias || space == Space::Scaling;
        ir::HardwareInfo hw;
        if (!vector) {
            const bool right = space == Space::Right;
            hw.blayout = right ? ir::TileLayout::row_major : ir::TileLayout::col_major;
            hw.slayout = right ? ir::TileLayout::col_major : ir::TileLayout::row_major;
            hw.fractal = dtype == Dtype::INT32 || space == Space::Acc ? 1024 : 512;
        }
        auto memory = std::make_shared<const ir::MemRef>(space, MakeConstInt(addr), vector ? 512 : 16384);
        return MakeVar(name, MakeTileType({vector ? 1 : 64, 64}, dtype, memory, hw));
    }

    static ir::CallPtr Call(const std::string& op, const std::vector<ir::ExprPtr>& args,
                            ir::AccPhase phase = ir::AccPhase::Final, Arch arch = Arch::DAV_5101)
    {
        return ir::OpRegistry::GetInstance().Create(op, args, {{"phase", static_cast<int>(phase)}}, ir::Span::Unknown(),
                                                    arch);
    }

    static std::string Emit(const ir::CallPtr& op, Arch arch = Arch::DAV_5101)
    {
        TestableCCECodegen codegen(ir::SectionKind::Cube, arch);
        auto info = BackendCCE::Instance().GetOpInfo(op->name_);
        EXPECT_NE(info, nullptr);
        if (info) {
            EXPECT_EQ(info->pipe, ir::PipeType::M);
            info->codegenFunc(op, codegen);
        }
        return codegen.GetEmittedCode();
    }

    ir::VarPtr dst = Tile("dst", Space::Mat, Dtype::FP16);
    ir::VarPtr acc = Tile("acc", Space::Mat, Dtype::INT32, 0x4000);
    ir::VarPtr lhs = Tile("lhs", Space::Mat, Dtype::FP16, 0x8000);
    ir::VarPtr rhs = Tile("rhs", Space::Right, Dtype::FP16);
    ir::VarPtr bias = Tile("bias", Space::Bias, Dtype::FP16);
    ir::VarPtr scale = Tile("scale", Space::Scaling, Dtype::INT64);
};

TEST_F(KirinMatmulTest, DistinguishesBiasAndScaling)
{
    const auto int8Lhs = Tile("lhs", Space::Mat, Dtype::INT8, 0x8000);
    const auto int8Rhs = Tile("rhs", Space::Right, Dtype::INT8);
    const auto left = Tile("left", Space::Left, Dtype::FP16);
    for (auto arch : npu::tile_fwk::kCubeEpilogueArchs) {
        SCOPED_TRACE(npu::tile_fwk::NPUArchToString(arch));
        ASSERT_TRUE(npu::tile_fwk::SupportsCubeEpilogue(arch));
        const auto with_bias = Call("block.matmul", {dst, lhs, rhs, bias}, ir::AccPhase::Final, arch);
        const auto scaled = Call("block.matmul", {dst, int8Lhs, int8Rhs, scale}, ir::AccPhase::Final, arch);
        const auto both = Call("block.matmul", {dst, int8Lhs, int8Rhs, bias, scale}, ir::AccPhase::Final, arch);
        const auto inplace = Call("block.matmul_acc", {dst, dst, int8Lhs, int8Rhs, scale}, ir::AccPhase::Final, arch);
        std::string generated;
        AppendCodegenSection(generated, "bias", Emit(with_bias, arch));
        AppendCodegenSection(generated, "scale", Emit(scaled, arch));
        AppendCodegenSection(generated, "bias and scale", Emit(both, arch));
        AppendCodegenSection(generated, "in-place scale", Emit(inplace, arch));
        EXPECT_EQ(generated, ReadCodegenGolden("kirin_matmul_scale.pypto.cce", {with_bias, scaled, both, inplace}));
        EXPECT_THROW(Call("block.matmul", {dst, left, rhs}, ir::AccPhase::Final, arch), npu::tile_fwk::Error);
    }
}

TEST_F(KirinMatmulTest, Int32AccumulatorPhases)
{
    auto addend = Tile("addend", Space::Bias, Dtype::INT32);
    const auto with_bias = Call("block.matmul", {acc, lhs, rhs, addend});
    const auto first = Call("block.matmul", {acc, lhs, rhs, addend}, ir::AccPhase::Partial);
    const auto init = Call("block.matmul", {acc, lhs, rhs});
    const auto partial = Call("block.matmul", {acc, lhs, rhs}, ir::AccPhase::Partial);
    const auto output = Call("block.matmul_acc", {dst, acc, lhs, rhs});
    const auto partial_code = Emit(partial);
    EXPECT_EQ(partial_code, Emit(Call("block.matmul_acc", {acc, acc, lhs, rhs}, ir::AccPhase::Partial)));
    std::string generated;
    AppendCodegenSection(generated, "bias", Emit(with_bias));
    AppendCodegenSection(generated, "bias on first slice", Emit(first));
    AppendCodegenSection(generated, "initial write", Emit(init));
    AppendCodegenSection(generated, "partial sum", partial_code);
    AppendCodegenSection(generated, "scalar output", Emit(output));
    EXPECT_EQ(generated, ReadCodegenGolden("kirin_matmul_int32.pypto.cce", {with_bias, first, init, partial, output}));
}

TEST_F(KirinMatmulTest, AccFromHelperIsScopedToOneKernel)
{
    codegen::CCECodegen codegen(ir::SectionKind::Cube);
    auto make_program = [](const ir::CallPtr& call) {
        std::vector<ir::StmtPtr> stmts;
        for (const auto& arg : call->args_) {
            stmts.push_back(MakeTileAssign(ir::As<ir::Var>(arg)));
        }
        stmts.push_back(std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown()));
        return MakeProgram(std::make_shared<const ir::SeqStmts>(stmts, ir::Span::Unknown()));
    };
    auto out = Tile("out", Space::Mat, Dtype::INT8);
    const auto converted = make_program(Call("block.matmul_acc", {out, acc, lhs, rhs, scale}));
    EXPECT_EQ(codegen.GenerateSingle(converted, Arch::DAV_5101),
              ReadCodegenGolden("kirin_matmul_acc_from.pypto.cce", {converted}));
    const auto plain = make_program(Call("block.matmul", {dst, lhs, rhs}));
    EXPECT_EQ(codegen.GenerateSingle(plain, Arch::DAV_5101),
              ReadCodegenGolden("kirin_matmul_plain.pypto.cce", {plain}));
}

TEST_F(KirinMatmulTest, RejectsInvalidPhaseBeforeNarrowing)
{
    // The last value would become Partial if narrowed to int before validation.
    for (int64_t phase : {-1LL, 99LL, 0x100000001LL}) {
        SCOPED_TRACE(phase);
        const std::vector<std::pair<std::string, std::any>> kwargs{{"phase", phase}};
        auto& registry = ir::OpRegistry::GetInstance();
        EXPECT_THROW(static_cast<void>(
                         registry.Create("block.matmul", {acc, lhs, rhs}, kwargs, ir::Span::Unknown(), Arch::DAV_5101)),
                     npu::tile_fwk::Error);
        EXPECT_THROW(static_cast<void>(registry.Create("block.matmul_acc", {acc, acc, lhs, rhs}, kwargs,
                                                       ir::Span::Unknown(), Arch::DAV_5101)),
                     npu::tile_fwk::Error);
    }
}

TEST_F(KirinMatmulTest, DefaultPhaseSelectsConfigOverload)
{
    auto& registry = ir::OpRegistry::GetInstance();
    const auto init = registry.Create("block.matmul", {acc, lhs, rhs}, ir::Span::Unknown(), Arch::DAV_5101);
    const auto update = registry.Create("block.matmul_acc", {acc, acc, lhs, rhs}, ir::Span::Unknown(), Arch::DAV_5101);
    std::string generated;
    AppendCodegenSection(generated, "init", Emit(init));
    AppendCodegenSection(generated, "acc", Emit(update));
    EXPECT_EQ(generated, ReadCodegenGolden("kirin_matmul_default_phase.pypto.cce", {init, update}));
    EXPECT_EQ(Emit(init), Emit(Call("block.matmul", {acc, lhs, rhs}, ir::AccPhase::Unspecified)));
    EXPECT_EQ(Emit(update), Emit(Call("block.matmul_acc", {acc, acc, lhs, rhs}, ir::AccPhase::Unspecified)));
}

TEST_F(KirinMatmulTest, ConfigNamesDoNotHideOperands)
{
    auto out = Tile("out", Space::Mat, Dtype::INT8);
    auto quant = Tile("matmul_cfg_0", Space::Scaling, Dtype::INT64);
    auto source = Tile("acc_from_cfg_0", Space::Mat, Dtype::INT32, 0x4000);
    auto scale1 = Tile("acc_from_macro_cfg_1", Space::Scaling, Dtype::INT64);
    auto helper = Tile("PtoMatmulConfigValue", Space::Mat, Dtype::INT32, 0x4000);
    const auto scaled = Call("block.matmul", {out, lhs, rhs, quant});
    const auto conflicts = Call("block.matmul_acc", {out, source, lhs, rhs, scale1});
    const auto from_helper = Call("block.matmul_acc", {dst, helper, lhs, rhs});
    std::string generated;
    AppendCodegenSection(generated, "scale", Emit(scaled));
    AppendCodegenSection(generated, "two conflicts", Emit(conflicts));
    AppendCodegenSection(generated, "helper", Emit(from_helper));
    EXPECT_EQ(generated, ReadCodegenGolden("kirin_matmul_names.pypto.cce", {scaled, conflicts, from_helper}));
}

TEST_F(KirinMatmulTest, IndexedTileUsesConcreteTypeAndPreservesCursor)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube, Arch::DAV_5101);
    codegen.RegisterVar(lhs, "tiles[matmul_cfg_0 % 2]");
    const auto call = Call("block.matmul_acc", {acc, acc, lhs, rhs}, ir::AccPhase::Partial);
    const auto* info = BackendCCE::Instance().GetOpInfo(call->name_);
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    EXPECT_EQ(codegen.GetEmittedCode(), ReadCodegenGolden("kirin_matmul_indexed.pypto.cce", {call}));
}

TEST_F(KirinMatmulTest, RejectsInvalidOptionalOperands)
{
    EXPECT_THROW(Call("block.matmul", {dst, lhs}), npu::tile_fwk::Error);
    EXPECT_THROW(Call("block.matmul", {dst, lhs, rhs, lhs}), npu::tile_fwk::Error);
    EXPECT_THROW(Call("block.matmul", {dst, lhs, rhs, scale, bias}), npu::tile_fwk::Error);
    EXPECT_THROW(Call("block.matmul", {dst, lhs, rhs, scale, scale}), npu::tile_fwk::Error);
    EXPECT_THROW(Call("block.matmul", {dst, lhs, rhs, bias, bias}), npu::tile_fwk::Error);
    EXPECT_THROW(Call("block.matmul", {dst, lhs, rhs, bias, scale, scale}), npu::tile_fwk::Error);
}

TEST_F(KirinMatmulTest, RejectsInvalidQuantOperands)
{
    EXPECT_THROW(Call("block.matmul_acc", {dst, dst, lhs, rhs, bias}), npu::tile_fwk::Error);
    auto addend = Tile("addend", Space::Bias, Dtype::INT32);
    // The IR accepts these operand spaces. Only target-specific lowering rejects the combination.
    const auto plain = Call("block.matmul", {acc, lhs, rhs, scale});
    const auto biased = Call("block.matmul", {acc, lhs, rhs, addend, scale});
    const auto update = Call("block.matmul_acc", {acc, acc, lhs, rhs, scale});
    EXPECT_THROW(Emit(plain), npu::tile_fwk::Error);
    EXPECT_THROW(Emit(biased), npu::tile_fwk::Error);
    EXPECT_THROW(Emit(update), npu::tile_fwk::Error);
}

TEST_F(KirinMatmulTest, OtherTargetsKeepBiasAndRejectScaling)
{
    auto out = Tile("out", Space::Acc, Dtype::FP32);
    auto left = Tile("left", Space::Left, Dtype::FP16);
    auto addend = Tile("addend", Space::Bias, Dtype::FP32);
    auto sum = Tile("sum", Space::Acc, Dtype::INT32);
    auto int8_lhs = Tile("int8_lhs", Space::Left, Dtype::INT8);
    auto int8_rhs = Tile("int8_rhs", Space::Right, Dtype::INT8);
    // Keep the lowering guard covered even for calls built for another target.
    const auto scaled = Call("block.matmul", {dst, lhs, rhs, scale});
    const auto update = Call("block.matmul_acc", {dst, acc, lhs, rhs, scale});
    const auto biased = Call("block.matmul", {dst, lhs, rhs, bias, scale});
    for (auto arch : {Arch::DAV_3510, Arch::DAV_9201}) {
        auto create = [arch](const std::string& name, const std::vector<ir::ExprPtr>& args) {
            return ir::OpRegistry::GetInstance().Create(name, args, {{"phase", static_cast<int>(ir::AccPhase::Final)}},
                                                        ir::Span::Unknown(), arch);
        };
        EXPECT_THROW(create("block.matmul", {out, left, rhs, scale}), npu::tile_fwk::Error);
        EXPECT_THROW(create("block.matmul", {out, left, rhs, addend, scale}), npu::tile_fwk::Error);
        EXPECT_THROW(create("block.matmul_acc", {out, out, left, rhs, scale}), npu::tile_fwk::Error);
        EXPECT_THROW(create("block.matmul_acc", {out, acc, left, rhs}), npu::tile_fwk::Error);
        const auto with_bias = create("block.matmul", {out, left, rhs, addend});
        const auto accumulate = create("block.matmul_acc", {out, out, left, rhs});
        const auto init_int32 = create("block.matmul", {sum, int8_lhs, int8_rhs});
        const auto acc_int32 = create("block.matmul_acc", {sum, sum, int8_lhs, int8_rhs});
        std::string generated;
        AppendCodegenSection(generated, "bias", Emit(with_bias, arch));
        AppendCodegenSection(generated, "acc", Emit(accumulate, arch));
        AppendCodegenSection(generated, "int32 init", Emit(init_int32, arch));
        AppendCodegenSection(generated, "int32 acc", Emit(acc_int32, arch));
        EXPECT_EQ(generated,
                  ReadCodegenGolden("kirin_matmul_legacy.pypto.cce", {with_bias, accumulate, init_int32, acc_int32}));
        EXPECT_THROW(Emit(scaled, arch), npu::tile_fwk::Error);
        EXPECT_THROW(Emit(update, arch), npu::tile_fwk::Error);
        EXPECT_THROW(Emit(biased, arch), npu::tile_fwk::Error);
    }
}

TEST(BackendCCEBlockOutOps, MatmulMx)
{
    auto tile = MakeTileType();
    auto args = std::vector<ir::ExprPtr>{MakeVar("dst", tile), MakeVar("left", tile), MakeVar("right", tile),
                                         MakeVar("scale_a", tile), MakeVar("scale_b", tile)};
    EXPECT_CONTAINS(RunCodegen("block.matmul_mx", MakeCall("block.matmul_mx", args)),
                    "TMATMUL_MX_IMPL(dst.tile, left.tile, scale_a.tile, right.tile, scale_b.tile);");

    auto call_phase = MakeCallWithKwargs("block.matmul_mx", args, {{"phase", 2}});
    EXPECT_CONTAINS(RunCodegen("block.matmul_mx", call_phase),
                    "TMATMUL_MX_IMPL<AccPhase::Final>(dst.tile, left.tile, scale_a.tile, right.tile, scale_b.tile);");

    args.emplace_back(MakeVar("bias", tile));
    EXPECT_CONTAINS(RunCodegen("block.matmul_mx", MakeCall("block.matmul_mx", args)),
                    "TMATMUL_MX_IMPL(dst.tile, left.tile, scale_a.tile, right.tile, scale_b.tile, bias.tile);");
}

TEST(BackendCCEBlockOutOps, MatmulMxAcc)
{
    auto tile = MakeTileType();
    auto args = std::vector<ir::ExprPtr>{MakeVar("dst", tile),   MakeVar("acc", tile),     MakeVar("left", tile),
                                         MakeVar("right", tile), MakeVar("scale_a", tile), MakeVar("scale_b", tile)};
    EXPECT_CONTAINS(RunCodegen("block.matmul_mx_acc", MakeCall("block.matmul_mx_acc", args)),
                    "TMATMUL_MX_IMPL(dst.tile, acc.tile, left.tile, scale_a.tile, right.tile, scale_b.tile);");

    auto call_phase = MakeCallWithKwargs("block.matmul_mx_acc", args, {{"phase", 1}});
    EXPECT_CONTAINS(
        RunCodegen("block.matmul_mx_acc", call_phase),
        "TMATMUL_MX_IMPL<AccPhase::Partial>(dst.tile, acc.tile, left.tile, scale_a.tile, right.tile, scale_b.tile);");
}

TEST(BackendCCEBlockOutOps, Cast)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.cast", {MakeVar("dst", tile), MakeVar("src", tile)}, {{"mode", 3}});
    EXPECT_EQ(RunCodegen("block.cast", call), ReadCodegenGolden("cast_default.pypto.cce", {call}));

    auto callSatOff = MakeCallWithKwargs("block.cast", {MakeVar("dst", tile), MakeVar("src", tile)},
                                         {{"mode", 3}, {"satmode", 0}});
    EXPECT_EQ(RunCodegen("block.cast", callSatOff), ReadCodegenGolden("cast_sat_off.pypto.cce", {callSatOff}));

    auto callSatOn = MakeCallWithKwargs("block.cast", {MakeVar("dst", tile), MakeVar("src", tile)},
                                        {{"mode", 3}, {"satmode", 1}});
    EXPECT_EQ(RunCodegen("block.cast", callSatOn), ReadCodegenGolden("cast_sat_on.pypto.cce", {callSatOn}));

    auto callBadSat = MakeCallWithKwargs("block.cast", {MakeVar("dst", tile), MakeVar("src", tile)},
                                         {{"mode", 3}, {"satmode", 2}});
    EXPECT_THROW(RunCodegen("block.cast", callBadSat), ir::ValueError);
}

TEST(BackendCCEBlockOutOps, Cmp)
{
    auto tile = MakeTileType();
    for (int i = 0; i <= 5; ++i) {
        auto call = MakeCallWithKwargs("block.cmp", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                       {{"cmp_mode", i}});
        auto code = RunCodegen("block.cmp", call);
        EXPECT_CONTAINS(code, "TCMP(dst.tile, lhs.tile, rhs.tile, ");
    }
    auto call0 = MakeCallWithKwargs("block.cmp", {MakeVar("dst", tile), MakeVar("lhs", tile), MakeVar("rhs", tile)},
                                    {{"cmp_mode", 0}});
    EXPECT_CONTAINS(RunCodegen("block.cmp", call0), "TCMP(dst.tile, lhs.tile, rhs.tile, CmpMode::EQ);");
}

TEST(BackendCCEBlockOutOps, Cmps)
{
    auto tile = MakeTileType();
    auto scal = MakeScalarType();
    auto call = MakeCallWithKwargs("block.cmps", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("scalar", scal)},
                                   {{"cmp_mode", 4}});
    EXPECT_CONTAINS(RunCodegen("block.cmps", call), "TCMPS(dst.tile, tile.tile, scalar, CmpMode::GT);");
}

TEST(BackendCCEBlockOutOps, Expands)
{
    auto fp_tile = MakeTileType({16, 16}, ir::DataType::FP16);
    auto int_scal = MakeScalarType(ir::DataType::INT32);
    auto call = MakeCall("block.expands", {MakeVar("dst", fp_tile), MakeVar("scalar", int_scal)});
    auto code = RunCodegen("block.expands", call);
    EXPECT_CONTAINS(code, "TEXPANDS(dst.tile, (float)((int64_t)(scalar)));");

    auto fp_scal = MakeScalarType(ir::DataType::FP16);
    auto call2 = MakeCall("block.expands", {MakeVar("dst", fp_tile), MakeVar("scalar", fp_scal)});
    auto code2 = RunCodegen("block.expands", call2);
    EXPECT_CONTAINS(code2, "TEXPANDS(dst.tile, scalar);");
    EXPECT_NOT_CONTAINS(code2, "(float)");
}

TEST(BackendCCEBlockOutOps, Full)
{
    auto fp_tile = MakeTileType({16, 16}, ir::DataType::FP16);
    auto fp_scal = MakeScalarType(ir::DataType::FP32);
    auto call = MakeCall("block.full", {MakeVar("dst", fp_tile), MakeVar("scalar", fp_scal)});
    EXPECT_CONTAINS(RunCodegen("block.full", call), "TEXPANDS(dst.tile, scalar);");
}

TEST(BackendCCEBlockOutOps, FillIndex)
{
    auto tile = MakeTileType({16, 16}, ir::DataType::INT32);
    auto call = MakeCall("block.fill_index", {MakeVar("dst", tile), MakeConstInt(0)});
    EXPECT_CONTAINS(RunCodegen("block.fill_index", call), "TCI<");

    auto tile16 = MakeTileType({16, 16}, ir::DataType::INT16);
    auto call16 = MakeCall("block.fill_index", {MakeVar("dst", tile16), MakeConstInt(0)});
    EXPECT_CONTAINS(RunCodegen("block.fill_index", call16), "int16_t");

    auto tile32 = MakeTileType({16, 16}, ir::DataType::UINT32);
    auto call32 = MakeCall("block.fill_index", {MakeVar("dst", tile32), MakeConstInt(0)});
    EXPECT_CONTAINS(RunCodegen("block.fill_index", call32), "uint32_t");

    auto tile16u = MakeTileType({16, 16}, ir::DataType::UINT16);
    auto call16u = MakeCall("block.fill_index", {MakeVar("dst", tile16u), MakeConstInt(0)});
    EXPECT_CONTAINS(RunCodegen("block.fill_index", call16u), "uint16_t");
}

TEST(BackendCCEBlockOutOps, Reshape)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.reshape", {MakeVar("dst", tile), MakeVar("src", tile), MakeConstInt(16)});
    EXPECT_CONTAINS(RunCodegen("block.reshape", call), "TRESHAPE(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, Transpose)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.transpose", {MakeVar("dst", tile), MakeVar("src", tile)});
    EXPECT_CONTAINS(RunCodegen("block.transpose", call), "TTRANS(dst.tile, src.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, Insert)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.insert",
                         {MakeVar("dst", tile), MakeVar("src", tile), MakeConstInt(0), MakeConstInt(0)});
    EXPECT_CONTAINS(RunCodegen("block.insert", call),
                    "TINSERT<decltype(dst.tile), decltype(src.tile)>(dst.tile, src.tile, 0, 0);");
}

TEST(BackendCCEBlockOutOps, InsertWithScalarQuantAndRelu)
{
    auto dst = MakeTileType({32, 32}, ir::DataType::INT8);
    auto src = MakeTileType({16, 16}, ir::DataType::FP32);
    auto call = MakeCallWithKwargs(
        "block.insert", {MakeVar("dst", dst), MakeVar("src", src), MakeConstInt(0), MakeConstInt(16), MakeConstInt(99)},
        {{"relu_pre_mode", 0}, {"phase", static_cast<int>(ir::STPhase::Final)}});
    auto code = RunCodegen("block.insert", call);
    EXPECT_CONTAINS(code, "TINSERT<");
    EXPECT_CONTAINS(code, "STPhase::Final");
    EXPECT_CONTAINS(code, "ReluPreMode::NormalRelu");
    EXPECT_CONTAINS(code, "static_cast<uint64_t>(99)");
    EXPECT_CONTAINS(code, ", 0, 16);");
}

TEST(BackendCCEBlockOutOps, InsertWithScalingTile)
{
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto dst = MakeTileType({32, 32}, ir::DataType::INT8);
    auto src = MakeTileType({16, 16}, ir::DataType::FP32);
    auto scale = MakeTileType({1, 16}, ir::DataType::INT64, scaling_memref);
    auto call = MakeCall("block.insert", {MakeVar("dst", dst), MakeVar("src", src), MakeConstInt(0), MakeConstInt(16),
                                          MakeVar("scale", scale)});
    EXPECT_CONTAINS(RunCodegen("block.insert", call), "TINSERT<decltype(dst.tile), decltype(src.tile), "
                                                      "decltype(scale.tile)>(dst.tile, src.tile, scale.tile, 0, 16);");
}

TEST(BackendCCEBlockOutOps, SetValidShape)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.set_validshape", {MakeVar("tile", tile), MakeConstInt(16), MakeConstInt(8)});
    auto code = RunCodegen("block.set_validshape", call);
    EXPECT_CONTAINS(code, "tile.tile.SetValidShape(static_cast<int64_t>(16), static_cast<int64_t>(8));");
}

TEST(BackendCCEBlockOutOps, SetValidShapeConvTileEmitsOneValuePerDim)
{
    // A conv tile passes one value per shape dim; pto::ConvTile::SetValidShape is variadic
    // and takes exactly the DYNAMIC-dim count of ValidShape_, with every argument cast to
    // int64_t (bare literals would deduce int and fail the template's static_assert).
    auto conv = MakeConvTileType({1, 4, 8, 8, 16});
    auto call = MakeCall("block.set_validshape", {MakeVar("tile", conv), MakeConstInt(1), MakeConstInt(4),
                                                  MakeConstInt(4), MakeConstInt(4), MakeConstInt(16)});
    auto code = RunCodegen("block.set_validshape", call);
    EXPECT_CONTAINS(code, "tile.tile.SetValidShape(static_cast<int64_t>(1), static_cast<int64_t>(4), "
                          "static_cast<int64_t>(4), static_cast<int64_t>(4), static_cast<int64_t>(16));");
}

TEST(BackendCCEBlockOutOps, SetValidShapeRejectsArgCountMismatch)
{
    // Two values for a rank-5 conv tile (and vice versa: five values for a 2-D tile) are
    // rejected at codegen instead of reaching bisheng as a pto static_assert.
    auto conv = MakeConvTileType({1, 4, 8, 8, 16});
    auto short_call = MakeCall("block.set_validshape", {MakeVar("tile", conv), MakeConstInt(1), MakeConstInt(4)});
    EXPECT_ANY_THROW((void)RunCodegen("block.set_validshape", short_call));
    auto tile = MakeTileType();
    auto long_call = MakeCall("block.set_validshape", {MakeVar("tile", tile), MakeConstInt(1), MakeConstInt(4),
                                                       MakeConstInt(4), MakeConstInt(4), MakeConstInt(16)});
    EXPECT_ANY_THROW((void)RunCodegen("block.set_validshape", long_call));
}

// ---------------------------------------------------------------------------
// Conv-layout paths: NCHW/NCDHW tensors into ConvTile destinations
// ---------------------------------------------------------------------------

namespace {
// A conv-layout destination tile: HardwareInfo.convLayout carries the Layout ordinal.
ir::TypePtr MakeConvTileType(const std::vector<int64_t>& shape, ir::Layout layout,
                             ir::DataType dtype = ir::DataType::FP16, int strideH = 1, int strideW = 1)
{
    ir::HardwareInfo hw;
    hw.convLayout = static_cast<int>(layout);
    hw.strideH = static_cast<uint32_t>(strideH);
    hw.strideW = static_cast<uint32_t>(strideW);
    return std::make_shared<const ir::MutexTileType>(
        ir::TileType(shape, dtype, std::make_optional(MakeMemRef(ir::MemorySpace::Mat)), std::nullopt, hw), 0);
}

ir::VarPtr MakeConvTileVar(const std::string& name, const std::vector<int64_t>& shape, ir::Layout layout)
{
    return MakeVar(name, MakeConvTileType(shape, layout));
}

ir::ExprPtr MakeOffsetsList(const std::vector<int64_t>& values)
{
    std::vector<ir::ExprPtr> elements;
    for (const auto value : values) {
        elements.push_back(MakeConstInt(value));
    }
    return std::make_shared<const ir::MakeTuple>(elements, ir::Span::Unknown());
}
} // namespace

TEST(BackendCCEBlockOutOps, ConvLoadNchwInputEmitsConvGlobalTensorAndTload)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    auto tensor = MakeTensorVar("x", {1, 16, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    // NC1HWC0 [N=1, C1=1, H=8, W=8, C0=16]
    auto tile = MakeConvTileVar("tile", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_input_nchw.pypto.cce", {call}));
    // The packed tile is local to each access while the GM descriptor is shared.
    EXPECT_CONTAINS(code, ".SetStride<1, 2, 3, 4>");
    EXPECT_CONTAINS(code, "TASSIGN(");
    // The feature-map window is loaded through a descriptor declared with the tile's
    // runtime valid shape, which is how TIMG2COL addresses its source.
    EXPECT_CONTAINS(code, "pto::ConvTileShape<-1, -1, -1, -1, -1>>");
    EXPECT_CONTAINS(code, "__transfer0_packed0Type __transfer0_packed0(tile.tile.GetValidShape(0), "
                          "tile.tile.GetValidShape(1), tile.tile.GetValidShape(2), "
                          "tile.tile.GetValidShape(3), tile.tile.GetValidShape(4));");
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0_packed0, (uint64_t)(tile.tile.data()));");
    EXPECT_CONTAINS(code, "TLOAD(__transfer0_packed0, __transfer0);");
    EXPECT_CONTAINS(code, ".SetShape<1, 2, 3, 4>(1, ");
    EXPECT_NOT_CONTAINS(code, "__transfer0_packed0.SetStride");
}

TEST(BackendCCEBlockOutOps, ConvLoadWithStridesSetsThemOnLoadDescriptor)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    auto tensor = MakeTensorVar("x", {1, 16, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeVar("tile", MakeConvTileType({1, 1, 8, 8, 16}, ir::Layout::NC1HWC0, ir::DataType::FP16, 2, 3));
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "__transfer0_packed0.SetStrideH(2);");
    EXPECT_CONTAINS(code, "__transfer0_packed0.SetStrideW(3);");
    EXPECT_LT(code.find("SetStrideW(3)"), code.find("TLOAD(__transfer0_packed0, __transfer0);"));
}

TEST(BackendCCEBlockOutOps, ConvLoadExtentUsesItAsWindowShape)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    auto tensor = MakeTensorVar("x", {1, 16, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto call = MakeCall("block.load_extent",
                         {tile, tensor, MakeOffsetsList({0, 0, 0, 0}), MakeOffsetsList({1, 16, 4, 6})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load_extent");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    EXPECT_CONTAINS(codegen.GetEmittedCode(), "__transfer0.SetShape<1, 2, 3, 4>(1, 16, 4, 6)");
}

TEST(BackendCCEBlockOutOps, LoadExtentOnPlainTileIsRejected)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType();
    auto tile_type = MakeTileType();
    auto tensor_var = MakeVar("tensor", tensor_type);
    auto out_var = MakeVar("out", tile_type);
    auto call = MakeCall("block.load_extent", {out_var, tensor_var, MakeOffsets(0, 0), MakeOffsetsList({16, 16})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load_extent");
    ASSERT_NE(info, nullptr);
    EXPECT_THROW(info->codegenFunc(call, codegen), npu::tile_fwk::Error);
}

TEST(BackendCCEBlockOutOps, ConvLoadNcdhwInputEmitsNcdhwGlobalTensor)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    auto tensor = MakeTensorVar("x", {1, 16, 2, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    // NDC1HWC0 [N=1, D=1, C1=1, H=8, W=8, C0=16]
    auto tile = MakeConvTileVar("tile", {1, 1, 1, 8, 8, 16}, ir::Layout::NDC1HWC0);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_input_ncdhw.pypto.cce", {call}));
    EXPECT_CONTAINS(code, ".SetStride<0, 1, 2, 3, 4>");
    EXPECT_CONTAINS(code, "pto::ConvTileShape<-1, -1, -1, -1, -1, -1>>");
    EXPECT_CONTAINS(code, "TLOAD(__transfer0_packed0, __transfer0);");
    EXPECT_CONTAINS(code, ".SetShape<0, 1, 2, 3, 4>(1, ");
}

TEST(BackendCCEBlockOutOps, ConvLoadNchwWeightEmitsFractalZDestination)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // Weight [Cout, Cin, Kh, Kw] into FRACTAL_Z [C1HW, Cout/16, 16, C0].
    auto tensor = MakeTensorVar("w", {16, 16, 3, 3}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {9, 1, 16, 16}, ir::Layout::FRACTAL_Z);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_weight_nchw.pypto.cce", {call}));
    EXPECT_CONTAINS(code, ".SetStride<1, 2, 3, 4>");
    // The window shape unfolds the packed K axis: [Cout, Cin, Kh, Kw] = (16, 16, 3, 3).
    EXPECT_CONTAINS(code, "__transfer0.SetShape<1, 2, 3, 4>(16, 16, 3, 3)");
    EXPECT_CONTAINS(code, "TLOAD(tile.tile, ");
}

TEST(BackendCCEBlockOutOps, ConvLoadNcdhwWeightEmitsFractalZ3DDestination)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // 3-D weight [Cout, Cin, Kd, Kh, Kw] into FRACTAL_Z_3D [C1DHW, Cout/16, 16, C0]; the window
    // carries D=1 (one depth plane per L1 tile).
    auto tensor = MakeTensorVar("w", {16, 16, 2, 3, 3}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {18, 1, 16, 16}, ir::Layout::FRACTAL_Z_3D);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_weight_ncdhw.pypto.cce", {call}));
    EXPECT_CONTAINS(code, ".SetStride<0, 1, 2, 3, 4>");
    EXPECT_CONTAINS(code, ", 1, 3, 3)");
    EXPECT_CONTAINS(code, "TLOAD(tile.tile, ");
}

TEST(BackendCCEBlockOutOps, ConvLoadClampsWindowCWithRuntimeChannelOffset)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // C_in=3 fmap loaded into a 16-channel NC1HWC0 block with a runtime channel
    // offset: the GM view's C extent is min(16, 3 - offset), evaluated per load,
    // so the read never passes the tensor end, and then bounded by the window's
    // runtime valid C1 * C0 like every feature-map extent. setValidShape is untouched.
    auto tensor = MakeTensorVar("x", {1, 3, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(0), MakeVar("c_off", MakeScalarType()), MakeConstInt(0), MakeConstInt(0)},
        ir::Span::Unknown());
    auto call = MakeCall("block.load", {tile, tensor, offsets});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_channel_offset.pypto.cce", {call}));
    EXPECT_CONTAINS(
        code, "__transfer0.SetShape<1, 2, 3, 4>(1, ((16 < (3 - c_off) ? 16 : (3 - c_off)) < (static_cast<int64_t>("
              "tile.tile.GetValidShape(1)) * static_cast<int64_t>(tile.tile.GetValidShape(4))) ? "
              "(16 < (3 - c_off) ? 16 : (3 - c_off))");
    EXPECT_CONTAINS(code, "(8 < static_cast<int64_t>(tile.tile.GetValidShape(2)) ? 8 : "
                          "static_cast<int64_t>(tile.tile.GetValidShape(2)))");
    EXPECT_NOT_CONTAINS(code, "SetValidShape");
    EXPECT_CONTAINS(code, "TLOAD(__transfer0_packed0, __transfer0);");
}

TEST(BackendCCEBlockOutOps, ConvLoadNchwWeightClampsWindowCWhenCinTails)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // Weight [Cout=16, Cin=3, Kh, Kw] into FZ [C1HW=9, Cout/16=1, 16, C0=16]:
    // the window's Cin extent is min(16, 3 - 0) as an all-constant ternary that
    // the compiler folds to 3.
    auto tensor = MakeTensorVar("w", {16, 3, 3, 3}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {9, 1, 16, 16}, ir::Layout::FRACTAL_Z);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_cin_tail.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__transfer0.SetShape<1, 2, 3, 4>(16, (16 < (3 - 0) ? 16 : (3 - 0)), 3, 3)");
    EXPECT_NOT_CONTAINS(code, "SetValidShape");
    EXPECT_CONTAINS(code, "TLOAD(tile.tile, ");
}

TEST(BackendCCEBlockOutOps, ConvLoadNchwWeightClampsWindowNWhenCoutTails)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // Weight [Cout=50, Cin=16, Kh, Kw] into FZ [C1HW=9, Cout/16=1, 16, C0=16] with
    // a runtime Cout offset: the window's N extent is min(16, 50 - offset), so the
    // last output-channel block reads only the 2 channels that remain.
    auto tensor = MakeTensorVar("w", {50, 16, 3, 3}, ir::DataType::FP16, ir::Layout::ND);
    auto tile = MakeConvTileVar("tile", {9, 1, 16, 16}, ir::Layout::FRACTAL_Z);
    auto offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeVar("cout_off", MakeScalarType()), MakeConstInt(0), MakeConstInt(0),
                                 MakeConstInt(0)},
        ir::Span::Unknown());
    auto call = MakeCall("block.load", {tile, tensor, offsets});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_cout_tail.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__transfer0.SetShape<1, 2, 3, 4>((16 < (50 - cout_off) ? 16 : (50 - cout_off)), 16, 3, 3)");
    EXPECT_NOT_CONTAINS(code, "SetValidShape");
    EXPECT_CONTAINS(code, "TLOAD(tile.tile, ");
}

TEST(BackendCCEBlockOutOps, ConvLoadClampsWindowCWithDynamicTensorCin)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // Fully dynamic fmap (pl.DYNAMIC signature dims): the tensor's cin is a
    // runtime dim, so the clamp can only be decided per load -- the GM view's C
    // extent is a runtime min over the dim and the channel offset.
    auto tensor = MakeTensorVar("x", {1, -1, 8, 8}, ir::DataType::FP16);
    auto tile = MakeConvTileVar("tile", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto offsets = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(0), MakeVar("c_off", MakeScalarType()), MakeConstInt(0), MakeConstInt(0)},
        ir::Span::Unknown());
    auto call = MakeCall("block.load", {tile, tensor, offsets});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("conv_dynamic_cin.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__transfer0.SetShape<1, 2, 3, 4>(1, ((16 < (x.GetShape(1) - c_off) ? 16 : (x.GetShape(1) - "
                          "c_off)) < (static_cast<int64_t>("
                          "tile.tile.GetValidShape(1)) * static_cast<int64_t>(tile.tile.GetValidShape(4))) ? "
                          "(16 < (x.GetShape(1) - c_off) ? 16 : (x.GetShape(1) - c_off))");
    EXPECT_NOT_CONTAINS(code, "SetValidShape");
    EXPECT_CONTAINS(code, "TLOAD(__transfer0_packed0, __transfer0);");
}

TEST(BackendCCEBlockOutOps, ConvLoadRejectsNonConstantDimBeyondLayoutRank)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // An NC1HWC0 tile carrying a sixth, runtime-valued dim: the window helper only visits
    // the five dims of the layout, so the capacity loop of the load descriptor has to
    // reject the extra dim itself instead of dereferencing a missing constant.
    std::vector<ir::ExprPtr> shape{MakeConstInt(1), MakeConstInt(1),  MakeConstInt(8),
                                   MakeConstInt(8), MakeConstInt(16), MakeVar("extra", MakeScalarType())};
    ir::HardwareInfo hw;
    hw.convLayout = static_cast<int>(ir::Layout::NC1HWC0);
    auto tile = MakeVar("tile", std::make_shared<const ir::MutexTileType>(
                                    ir::TileType(shape, ir::DataType::FP16, std::nullopt, std::nullopt, hw), 0));
    auto tensor = MakeTensorVar("x", {1, 16, 8, 8}, ir::DataType::FP16, ir::Layout::ND);
    auto call = MakeCall("block.load", {tile, tensor, MakeOffsetsList({0, 0, 0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    EXPECT_ANY_THROW(info->codegenFunc(call, codegen));
}

TEST(BackendCCEBlockOutOps, ConvMoveEmitsTextract)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // A 4-D packed FRACTAL_Z weight folds into the 2-D L0B Right matrix through TEXTRACT.
    auto src = MakeConvTileVar("src", {9, 1, 16, 16}, ir::Layout::FRACTAL_Z);
    auto dst = MakeVar("dst",
                       MakeTileType({144, 16}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Right), std::nullopt));
    auto call = MakeCall("block.move", {dst, src, MakeOffsets({0, 0})});
    auto* info = BackendCCE::Instance().GetOpInfo("block.move");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "TEXTRACT<");
    EXPECT_NOT_CONTAINS(code, "TMOV");
}

TEST(BackendCCEBlockOutOps, ConvMoveEmitsSetTranspose)
{
    auto src = MakeConvTileVar("src", {9, 1, 16, 16}, ir::Layout::FRACTAL_Z);
    auto dst = MakeVar("dst",
                       MakeTileType({144, 16}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Right), std::nullopt));
    auto* info = BackendCCE::Instance().GetOpInfo("block.move");
    ASSERT_NE(info, nullptr);

    TestableCCECodegen transposed(ir::SectionKind::Cube);
    info->codegenFunc(MakeCallWithKwargs("block.move", {dst, src, MakeOffsets({0, 0})}, {{"transpose", true}}),
                      transposed);
    auto code = transposed.GetEmittedCode();
    EXPECT_CONTAINS(code, "src.tile.SetTranspose(true);");
    EXPECT_LT(code.find("SetTranspose(true)"), code.find("TEXTRACT<"));

    TestableCCECodegen plain(ir::SectionKind::Cube);
    info->codegenFunc(MakeCall("block.move", {dst, src, MakeOffsets({0, 0})}), plain);
    EXPECT_CONTAINS(plain.GetEmittedCode(), "src.tile.SetTranspose(false);");
}

TEST(BackendCCEBlockOutOps, ConvImg2ColEmitsTimg2col)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // One NC1HWC0 window [1, C1=1, H=8, W=8, C0=16] expanded into the Left matrix [64, 144].
    auto src = MakeConvTileVar("src", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto dst = MakeVar("dst",
                       MakeTileType({64, 144}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Left), std::nullopt));
    auto call = MakeCallWithKwargs("block.img2col",
                                   {dst, src, MakeConstInt(0), MakeConstInt(0), MakeConstInt(1), MakeConstInt(1),
                                    MakeConstInt(1), MakeConstInt(1)},
                                   {{"kernel_h", 3},
                                    {"kernel_w", 3},
                                    {"stride_h", 1},
                                    {"stride_w", 1},
                                    {"dilation_h", 1},
                                    {"dilation_w", 1},
                                    {"pad_value", 0},
                                    {"fmap_h", 8},
                                    {"fmap_w", 8},
                                    {"channel_size", 16}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.img2col");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    TestableCCECodegen other(ir::SectionKind::Cube);
    info->codegenFunc(call, other);
    EXPECT_EQ(code, ReadCodegenGolden("img2col.pypto.cce", {call}));
    EXPECT_EQ(code, other.GetEmittedCode());
    EXPECT_CONTAINS(code, "TIMG2COL<");
    EXPECT_CONTAINS(code, "FMATRIX_A_AUTO");
    EXPECT_CONTAINS(code, "SetFilterH(3)");
    // The source is declared and configured with the tile's runtime valid shape, the
    // layout block.load packs the window in.
    EXPECT_CONTAINS(code, "pto::ConvTileShape<-1, -1, -1, -1, -1>>");
    EXPECT_CONTAINS(code, "(src.tile.GetValidShape(0), src.tile.GetValidShape(1), src.tile.GetValidShape(2), "
                          "src.tile.GetValidShape(3), src.tile.GetValidShape(4));");
    EXPECT_CONTAINS(code, "SetFmapH(static_cast<uint16_t>(src.tile.GetValidShape(2)));");
    EXPECT_CONTAINS(code, "SetFmapW(static_cast<uint16_t>(src.tile.GetValidShape(3)));");
    EXPECT_CONTAINS(code, "SetChannelSize(static_cast<uint16_t>(src.tile.GetValidShape(1) * "
                          "src.tile.GetValidShape(4)));");
    // pto pads are packed {left, right, top, bottom} regardless of the user order.
    EXPECT_CONTAINS(code, "{static_cast<uint8_t>(1), static_cast<uint8_t>(1), static_cast<uint8_t>(1), "
                          "static_cast<uint8_t>(1)}");
}

TEST(BackendCCEBlockOutOps, ConvImg2ColRuntimePaddingEmitsScalarOperands)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    // Runtime padding scalars ride as operands and reach the pad registers as
    // kernel-time expressions, one cast per fmatrix padList entry.
    auto src = MakeConvTileVar("src", {1, 1, 8, 8, 16}, ir::Layout::NC1HWC0);
    auto dst = MakeVar("dst",
                       MakeTileType({64, 144}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Left), std::nullopt));
    auto call = MakeCallWithKwargs("block.img2col",
                                   {dst, src, MakeConstInt(0), MakeConstInt(0), MakeVar("pad_top", MakeScalarType()),
                                    MakeVar("pad_bottom", MakeScalarType()), MakeVar("pad_left", MakeScalarType()),
                                    MakeVar("pad_right", MakeScalarType())},
                                   {{"kernel_h", 3},
                                    {"kernel_w", 3},
                                    {"stride_h", 1},
                                    {"stride_w", 1},
                                    {"dilation_h", 1},
                                    {"dilation_w", 1},
                                    {"pad_value", 0},
                                    {"fmap_h", 8},
                                    {"fmap_w", 8},
                                    {"channel_size", 16}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.img2col");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "TIMG2COL<");
    // pto padList order is {left, right, top, bottom} (fmatrix register packing).
    EXPECT_CONTAINS(code, "{static_cast<uint8_t>(pad_left), static_cast<uint8_t>(pad_right), "
                          "static_cast<uint8_t>(pad_top), static_cast<uint8_t>(pad_bottom)}");
}

TEST(BackendCCEBlockOutOps, ConvImg2ColRejectsNonConvSource)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    auto plain = MakeVar("src",
                         MakeTileType({8, 8}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), std::nullopt));
    auto dst = MakeVar("dst",
                       MakeTileType({64, 144}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Left), std::nullopt));
    auto call = MakeCallWithKwargs("block.img2col",
                                   {dst, plain, MakeConstInt(0), MakeConstInt(0), MakeConstInt(1), MakeConstInt(1),
                                    MakeConstInt(1), MakeConstInt(1)},
                                   {{"kernel_h", 3},
                                    {"kernel_w", 3},
                                    {"stride_h", 1},
                                    {"stride_w", 1},
                                    {"dilation_h", 1},
                                    {"dilation_w", 1},
                                    {"pad_value", 0},
                                    {"fmap_h", 8},
                                    {"fmap_w", 8},
                                    {"channel_size", 16}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.img2col");
    ASSERT_NE(info, nullptr);
    EXPECT_ANY_THROW(info->codegenFunc(call, codegen));
}

TEST(BackendCCEBlockOutOps, Load)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType();
    auto tile_type = MakeTileType();
    auto tensor_var = MakeVar("tensor", tensor_type);
    auto out_var = MakeVar("out", tile_type);
    auto call = MakeCall("block.load", {out_var, tensor_var, MakeOffsets(0, 0)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.load");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("load.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0, tensor.data() + ");
    EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer0);");
    EXPECT_CONTAINS(code, "SetShape");
}

TEST(BackendCCEBlockOutOps, L2CacheModeCodegenThroughFullProgram)
{
    const std::vector<std::pair<ir::TLoadL2Hint, std::string>> load_cases = {
        {ir::TLoadL2Hint::NormalFirstVictim, "TLoadL2Hint::NormalFirstVictim"},
        {ir::TLoadL2Hint::NormalLastVictim, "TLoadL2Hint::NormalLastVictim"},
        {ir::TLoadL2Hint::NormalPersistent, "TLoadL2Hint::NormalPersistent"},
        {ir::TLoadL2Hint::NotAllocKeep, "TLoadL2Hint::NotAllocKeep"},
        {ir::TLoadL2Hint::NotAllocClean, "TLoadL2Hint::NotAllocClean"},
        {ir::TLoadL2Hint::NotAllocDrop, "TLoadL2Hint::NotAllocDrop"},
    };
    const std::vector<std::pair<ir::TStoreL2Hint, std::string>> store_cases = {
        {ir::TStoreL2Hint::NormalFirstVictim, "TStoreL2Hint::NormalFirstVictim"},
        {ir::TStoreL2Hint::NormalLastVictim, "TStoreL2Hint::NormalLastVictim"},
        {ir::TStoreL2Hint::NormalPersistent, "TStoreL2Hint::NormalPersistent"},
        {ir::TStoreL2Hint::NotAllocClean, "TStoreL2Hint::NotAllocClean"},
    };

    auto tensor = MakeTensorVar("tensor", {32, 32}, ir::DataType::FP16);
    auto tile = MakeVar("tile", MakeTileType({16, 16}, ir::DataType::FP16, std::nullopt, ir::HardwareInfo{}));
    std::vector<ir::StmtPtr> vector_stmts = {MakeTileAssign(tile)};
    for (const auto& load_case : load_cases) {
        const auto mode = load_case.first;
        auto load = MakeCallWithKwargs("block.load", {tile, tensor, MakeOffsets(0, 0)},
                                       {{"l2_cache_mode", static_cast<int>(mode)}});
        vector_stmts.push_back(
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()));
    }
    for (const auto& store_case : store_cases) {
        const auto mode = store_case.first;
        auto store = MakeCallWithKwargs("block.store", {tensor, tile, MakeOffsets(0, 0)},
                                        {{"l2_cache_mode", static_cast<int>(mode)}});
        vector_stmts.push_back(
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown()));
    }
    const auto [vector_program, vector_code] = GenerateKernel(vector_stmts, {tensor}, ir::SectionKind::Vector);

    auto fp32_tensor = MakeTensorVar("fp32_tensor", {32, 32}, ir::DataType::FP32);
    auto int8_tensor = MakeTensorVar("int8_tensor", {32, 32}, ir::DataType::INT8);
    auto acc_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 1024);
    auto acc_tile = MakeVar("acc_tile",
                            MakeTileType({16, 16}, ir::DataType::FP32, MakeMemRef(ir::MemorySpace::Acc), acc_hw));
    auto scaling_tile = MakeVar("scaling_tile", MakeTileType({1, 16}, ir::DataType::INT64,
                                                             MakeMemRef(ir::MemorySpace::Scaling), ir::HardwareInfo{}));
    auto phase_store = MakeCallWithKwargs("block.store", {fp32_tensor, acc_tile, MakeOffsets(0, 0)},
                                          {{"l2_cache_mode", static_cast<int>(ir::TStoreL2Hint::NormalPersistent)},
                                           {"phase", static_cast<int>(ir::STPhase::Final)}});
    auto scaling_store = MakeCallWithKwargs("block.store", {int8_tensor, acc_tile, MakeOffsets(0, 0), scaling_tile},
                                            {{"phase", static_cast<int>(ir::STPhase::Final)},
                                             {"l2_cache_mode", static_cast<int>(ir::TStoreL2Hint::NotAllocClean)}});
    const auto [cube_program, cube_code] = GenerateKernel(
        {MakeTileAssign(acc_tile), MakeTileAssign(scaling_tile),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, phase_store, ir::Span::Unknown()),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, scaling_store, ir::Span::Unknown())},
        {fp32_tensor, int8_tensor}, ir::SectionKind::Cube);

    std::string generated;
    AppendCodegenSection(generated, "vector l2 cache modes", vector_code);
    AppendCodegenSection(generated, "cube l2 cache modes with phase and scaling", cube_code);
    EXPECT_EQ(generated, ReadCodegenGolden("l2_cache_modes.pypto.cce", {vector_program, cube_program}));

    for (const auto& load_case : load_cases) {
        const auto& expected = load_case.second;
        EXPECT_CONTAINS(vector_code, "TLOAD<" + expected + ">(tile.tile, __transfer0);");
    }
    for (const auto& store_case : store_cases) {
        const auto& expected = store_case.second;
        EXPECT_CONTAINS(vector_code, "TSTORE<" + expected + ", decltype(tile.tile),");
    }
    EXPECT_CONTAINS(cube_code, "TSTORE<TStoreL2Hint::NormalPersistent, STPhase::Final, decltype(acc_tile.tile),");
    EXPECT_CONTAINS(cube_code, "TSTORE<TStoreL2Hint::NotAllocClean, STPhase::Final, decltype(acc_tile.tile), "
                               "std::remove_reference_t<decltype(__transfer1)>, decltype(scaling_tile.tile)>");
}

TEST(BackendCCEBlockOutOps, InitOutput)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor = MakeTensorVar("tensor", {64, 64}, ir::DataType::FP32);
    auto call = MakeCall("block.init_output", {tensor, MakeConstInt(0), MakeConstInt(4096), MakeConstInt(0)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.init_output");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("init_output.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__transfer0.SetStride<3, 4>(int64_t{1} * tensor.GetShape(0) * tensor.GetShape(1), 1);");
    EXPECT_CONTAINS(code, "pto::Tile<pto::TileType::Vec, float, 1, 2048,");
    EXPECT_CONTAINS(code, "__transfer0_tile0(1, 2048);");
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0_tile0, 0x0);");
    EXPECT_CONTAINS(code, "TEXPANDS(__transfer0_tile0, (float)(0));");
    EXPECT_CONTAINS(code, "for (int64_t __io_i = 0; __io_i < static_cast<int64_t>(4096); __io_i += 2048) {");
    EXPECT_CONTAINS(code, "__transfer0_tile0.SetValidShape(1, __io_chunk);");
    EXPECT_CONTAINS(code,
                    "__transfer0.SetShape<pto::GlobalTensorDim::DIM_3, pto::GlobalTensorDim::DIM_4>(1, __io_chunk);");
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0, tensor.data() + (0 + __io_i));");
    EXPECT_CONTAINS(code, "TSTORE(__transfer0, __transfer0_tile0);");
    EXPECT_NOT_CONTAINS(code, "pipe_barrier");
}

TEST(BackendCCEBlockOutOps, InitOutput_FloatValueNotCasted)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor = MakeTensorVar("tensor", {100}, ir::DataType::FP16);
    auto value = std::make_shared<const ir::ConstFloat>(1.5, ir::DataType::FP32, ir::Span::Unknown());
    auto call = MakeCall("block.init_output", {tensor, MakeConstInt(8), MakeConstInt(100), value});
    auto* info = BackendCCE::Instance().GetOpInfo("block.init_output");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("init_output_float.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__io_i += 4096)");
    EXPECT_CONTAINS(code, "TEXPANDS(__transfer0_tile0, 1.5f);");
    EXPECT_NOT_CONTAINS(code, "(float)((int64_t)(");
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0, tensor.data() + (8 + __io_i));");
}

TEST(BackendCCEBlockOutOps, InitOutput_IntTensorValueNotCasted)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor = MakeTensorVar("tensor", {512}, ir::DataType::INT8);
    auto call = MakeCall("block.init_output", {tensor, MakeConstInt(0), MakeConstInt(512), MakeConstInt(3)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.init_output");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("init_output_int.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__io_i += 8192)");
    EXPECT_CONTAINS(code, "TEXPANDS(__transfer0_tile0, 3);");
    EXPECT_NOT_CONTAINS(code, "(float)((int64_t)(");
}

// B64 dtypes: TEXPANDS lowers to Int64Fill, whose single vsts covers at most 512 bytes
// (64 int64/uint64 elements). The temp UB tile must be clamped to 64 elements so the
// whole tile is filled before TSTORE copies it to GM.
TEST(BackendCCEBlockOutOps, InitOutput_B64ChunkClampedTo64)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor = MakeTensorVar("tensor", {1024}, ir::DataType::INT64);
    auto call = MakeCall("block.init_output", {tensor, MakeConstInt(0), MakeConstInt(1024), MakeConstInt(0)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.init_output");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("init_output_b64.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "pto::Tile<pto::TileType::Vec, int64_t, 1, 64,");
    EXPECT_CONTAINS(code, "__transfer0_tile0(1, 64);");
    EXPECT_CONTAINS(code, "for (int64_t __io_i = 0; __io_i < static_cast<int64_t>(1024); __io_i += 64) {");
    EXPECT_CONTAINS(code, "TSTORE(__transfer0, __transfer0_tile0);");
}

// init_output addresses GM through flat element offsets over a [1, numel] ND view, so
// layout is irrelevant: an NZ tensor emits exactly the same code as an ND one.
TEST(BackendCCEBlockOutOps, InitOutput_NzTensorUsesFlatNdView)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor = MakeTensorVar("tensor", {128, 128}, ir::DataType::FP16, ir::Layout::NZ);
    auto call = MakeCall("block.init_output", {tensor, MakeConstInt(0), MakeConstInt(128 * 128), MakeConstInt(0)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.init_output");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("init_output_nz.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "__transfer0.SetStride<3, 4>(int64_t{1} * tensor.GetShape(0) * tensor.GetShape(1), 1);");
    EXPECT_CONTAINS(code, "TEXPANDS(__transfer0_tile0, (half)(0));");
    EXPECT_CONTAINS(code, "__transfer0.SetShape<pto::GlobalTensorDim::DIM_3, pto::GlobalTensorDim::DIM_4>(1, "
                          "__io_chunk);");
    EXPECT_CONTAINS(code, "TSTORE(__transfer0, __transfer0_tile0);");
}

// A dynamic-shape tensor has no static access shape: the declaration is still a [1, numel]
// ND view, with numel carried as the runtime product of the dynamic dims.
TEST(BackendCCEBlockOutOps, GeneratesInitOutputDynamicShapeFallback)
{
    auto tensor = MakeTensorVar("tensor", {-1, -1}, ir::DataType::FP32);
    auto init = MakeCall("block.init_output", {tensor, MakeConstInt(0), MakeConstInt(128), MakeConstInt(0)});
    const auto [program, generated] = GenerateKernel(
        {std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, init, ir::Span::Unknown())}, {tensor},
        ir::SectionKind::Vector);
    EXPECT_EQ(generated, ReadCodegenGolden("init_output_dynamic.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "pto::TileShape2D<float, pto::DYNAMIC, pto::DYNAMIC, Layout::ND>");
    EXPECT_CONTAINS(generated, "pto::Stride<1, 1, 1, -1, -1>");
    EXPECT_CONTAINS(generated, "int64_t __pypto_dyn_tensor_d0, int64_t __pypto_dyn_tensor_d1");
    EXPECT_CONTAINS(generated, "__transfer0.SetStride<3, 4>(int64_t{1} * tensor.GetShape(0) * tensor.GetShape(1), 1);");
    EXPECT_CONTAINS(generated, "TASSIGN(__transfer0, tensor.data() + (0 + __io_i));");
    EXPECT_CONTAINS(generated, "__io_i < static_cast<int64_t>(128);");
}

TEST(BackendCCEBlockOutOps, GeneratesDumpTileThroughFullCodegen)
{
    auto tile = MakeVar(
        "tile", MakeTileType({16, 16}, ir::DataType::FP16, std::make_optional(MakeMemRef(ir::MemorySpace::Vec))));
    auto dump = MakeCall("debug.dump_tile", {tile});
    const auto [program, generated] = GenerateKernel(
        {MakeTileAssign(tile),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, dump, ir::Span::Unknown())},
        {}, ir::SectionKind::Vector);
    const std::regex dump_id(R"((PYPTO_DUMP_TILE_WINDOW\([^,]+, tile\.tile, )\d+,)");
    EXPECT_EQ(std::regex_replace(generated, dump_id, "$1<id>,"), ReadCodegenGolden("dump_tile.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "PYPTO_DUMP_TILE_WINDOW(");
    EXPECT_EQ(generated.find("#include <utils/debug/pto_dump.h>"), std::string::npos);
    EXPECT_CONTAINS(generated, "#include <pypto_dump.h>");
}

TEST(BackendCCEBlockOutOps, MergedLoadPreservesStaticInnerExtent)
{
    for (bool transposed : {false, true}) {
        for (int inner : {3, 64, 65536}) {
            SCOPED_TRACE("inner=" + std::to_string(inner) + ", transposed=" + std::to_string(transposed));
            auto tensor = MakeVar("tensor", MakeTensorType({1, 64, 3, inner, 128}));
            const auto shape = transposed ? std::vector<int64_t>{128, 32} : std::vector<int64_t>{32, 128};
            const auto hw = transposed ? ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::col_major, 512) :
                                         ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
            auto out = MakeVar("out", MakeTileType(shape, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw));
            auto call = MakeCallWithKwargs(
                "block.load", {out, tensor, MakeOffsets({0, 0, 0, 0, 0})},
                {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", inner}, {"is_transpose", transposed}});
            const auto [program, code] = GenerateKernel(
                {MakeTileAssign(out),
                 std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown())},
                {tensor}, ir::SectionKind::Cube);
            const auto golden = std::string(transposed ? "merged_dn_" : "merged_nd_") + std::to_string(inner) +
                                ".pypto.cce";
            EXPECT_EQ(code, ReadCodegenGolden(golden, {program}));
            EXPECT_CONTAINS(code, "auto* __merged_src = tensor.data() + ");
            EXPECT_CONTAINS(code, "const uint64_t __merged_inner = " + std::to_string(inner) + ";");
            EXPECT_CONTAINS(code, transposed ? "out.tile.GetValidRow()" : "out.tile.GetValidCol()");
            EXPECT_CONTAINS(code, "const int32_t __merged_rows = static_cast<int32_t>("
                                  "__merged_inner < 32 ? __merged_inner : 32);");
            EXPECT_CONTAINS(code, "pto::Shape<1, 1, -1, -1, -1>");
            EXPECT_CONTAINS(code, transposed ? "pto::Stride<1, 1, -1, 1, -1>" : "pto::Stride<1, 1, -1, -1, 1>");
            EXPECT_CONTAINS(code, transposed ? ", Layout::DN>;" : ", Layout::ND>;");
            EXPECT_CONTAINS(code, transposed ? ".SetStride<2, 4>" : ".SetStride<2, 3>");
            EXPECT_CONTAINS(code, "(tensor.GetStride(1), tensor.GetStride(3))");
            EXPECT_CONTAINS(code, "__transfer0.SetShape<2, 3, 4>(__merged_count, ");
            EXPECT_CONTAINS(code, "TASSIGN(__transfer0, __merged_src);");
            EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer0);");
            EXPECT_NOT_CONTAINS(code, "__merged_tensor");
        }
    }
}

TEST(BackendCCEBlockOutOps, MergedLoadKeepsValidWindowBoundForLargeZnTiles)
{
    auto tensor = MakeVar("tensor", MakeTensorType({1, 2, 1, 65536, 16}));
    const auto zn = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::col_major, 512);
    auto out = MakeVar("out", MakeTileType({16, 32768}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), zn));
    auto load = MakeCallWithKwargs(
        "block.load", {out, tensor, MakeOffsets({0, 0, 0, 0, 0})},
        {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", 65536}, {"is_transpose", true}});
    const auto [program, code] = GenerateKernel(
        {MakeTileAssign(out),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Cube);
    EXPECT_EQ(code, ReadCodegenGolden("merged_zn.pypto.cce", {program}));
    EXPECT_CONTAINS(code, "const int32_t __merged_valid = static_cast<int64_t>(out.tile.GetValidCol());");
    EXPECT_CONTAINS(code, "static_cast<int32_t>(__merged_inner < __merged_valid ? "
                          "__merged_inner : __merged_valid)");
    EXPECT_NOT_CONTAINS(code, "__merged_inner < 32768");
}

TEST(BackendCCEBlockOutOps, MergedLoadsSeparateAxesAndReuseAliases)
{
    const auto nz = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    const auto zn = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::col_major, 512);
    auto tensor = MakeVar("tensor", MakeTensorType({1, 64, 3, 2, 128}));
    auto alias = MakeVar("alias", tensor->GetType());
    auto out = MakeVar("out", MakeTileType({32, 128}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), nz));
    auto transposed = MakeVar("transposed",
                              MakeTileType({128, 32}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), zn));
    std::vector<ir::StmtPtr> stmts = {
        MakeTileAssign(out), MakeTileAssign(transposed),
        std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{alias}, tensor, ir::Span::Unknown())};
    auto add_load = [&](const ir::VarPtr& dst, std::vector<int64_t> axes, int64_t inner, bool is_transpose = false) {
        std::vector<std::pair<std::string, std::any>> kwargs = {{"tile_dims", axes}, {"is_transpose", is_transpose}};
        if (inner != 0) {
            kwargs.emplace_back("nd_inner", inner);
        }
        auto load = MakeCallWithKwargs("block.load", {dst, alias, MakeOffsets({0, 0, 0, 0, 0})}, kwargs);
        stmts.push_back(std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()));
    };
    add_load(out, {1, 3, 4}, 2);
    add_load(transposed, {1, 3, 4}, 2, true);
    add_load(out, {1, 4}, 0);
    add_load(out, {1, 2, 4}, 3);
    add_load(transposed, {1, 2, 4}, 3, true);
    const auto acc_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 1024);
    auto result = MakeVar("result",
                          MakeTileType({32, 128}, ir::DataType::FP32, MakeMemRef(ir::MemorySpace::Acc), acc_hw));
    stmts.push_back(MakeTileAssign(result));
    auto store = MakeCallWithKwargs("block.store", {alias, result, MakeOffsets({0, 0, 0, 0, 0})},
                                    {{"tile_dims", std::vector<int>{1, 4}}});
    stmts.push_back(std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown()));
    const auto [program, code] = GenerateKernel(stmts, {tensor}, ir::SectionKind::Cube);
    EXPECT_EQ(code, ReadCodegenGolden("merged_aliases.pypto.cce", {program}));
    for (const auto& name : {"__transfer0", "__transfer1", "__transfer2"}) {
        const std::string decl = "using " + std::string(name) + "Type = pto::GlobalTensor<";
        EXPECT_CONTAINS(code, decl);
        EXPECT_EQ(code.find(decl), code.rfind(decl));
    }
    EXPECT_NOT_CONTAINS(code, "__transfer3");
    EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer0);");
    EXPECT_CONTAINS(code, "TLOAD(transposed.tile, __transfer1);");
    EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer2);");
    EXPECT_CONTAINS(code, "TSTORE(__transfer2, result.tile);");
    EXPECT_CONTAINS(code, "__transfer0.SetStride<2, 3>(tensor.GetStride(1), tensor.GetStride(3))");
    EXPECT_CONTAINS(code, "__transfer0.SetStride<2, 3>(tensor.GetStride(1), tensor.GetStride(2))");
    EXPECT_CONTAINS(code, "__transfer1.SetStride<2, 4>(tensor.GetStride(1), tensor.GetStride(2))");
    EXPECT_CONTAINS(code, "__transfer2.SetStride<3, 4>(tensor.GetStride(1), tensor.GetStride(4))");
}

TEST(BackendCCEBlockOutOps, MergedSingleColumnLoadKeepsDestinationLayout)
{
    for (bool transposed : {false, true}) {
        SCOPED_TRACE(transposed);
        auto tensor = MakeVar("tensor", MakeTensorType({1, 64, 3, 2, 1}));
        const auto shape = transposed ? std::vector<int64_t>{1, 32} : std::vector<int64_t>{32, 1};
        const auto hw = transposed ? ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::col_major, 512) :
                                     ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
        auto out = MakeVar("out", MakeTileType(shape, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw));
        auto load = MakeCallWithKwargs(
            "block.load", {out, tensor, MakeOffsets({0, 0, 0, 0, 0})},
            {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", 2}, {"is_transpose", transposed}});
        const auto [program, code] = GenerateKernel(
            {MakeTileAssign(out),
             std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown())},
            {tensor}, ir::SectionKind::Cube);
        const auto golden = transposed ? "merged_column_dn.pypto.cce" : "merged_column_nd.pypto.cce";
        EXPECT_EQ(code, ReadCodegenGolden(golden, {program}));
        EXPECT_CONTAINS(code, "pto::GlobalTensor<half, pto::Shape<1, 1, -1, -1, -1>");
        EXPECT_CONTAINS(code, transposed ? ", Layout::DN>;" : ", Layout::ND>;");
        EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer0);");
    }
}

TEST(BackendCCEBlockOutOps, MergedLoadRejectsTransposeLayoutMismatch)
{
    for (bool is_transpose : {false, true}) {
        SCOPED_TRACE(is_transpose);
        auto tensor = MakeVar("tensor", MakeTensorType({1, 64, 3, 2, 128}));
        const auto hw = is_transpose ? ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512) :
                                       ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::col_major, 512);
        auto out = MakeVar("out", MakeTileType({32, 128}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw));
        auto load = MakeCallWithKwargs(
            "block.load", {out, tensor, MakeOffsets({0, 0, 0, 0, 0})},
            {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", 2}, {"is_transpose", is_transpose}});
        EXPECT_THROW(RunCodegen("block.load", load), npu::tile_fwk::Error);
    }
}

TEST(BackendCCEBlockOutOps, MergedLoadPreservesWideSourceStrides)
{
    for (bool wide_row : {false, true}) {
        SCOPED_TRACE(wide_row);
        const auto wide = MakeConstInt(int64_t{1} << 31);
        std::vector<ir::ExprPtr> strides = {MakeConstInt(1), wide, MakeConstInt(1), wide_row ? wide : MakeConstInt(64),
                                            MakeConstInt(1)};
        auto tensor_type = std::make_shared<const ir::TensorType>(std::vector<int64_t>{1, 2, 1, 16, 64},
                                                                  ir::DataType::FP16, std::nullopt,
                                                                  ir::TensorView(strides, ir::Layout::ND));
        auto tensor = MakeVar("tensor", tensor_type);
        const auto hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
        auto out = MakeVar("out", MakeTileType({32, 64}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw));
        auto call = MakeCallWithKwargs("block.load", {out, tensor, MakeOffsets({0, 1, 0, 0, 0})},
                                       {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", 16}});
        const auto [program, code] = GenerateKernel(
            {MakeTileAssign(out),
             std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown())},
            {tensor}, ir::SectionKind::Cube);
        const auto golden = wide_row ? "merged_wide_row.pypto.cce" : "merged_wide_group.pypto.cce";
        EXPECT_EQ(code, ReadCodegenGolden(golden, {program}));
        EXPECT_CONTAINS(code, "static_cast<int64_t>(2147483648)");
        EXPECT_CONTAINS(code, "static_cast<uint64_t>(1) * (tensor.GetStride(1))");
        EXPECT_CONTAINS(code, ".SetStride<2, 3>(tensor.GetStride(1), tensor.GetStride(3))");
        EXPECT_CONTAINS(code, "TLOAD(out.tile, __transfer0);");
        EXPECT_NOT_CONTAINS(code, "MultiNd2Nz");
    }
}

TEST(BackendCCEBlockOutOps, MergedLoadPromotesDynamicDimensionProducts)
{
    auto tensor = MakeTensorVar("tensor", {1, -1, -1, -1, -1}, ir::DataType::FP16);
    const auto hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto out = MakeVar("out", MakeTileType({32, 64}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw));
    auto call = MakeCallWithKwargs("block.load", {out, tensor, MakeOffsets({0, 1, 0, 0, 0})},
                                   {{"tile_dims", std::vector<int>{1, 3, 4}}, {"nd_inner", -1}});
    const auto [program, code] = GenerateKernel(
        {MakeTileAssign(out),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, call, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Cube);
    EXPECT_EQ(code, ReadCodegenGolden("merged_products.pypto.cce", {program}));
    EXPECT_CONTAINS(code, "const uint64_t __merged_inner = tensor.GetShape(3);");
    EXPECT_CONTAINS(code, ".SetStride<2, 3>(tensor.GetStride(1), tensor.GetStride(3))");
    EXPECT_CONTAINS(code, "static_cast<uint64_t>(1) * (tensor.GetStride(1))");
}

TEST(BackendCCEBlockOutOps, GeneratesHighDimensionalNzLoadAndStore)
{
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto tile_type = MakeTileType({32, 32}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), nz_hw);
    auto tile = MakeVar("tile", tile_type);
    auto tensor = MakeTensorVar("tensor", {2, 3, 64, 64}, ir::DataType::FP16, ir::Layout::NZ);
    auto offsets = MakeOffsets({1, 2, 16, 16});
    auto load = MakeCall("block.load", {tile, tensor, offsets});
    auto store = MakeCall("block.store", {tensor, tile, offsets});

    const auto [program, generated] = GenerateKernel(
        {MakeTileAssign(tile),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Vector);
    EXPECT_EQ(generated, ReadCodegenGolden("nz_high_rank.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "pto::TileShape2D<half, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "pto::BaseShape2D<half, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "__transfer0.SetStride<0, 1>");
    EXPECT_CONTAINS(generated, ".SetShape<1, 2>");
    EXPECT_CONTAINS(generated, "1 * tensor.GetShape(1) * ((tensor.GetShape(2) + 15) / 16 * 16)");
    EXPECT_CONTAINS(generated, "TLOAD(tile.tile, __transfer0);");
    EXPECT_CONTAINS(generated, "TSTORE(__transfer0, tile.tile);");
}

TEST(BackendCCEBlockOutOps, GeneratesFp8NzLoadAndStore)
{
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto tile = MakeVar("tile",
                        MakeTileType({16, 32}, ir::DataType::FP8E4M3FN, MakeMemRef(ir::MemorySpace::Vec), nz_hw));
    auto tensor = MakeTensorVar("tensor", {64, 64}, ir::DataType::FP8E4M3FN, ir::Layout::NZ);
    auto offsets = MakeOffsets(16, 32);
    auto load = MakeCall("block.load", {tile, tensor, offsets});
    auto store = MakeCall("block.store", {tensor, tile, offsets});

    const auto [program, generated] = GenerateKernel(
        {MakeTileAssign(tile),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Vector);
    EXPECT_EQ(generated, ReadCodegenGolden("nz_fp8.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "pto::TileShape2D<float8_e4m3_t, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "(32 / 32) * ((tensor.GetShape(0) + 15) / 16 * 16) * 32 + 16 * 32 + 32 % 32");
    EXPECT_CONTAINS(generated, "TLOAD(tile.tile, __transfer0);");
    EXPECT_CONTAINS(generated, "TSTORE(__transfer0, tile.tile);");
}

TEST(BackendCCEBlockOutOps, GeneratesPackedFp4NzLoadAndStore)
{
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto tile = MakeVar("tile", MakeTileType({16, 64}, ir::DataType::FP4E2M1, MakeMemRef(ir::MemorySpace::Vec), nz_hw));
    auto tensor = MakeTensorVar("tensor", {70, 130}, ir::DataType::FP4E2M1, ir::Layout::NZ);
    auto offsets = MakeOffsets(48, 64);
    auto load = MakeCall("block.load", {tile, tensor, offsets});
    auto store = MakeCall("block.store", {tensor, tile, offsets});

    const auto [program, generated] = GenerateKernel(
        {MakeTileAssign(tile),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Vector);
    EXPECT_EQ(generated, ReadCodegenGolden("nz_fp4.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "pto::TileShape2D<float4_e2m1x2_t, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "pto::BaseShape2D<float4_e2m1x2_t, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "((tensor.GetShape(1) + 63) / 64 * 64)");
    EXPECT_CONTAINS(generated, "__transfer0Type::Shape __transfer0_shape");
    EXPECT_CONTAINS(generated, ".SetShape<1, 2>");
    EXPECT_CONTAINS(generated, "((64 / 64) * ((tensor.GetShape(0) + 15) / 16 * 16) * 64 + 48 * 64 + 64 % 64) / 2");
    EXPECT_CONTAINS(generated, "TLOAD(tile.tile, __transfer0);");
    EXPECT_CONTAINS(generated, "TSTORE(__transfer0, tile.tile);");
}

TEST(BackendCCEBlockOutOps, RejectsUnsupportedNzTileLayoutAndTranspose)
{
    auto tensor = MakeTensorVar("tensor", {64, 64}, ir::DataType::FP16, ir::Layout::NZ);
    auto nd_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::none_box, 0);
    auto nd_tile = MakeVar("nd_tile",
                           MakeTileType({32, 32}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), nd_hw));
    auto nd_load = MakeCall("block.load", {nd_tile, tensor, MakeOffsets(0, 0)});
    EXPECT_THROW(RunCodegen("block.load", nd_load), npu::tile_fwk::Error);

    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto nz_tile = MakeVar("nz_tile",
                           MakeTileType({32, 32}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), nz_hw));
    auto transpose_load = MakeCallWithKwargs("block.load", {nz_tile, tensor, MakeOffsets(0, 0)},
                                             {{"is_transpose", true}});
    EXPECT_THROW(RunCodegen("block.load", transpose_load), npu::tile_fwk::Error);
}

TEST(BackendCCEBlockOutOps, RejectsMisalignedNzTransferWindow)
{
    auto tensor = MakeTensorVar("tensor", {64, 64}, ir::DataType::FP16, ir::Layout::NZ);
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto make_load = [&](const std::vector<int64_t>& tile_shape, int64_t col_offset) {
        auto tile = MakeVar("tile",
                            MakeTileType(tile_shape, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), nz_hw));
        return MakeCall("block.load", {tile, tensor, MakeOffsets(0, col_offset)});
    };

    EXPECT_THROW(RunCodegen("block.load", make_load({24, 32}, 0)), npu::tile_fwk::Error);
    EXPECT_THROW(RunCodegen("block.load", make_load({32, 24}, 0)), npu::tile_fwk::Error);
    EXPECT_THROW(RunCodegen("block.load", make_load({32, 32}, 8)), npu::tile_fwk::Error);
}

TEST(BackendCCEBlockOutOps, PadsNonAlignedNzTensorShapeAndRejectsInvalidOffsetRank)
{
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 512);
    auto tile = MakeVar("tile", MakeTileType({16, 16}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), nz_hw));

    auto generate_load = [&](const std::vector<int64_t>& tensor_shape, const std::vector<int64_t>& offsets) {
        auto tensor = MakeTensorVar("tensor", tensor_shape, ir::DataType::FP16, ir::Layout::NZ);
        auto load = MakeCall("block.load", {tile, tensor, MakeOffsets(offsets)});
        return GenerateKernel({MakeTileAssign(tile), std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{},
                                                                                            load, ir::Span::Unknown())},
                              {tensor}, ir::SectionKind::Vector);
    };

    const auto [program, generated] = generate_load({2, 3, 70, 50}, {1, 2, 64, 48});
    EXPECT_EQ(generated, ReadCodegenGolden("nz_padded.pypto.cce", {program}));
    EXPECT_CONTAINS(generated, "pto::TileShape2D<half, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "pto::BaseShape2D<half, pto::DYNAMIC, pto::DYNAMIC, Layout::NZ>");
    EXPECT_CONTAINS(generated, "((tensor.GetShape(3) + 15) / 16 * 16)");
    EXPECT_CONTAINS(generated, "(48 / 16) * ((tensor.GetShape(2) + 15) / 16 * 16) * 16 + 64 * 16 + 48 % 16");

    auto tensor = MakeTensorVar("high_dim_tensor", {2, 3, 64, 64}, ir::DataType::FP16, ir::Layout::NZ);
    auto load = MakeCall("block.load", {tile, tensor, MakeOffsets(0, 0)});
    EXPECT_THROW(RunCodegen("block.load", load), npu::tile_fwk::Error);
}

TEST(BackendCCEBlockOutOps, RejectsUnsafeAccNzDirectStoreWindow)
{
    auto tensor = MakeTensorVar("tensor", {64, 64}, ir::DataType::FP32, ir::Layout::NZ);
    auto nz_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::row_major, 1024);
    auto unsafe_tile = MakeVar("unsafe",
                               MakeTileType({32, 16}, ir::DataType::FP32, MakeMemRef(ir::MemorySpace::Acc), nz_hw));
    auto unsafe_store = MakeCall("block.store", {tensor, unsafe_tile, MakeOffsets(0, 0)});
    EXPECT_THROW(RunCodegen("block.store", unsafe_store), npu::tile_fwk::Error);

    auto safe_tile = MakeVar("safe",
                             MakeTileType({32, 8}, ir::DataType::FP32, MakeMemRef(ir::MemorySpace::Acc), nz_hw));
    auto safe_store = MakeCall("block.store", {tensor, safe_tile, MakeOffsets(0, 0)});
    auto offsets = std::dynamic_pointer_cast<const ir::MakeTuple>(safe_store->args_[2]);
    auto tensor_type = ir::As<ir::TensorType>(tensor->GetType());
    EXPECT_NO_THROW(cce::ValidateNZTransfer("block.store", safe_store, safe_tile, offsets, tensor_type));
}

TEST(BackendCCEBlockOutOps, ComputesNzInnerColsFromDtype)
{
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::INT8), 32);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP8E4M3FN), 32);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP8E5M2), 32);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP8E8M0), 32);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::HF8), 32);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP4E2M1), 64);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP4E1M2), 64);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP16), 16);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::FP32), 8);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::INT64), 4);
    EXPECT_EQ(cce::GetNZInnerCols(ir::DataType::HF4), 64);
}

TEST(BackendCCEBlockOutOps, InfersHighDimensionalMxScaleLoadFromDestinationAndOrder)
{
    auto zz_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto nn_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::col_major, 32);
    auto zz_tile = MakeTileType({64, 6}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), zz_hw);
    auto nn_tile = MakeTileType({6, 64}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), nn_hw);

    const auto [a_program, a_code] = GenerateMxLoadKernel(
        MakeTensorVar("scale_a", {2, 64, 3, 3, 2}, ir::DataType::FP8E8M0), MakeVar("out_a", zz_tile), {1, 4, 2, 1, 0},
        {{"tile_dims", std::vector<int>{1, 3}}});
    EXPECT_EQ(a_code, ReadCodegenGolden("mx_high_rank_a.pypto.cce", {a_program}));
    EXPECT_CONTAINS(a_code, "pto::TileShape2D<float8_e8m0_t");
    EXPECT_CONTAINS(a_code, "Layout::MX_A_ND");
    EXPECT_CONTAINS(a_code, "pto::Stride<1, 1, -1, -1, 1>");
    EXPECT_CONTAINS(a_code, ".SetStride<2, 3>(scale_a.GetStride(1), scale_a.GetStride(3))");
    EXPECT_CONTAINS(a_code,
                    "TASSIGN(__transfer0, scale_a.data() + (1 * (scale_a.GetStride(0)) + 4 * (scale_a.GetStride(1))");
    EXPECT_CONTAINS(a_code, "TLOAD(out_a.tile, __transfer0);");

    const auto [b_program, b_code] = GenerateMxLoadKernel(
        MakeTensorVar("scale_b", {2, 64, 3, 3, 2}, ir::DataType::FP8E8M0), MakeVar("out_b", nn_tile), {1, 4, 2, 1, 0},
        {{"tile_dims", std::vector<int>{1, 3}}, {"is_transpose", true}});
    EXPECT_EQ(b_code, ReadCodegenGolden("mx_high_rank_b.pypto.cce", {b_program}));
    EXPECT_CONTAINS(b_code, "Layout::MX_B_DN");
    EXPECT_CONTAINS(b_code, "TLOAD(out_b.tile, __transfer0);");
}

TEST(BackendCCEBlockOutOps, InfersAllMxScaleLayouts)
{
    auto zz_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto nn_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::col_major, 32);
    auto zz_tile = MakeTileType({64, 6}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), zz_hw);
    auto nn_tile = MakeTileType({6, 64}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), nn_hw);

    auto infer = [&](const std::vector<int64_t>& tensor_shape, const ir::TypePtr& tile,
                     const std::vector<int64_t>& offsets, bool is_transpose) {
        std::vector<std::pair<std::string, std::any>> kwargs{{"tile_dims", std::vector<int>{0, 1}}};
        if (is_transpose) {
            kwargs.emplace_back("is_transpose", true);
        }
        return GenerateMxLoadKernel(MakeTensorVar("scale", tensor_shape, ir::DataType::FP8E8M0), MakeVar("out", tile),
                                    offsets, kwargs);
    };

    const auto [a_nd_program, a_nd] = infer({64, 3, 2}, zz_tile, {4, 1, 0}, false);
    const auto [a_dn_program, a_dn] = infer({3, 64, 2}, zz_tile, {1, 4, 0}, true);
    const auto [b_nd_program, b_nd] = infer({3, 64, 2}, nn_tile, {1, 4, 0}, false);
    const auto [b_dn_program, b_dn] = infer({64, 3, 2}, nn_tile, {4, 1, 0}, true);

    std::string generated;
    AppendCodegenSection(generated, "MX A ND", a_nd);
    AppendCodegenSection(generated, "MX A DN", a_dn);
    AppendCodegenSection(generated, "MX B ND", b_nd);
    AppendCodegenSection(generated, "MX B DN", b_dn);
    EXPECT_EQ(generated, ReadCodegenGolden("mx_scale_layouts.pypto.cce",
                                           {a_nd_program, a_dn_program, b_nd_program, b_dn_program}));
}

TEST(BackendCCEBlockOutOps, InfersMxScaleLoadWithMiddleGroupAxis)
{
    auto nn_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::col_major, 32);
    auto nn_tile = MakeTileType({6, 64}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), nn_hw);

    const auto [program, generated] = GenerateMxLoadKernel(
        MakeTensorVar("scale", {2, 3, 3, 64, 2}, ir::DataType::FP8E8M0), MakeVar("out", nn_tile), {1, 1, 1, 4, 0},
        {{"tile_dims", std::vector<int>{1, 3}}});
    EXPECT_EQ(generated, ReadCodegenGolden("mx_middle_group.pypto.cce", {program}));
    EXPECT_CONTAINS(generated, "Layout::MX_B_ND");
    EXPECT_CONTAINS(generated, ".SetStride<2, 3>(scale.GetStride(1), scale.GetStride(3))");
    EXPECT_CONTAINS(generated, "1 * (scale.GetStride(2)) + 4 * (scale.GetStride(3))");
}

TEST(BackendCCEBlockOutOps, Hif4LoadRequiresTwoSourceAxes)
{
    auto hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto tile = MakeVar("out", MakeTileType({128, 8}, ir::DataType::UINT8, MakeMemRef(ir::MemorySpace::Mat), hw));
    for (auto layout :
         {ir::Layout::HIF4_A_ZZ, ir::Layout::HIF4_B_NN, ir::Layout::HIF4_SCALE_ND, ir::Layout::HIF4_SCALE_DN}) {
        auto vector = MakeTensorVar("scale", {128}, ir::DataType::UINT8, layout);
        EXPECT_THROW(GenerateMxLoadKernel(vector, tile, {0}), npu::tile_fwk::Error);
    }
}

// An HIF4_A_ZZ / HIF4_B_NN scale sub-block: the GlobalTensor stride must come from the
// FULL source (not the destination tile), and the start address must use the uint8 patch
// formula nonK*skcFull + kOff*16 -- otherwise a sub-block / K-tiled read gets the wrong
// scale from the second fractal block on.
TEST(BackendCCEBlockOutOps, Hif4FractalScaleSubBlockUsesFullSourceStrideAndPatchStart)
{
    auto zz_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto nn_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::col_major, 32);

    // A_ZZ: declared [M=128, skc=16]; read 2 groups at K offset 8 -> batch stride = cols(16).
    auto a_tile = MakeTileType({128, 8}, ir::DataType::UINT8, MakeMemRef(ir::MemorySpace::Mat), zz_hw);
    const auto [a_program, a_code] = GenerateMxLoadKernel(
        MakeTensorVar("scale_a", {128, 16}, ir::DataType::UINT8, ir::Layout::HIF4_A_ZZ), MakeVar("out_a", a_tile),
        {0, 8});
    EXPECT_EQ(a_code, ReadCodegenGolden("hif4_subblock_a.pypto.cce", {a_program}));
    EXPECT_CONTAINS(a_code, "Layout::HIF4_A_ZZ");
    EXPECT_CONTAINS(a_code, "(scale_a.GetShape(0), scale_a.GetShape(1))");
    EXPECT_CONTAINS(a_code, "scale_a.data() + (0) * (scale_a.GetShape(1)) + (8) * 16");

    // B_NN: declared [skc=16, N=128]; read at K(rows) offset 8 -> batch stride = rows(16).
    auto b_tile = MakeTileType({8, 128}, ir::DataType::UINT8, MakeMemRef(ir::MemorySpace::Mat), nn_hw);
    const auto [b_program, b_code] = GenerateMxLoadKernel(
        MakeTensorVar("scale_b", {16, 128}, ir::DataType::UINT8, ir::Layout::HIF4_B_NN), MakeVar("out_b", b_tile),
        {8, 0});
    EXPECT_EQ(b_code, ReadCodegenGolden("hif4_subblock_b.pypto.cce", {b_program}));
    EXPECT_CONTAINS(b_code, "Layout::HIF4_B_NN");
    EXPECT_CONTAINS(b_code, "(scale_b.GetShape(0), scale_b.GetShape(1))");
    EXPECT_CONTAINS(b_code, "scale_b.data() + (0) * (scale_b.GetShape(0)) + (8) * 16");
}

// One tensor read with two layouts gets one declaration per layout -- the second one named
// "__v1" -- and each load binds the one matching its own layout.
TEST(BackendCCEBlockOutOps, InfersMxLayoutPerLoadForSameTensor)
{
    auto tensor = MakeTensorVar("scale", {64, 32, 2}, ir::DataType::FP8E8M0);
    auto zz_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto nn_hw = ir::HardwareInfo(ir::TileLayout::col_major, ir::TileLayout::col_major, 32);
    auto zz_tile = MakeTileType({64, 64}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), zz_hw);
    auto nn_tile = MakeTileType({64, 64}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), nn_hw);
    auto out_a = MakeVar("out_a", zz_tile);
    auto out_b = MakeVar("out_b", nn_tile);

    auto a_load = MakeCallWithKwargs("block.load", {out_a, tensor, MakeOffsets({0, 0, 0})},
                                     {{"tile_dims", std::vector<int>{0, 1}}});
    auto b_load = MakeCallWithKwargs("block.load", {out_b, tensor, MakeOffsets({0, 0, 0})},
                                     {{"tile_dims", std::vector<int>{0, 1}}, {"is_transpose", true}});
    const auto [program, generated] = GenerateKernel(
        {MakeTileAssign(out_a), MakeTileAssign(out_b),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, a_load, ir::Span::Unknown()),
         std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, b_load, ir::Span::Unknown())},
        {tensor}, ir::SectionKind::Cube);
    EXPECT_EQ(generated, ReadCodegenGolden("mx_per_load.pypto.cce", {program}));
    EXPECT_CONTAINS(generated, ", Layout::MX_A_ND>;");
    EXPECT_CONTAINS(generated, ", Layout::MX_B_DN>;");
    EXPECT_CONTAINS(generated, "TLOAD(out_a.tile, __transfer0);");
    EXPECT_CONTAINS(generated, "TLOAD(out_b.tile, __transfer1);");
}

// The inferred MX view is a GlobalTensor declaration hoisted to the prologue; each load resizes
// and rebinds that one instance rather than emitting a view of its own.
TEST(BackendCCEBlockOutOps, HoistsInferredMxViewToPrologue)
{
    auto zz_hw = ir::HardwareInfo(ir::TileLayout::row_major, ir::TileLayout::row_major, 32);
    auto tile_type = MakeTileType({64, 2}, ir::DataType::FP8E8M0, MakeMemRef(ir::MemorySpace::Mat), zz_hw);

    const auto [program, generated] = GenerateMxLoadKernel(MakeTensorVar("scale", {64, 1, 2}, ir::DataType::FP8E8M0),
                                                           MakeVar("tile", tile_type), {0, 0, 0},
                                                           {{"tile_dims", std::vector<int>{0, 1}}});
    EXPECT_EQ(generated, ReadCodegenGolden("mx_prologue.pypto.cce", {program}));
    EXPECT_CONTAINS(generated,
                    "using __transfer0Type = pto::GlobalTensor<float8_e8m0_t, pto::TileShape2D<float8_e8m0_t");
    EXPECT_CONTAINS(generated, "__transfer0.SetShape<2, 3>");
    EXPECT_CONTAINS(generated, "TLOAD(tile.tile, __transfer0);");
}

TEST(BackendCCEBlockOutOps, Store)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType();
    auto tile_type = MakeTileType();
    auto tensor_var = MakeVar("tensor", tensor_type);
    auto tile_var = MakeVar("tile", tile_type);
    auto call = MakeCall("block.store", {tensor_var, tile_var, MakeOffsets(0, 0)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("store.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0, tensor.data() + ");
    EXPECT_CONTAINS(code, "TSTORE(__transfer0, tile.tile);");
}

TEST(BackendCCEBlockOutOps, GeneratesLoadAndStoreThroughFullCodegen)
{
    auto tensor = MakeTensorVar("tensor", {32, 32}, ir::DataType::FP16);
    auto tile_type = MakeTileType({16, 16}, ir::DataType::FP16);
    auto tile = MakeVar("tile", tile_type);
    auto make_tile = std::make_shared<const ir::Call>("block.make_mutex_tile", MakeTileOperands(tile_type), tile_type,
                                                      ir::Span::Unknown());
    auto tile_assign = std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{tile}, make_tile,
                                                              ir::Span::Unknown());
    auto offsets = MakeOffsets(0, 0);
    auto load = std::make_shared<const ir::Call>("block.load", std::vector<ir::ExprPtr>{tile, tensor, offsets},
                                                 ir::Span::Unknown());
    auto store = std::make_shared<const ir::Call>("block.store", std::vector<ir::ExprPtr>{tensor, tile, offsets},
                                                  ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            tile_assign, std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, load, ir::Span::Unknown()),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{}, store, ir::Span::Unknown())},
        ir::Span::Unknown());

    codegen::CCECodegen codegen(ir::SectionKind::Vector);
    const auto program = MakeProgram(body, {tensor});
    auto generated = codegen.GenerateSingle(program, npu::tile_fwk::NPUArch::DAV_3510);
    EXPECT_EQ(generated, ReadCodegenGolden("load_store.pypto.cce", {program}));

    EXPECT_CONTAINS(generated, "TASSIGN(__transfer0, tensor.data() + ");
    EXPECT_CONTAINS(generated, "TLOAD(tile");
    EXPECT_CONTAINS(generated, "TSTORE(__transfer0, tile");
}

TEST(BackendCCEBlockOutOps, StoreWithPhase)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType();
    auto tile_type = MakeTileType();
    auto call = MakeCallWithKwargs(
        "block.store", {MakeVar("tensor", tensor_type), MakeVar("tile", tile_type), MakeOffsets(0, 0)}, {{"phase", 1}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "STPhase::Partial");
    EXPECT_CONTAINS(code, "TSTORE<");
}

TEST(BackendCCEBlockOutOps, StoreWithPreQuant)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType({32, 32}, ir::DataType::FP16);
    auto tile_type = MakeTileType();
    auto call = MakeCall("block.store", {MakeVar("tensor", tensor_type), MakeVar("tile", tile_type), MakeOffsets(0, 0),
                                         MakeConstInt(42)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "static_cast<uint64_t>(42)");
    EXPECT_CONTAINS(code, "TSTORE<");
}

TEST(BackendCCEBlockOutOps, StoreWithPreQuantInt8)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType({32, 32}, ir::DataType::INT8);
    auto tile_type = MakeTileType();
    auto call = MakeCall("block.store", {MakeVar("tensor", tensor_type), MakeVar("tile", tile_type), MakeOffsets(0, 0),
                                         MakeConstInt(42)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "(1ULL << 46)");
    EXPECT_CONTAINS(code, "TSTORE<");
}

TEST(BackendCCEBlockOutOps, StoreWithReluPreMode)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto tensor_type = MakeTensorType();
    auto tile_type = MakeTileType();
    auto call = MakeCallWithKwargs("block.store",
                                   {MakeVar("tensor", tensor_type), MakeVar("tile", tile_type), MakeOffsets(0, 0)},
                                   {{"relu_pre_mode", 0}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "ReluPreMode::NormalRelu");
    EXPECT_CONTAINS(code, "AtomicType::AtomicNone");
}

TEST(BackendCCEBlockOutOps, StoreWithAtomic)
{
    for (auto dtype : {ir::DataType::FP32, ir::DataType::FP16, ir::DataType::BF16, ir::DataType::INT32,
                       ir::DataType::INT16, ir::DataType::INT8}) {
        TestableCCECodegen codegen(ir::SectionKind::Vector);
        auto tensor_type = MakeTensorType({32, 32}, dtype);
        auto tile_type = MakeTileType({16, 16}, dtype);
        auto call = MakeCallWithKwargs("block.store",
                                       {MakeVar("tensor", tensor_type), MakeVar("tile", tile_type), MakeOffsets(0, 0)},
                                       {{"atomic", 1}});
        auto* info = BackendCCE::Instance().GetOpInfo("block.store");
        ASSERT_NE(info, nullptr);
        info->codegenFunc(call, codegen);
        auto code = codegen.GetEmittedCode();
        EXPECT_CONTAINS(code, "set_atomic_add();");
        EXPECT_CONTAINS(code, "set_atomic_none();");
    }
}

TEST(BackendCCEBlockOutOps, StoreWithScalingTile)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto tensor_type = MakeTensorType();
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCall("block.store", {MakeVar("tensor", tensor_type), MakeVar("tile", acc_tile), MakeOffsets(0, 0),
                                         MakeVar("fp", scaling_tile)});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("store_scale.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "TASSIGN(__transfer0, tensor.data() + ");
    EXPECT_CONTAINS(code, "TSTORE<");
    EXPECT_CONTAINS(code, ">(__transfer0, tile.tile, fp.tile);");
}

TEST(BackendCCEBlockOutOps, StoreWithScalingTileAndAtomicAdd)
{
    auto src = MakeVar("tile", MakeTileType({16, 16}, ir::DataType::FP32, MakeMemRef(ir::MemorySpace::Acc)));
    auto fp = MakeVar("fp", MakeTileType({1, 16}, ir::DataType::INT64, MakeMemRef(ir::MemorySpace::Scaling)));
    auto dst = MakeVar("tensor", MakeTensorType({16, 16}, ir::DataType::INT8));
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    for (bool withRelu : {false, true}) {
        TestableCCECodegen codegen(ir::SectionKind::Cube);
        std::vector<std::pair<std::string, std::any>> kwargs{{"atomic", static_cast<int>(ir::AtomicType::AtomicAdd)}};
        if (withRelu) {
            kwargs.emplace_back("relu_pre_mode", 0);
        }
        auto call = MakeCallWithKwargs("block.store", {dst, src, MakeOffsets(0, 0), fp}, kwargs);
        info->codegenFunc(call, codegen);
        auto code = codegen.GetEmittedCode();
        const auto golden = withRelu ? "store_atomic_relu.pypto.cce" : "store_atomic.pypto.cce";
        EXPECT_EQ(code, ReadCodegenGolden(golden, {call}));
        if (withRelu) {
            EXPECT_CONTAINS(code, "AtomicType::AtomicAdd, ReluPreMode::NormalRelu>(__transfer0, tile.tile, fp.tile)");
        } else {
            EXPECT_CONTAINS(code, "AtomicType::AtomicAdd>(__transfer0, tile.tile, fp.tile)");
        }
    }
}

TEST(BackendCCEBlockOutOps, StoreWithScalingTileAndPhase)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto tensor_type = MakeTensorType();
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs(
        "block.store",
        {MakeVar("tensor", tensor_type), MakeVar("tile", acc_tile), MakeOffsets(0, 0), MakeVar("fp", scaling_tile)},
        {{"phase", static_cast<int>(ir::STPhase::Final)}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("store_phase.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "TSTORE<STPhase::Final,");
    EXPECT_CONTAINS(code, ">(__transfer0, tile.tile, fp.tile);");
}

TEST(BackendCCEBlockOutOps, StoreWithScalingTileAndReluPhase)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto tensor_type = MakeTensorType();
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs(
        "block.store",
        {MakeVar("tensor", tensor_type), MakeVar("tile", acc_tile), MakeOffsets(0, 0), MakeVar("fp", scaling_tile)},
        {{"phase", static_cast<int>(ir::STPhase::Final)}, {"relu_pre_mode", 0}});
    auto* info = BackendCCE::Instance().GetOpInfo("block.store");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_EQ(code, ReadCodegenGolden("store_relu_phase.pypto.cce", {call}));
    EXPECT_CONTAINS(code, "TSTORE<STPhase::Final,");
    EXPECT_CONTAINS(code, "AtomicType::AtomicNone");
    EXPECT_CONTAINS(code, "ReluPreMode::NormalRelu");
    EXPECT_CONTAINS(code, ">(__transfer0, tile.tile, fp.tile);");
}

TEST(BackendCCEBlockOutOps, Move)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.move", {MakeVar("dst", tile), MakeVar("src", tile)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<");
    EXPECT_CONTAINS(code, "decltype(dst.tile)");
    EXPECT_CONTAINS(code, "decltype(src.tile)");
    EXPECT_CONTAINS(code, "(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, MoveWithPhase)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"phase", static_cast<int>(ir::STPhase::Final)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<STPhase::Final,");
}

TEST(BackendCCEBlockOutOps, MoveWithOffset)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.move", {MakeVar("dst", tile), MakeVar("src", tile), MakeOffsets(2, 4)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TEXTRACT<decltype(dst.tile), decltype(src.tile)>(dst.tile, src.tile, 2, 4);");
}

TEST(BackendCCEBlockOutOps, MoveWithOffsetAndPreQuant)
{
    auto dst = MakeTileType({16, 16}, ir::DataType::INT8);
    auto src = MakeTileType({32, 32}, ir::DataType::FP32);
    auto call = MakeCall("block.move", {MakeVar("dst", dst), MakeVar("src", src), MakeOffsets(2, 4), MakeConstInt(99)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TEXTRACT<");
    EXPECT_CONTAINS(code, "static_cast<uint64_t>(99)");
    EXPECT_CONTAINS(code, ", 2, 4);");
}

TEST(BackendCCEBlockOutOps, MoveWithAccToVecMode)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"acc_to_vec_mode", 0}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "AccToVecMode::SingleModeVec0");
}

TEST(BackendCCEBlockOutOps, MoveWithDualModeSplitMAlignsValidShape)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::DualModeSplitM)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "AccToVecMode::DualModeSplitM");
    EXPECT_CONTAINS(code, "src.tile.SetValidShape((src.tile.GetValidRow() + 1) / 2 * 2, src.tile.GetValidCol());");
}

TEST(BackendCCEBlockOutOps, MoveWithDualModeSplitNAlignsValidShape)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::DualModeSplitN)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "AccToVecMode::DualModeSplitN");
    EXPECT_CONTAINS(code, "src.tile.SetValidShape(src.tile.GetValidRow(), (src.tile.GetValidCol() + 31) / 32 * 32);");
}

TEST(BackendCCEBlockOutOps, MoveWithSingleModeVec1NoAlignment)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::SingleModeVec1)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "AccToVecMode::SingleModeVec1");
    EXPECT_NOT_CONTAINS(code, "SetValidShape");
}

TEST(BackendCCEBlockOutOps, MoveWithReluPreMode)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)}, {{"relu_pre_mode", 0}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "ReluPreMode::NormalRelu");
}

TEST(BackendCCEBlockOutOps, MoveWithPreQuant)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.move", {MakeVar("dst", tile), MakeVar("src", tile), MakeConstInt(99)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "static_cast<uint64_t>(99)");
}

TEST(BackendCCEBlockOutOps, MoveWithPreQuantInt8)
{
    auto int8_tile = MakeTileType({16, 16}, ir::DataType::INT8);
    auto tile = MakeTileType();
    auto call = MakeCall("block.move", {MakeVar("dst", int8_tile), MakeVar("src", tile), MakeConstInt(99)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "(1ULL << 46)");
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTile)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCall("block.move",
                         {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code,
                    "TMOV<decltype(dst.tile), decltype(src.tile), decltype(fp.tile)>(dst.tile, src.tile, fp.tile);");
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileAccToMatOffset)
{
    auto mat_memref = MakeMemRef(ir::MemorySpace::Mat);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto mat_tile = MakeTileType({16, 16}, ir::DataType::INT8, mat_memref);
    auto acc_tile = MakeTileType({32, 32}, ir::DataType::FP32, acc_memref);
    auto scaling_tile = MakeTileType({1, 16}, ir::DataType::INT64, scaling_memref);
    auto call = MakeCallWithKwargs(
        "block.move",
        {MakeVar("dst", mat_tile), MakeVar("src", acc_tile), MakeOffsets(2, 4), MakeVar("fp", scaling_tile)},
        {{"phase", static_cast<int>(ir::STPhase::Final)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TEXTRACT<STPhase::Final,");
    EXPECT_CONTAINS(code, "(dst.tile, src.tile, fp.tile, 2, 4);");
}

TEST(BackendCCEBlockOutOps, MoveRejectsDuplicateScaleAndNon2dOffset)
{
    auto tile = MakeTileType();
    auto non_tuple = MakeCall("block.move",
                              {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("fp", tile), MakeConstInt(0)});
    EXPECT_THROW(RunCodegen("block.move", non_tuple), npu::tile_fwk::Error);
    auto non_2d = MakeCall("block.move",
                           {MakeVar("dst", tile), MakeVar("src", tile), MakeOffsets({0}), MakeVar("fp", tile)});
    EXPECT_THROW(RunCodegen("block.move", non_2d), npu::tile_fwk::Error);
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileAccToVecMode)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs("block.move",
                                   {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)},
                                   {{"acc_to_vec_mode", 0}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<");
    EXPECT_CONTAINS(code, "AccToVecMode::SingleModeVec0");
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileReluPreMode)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs("block.move",
                                   {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)},
                                   {{"relu_pre_mode", 0}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<");
    EXPECT_CONTAINS(code, "ReluPreMode::NormalRelu");
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileDualModeThrows)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs("block.move",
                                   {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)},
                                   {{"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::DualModeSplitM)}});
    EXPECT_THROW(RunCodegen("block.move", call), ir::ValueError);
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileSingleModeVec1)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs("block.move",
                                   {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)},
                                   {{"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::SingleModeVec1)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<");
    EXPECT_CONTAINS(code, "AccToVecMode::SingleModeVec1");
}

TEST(BackendCCEBlockOutOps, MoveWithScalingTileAndPhase)
{
    auto vec_memref = MakeMemRef(ir::MemorySpace::Vec);
    auto acc_memref = MakeMemRef(ir::MemorySpace::Acc);
    auto scaling_memref = MakeMemRef(ir::MemorySpace::Scaling);
    auto vec_tile = MakeTileType({16, 16}, ir::DataType::FP16, vec_memref);
    auto acc_tile = MakeTileType({16, 16}, ir::DataType::FP16, acc_memref);
    auto scaling_tile = MakeTileType({16, 16}, ir::DataType::FP16, scaling_memref);
    auto call = MakeCallWithKwargs("block.move",
                                   {MakeVar("dst", vec_tile), MakeVar("src", acc_tile), MakeVar("fp", scaling_tile)},
                                   {{"phase", static_cast<int>(ir::STPhase::Final)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "TMOV<STPhase::Final,");
}

TEST(BackendCCEBlockOutOps, MoveWithPhaseAndAccToVecMode)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.move", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"phase", static_cast<int>(ir::STPhase::Partial)},
                                    {"acc_to_vec_mode", static_cast<int>(ir::AccToVecMode::SingleModeVec0)}});
    auto code = RunCodegen("block.move", call);
    EXPECT_CONTAINS(code, "STPhase::Partial");
    EXPECT_CONTAINS(code, "AccToVecMode::SingleModeVec0");
}
TEST(BackendCCEBlockOutOps, UbCopy)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.ub_copy", {MakeVar("dst", tile), MakeVar("src", tile)});
    auto code = RunCodegen("block.ub_copy", call);
    EXPECT_CONTAINS(code, "TMOV<");
}

TEST(BackendCCEBlockOutOps, SsbufStore)
{
    const auto [program, code] = RunSsbufCodegen("block.ssbuf_store");
    EXPECT_EQ(code, ReadCodegenGolden("ssbuf_store.pypto.cce", {program}));
    EXPECT_EQ(code, RunSsbufCodegen("block.ssbuf_store").second);
    EXPECT_CONTAINS(code, "class SsbufStruct {\npublic:\n    volatile int32_t value;");
    EXPECT_CONTAINS(code, "reinterpret_cast<__ssbuf__ uint32_t*>((uint64_t)(0))");
    EXPECT_CONTAINS(code, "reinterpret_cast<const uint32_t*>(&struct_var)");
    EXPECT_CONTAINS(code, "sizeof(SsbufStruct) / sizeof(uint32_t)");
}

TEST(BackendCCEBlockOutOps, SsbufLoad)
{
    const auto [program, code] = RunSsbufCodegen("block.ssbuf_load");
    EXPECT_EQ(code, ReadCodegenGolden("ssbuf_load.pypto.cce", {program}));
    EXPECT_EQ(code, RunSsbufCodegen("block.ssbuf_load").second);
    EXPECT_CONTAINS(code, "class SsbufStruct {\npublic:\n    volatile int32_t value;");
    EXPECT_CONTAINS(code, "reinterpret_cast<__ssbuf__ uint32_t*>((uint64_t)(0))");
    EXPECT_CONTAINS(code, "reinterpret_cast<uint32_t*>(&struct_var)");
    EXPECT_CONTAINS(code, "sizeof(SsbufStruct) / sizeof(uint32_t)");
}

TEST(BackendCCEBlockOutOps, Fillpad)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.fillpad", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"mode", static_cast<int>(ir::FillPadMode::NORMAL)}});
    EXPECT_CONTAINS(RunCodegen("block.fillpad", call), "TFILLPAD(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, FillpadWithPaddedSource)
{
    ir::HardwareInfo hw;
    hw.pad = ir::TilePad::zero;
    auto tile_with_pad = MakeTileType({16, 16}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Vec), hw);
    const std::pair<ir::FillPadMode, const char*> cases[] = {
        {ir::FillPadMode::NORMAL, "TFILLPAD"},
        {ir::FillPadMode::EXPAND, "TFILLPAD_EXPAND"},
        {ir::FillPadMode::INPLACE, "TFILLPAD_INPLACE"},
    };
    for (const auto& [mode, instruction] : cases) {
        auto call = MakeCallWithKwargs("block.fillpad", {MakeVar("dst", tile_with_pad), MakeVar("src", tile_with_pad)},
                                       {{"mode", static_cast<int>(mode)}});
        auto code = RunCodegen("block.fillpad", call);
        EXPECT_CONTAINS(code, std::string(instruction) + "(dst.tile, src.tile);");
        EXPECT_EQ(code.find("__block_fillpad_src_alias_"), std::string::npos);
    }
}

// The Mat (L1) TFILLPAD entry takes one TileData for both operands.
TEST(BackendCCEBlockOutOps, FillpadMat)
{
    for (auto pad : {ir::TilePad::null, ir::TilePad::zero}) {
        ir::HardwareInfo hw(ir::TileLayout::col_major, ir::TileLayout::row_major, 512, pad);
        auto matTile = MakeTileType({16, 16}, ir::DataType::FP16, MakeMemRef(ir::MemorySpace::Mat), hw);
        auto call = MakeCallWithKwargs("block.fillpad", {MakeVar("dst", matTile), MakeVar("src", matTile)},
                                       {{"mode", static_cast<int>(ir::FillPadMode::NORMAL)}});
        auto code = RunCodegen("block.fillpad", call);
        EXPECT_CONTAINS(code, "TFILLPAD(dst.tile, src.tile);");
    }
}

TEST(BackendCCEBlockOutOps, FillpadInplace)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.fillpad", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"mode", static_cast<int>(ir::FillPadMode::INPLACE)}});
    EXPECT_CONTAINS(RunCodegen("block.fillpad", call), "TFILLPAD_INPLACE(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, FillpadExpand)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.fillpad", {MakeVar("dst", tile), MakeVar("src", tile)},
                                   {{"mode", static_cast<int>(ir::FillPadMode::EXPAND)}});
    EXPECT_CONTAINS(RunCodegen("block.fillpad", call), "TFILLPAD_EXPAND(dst.tile, src.tile);");
}

TEST(BackendCCEBlockOutOps, Gather3Args)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.gather", {MakeVar("out", tile), MakeVar("src", tile), MakeVar("idx", tile)});
    EXPECT_CONTAINS(RunCodegen("block.gather", call), "TGATHER(out.tile, src.tile, idx.tile, idx.tile);");
}

TEST(BackendCCEBlockOutOps, Gather4Args)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.gather",
                         {MakeVar("out", tile), MakeVar("src", tile), MakeVar("idx", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.gather", call), "TGATHER(out.tile, src.tile, idx.tile, tmp.tile);");
}

TEST(BackendCCEBlockOutOps, Gather5ArgsCmp)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs(
        "block.gather",
        {MakeVar("out", tile), MakeVar("src", tile), MakeVar("k", tile), MakeVar("cdst", tile), MakeVar("tmp", tile)},
        {{"cmp_mode", 4}, {"offset", 0}});
    auto code = RunCodegen("block.gather", call);
    EXPECT_CONTAINS(code, "TGATHER<");
    EXPECT_CONTAINS(code, "CmpMode::GT");
}

TEST(BackendCCEBlockOutOps, Gather5ArgsCmpEq)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs(
        "block.gather",
        {MakeVar("out", tile), MakeVar("src", tile), MakeVar("k", tile), MakeVar("cdst", tile), MakeVar("tmp", tile)},
        {{"cmp_mode", 0}, {"offset", 0}});
    auto code = RunCodegen("block.gather", call);
    EXPECT_CONTAINS(code, "CmpMode::EQ");
}

TEST(BackendCCEBlockOutOps, GatherMask)
{
    auto tile = MakeTileType();
    const std::vector<std::pair<int, std::string>> patterns = {
        {1, "P0101"}, {2, "P1010"}, {3, "P0001"}, {4, "P0010"}, {5, "P0100"}, {6, "P1000"}, {7, "P1111"},
    };
    for (const auto& [mode, name] : patterns) {
        auto call = MakeCallWithKwargs("block.gathermask", {MakeVar("out", tile), MakeVar("src", tile)},
                                       {{"pattern_mode", mode}});
        auto code = RunCodegen("block.gathermask", call);
        EXPECT_CONTAINS(code, "MaskPattern::" + name);
        EXPECT_CONTAINS(code, "TGATHER<");
    }
}

TEST(BackendCCEBlockOutOps, Sort32)
{
    auto tile = MakeTileType();
    auto call3 = MakeCall("block.sort32", {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("idx", tile)});
    EXPECT_CONTAINS(RunCodegen("block.sort32", call3), "TSORT32(dst.tile, src.tile, idx.tile);");

    auto call4 = MakeCall("block.sort32",
                          {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("idx", tile), MakeVar("tmp", tile)});
    EXPECT_CONTAINS(RunCodegen("block.sort32", call4), "TSORT32(dst.tile, src.tile, idx.tile, tmp.tile);");
}

TEST(BackendCCEBlockOutOps, Mrgsort)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("block.mrgsort", {MakeVar("dst", tile), MakeVar("src", tile)}, {{"block_len", 16}});
    EXPECT_CONTAINS(RunCodegen("block.mrgsort", call), "TMRGSORT(dst.tile, src.tile, 16);");
}

TEST(BackendCCEBlockOutOps, Mrgsort2)
{
    auto tile = MakeTileType();
    auto call4 = MakeCallWithKwargs(
        "block.mrgsort2", {MakeVar("dst", tile), MakeVar("src0", tile), MakeVar("tmp", tile), MakeVar("src1", tile)},
        {{"exhausted", false}});
    auto code4 = RunCodegen("block.mrgsort2", call4);
    EXPECT_CONTAINS(code4, "MrgSortExecutedNumList");
    EXPECT_CONTAINS(code4, "TMRGSORT_IMPL<");
    EXPECT_CONTAINS(code4, "false");

    auto call5 = MakeCallWithKwargs("block.mrgsort2",
                                    {MakeVar("dst", tile), MakeVar("src0", tile), MakeVar("tmp", tile),
                                     MakeVar("src1", tile), MakeVar("src2", tile)},
                                    {{"exhausted", true}});
    auto code5 = RunCodegen("block.mrgsort2", call5);
    EXPECT_CONTAINS(code5, "true");
    EXPECT_CONTAINS(code5, "decltype(src2.tile)");

    auto call6 = MakeCallWithKwargs("block.mrgsort2",
                                    {MakeVar("dst", tile), MakeVar("src0", tile), MakeVar("tmp", tile),
                                     MakeVar("src1", tile), MakeVar("src2", tile), MakeVar("src3", tile)},
                                    {{"exhausted", false}});
    auto code6 = RunCodegen("block.mrgsort2", call6);
    EXPECT_CONTAINS(code6, "decltype(src3.tile)");
}

TEST(BackendCCEBlockOutOps, Histogram)
{
    auto u16_tile = MakeTileType({16, 16}, ir::DataType::UINT16);
    auto u32_tile = MakeTileType({16, 16}, ir::DataType::UINT32);

    auto callU16Msb = MakeCallWithKwargs("block.histogram",
                                         {MakeVar("dst", u16_tile), MakeVar("src", u16_tile), MakeVar("idx", u16_tile)},
                                         {{"is_msb", true}});
    EXPECT_CONTAINS(RunCodegen("block.histogram", callU16Msb), "HistByte::BYTE_1");

    auto callU16Lsb = MakeCallWithKwargs("block.histogram",
                                         {MakeVar("dst", u16_tile), MakeVar("src", u16_tile), MakeVar("idx", u16_tile)},
                                         {{"is_msb", false}});
    EXPECT_CONTAINS(RunCodegen("block.histogram", callU16Lsb), "HistByte::BYTE_0");

    auto callU32Msb = MakeCallWithKwargs("block.histogram",
                                         {MakeVar("dst", u32_tile), MakeVar("src", u32_tile), MakeVar("idx", u32_tile)},
                                         {{"is_msb", true}});
    EXPECT_CONTAINS(RunCodegen("block.histogram", callU32Msb), "HistByte::BYTE_3");

    auto callU32Lsb = MakeCallWithKwargs("block.histogram",
                                         {MakeVar("dst", u32_tile), MakeVar("src", u32_tile), MakeVar("idx", u32_tile)},
                                         {{"is_msb", false}});
    EXPECT_CONTAINS(RunCodegen("block.histogram", callU32Lsb), "HistByte::BYTE_0");
}

TEST(BackendCCEBlockOutOps, RowReduce)
{
    auto tile = MakeTileType();
    const std::vector<std::pair<int, std::string>> ops = {
        {0, "TROWSUM"},
        {1, "TROWMAX"},
        {2, "TROWMIN"},
        {3, "TROWPROD"},
    };
    for (const auto& [op_type, op_name] : ops) {
        auto call = MakeCallWithKwargs("block.row_reduce",
                                       {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)},
                                       {{"op_type", op_type}});
        EXPECT_CONTAINS(RunCodegen("block.row_reduce", call), op_name + "(dst.tile, tile.tile, tmp.tile);");
    }
}

TEST(BackendCCEBlockOutOps, ColReduce)
{
    auto tile = MakeTileType();
    auto call0 = MakeCallWithKwargs(
        "block.col_reduce", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)}, {{"op_type", 0}});
    EXPECT_CONTAINS(RunCodegen("block.col_reduce", call0), "TCOLSUM(dst.tile, tile.tile, tmp.tile, false);");

    auto call1 = MakeCallWithKwargs(
        "block.col_reduce", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)}, {{"op_type", 1}});
    EXPECT_CONTAINS(RunCodegen("block.col_reduce", call1), "TCOLMAX(dst.tile, tile.tile);");

    auto call2 = MakeCallWithKwargs(
        "block.col_reduce", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)}, {{"op_type", 2}});
    EXPECT_CONTAINS(RunCodegen("block.col_reduce", call2), "TCOLMIN(dst.tile, tile.tile);");

    auto call3 = MakeCallWithKwargs(
        "block.col_reduce", {MakeVar("dst", tile), MakeVar("tile", tile), MakeVar("tmp", tile)}, {{"op_type", 3}});
    EXPECT_CONTAINS(RunCodegen("block.col_reduce", call3), "TCOLPROD(dst.tile, tile.tile);");
}

TEST(BackendCCEBlockOutOps, Quant)
{
    auto tile = MakeTileType();
    auto callSym = MakeCallWithKwargs(
        "block.quant", {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("scale", tile)}, {{"mode", 0}});
    EXPECT_CONTAINS(RunCodegen("block.quant", callSym), "TQUANT<QuantType::INT8_SYM>(dst.tile, src.tile, scale.tile);");

    auto callAsym = MakeCallWithKwargs(
        "block.quant", {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("scale", tile), MakeVar("offset", tile)},
        {{"mode", 1}});
    EXPECT_CONTAINS(RunCodegen("block.quant", callAsym),
                    "TQUANT<QuantType::INT8_ASYM>(dst.tile, src.tile, scale.tile, &offset.tile);");
}

TEST(BackendCCEBlockOutOps, Dequant)
{
    auto tile = MakeTileType();
    auto call = MakeCall("block.dequant",
                         {MakeVar("dst", tile), MakeVar("src", tile), MakeVar("scale", tile), MakeVar("offset", tile)});
    EXPECT_CONTAINS(RunCodegen("block.dequant", call), "TDEQUANT(dst.tile, src.tile, scale.tile, offset.tile);");
}

TEST(BackendCCEBlockOutOps, StructCreate)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    codegen.SetCurrentTargetVar("result");
    auto tile = MakeTileType();
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{tile, tile});
    auto call = std::make_shared<const ir::Call>("struct.create",
                                                 std::vector<ir::ExprPtr>{MakeVar("v0", tile), MakeVar("v1", tile)},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"name", std::string("MyStruct")},
                                                     {"fields", std::vector<std::string>{"f0", "f1"}},
                                                 },
                                                 tuple_type, ir::Span::Unknown());
    auto* info = BackendCCE::Instance().GetOpInfo("struct.create");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "MyStruct result = {");
    EXPECT_CONTAINS(code, ".f0=v0");
    EXPECT_CONTAINS(code, ".f1=v1");
    EXPECT_CONTAINS(code, "};");
}

TEST(BackendCCEBlockOutOps, StructCreateCastsScalarInitializerToFieldType)
{
    TestableCCECodegen codegen(ir::SectionKind::Cube);
    codegen.SetCurrentTargetVar("run_info");
    auto index = MakeScalarType(ir::DataType::INT64);
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{index});
    auto call = std::make_shared<const ir::Call>("struct.create", std::vector<ir::ExprPtr>{MakeVar("work_id", index)},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"name", std::string("RunInfo")},
                                                     {"fields", std::vector<std::string>{"workId"}},
                                                 },
                                                 tuple_type, ir::Span::Unknown());

    auto* info = BackendCCE::Instance().GetOpInfo("struct.create");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);

    EXPECT_CONTAINS(codegen.GetEmittedCode(), ".workId=static_cast<int64_t>(work_id)");
}

TEST(BackendCCEBlockOutOps, GeneratesStructCreateThroughAssignStmt)
{
    auto tile = MakeTileType();
    auto v0 = MakeVar("v0", tile);
    auto v1 = MakeVar("v1", tile);
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{tile, tile});
    auto result = MakeVar("result", tuple_type);
    auto create = std::make_shared<const ir::Call>("struct.create", std::vector<ir::ExprPtr>{v0, v1},
                                                   std::vector<std::pair<std::string, std::any>>{
                                                       {"name", std::string("MyStruct")},
                                                       {"fields", std::vector<std::string>{"f0", "f1"}},
                                                   },
                                                   tuple_type, ir::Span::Unknown());
    auto body = std::make_shared<const ir::SeqStmts>(
        std::vector<ir::StmtPtr>{
            MakeTileAssign(v0), MakeTileAssign(v1),
            std::make_shared<const ir::AssignStmt>(std::vector<ir::VarPtr>{result}, create, ir::Span::Unknown())},
        ir::Span::Unknown());

    codegen::CCECodegen codegen(ir::SectionKind::Vector);
    auto generated = codegen.GenerateSingle(MakeProgram(body), npu::tile_fwk::NPUArch::DAV_3510);

    EXPECT_CONTAINS(generated, "class MyStruct");
    EXPECT_CONTAINS(generated, "MyStruct result = {");
    EXPECT_CONTAINS(generated, ".f0=v0");
    EXPECT_CONTAINS(generated, ".f1=v1");
}

TEST(BackendCCEBlockOutOps, StructSet)
{
    auto tile = MakeTileType();
    auto call = MakeCallWithKwargs("struct.set", {MakeVar("base", tile), MakeVar("value", tile)},
                                   {{"field", std::string("my_field")}});
    auto code = RunCodegen("struct.set", call);
    EXPECT_CONTAINS(code, "base.my_field = value;");
}

TEST(BackendCCEBlockOutOps, StructSet_WithIndex)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto call = MakeCallWithKwargs(
        "struct.set", {MakeVar("base", scalar_type), MakeVar("idx", scalar_type), MakeVar("value", scalar_type)},
        {{"field", std::string("arr")}});
    auto code = RunCodegen("struct.set", call);
    EXPECT_CONTAINS(code, "base.arr[idx] = value;");
}

TEST(BackendCCEBlockOutOps, StructCreate_WithArrayField)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    codegen.SetCurrentTargetVar("result");
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto array_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{scalar_type, scalar_type, scalar_type, scalar_type});
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar_type, array_type});
    auto arr_init = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(0), MakeConstInt(0), MakeConstInt(0), MakeConstInt(0)},
        ir::Span::Unknown());
    auto call = std::make_shared<const ir::Call>("struct.create", std::vector<ir::ExprPtr>{MakeConstInt(42), arr_init},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"name", std::string("MyStruct")},
                                                     {"fields", std::vector<std::string>{"x", "arr"}},
                                                 },
                                                 tuple_type, ir::Span::Unknown());
    auto* info = BackendCCE::Instance().GetOpInfo("struct.create");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "MyStruct result = {");
    EXPECT_CONTAINS(code, ".x=static_cast<int64_t>(42)");
    EXPECT_CONTAINS(code, ".arr={static_cast<int64_t>(0), static_cast<int64_t>(0), static_cast<int64_t>(0), "
                          "static_cast<int64_t>(0)}");
    EXPECT_CONTAINS(code, "};");
}

TEST(BackendCCEBlockOutOps, StructCreate_MultipleArrayFields)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    codegen.SetCurrentTargetVar("result");
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto array_type_2 = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{scalar_type, scalar_type});
    auto array_type_4 = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{scalar_type, scalar_type, scalar_type, scalar_type});
    auto tuple_type = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{array_type_2, array_type_4});
    auto a_init = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{MakeConstInt(1), MakeConstInt(2)},
                                                        ir::Span::Unknown());
    auto b_init = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(10), MakeConstInt(20), MakeConstInt(30), MakeConstInt(40)},
        ir::Span::Unknown());
    auto call = std::make_shared<const ir::Call>("struct.create", std::vector<ir::ExprPtr>{a_init, b_init},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"name", std::string("DualArr")},
                                                     {"fields", std::vector<std::string>{"a", "b"}},
                                                 },
                                                 tuple_type, ir::Span::Unknown());
    auto* info = BackendCCE::Instance().GetOpInfo("struct.create");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "DualArr result = {");
    EXPECT_CONTAINS(code, ".a={static_cast<int64_t>(1), static_cast<int64_t>(2)}");
    EXPECT_CONTAINS(code, ".b={static_cast<int64_t>(10), static_cast<int64_t>(20), static_cast<int64_t>(30), "
                          "static_cast<int64_t>(40)}");
    EXPECT_CONTAINS(code, "};");
}

TEST(BackendCCEBlockOutOps, StructCreate_MixedScalarArray)
{
    TestableCCECodegen codegen(ir::SectionKind::Vector);
    codegen.SetCurrentTargetVar("result");
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto array_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{scalar_type, scalar_type, scalar_type, scalar_type});
    auto tuple_type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{scalar_type, array_type, scalar_type});
    auto arr_init = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{MakeConstInt(0), MakeConstInt(0), MakeConstInt(0), MakeConstInt(0)},
        ir::Span::Unknown());
    auto call = std::make_shared<const ir::Call>("struct.create",
                                                 std::vector<ir::ExprPtr>{MakeConstInt(42), arr_init, MakeConstInt(99)},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"name", std::string("Mixed")},
                                                     {"fields", std::vector<std::string>{"x", "arr", "y"}},
                                                 },
                                                 tuple_type, ir::Span::Unknown());
    auto* info = BackendCCE::Instance().GetOpInfo("struct.create");
    ASSERT_NE(info, nullptr);
    info->codegenFunc(call, codegen);
    auto code = codegen.GetEmittedCode();
    EXPECT_CONTAINS(code, "Mixed result = {");
    EXPECT_CONTAINS(code, ".x=static_cast<int64_t>(42)");
    EXPECT_CONTAINS(code, ".arr={static_cast<int64_t>(0), static_cast<int64_t>(0), static_cast<int64_t>(0), "
                          "static_cast<int64_t>(0)}");
    EXPECT_CONTAINS(code, ".y=static_cast<int64_t>(99)");
    EXPECT_CONTAINS(code, "};");
}

TEST(BackendCCEBlockOutOps, StructSet_WithConstIndex)
{
    auto scalar_type = std::make_shared<const ir::ScalarType>(ir::DataType::INT64);
    auto call = MakeCallWithKwargs("struct.set",
                                   {MakeVar("base", scalar_type), MakeConstInt(2), MakeVar("value", scalar_type)},
                                   {{"field", std::string("arr")}});
    auto code = RunCodegen("struct.set", call);
    EXPECT_CONTAINS(code, "base.arr[2] = value;");
}

} // namespace
} // namespace backend
} // namespace pypto
