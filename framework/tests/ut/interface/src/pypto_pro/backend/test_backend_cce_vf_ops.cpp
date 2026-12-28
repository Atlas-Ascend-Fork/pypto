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
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_cce.h"
#include "backend/common/backend_utils.h"
#include "codegen/cce/cce_codegen.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/op_attr_types.h"
#include "ir/scalar_expr.h"
#include "ir/type.h"
#include "ir/reg_op.h"
#include "pypto_pro/codegen/cce/cce_golden.h"

namespace pypto {
namespace backend {
namespace {

std::string ReadVfCodegenGolden(const std::string& filename, std::initializer_list<ir::IRNodePtr> inputs)
{
    namespace fs = std::filesystem;
    const fs::path relative_path = fs::path("framework/tests/ut/interface/src/pypto_pro/backend") /
                                   "test_backend_cce_vf_ops" / filename;
    fs::path path = fs::path(__FILE__).parent_path() / "test_backend_cce_vf_ops" / filename;
    for (fs::path dir = fs::current_path(); !fs::exists(path) && dir != dir.root_path(); dir = dir.parent_path()) {
        path = dir / relative_path;
    }
    return codegen::CheckIrAndReadCce(path, inputs);
}

using Kwargs = std::vector<std::pair<std::string, std::any>>;

class CapturingCCECodegen final : public codegen::CCECodegen {
public:
    using codegen::CCECodegen::CCECodegen;
    void SetTarget(std::string target)
    {
        target_ = std::move(target);
        currentTargetVar_ = target_;
    }

    [[nodiscard]] std::string GetCurrentResultTarget() const override { return target_; }

    void Emit(const std::string& line) override
    {
        emitted_ += line;
        emitted_ += '\n';
    }

    std::string GetExprAsCode(const ir::ExprPtr& expr) override
    {
        if (auto var = ir::As<ir::Var>(expr)) {
            return var->name_;
        }
        if (auto value = ir::As<ir::ConstInt>(expr)) {
            return std::to_string(value->value_);
        }
        if (auto value = ir::As<ir::ConstFloat>(expr)) {
            return std::to_string(value->value_);
        }
        return codegen::CCECodegen::GetExprAsCode(expr);
    }

    std::string GetVarName(const ir::VarPtr& var) override { return var->name_; }

    [[nodiscard]] const std::string& Emitted() const { return emitted_; }

private:
    std::string target_{"result"};
    std::string emitted_;
};

ir::TypePtr ScalarType(ir::DataType dtype) { return std::make_shared<const ir::ScalarType>(dtype); }

ir::VarPtr MakeMaskVar(const std::string& name, ir::DataType dtype = ir::DataType::UINT32)
{
    auto type = std::make_shared<const ir::RegType>(ir::RegKind::PredReg, dtype);
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::VarPtr MakeRegVar(const std::string& name, ir::DataType dtype = ir::DataType::FP32)
{
    auto type = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, dtype);
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::VarPtr MakeAddrRegVar(const std::string& name, ir::DataType dtype = ir::DataType::INT64)
{
    auto type = std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, dtype);
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::VarPtr MakeUnalignRegVar(const std::string& name)
{
    auto type = std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32);
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::VarPtr MakeTile(const std::string& name, ir::DataType dtype = ir::DataType::FP32)
{
    auto type = std::make_shared<const ir::MutexTileType>(
        ir::TileType(std::vector<int64_t>{16, 16}, dtype, std::optional<ir::MemRefPtr>(std::nullopt),
                     std::optional<ir::TileView>(std::nullopt)),
        0);
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::ExprPtr Int(int64_t value)
{
    return std::make_shared<const ir::ConstInt>(value, ir::DataType::INT64, ir::Span::Unknown());
}

ir::ExprPtr Float(double value)
{
    return std::make_shared<const ir::ConstFloat>(value, ir::DataType::FP32, ir::Span::Unknown());
}

int EnumValue(ir::MergeMode value) { return static_cast<int>(value); }

template <typename Enum>
int EnumValue(Enum value)
{
    return static_cast<int>(value);
}

ir::CallPtr MakeCall(const std::string& name, std::vector<ir::ExprPtr> args = {}, Kwargs kwargs = {},
                     ir::TypePtr callType = nullptr)
{
    if (callType != nullptr) {
        return std::make_shared<const ir::Call>(name, std::move(args), std::move(kwargs), callType,
                                                ir::Span::Unknown());
    }
    return std::make_shared<const ir::Call>(name, std::move(args), std::move(kwargs), ir::Span::Unknown());
}

// The call type of a value-form op is a RegType (single dst) or a TupleType of
// them (dual dst). Tests describe the destination by its data type, so project a
// ScalarType / tuple of ScalarTypes to the register type the parser would deduce.
ir::TypePtr ValueFormResultType(const ir::TypePtr& type)
{
    if (auto scalar = ir::As<ir::ScalarType>(type)) {
        return std::make_shared<const ir::RegType>(ir::RegKind::VecReg, scalar->dtype_);
    }
    if (auto tuple = ir::As<ir::TupleType>(type)) {
        std::vector<ir::TypePtr> elements;
        elements.reserve(tuple->types_.size());
        for (const auto& element : tuple->types_) {
            elements.push_back(ValueFormResultType(element));
        }
        return std::make_shared<const ir::TupleType>(std::move(elements));
    }
    return type;
}

// Value-form SSA: the destination lives on the AssignStmt LHS, not in the call
// arguments. The backend's value-form wrapper synthesizes it from
// GetCurrentResultTarget() and the call's result type, then prepends it before
// the op-specific emitter runs. This fixture therefore only provides the result
// target and the result type; it must not prepend a destination of its own.
// Statement and auxiliary-register ops keep their tile/register source as
// args[0], so their tests stay intact.
bool IsDstFirstVfOp(const std::string& name)
{
    static const std::set<std::string> kNoDst = {
        VF_STORE_ALIGN,
        VF_STORE_UNALIGN,
        VF_STORE_UNALIGN_POST,
        VF_SQUEEZE_STORE_UNALIGN,
        VF_SQUEEZE_STORE_UNALIGN_POST,
        VF_STORE,
        VF_SCATTER,
        VF_LOAD_UNALIGN_PRE,
        VF_LOAD_UNALIGN_INIT,
        VF_UNALIGN_REG_FOR_STORE,
        VF_CREATE_ADDR_REG,
        VF_CLEAR_SPR,
        VF_MEM_BAR,
    };
    return kNoDst.count(name) == 0;
}

std::string Invoke(CapturingCCECodegen& codegen, const ir::CallPtr& call, const std::string& target = "result")
{
    const auto& name = call->name_;
    const std::size_t emitted_size = codegen.Emitted().size();
    const auto* info = BackendCCE::Instance().GetOpInfo(name);
    EXPECT_NE(info, nullptr) << name;
    if (info == nullptr) {
        return "";
    }
    EXPECT_EQ(info->pipe, ir::PipeType::V) << name;
    codegen.SetTarget(target);
    EXPECT_TRUE(info->codegenFunc(call, codegen).empty());
    return codegen.Emitted().substr(emitted_size);
}

std::string Invoke(CapturingCCECodegen& codegen, const std::string& name, std::vector<ir::ExprPtr> args = {},
                   Kwargs kwargs = {}, const std::string& target = "result", ir::TypePtr targetType = nullptr,
                   bool exactResultType = false)
{
    ir::TypePtr callType = nullptr;
    if (IsDstFirstVfOp(name)) {
        if (targetType != nullptr) {
            callType = exactResultType ? targetType : ValueFormResultType(targetType);
        } else {
            callType = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32);
        }
    }
    return Invoke(codegen, MakeCall(name, std::move(args), std::move(kwargs), callType), target);
}

void ExpectContains(const std::string& generated, const std::vector<std::string>& fragments)
{
    for (const auto& fragment : fragments) {
        EXPECT_NE(generated.find(fragment), std::string::npos) << fragment << "\n" << generated;
    }
}

void ExpectInvoke(CapturingCCECodegen& codegen, const std::string& name, const std::vector<std::string>& expected,
                  std::vector<ir::ExprPtr> args = {}, Kwargs kwargs = {}, const std::string& target = "result",
                  ir::TypePtr targetType = nullptr, bool exactResultType = false)
{
    SCOPED_TRACE(name);
    ExpectContains(Invoke(codegen, name, std::move(args), std::move(kwargs), target, targetType, exactResultType),
                   expected);
}

TEST(BackendCCEVFOpsTest, RegistersExpectedVectorFunctionOperations)
{
    const std::vector<std::string> names = {VF_CREATE_MASK,
                                            VF_FULL,
                                            VF_LOAD_ALIGN,
                                            VF_STORE_ALIGN,
                                            VF_MAX,
                                            VF_ADD,
                                            VF_SUB,
                                            VF_AND,
                                            VF_XOR,
                                            VF_OR,
                                            VF_REDUCE_SUM,
                                            VF_REDUCE_MAX,
                                            VF_REDUCE_MIN,
                                            VF_MUL,
                                            VF_MUL_ADD_DST,
                                            VF_DIV,
                                            VF_MULS,
                                            VF_LN,
                                            VF_LOG,
                                            VF_MIN,
                                            VF_EXP,
                                            VF_ABS,
                                            VF_NOT,
                                            VF_SQRT,
                                            VF_RELU,
                                            VF_NEG,
                                            VF_ADDS,
                                            VF_MINS,
                                            VF_MAXS,
                                            VF_LEAKY_RELU,
                                            VF_INTERLEAVE,
                                            VF_PAIR_REDUCE_SUM,
                                            VF_ABS_SUB,
                                            VF_AXPY,
                                            VF_AXPY_ACC,
                                            VF_MUL_DST_ADD,
                                            VF_MUL_DST_ADD_ACC,
                                            VF_PACK,
                                            VF_UNPACK,
                                            VF_PRELU,
                                            VF_SHIFT_LEFT,
                                            VF_SHIFT_RIGHT,
                                            VF_MULL,
                                            VF_ADDC,
                                            VF_SUBC,
                                            VF_EXP_SUB,
                                            VF_ASTYPE,
                                            VF_DE_INTERLEAVE,
                                            VF_SELECT,
                                            VF_UPDATE_MASK,
                                            VF_MEM_BAR,
                                            VF_HISTOGRAMS,
                                            VF_HISTOGRAM_ACC,
                                            VF_EQ,
                                            VF_NE,
                                            VF_LT,
                                            VF_GT,
                                            VF_LE,
                                            VF_GE,
                                            VF_SQUEEZE,
                                            VF_ARANGE,
                                            VF_GATHER,
                                            VF_STORE_UNALIGN,
                                            VF_STORE_UNALIGN_POST,
                                            VF_UNALIGN_REG_FOR_STORE,
                                            VF_CLEAR_SPR,
                                            VF_LOAD_UNALIGN_INIT,
                                            VF_LOAD_UNALIGN_PRE,
                                            VF_LOAD_UNALIGN,
                                            VF_SCATTER,
                                            VF_UNSQUEEZE,
                                            VF_TRUNCATE,
                                            VF_MASK_GEN_WITH_REG_TENSOR,
                                            VF_GET_MASK_SPR,
                                            VF_LOG2,
                                            VF_LOG10,
                                            VF_MULS_CAST,
                                            VF_LOAD,
                                            VF_STORE,
                                            VF_CREATE_ADDR_REG,
                                            VF_MOVE,
                                            VF_MOVE_MERG};

    for (const auto& name : names) {
        const auto* info = BackendCCE::Instance().GetOpInfo(name);
        ASSERT_NE(info, nullptr) << name;
        EXPECT_EQ(info->pipe, ir::PipeType::V) << name;
        EXPECT_TRUE(static_cast<bool>(info->codegenFunc)) << name;
    }
}

TEST(BackendCCEVFOpsTest, EmitsDeclarationsMasksBroadcastsAndMoves)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp = MakeRegVar("fp");
    auto s4 = MakeRegVar("s4", ir::DataType::INT4);
    auto mask = MakeMaskVar("mask");
    auto mask2 = MakeMaskVar("mask2", ir::DataType::UINT32);
    auto addr = MakeAddrRegVar("addr", ir::DataType::INT64);

    // Value-form: the declaration and name registration are synthesized by
    // codegen's assignment dispatch (VisitExpr_(CallPtr)), not by the backend
    // emitter, so invoking the backend directly neither emits nor registers.

    ExpectInvoke(codegen, VF_CREATE_MASK, {"mask = pset_b8(PAT_VL16);"}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::VL16)}, {"dtype", ir::DataType::INT8}}, "mask");
    ExpectInvoke(codegen, VF_CREATE_MASK, {"mask2 = pset_b16(PAT_ALL);"}, {}, {{"dtype", ir::DataType::FP16}}, "mask2");
    ExpectInvoke(codegen, VF_CREATE_MASK, {"mask_default = pset_b32(PAT_ALL);"}, {}, {}, "mask_default");
    ExpectInvoke(codegen, VF_CREATE_MASK, {"pset_b8("}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::ALL)}, {"dtype", ir::DataType::FP8E4M3FN}}, "mask_fp8");
    ExpectInvoke(codegen, VF_CREATE_MASK, {"pset_b8("}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::ALL)}, {"dtype", ir::DataType::FP4E2M1}}, "mask_fp4");
    // b64 (INT64/UINT64): pset_b32 + punpack(LOWER)
    ExpectInvoke(codegen, VF_CREATE_MASK, {"pset_b32(", "punpack(", "LOWER"}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::ALL)}, {"dtype", ir::DataType::INT64}}, "mask_i64");
    // b64 H pattern remapped to VL16 before pset_b32 + punpack
    ExpectInvoke(codegen, VF_CREATE_MASK, {"pset_b32(PAT_VL16)", "punpack("}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::H)}, {"dtype", ir::DataType::INT64}}, "mask_i64_h");
    // b64 Q pattern remapped to VL8 before pset_b32 + punpack
    ExpectInvoke(codegen, VF_CREATE_MASK, {"pset_b32(PAT_VL8)", "punpack("}, {},
                 {{"pattern", EnumValue(ir::MaskPattern::Q)}, {"dtype", ir::DataType::UINT64}}, "mask_u64_q");
    // The destination declaration is synthesized by the value-form wrapper; these
    // cases assert only the emitted mask initialization.

    ExpectInvoke(codegen, VF_FULL, {"vbr(fp, 2.500000);"}, {Float(2.5)}, {}, "fp");
    // full rejects MERGING on current device (vdup/vbr have no merging form)
    EXPECT_ANY_THROW(Invoke(codegen, VF_FULL, {Float(1.0), mask}, {{"mode", EnumValue(ir::MergeMode::MERGING)}}));
    ExpectInvoke(codegen, VF_FULL, {"POS_HIGHEST", "MODE_ZEROING"}, {s4},
                 {{"pos", EnumValue(ir::DuplicatePos::HIGHEST)}}, "s4");

    ExpectInvoke(codegen, VF_CREATE_ADDR_REG, {"AddrReg addr = _vag_b32_2((4) * 2, (8) * 2);"}, {Int(4), Int(8)},
                 {{"dtype", ir::DataType::INT64}}, "addr");
    // UINT64 doubles the strides like INT64 (the AddrReg itself is b32).
    ExpectInvoke(codegen, VF_CREATE_ADDR_REG, {"AddrReg addr_u64 = _vag_b32_2((4) * 2, (8) * 2);"}, {Int(4), Int(8)},
                 {{"dtype", ir::DataType::UINT64}}, "addr_u64");
    ExpectInvoke(codegen, VF_MOVE, {"vmov(fp, fp);"}, {fp}, {}, "fp");
    ExpectInvoke(codegen, VF_MOVE, {"vmov(fp, fp, mask, MODE_MERGING);"}, {fp, mask}, {}, "fp");
    ExpectInvoke(codegen, VF_MOVE, {"pmov(mask2, mask);"}, {mask}, {}, "mask2");
    ExpectInvoke(codegen, VF_MOVE, {"pmov(mask2, mask, mask);"}, {mask, mask}, {}, "mask2");
}

TEST(BackendCCEVFOpsTest, EmitsArithmeticIntrinsics)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src0 = MakeRegVar("src0");
    auto src1 = MakeRegVar("src1");
    auto int_dst = MakeRegVar("int_dst", ir::DataType::INT32);
    auto int_src0 = MakeRegVar("int_src0", ir::DataType::INT32);
    auto int_src1 = MakeRegVar("int_src1", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask");
    auto carry = MakeMaskVar("carry", ir::DataType::UINT32);

    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};
    // Value-form ops take the dst from the result target, not from args.
    const auto expectBinaryValueForm = [&](const std::string& name, const std::string& intrinsic) {
        ExpectInvoke(codegen, name, {intrinsic}, {src0, src1, mask}, zeroing, "dst");
    };
    expectBinaryValueForm(VF_MAX, "vmax(");
    expectBinaryValueForm(VF_ADD, "vadd(");
    expectBinaryValueForm(VF_SUB, "vsub(");
    expectBinaryValueForm(VF_AND, "vand(");
    expectBinaryValueForm(VF_XOR, "vxor(");
    expectBinaryValueForm(VF_OR, "vor(");
    expectBinaryValueForm(VF_MUL, "vmul(");
    expectBinaryValueForm(VF_DIV, "vdiv(");
    expectBinaryValueForm(VF_MIN, "vmin(");
    expectBinaryValueForm(VF_ABS_SUB, "vabsdif(");
    // All single-dst compute ops are value-form: the dst comes from the
    // result target, the call carries only the sources.
    const auto expect_binary = [&](const std::string& name, const std::string& intrinsic) {
        ExpectInvoke(codegen, name, {intrinsic}, {src0, src1, mask}, zeroing, "dst");
    };
    expect_binary(VF_MUL_ADD_DST, "vmula(");
    expect_binary(VF_MUL_DST_ADD, "vmadd(");
    expect_binary(VF_MUL_DST_ADD_ACC, "vmadd(");
    expect_binary(VF_PRELU, "vprelu(");

    // vf.mul_add_dst has no b64 vmula form: the documented 16/32-bit set is enforced
    auto src64 = MakeRegVar("src64", ir::DataType::INT64);
    ExpectInvoke(codegen, VF_MUL_ADD_DST, {"vmula("}, {int_src0, int_src1, mask}, zeroing, "dst",
                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST, {src64, src64, mask}, zeroing, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST_ACC, {src64, src64, src64, mask}, zeroing, "dst"));

    // B64 bitwise ops (mirrors AscendC b64 path): b64 mask packed via ppack,
    // operands deinterleaved into u32 lo/hi halves, b32 vand/vxor/vor/vnot per
    // half with the packed mask, halves re-interleaved into the b64 dst.
    auto dst64 = MakeRegVar("dst64", ir::DataType::INT64);
    auto src64a = MakeRegVar("src64a", ir::DataType::INT64);
    auto src64b = MakeRegVar("src64b", ir::DataType::INT64);
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);
    ExpectInvoke(codegen, VF_AND,
                 {"ppack(dst64_and__pm_, mask64, LOWER)", "vdintlv(dst64_and_s0_lo_", "vand(dst64_and__lod_",
                  "vand(dst64_and__hid_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_XOR,
                 {"ppack(dst64_xor__pm_, mask64, LOWER)", "vxor(dst64_xor__lod_", "vxor(dst64_xor__hid_",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_OR, {"ppack(dst64_or__pm_", "vor(dst64_or__lod_", "vor(dst64_or__hid_"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_NOT,
                 {"ppack(dst64_not__pm_", "vdintlv(dst64_not_s0_lo_", "vnot(dst64_not__lod_", "vnot(dst64_not__hid_",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, mask64}, zeroing, "dst64");

    const auto expect_unary = [&](const std::string& name, const std::vector<std::string>& expected) {
        ExpectInvoke(codegen, name, expected, {src0, mask}, zeroing, "dst");
    };
    expect_unary(VF_LN, {"vln("});
    expect_unary(VF_LOG, {"vln("});
    expect_unary(VF_EXP, {"vexp("});
    expect_unary(VF_ABS, {"vabs("});
    expect_unary(VF_NOT, {"vnot("});
    expect_unary(VF_SQRT, {"vsqrt("});
    ExpectInvoke(codegen, VF_SQRT, {"vcmps_lt(", "16777216.0f", "0.000244140625f", "vsel("}, {src0, mask},
                 {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_EXP, {"vexp(", "vcmps_le(", "vdup(", "vdiv(", "vmul(", "vsel("}, {src0, mask},
                 {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LN, {"vcmps_lt(", "8388608.0f", "-15.9423851528787421f", "vsel("}, {src0, mask},
                 {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG, {"vcmps_lt(", "8388608.0f", "-15.9423851528787421f", "vsel("}, {src0, mask},
                 {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG2, {"vcmps_lt(", "8388608.0f", "1.4426950408889634f", "-23.0f", "vsel("}, {src0, mask},
                 {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG10, {"vcmps_lt(", "8388608.0f", "0.43429448190325176f", "-6.923689900271567f", "vsel("},
                 {src0, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_DIV, {"vdiv(", "vmuls(", "vmula(", "vcmps_ge(", "vabs("}, {src0, src1, mask},
                 {{"precision", true}}, "dst");
    expect_unary(VF_RELU, {"vrelu("});
    expect_unary(VF_NEG, {"vneg("});
    expect_unary(VF_LOG2, {"vln(", "1.4426950408889634f"});
    expect_unary(VF_LOG10, {"vln(", "0.4342944819032518f"});

    const auto expect_scalar = [&](const std::string& name, const std::string& intrinsic) {
        ExpectInvoke(codegen, name, {intrinsic}, {src0, Float(0.5), mask}, zeroing, "dst");
    };
    expect_scalar(VF_MULS, "vmuls(");
    expect_scalar(VF_ADDS, "vadds(");
    expect_scalar(VF_MINS, "vmins(");
    expect_scalar(VF_MAXS, "vmaxs(");
    expect_scalar(VF_LEAKY_RELU, "vlrelu(");
    auto fp32_src = MakeRegVar("fp32_src", ir::DataType::FP32);
    auto fp16_dst = MakeRegVar("fp16_dst", ir::DataType::FP16);
    ExpectInvoke(codegen, VF_MULS_CAST, {"vmulscvt("}, {fp32_src, Float(0.5), mask},
                 {{"mode", EnumValue(ir::MergeMode::ZEROING)}, {"dtype", ir::DataType::FP16}}, "fp16_dst");
    auto f8_src = MakeRegVar("f8_src", ir::DataType::FP8E4M3FN);
    ExpectInvoke(codegen, VF_FULL, {"vdup("}, {f8_src, mask},
                 {{"mode", EnumValue(ir::MergeMode::ZEROING)}, {"pos", EnumValue(ir::DuplicatePos::LOWEST)}}, "f8_src");
}

TEST(BackendCCEVFOpsTest, EmitsReductionAndPermutationIntrinsics)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto dst2 = MakeRegVar("dst2");
    auto src0 = MakeRegVar("src0");
    auto src1 = MakeRegVar("src1");
    auto int_dst = MakeRegVar("int_dst", ir::DataType::INT32);
    auto int_src0 = MakeRegVar("int_src0", ir::DataType::INT32);
    auto int_src1 = MakeRegVar("int_src1", ir::DataType::INT32);
    auto int_src = MakeRegVar("int_src", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask");
    auto carry = MakeMaskVar("carry", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};
    auto dualRegTuple = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32),
                                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32)});
    auto intRegPair = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32),
                                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32)});
    auto carryRegPair = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::INT32),
                                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32)});

    ExpectInvoke(codegen, VF_REDUCE_SUM, {"vcgadd("}, {src0, mask},
                 {{"datablock", true}, {"merge_mode", EnumValue(ir::MergeMode::ZEROING)}}, "dst");
    ExpectInvoke(codegen, VF_REDUCE_MAX, {"vcmax("}, {src0, mask}, {}, "dst");
    ExpectInvoke(codegen, VF_REDUCE_MIN, {"vcgmin("}, {src0, mask}, {{"datablock", true}}, "dst");
    ExpectInvoke(codegen, VF_INTERLEAVE, {"vintlv("}, {src0, src1}, {}, "dst", dualRegTuple);
    ExpectInvoke(codegen, VF_DE_INTERLEAVE, {"vdintlv("}, {src0, src1}, {}, "dst", dualRegTuple);
    ExpectInvoke(codegen, VF_PAIR_REDUCE_SUM, {"vcpadd("}, {src0, mask}, zeroing, "dst");
    ExpectInvoke(codegen, VF_AXPY, {"vaxpy("}, {src0, Float(0.25), mask}, zeroing, "dst");
    ExpectInvoke(codegen, VF_SHIFT_LEFT, {"vshls("}, {int_src0, Int(2), mask}, zeroing, "int_dst");
    ExpectInvoke(codegen, VF_SHIFT_RIGHT, {"vshr("}, {int_src0, int_src, mask}, zeroing, "int_dst");
    ExpectInvoke(codegen, VF_MULL, {"vmull("}, {int_src0, int_src1, mask}, {}, "dst", intRegPair);
    ExpectInvoke(codegen, VF_ADDC, {"vaddcs("}, {int_src0, int_src1, mask, mask}, {}, "dst", carryRegPair);
    ExpectInvoke(codegen, VF_SUBC, {"vsubcs("}, {int_src0, int_src1, mask, mask}, {}, "dst", carryRegPair);
    ExpectInvoke(codegen, VF_EXP_SUB, {"vexpdif(", "PART_ODD"}, {src0, src1, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP32}}, "dst");
    ExpectInvoke(codegen, VF_SELECT, {"vsel("}, {src0, int_src, mask}, {}, "dst");
    ExpectInvoke(codegen, VF_MEM_BAR, {"mem_bar(VV_ALL)"}, {}, {{"mode", EnumValue(ir::MemBarMode::VV_ALL)}});
}

TEST(BackendCCEVFOpsTest, EmitsPackAndCastIntrinsics)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto bf16 = MakeRegVar("bf16", ir::DataType::BF16);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto i32 = MakeRegVar("i32", ir::DataType::INT32);
    auto i16 = MakeRegVar("i16", ir::DataType::INT16);
    auto i8 = MakeRegVar("i8", ir::DataType::INT8);
    auto u16 = MakeRegVar("u16", ir::DataType::UINT16);
    auto u32 = MakeRegVar("u32", ir::DataType::UINT32);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto s4 = MakeRegVar("s4", ir::DataType::INT4);
    auto f8e4m3 = MakeRegVar("f8e4m3", ir::DataType::FP8E4M3FN);
    auto f8e5m2 = MakeRegVar("f8e5m2", ir::DataType::FP8E5M2);
    auto hf8 = MakeRegVar("hf8", ir::DataType::HF8);
    auto f4e2m1 = MakeRegVar("f4e2m1", ir::DataType::FP4E2M1);
    auto f4e1m2 = MakeRegVar("f4e1m2", ir::DataType::FP4E1M2);
    auto f8e8m0 = MakeRegVar("f8e8m0", ir::DataType::FP8E8M0);
    auto mask = MakeMaskVar("mask");

    ExpectInvoke(codegen, VF_PACK, {"vpack(", "HIGHER"}, {u32},
                 {{"part", EnumValue(ir::PackPart::UPPER)}, {"dtype", ir::DataType::UINT16}}, "u16");
    ExpectInvoke(codegen, VF_PACK, {"vdintlv("}, {i64}, {{"dtype", ir::DataType::UINT32}}, "u32");
    ExpectInvoke(codegen, VF_UNPACK, {"vunpack(", "HIGHER"}, {u16},
                 {{"part", EnumValue(ir::PackPart::UPPER)}, {"dtype", ir::DataType::UINT32}}, "u32");
    ExpectInvoke(codegen, VF_UNPACK, {"vintlv("}, {i32}, {{"dtype", ir::DataType::INT64}}, "i64");

    const Kwargs cast_options = {{"layout", EnumValue(ir::CastLayout::ONE)},
                                 {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                                 {"saturate", EnumValue(ir::SaturateMode::ON)}};
    auto with_dtype = [](const Kwargs& base, ir::DataType dt) {
        Kwargs result = base;
        result.emplace_back("dtype", dt);
        return result;
    };
    // FP16→FP32 (2x widening): no round_mode/saturate
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, fp16, mask, PART_ODD, MODE_ZEROING);"}, {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP32}}, "fp32");
    // INT32→FP32 (same-width int→float): layout=ZERO, no saturate
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, i32, mask, ROUND_F, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"dtype", ir::DataType::FP32}},
                 "fp32");
    // FP32→INT32 (same-width float→int): layout=ZERO
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, fp32, mask, ROUND_F, RS_ENABLE, MODE_ZEROING);"}, {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT32}},
                 "i32");
    // FP16→INT32 (wider int): uses ROUND + PART (no saturation argument)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, fp16, mask, ROUND_F, PART_ODD, MODE_ZEROING);"}, {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"dtype", ir::DataType::INT32}},
                 "i32");
    // BF16→INT32 (wider int with saturation): ROUND + SAT + PART + MODE
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, bf16, mask, ROUND_F, RS_ENABLE, PART_ODD, MODE_ZEROING);"},
                 {bf16, mask}, with_dtype(cast_options, ir::DataType::INT32), "i32");
    // INT32→FP16 has no vcvt/Cast overload (AscendC rejects the pair) → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i32, mask}, with_dtype(cast_options, ir::DataType::FP16), "fp16"));
    // FP16/BF16→UINT32 has no vcvt/Cast overload (only INT32 dst) → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp16, mask}, {{"dtype", ir::DataType::UINT32}}, "u32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {bf16, mask}, {{"dtype", ir::DataType::UINT32}}, "u32"));
    // FP32→INT8/UINT8 has no vcvt/Cast overload (only FP16 sources) → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp32, mask}, {{"dtype", ir::DataType::INT8}}, "i8"));
    // UINT16/UINT32↔float and FP16→UINT16 have no vcvt/Cast overload → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u16, mask}, {{"dtype", ir::DataType::FP16}}, "fp16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u16, mask}, {{"dtype", ir::DataType::FP32}}, "fp32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u32, mask}, {{"dtype", ir::DataType::FP32}}, "fp32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp32, mask}, {{"dtype", ir::DataType::UINT32}}, "u32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp16, mask}, {{"dtype", ir::DataType::UINT16}}, "u16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i8, mask}, {{"dtype", ir::DataType::UINT16}}, "u16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i64, mask}, {{"dtype", ir::DataType::UINT32}}, "u32"));
    // INT64→INT16/INT8 has no two-step sequence → reject instead of no-op
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i64, mask}, {{"dtype", ir::DataType::INT16}}, "i16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i64, mask}, {{"dtype", ir::DataType::INT8}}, "i8"));
    // Only S32→S64 may widen to int64; other int sources have no f16→s64 overload
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i16, mask}, {{"dtype", ir::DataType::INT64}}, "i64"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u32, mask}, {{"dtype", ir::DataType::INT64}}, "i64"));
    // FP16→INT32 does not take a saturation argument (doc: UNKNOWN) → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp16, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::INT32}},
                            "i32"));
    // INT32→INT16 (int narrowing): no round_mode, uses RS + PART
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i16, i32, mask, RS_ENABLE, PART_ODD, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT16}},
                 "i16");
    // INT4→FP16 (s4 widening): no round_mode/saturate
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt_s42f16(fp16, s4, mask, PART_P1, MODE_ZEROING);"}, {s4, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP16}}, "fp16");
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt_f162s4(s4, fp16, mask, ROUND_F, RS_ENABLE, PART_P1, MODE_ZEROING);"},
                 {fp16, mask}, with_dtype(cast_options, ir::DataType::INT4), "s4");
    // INT16→INT4: typed vcvt (AscendC Reg::Cast s162s4x2 path)
    // Default layout=ZERO → PART_P0, default saturate=OFF → RS_DISABLE
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(s4, i16, mask, RS_DISABLE, PART_P0, MODE_ZEROING);"}, {i16, mask},
                 {{"dtype", ir::DataType::INT4}}, "s4");
    // UINT8→INT16: two-step u8→f16→s16
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i16_f16_tmp, u8, mask, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i16, i16_f16_tmp, mask, ROUND_R, RS_DISABLE, MODE_ZEROING);"},
                 {u8, mask}, {{"dtype", ir::DataType::INT16}}, "i16");
    // UINT8→INT32: two-step u8→f16→s32
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i32_f16_tmp, u8, mask, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i32, i32_f16_tmp, mask, ROUND_R, PART_EVEN, MODE_ZEROING);"},
                 {u8, mask}, {{"dtype", ir::DataType::INT32}}, "i32");
    // INT32→INT8: three-step s32→f32→f16→s8
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i8_f32_tmp, i32, mask, ROUND_R, MODE_ZEROING);",
                  "vcvt(i8_f16_tmp, i8_f32_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i8, i8_f16_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {i32, mask}, {{"dtype", ir::DataType::INT8}}, "i8");
    // UINT16→INT32: u16→u32 widening with dst cast (zero-extend)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt((RegTensor<uint32_t> &)i32, u16, mask, PART_EVEN, MODE_ZEROING);"},
                 {u16, mask}, {{"dtype", ir::DataType::INT32}}, "i32");
    // FP8/FP4 low-precision conversions
    // 4x widening PP (5-arg): FP8→FP32, FP4→BF16 → vcvt(dst,src,mask,PART_PP,MODE)
    // Widening paths: round_mode and saturate are not applicable
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, f8e4m3, mask, PART_P1, MODE_ZEROING);"}, {f8e4m3, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP32}}, "fp32");
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, f8e5m2, mask, PART_P1, MODE_ZEROING);"}, {f8e5m2, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP32}}, "fp32");
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(bf16, f4e2m1, mask, PART_P1, MODE_ZEROING);"}, {f4e2m1, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::BF16}}, "bf16");
    // 2x widening PART (5-arg): HF8→FP16 → vcvt(dst,src,mask,PART,MODE)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp16, hf8, mask, PART_ODD, MODE_ZEROING);"}, {hf8, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP16}}, "fp16");
    // 4x narrowing RND_SAT_PP (7-arg): FP32→FP8 → vcvt(dst,src,mask,ROUND,SAT,PART_PP,MODE)
    // FP32→FP8E4M3FN: round_mode must be CAST_RINT
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f8e4m3, fp32, mask, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::FP8E4M3FN}},
                 "f8e4m3");
    // FP32→FP8E4M3FN with saturate=OFF (both OFF/ON are supported by vcvt)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f8e4m3_off, fp32, mask, ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                  {"saturate", EnumValue(ir::SaturateMode::OFF)},
                  {"dtype", ir::DataType::FP8E4M3FN}},
                 "f8e4m3_off");
    // FP32→FP8E4M3FN without explicit saturate: doc default is OFF (RS_DISABLE)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f8e4m3_def, fp32, mask, ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                  {"dtype", ir::DataType::FP8E4M3FN}},
                 "f8e4m3_def");
    // 4x narrowing RND_PP (6-arg): BF16→FP4 → vcvt(dst,src,mask,ROUND,PART_PP,MODE)
    // BF16→FP4: saturate not applicable
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f4e2m1, bf16, mask, ROUND_F, PART_P1, MODE_ZEROING);"}, {bf16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"dtype", ir::DataType::FP4E2M1}},
                 "f4e2m1");
    // 2x narrowing RND_SAT_PART (7-arg): FP16→HF8 → vcvt(dst,src,mask,ROUND,SAT,PART,MODE)
    // FP16→HF8: round_mode must be CAST_ROUND/CAST_HYBRID
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(hf8, fp16, mask, ROUND_A, RS_ENABLE, PART_ODD, MODE_ZEROING);"},
                 {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_ROUND)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::HF8}},
                 "hf8");
    // FP16→HF8 with CAST_HYBRID is supported (doc: CAST_ROUND/CAST_HYBRID)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(hf8, fp16, mask, ROUND_H, RS_ENABLE, PART_ODD, MODE_ZEROING);"},
                 {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_HYBRID)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::HF8}},
                 "hf8");
    // FP16→HF8 with CAST_TRUNC is rejected (only CAST_ROUND/CAST_HYBRID)
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp16, mask},
                            {{"layout", EnumValue(ir::CastLayout::ONE)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_TRUNC)},
                             {"dtype", ir::DataType::HF8}},
                            "hf8"));
    // FP16→HF8 without explicit round_mode: CAST_RINT is not supported, so the
    // implementation falls back to CAST_ROUND (ROUND_A)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(hf8_def, fp16, mask, ROUND_A, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp16, mask}, {{"dtype", ir::DataType::HF8}}, "hf8_def");
    // FP8E5M2 / FP4E1M2 narrowing casts with dtype
    // FP32→FP8E5M2: round_mode must be CAST_RINT
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f8e5m2, fp32, mask, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::FP8E5M2}},
                 "f8e5m2");
    // BF16→FP4E1M2: saturate not applicable
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f4e1m2, bf16, mask, ROUND_F, PART_P1, MODE_ZEROING);"}, {bf16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"dtype", ir::DataType::FP4E1M2}},
                 "f4e1m2");
    // FP8E8M0→BF16: u8→u16 widen + shift + inf/nan fixup (AscendC CastOperator)
    ExpectInvoke(
        codegen, VF_ASTYPE,
        {"RtWrap<uint16_t> bf16_e8m0_tmp;",
         "vcvt((RegTensor<uint16_t>&)bf16_e8m0_tmp, (RegTensor<uint8_t>&)f8e8m0, mask, PART_EVEN, "
         "MODE_ZEROING);",
         "vshls((RegTensor<uint16_t>&)bf16, (RegTensor<uint16_t>&)bf16_e8m0_tmp, (int16_t)7, mask, "
         "MODE_ZEROING);",
         "MaskReg bf16_e8m0_nan;", "vcmps_eq(bf16_e8m0_nan, (RegTensor<uint16_t>&)bf16, (uint16_t)0x7f80, mask);",
         "vdup((RegTensor<uint16_t>&)bf16, (uint16_t)0x7fc0, bf16_e8m0_nan, MODE_MERGING);"},
        {f8e8m0, mask}, {{"dtype", ir::DataType::BF16}}, "bf16");
    // BF16→FP8E8M0: shift then saturating u16→u8 vcvt
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"RegTensor<uint16_t> f8e8m0_e8m0_tmp = (RegTensor<uint16_t>&)bf16;",
                  "vshls((RegTensor<uint16_t>&)f8e8m0_e8m0_tmp, (RegTensor<uint16_t>&)f8e8m0_e8m0_tmp, (int16_t)1, "
                  "mask, MODE_ZEROING);",
                  "vshrs((RegTensor<uint16_t>&)f8e8m0_e8m0_tmp, (RegTensor<uint16_t>&)f8e8m0_e8m0_tmp, (int16_t)8, "
                  "mask, MODE_ZEROING);",
                  "vcvt((RegTensor<uint8_t>&)f8e8m0, (RegTensor<uint16_t>&)f8e8m0_e8m0_tmp, mask, RS_ENABLE, "
                  "PART_EVEN, MODE_ZEROING);"},
                 {bf16, mask}, {{"dtype", ir::DataType::FP8E8M0}}, "f8e8m0");
    // layout TWO/THREE → PART_P2/PART_P3 (only for 4x narrowing: FP32→FP8)
    const Kwargs layout_two = {{"layout", EnumValue(ir::CastLayout::TWO)},
                               {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                               {"saturate", EnumValue(ir::SaturateMode::ON)},
                               {"dtype", ir::DataType::FP8E4M3FN}};
    ExpectInvoke(codegen, VF_ASTYPE, {"PART_P2"}, {fp32, mask}, layout_two, "f8e4m3");
    const Kwargs layout_three = {{"layout", EnumValue(ir::CastLayout::THREE)},
                                 {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                                 {"saturate", EnumValue(ir::SaturateMode::ON)},
                                 {"dtype", ir::DataType::FP8E4M3FN}};
    ExpectInvoke(codegen, VF_ASTYPE, {"PART_P3"}, {fp32, mask}, layout_three, "f8e4m3");

    // FP32→FP16 (2x float narrowing, 7-arg)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(f16_out, fp32, mask, ROUND_F, RS_DISABLE, PART_ODD, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"dtype", ir::DataType::FP16}},
                 "f16_out");
    // FP32→BF16 (2x float narrowing, 7-arg): default round RINT, sat OFF
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(bf16_out, fp32, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp32, mask}, {{"dtype", ir::DataType::BF16}}, "bf16_out");
    // FP32→HF8 (4x narrowing, 7-arg): omitted round_mode falls back to CAST_ROUND, sat OFF
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(hf8_out, fp32, mask, ROUND_A, RS_DISABLE, PART_P0, MODE_ZEROING);"},
                 {fp32, mask}, {{"dtype", ir::DataType::HF8}}, "hf8_out");
    // FP32→INT64 (cross-width, 7-arg)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i64_out, fp32, mask, ROUND_Z, RS_ENABLE, PART_ODD, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_TRUNC)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT64}},
                 "i64_out");
    // INT64→FP32 (cross-width, 6-arg)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32_out, i64, mask, ROUND_R, PART_EVEN, MODE_ZEROING);"}, {i64, mask},
                 {{"dtype", ir::DataType::FP32}}, "fp32_out");
    // INT32→INT64 (2x int widening, 5-arg)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i64_out, i32, mask, PART_EVEN, MODE_ZEROING);"}, {i32, mask},
                 {{"dtype", ir::DataType::INT64}}, "i64_out");
}

// ============================================================================
// Tests for new validation CHECKs added for data type consistency and
// parameter combination constraints.
// ============================================================================

TEST(BackendCCEVFOpsTest, RejectsMismatchedSrcDstTypes)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp32_dst = MakeRegVar("fp32_dst", ir::DataType::FP32);
    auto fp16_src = MakeRegVar("fp16_src", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // vf.add/sub: src0=FP32, src1=FP16 -> should reject (value-form sources must match)
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {fp32_dst, fp16_src, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUB, {fp32_dst, fp16_src, mask}));
    // vf.xor: src0=32-bit, src1=16-bit -> should reject (bit width mismatch)
    auto fp16_dst = MakeRegVar("fp16_dst", ir::DataType::FP16);
    EXPECT_ANY_THROW(Invoke(codegen, VF_XOR, {fp32_dst, fp16_src, mask}));
}

TEST(BackendCCEVFOpsTest, RejectsMergingForZeroingOnlyOps)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst", ir::DataType::FP32);
    auto src0 = MakeRegVar("src0", ir::DataType::FP32);
    auto src1 = MakeRegVar("src1", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs merging = {{"mode", EnumValue(ir::MergeMode::MERGING)}};

    // Ops that only support ZEROING should reject MERGING (value-form: no dst arg)
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUB, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_DIV, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAX, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MIN, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_FULL, {Float(1.0), mask}, merging));
    EXPECT_ANY_THROW(Invoke(codegen, VF_AND, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_XOR, {src0, src1, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADDS, {src0, Float(1.0), mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ABS, {src0, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQRT, {src0, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_TRUNCATE, {src0, mask}, merging, "dst"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {src0, mask},
                            {{"mode", EnumValue(ir::MergeMode::MERGING)}, {"dtype", ir::DataType::FP16}}, "dst"));

    // vf.move only supports MERGING, should reject ZEROING
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};
    EXPECT_ANY_THROW(Invoke(codegen, VF_MOVE, {src0, mask}, zeroing, "dst"));
}

TEST(BackendCCEVFOpsTest, RejectsInvalidParameterCombinations)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto tile8 = MakeTile("tile8", ir::DataType::UINT8);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    auto addr = MakeAddrRegVar("addr");

    // load_align 1-arg with data_copy_mode (mask missing) → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}, "fp16"));

    // load_align (de-interleave) with data_copy_mode → should reject
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);
    EXPECT_ANY_THROW(Invoke(
        codegen, VF_LOAD_ALIGN, {tile, Int(0)},
        {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)},
         {"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}},
        "deintlv", std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{fp16->GetType(), fp16b->GetType()})));

    // store_align MaskReg with data_copy_mode → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));

    // store_align INTLV with data_copy_mode → should reject
    auto fp16c = MakeRegVar("fp16c", ir::DataType::FP16);
    EXPECT_ANY_THROW(Invoke(
        codegen, VF_STORE_ALIGN, {tile, fp16, fp16c, mask},
        {{"dist", EnumValue(ir::StoreDist::INTLV)}, {"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));

    // gather reg→reg with 4 args (mask) → should reject
    auto u16_idx = MakeRegVar("u16_idx", ir::DataType::UINT16);
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {fp16, fp16b, u16_idx, mask}));

    // gather reg→reg with data_copy_mode → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {fp16, fp16b, u16_idx},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_LOAD)}}));
}

TEST(BackendCCEVFOpsTest, RejectsInvalidAstypeRoundMode)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // FP16→FP32 widening with round_mode=CAST_ROUND → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp16, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_ROUND)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::FP32}},
                            "fp32"));

    // FP32→FP8E4M3FN with round_mode=CAST_ROUND (only CAST_RINT allowed) → should reject
    auto f8_dst = MakeRegVar("f8_dst", ir::DataType::FP8E4M3FN);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp32, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_ROUND)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::FP8E4M3FN}},
                            "f8_dst"));

    // INT32→FP32 (is_int_to_float) with round_mode=CAST_ODD → should reject
    auto i32 = MakeRegVar("i32", ir::DataType::INT32);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i32, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_ODD)},
                             {"dtype", ir::DataType::FP32}},
                            "fp32"));
}

TEST(BackendCCEVFOpsTest, RejectsInvalidAstypeSaturateAndLayout)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto bf16 = MakeRegVar("bf16", ir::DataType::BF16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // FP8→FP32 widening with saturate=ON → should reject (saturate not applicable)
    auto f8_src = MakeRegVar("f8_src", ir::DataType::FP8E4M3FN);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {f8_src, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::FP32}},
                            "fp32"));

    // FP32→INT32 (is_float_to_same_int) with layout=ONE → should reject (layout not applicable)
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::INT32);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {fp32, mask},
                            {{"layout", EnumValue(ir::CastLayout::ONE)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::INT32}},
                            "i32_dst"));

    // HF8→FP16 widening with layout=TWO → should reject (only ZERO/ONE for 2x widening)
    auto hf8 = MakeRegVar("hf8", ir::DataType::HF8);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {hf8, mask},
                            {{"layout", EnumValue(ir::CastLayout::TWO)}, {"dtype", ir::DataType::FP16}}, "fp16"));
}

TEST(BackendCCEVFOpsTest, EmitsCompareHistogramAndMaskConversions)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto i32 = MakeRegVar("i32", ir::DataType::INT32);
    auto u16 = MakeRegVar("u16", ir::DataType::UINT16);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto mask = MakeMaskVar("mask");

    ExpectInvoke(codegen, VF_UPDATE_MASK, {"plt_b8("}, {Int(17)}, {{"dtype", ir::DataType::UINT8}}, "mask8");
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"plt_b16("}, {Int(17)}, {{"dtype", ir::DataType::FP16}}, "mask16");
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"plt_b32("}, {Int(17)}, {}, "mask32");
    // b64 update_mask: plt_b32 + punpack(LOWER)
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"plt_b32(", "punpack(", "LOWER"}, {Int(17)},
                 {{"dtype", ir::DataType::INT64}}, "mask64");
    // post_update=True: the result is (mask, post-update scalar). The updated
    // value is written to the second tuple element for the next call.
    auto maskDstType = std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::UINT16);
    auto countVar = std::make_shared<const ir::Var>("count", ScalarType(ir::DataType::INT32), ir::Span::Unknown());
    auto maskScalarType = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{maskDstType, ScalarType(ir::DataType::INT32)});
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"upd_mask__item_0 = plt_b32(", "count", "upd_mask__item_1 = (int32_t)"},
                 {countVar}, {{"post_update", true}}, "upd_mask", maskScalarType, true);
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"upd_mask__item_0 = plt_b8(", "count", "upd_mask__item_1 = (int32_t)"},
                 {countVar}, {{"dtype", ir::DataType::UINT8}, {"post_update", true}}, "upd_mask", maskScalarType, true);
    ExpectInvoke(codegen, VF_UPDATE_MASK, {"upd_mask__item_0 = plt_b16(", "count", "upd_mask__item_1 = (int32_t)"},
                 {countVar}, {{"dtype", ir::DataType::FP16}, {"post_update", true}}, "upd_mask", maskScalarType, true);
    auto maskScalar64Type = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{maskDstType, ScalarType(ir::DataType::INT64)});
    ExpectInvoke(codegen, VF_UPDATE_MASK,
                 {"upd_mask__item_0 = plt_b32(", "punpack(", "LOWER", "> 32", "upd_mask__item_1 = (int64_t)"},
                 {countVar}, {{"dtype", ir::DataType::INT64}, {"post_update", true}}, "upd_mask", maskScalar64Type,
                 true);
    // Constant scalar input is supported by the post_update form.
    ExpectInvoke(codegen, VF_UPDATE_MASK,
                 {"upd_mask__item_0 = plt_b32(", "(uint32_t)17", "upd_mask__item_1 = (int32_t)"}, {Int(17)},
                 {{"post_update", true}}, "upd_mask", maskScalarType, true);
    ExpectInvoke(codegen, VF_HISTOGRAMS, {"dhistv2("}, {u8, mask},
                 {{"bin_type", EnumValue(ir::BinType::BIN1)}, {"hist_type", EnumValue(ir::HistType::FREQUENCY)}},
                 "u16");
    ExpectInvoke(codegen, VF_HISTOGRAMS, {"chistv2("}, {u8, mask}, {{"bin_type", EnumValue(ir::BinType::BIN0)}}, "u16");

    ExpectInvoke(codegen, VF_EQ, {"vcmps_eq("}, {fp32, Float(1.0), mask}, {}, "mask");
    // Vector-vector compare requires src0/src1 to have the same type (AscendC
    // CompareImpl takes both sources as one register type U).
    ExpectInvoke(codegen, VF_NE, {"vcmp_ne("}, {fp32, fp32, mask}, {}, "mask");
    ExpectInvoke(codegen, VF_LT, {"vcmp_lt("}, {fp32, fp32, mask}, {}, "mask");
    ExpectInvoke(codegen, VF_GT, {"vcmp_gt("}, {fp32, fp32, mask}, {}, "mask");
    ExpectInvoke(codegen, VF_LE, {"vcmp_le("}, {fp32, fp32, mask}, {}, "mask");
    ExpectInvoke(codegen, VF_GE, {"vcmp_ge("}, {fp32, fp32, mask}, {}, "mask");
    ExpectInvoke(codegen, VF_SQUEEZE, {"vsqz(", "MODE_NO_STORED"}, {fp16, mask},
                 {{"gather_mode", EnumValue(ir::SqueezeMode::NO_STORE_REG)}}, "i32");
    ExpectInvoke(codegen, VF_ARANGE, {"vci(i32, 3, DEC_ORDER)"}, {Int(3)},
                 {{"index_order", EnumValue(ir::IndexOrder::DECREASE_ORDER)}, {"dtype", ir::DataType::INT32}}, "i32");
    ExpectInvoke(codegen, VF_ARANGE, {"vci(i64_b64_lo_"}, {Int(5)}, {{"dtype", ir::DataType::INT64}}, "i64");
    ExpectInvoke(codegen, VF_UNSQUEEZE, {"RtWrap<int32_t> i32", "vusqz(i32"}, {mask}, {}, "i32",
                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32));
    EXPECT_ANY_THROW(Invoke(codegen, VF_UNSQUEEZE, {mask}, {}, "i32",
                            std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32)));
    ExpectInvoke(codegen, VF_TRUNCATE, {"vtrc(fp32, fp32, ROUND_C, mask, MODE_ZEROING)"}, {fp32, mask},
                 {{"round_mode", EnumValue(ir::VFRoundMode::CAST_CEIL)}, {"mode", EnumValue(ir::MergeMode::ZEROING)}},
                 "fp32");
}

TEST(BackendCCEVFOpsTest, EmitsAlignedDataMovement)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto tile8 = MakeTile("tile8", ir::DataType::UINT8);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto u64 = MakeRegVar("u64", ir::DataType::UINT64);
    auto mask = MakeMaskVar("mask");
    auto addr = MakeAddrRegVar("addr");
    auto f8 = MakeRegVar("f8", ir::DataType::FP8E4M3FN);

    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vlds(fp16, tile"}, {tile, Int(0)}, {}, "fp16", fp16->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"BRC_B8"}, {tile8, Int(1)}, {{"dist", EnumValue(ir::LoadDist::BRC)}}, "u8",
                 u8->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"(2)", "POST_UPDATE"}, {tile64, Int(2)}, {{"post_update", true}}, "i64",
                 i64->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN,
                 {"vlds((RegTensor<uint32_t>&)i64", "(__ubuf__ uint32_t *)tile64", "(32) * 2", "NORM"},
                 {tile64, Int(32)}, {}, "i64", i64->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vld(fp16"}, {tile, addr}, {}, "fp16", fp16->GetType());
    // b64 AddrReg loads have no b64 vld form: both signed and unsigned load
    // through the int32 view, reinterpreting the register and the pointer
    // (mirrors AscendC LoadAlign's b64 branch).
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vld((RegTensor<int32_t>&)i64", "(__ubuf__ int32_t *)tile64", "addr", "NORM"},
                 {tile64, addr}, {}, "i64", i64->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vld((RegTensor<int32_t>&)u64", "(__ubuf__ int32_t *)tile64", "addr", "NORM"},
                 {tile64, addr}, {}, "u64", u64->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"plds(mask"}, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::US)}}, "mask",
                 mask->GetType());
    // Suffix-free US/DS are MaskDist (plds) names and are rejected on a
    // RegTensor dst; the vlds sampling forms carry the element-width suffix.
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::US)}}, "fp16",
                            fp16->GetType()));
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vlds(", "US_B16"}, {tile, Int(0)},
                 {{"dist", EnumValue(ir::LoadDist::US_B16)}}, "fp16", fp16->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"DINTLV_B16", "POST_UPDATE"}, {tile, Int(3)},
                 {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}, {"post_update", true}}, "deintlv",
                 std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{fp16->GetType(), fp16b->GetType()}));
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vsldb(", "POST_UPDATE"}, {tile8, mask},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)},
                  {"block_stride", 2},
                  {"repeat_stride", 3},
                  {"post_update", true}},
                 "u8", u8->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"BRC_B8"}, {tile8, Int(1)}, {{"dist", EnumValue(ir::LoadDist::BRC)}}, "f8",
                 f8->GetType());

    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsts("}, {tile, fp16, mask});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"ONEPT_B8"}, {tile8, u8, mask},
                 {{"dist", EnumValue(ir::StoreDist::FIRST_ELEMENT)}});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"INTLV_B16"}, {tile, fp16, fp16b, mask},
                 {{"dist", EnumValue(ir::StoreDist::INTLV)}});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsstb(", "POST_UPDATE"}, {tile, fp16, mask},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)},
                  {"block_stride", 2},
                  {"repeat_stride", 3},
                  {"post_update", true}});
    // DataBlock mode: the 4th/5th positional args are block_stride/repeat_stride.
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsstb("}, {tile, fp16, mask, Int(2)},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsstb(", "POST_UPDATE"}, {tile, fp16, mask, Int(2), Int(3)},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}, {"post_update", true}});
    // A non-scalar positional stride or an over-long positional list must be
    // rejected instead of emitting invalid CCE.
    auto rowColOffset = std::make_shared<const ir::MakeTuple>(std::vector<ir::ExprPtr>{Int(0), Int(0)},
                                                              ir::Span::Unknown());
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, rowColOffset},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, Int(2), Int(3), Int(4)},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vst(fp16"}, {tile, fp16, mask, addr});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"NORM_B8"}, {tile8, f8, mask});
}

TEST(BackendCCEVFOpsTest, EmitsPostUpdatePointerReferences)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask");

    // plds POST_UPDATE takes a b32 pointer reference even for an FP32 tile.
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"plds(", "(__ubuf__ uint32_t *&)tile", "US", "POST_UPDATE"}, {tile, Int(32)},
                 {{"dist", EnumValue(ir::LoadDist::US)}, {"post_update", true}}, "mask", mask->GetType());
    // psts POST_UPDATE has the same b32 reference contract.
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"psts(", "(__ubuf__ uint32_t *&)tile", "POST_UPDATE"}, {tile, mask, Int(32)},
                 {{"post_update", true}});
    // vlds POST_UPDATE with a dtype reinterpretation casts the pointer to the
    // destination element type so the typed vlds overload is selected.
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vlds(", "(__ubuf__ uint32_t *&)tile", "POST_UPDATE"}, {tile, Int(32)},
                 {{"dtype", ir::DataType::UINT32}, {"post_update", true}}, "u32",
                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::UINT32));
}

TEST(BackendCCEVFOpsTest, RejectsInvalidPostUpdateForms)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask");
    auto addr = MakeAddrRegVar("addr");

    // The 1-arg load_align form carries no post-update stride.
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile}, {{"post_update", true}}, "fp16",
                            std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP16)));
    // A MaskReg store_align needs a trailing stride to post-update.
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask}, {{"post_update", true}}));
    // pst (AddrReg mode) has no post mode parameter.
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask, addr}, {{"post_update", true}}));
    // vsldb has no b64 form.
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile64, mask},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}, "i64", i64->GetType()));
}

TEST(BackendCCEVFOpsTest, AcceptsB4PackedDataBlockTransfer)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP4E2M1);
    auto mask = MakeMaskVar("mask");
    auto src = MakeRegVar("src", ir::DataType::FP4E2M1);
    auto fp4 = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP4E2M1);

    // b4-packed dtypes have GetBit() == 4 but travel through the b8 form
    // (uint8_t pointer and register), so DataBlock transfer must accept them.
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vsldb(", "(RegTensor<uint8_t>&)", "(__ubuf__ uint8_t *&)", "POST_UPDATE"},
                 {tile, mask},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}, {"post_update", true}}, "fp4", fp4);
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsstb(", "(RegTensor<uint8_t>&)", "(__ubuf__ uint8_t *&)", "POST_UPDATE"},
                 {tile, src, mask},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}, {"post_update", true}});
}

TEST(BackendCCEVFOpsTest, TemporaryNamesAreLocalToEachCodegen)
{
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto reg = MakeRegVar("fp16", ir::DataType::FP16);
    const auto broadcast = MakeCall(VF_FULL, {reg}, {{"pos", EnumValue(ir::DuplicatePos::HIGHEST)}}, reg->GetType());
    const auto load = MakeCall(VF_LOAD, {tile}, {}, reg->GetType());
    const auto store = MakeCall(VF_STORE, {tile, reg});
    auto emit = [&](CapturingCCECodegen& codegen, const std::string& prefix) {
        Invoke(codegen, broadcast, prefix + "broadcast");
        Invoke(codegen, load, prefix + "loaded");
        Invoke(codegen, store);
    };

    CapturingCCECodegen first(ir::SectionKind::Vector);
    CapturingCCECodegen second(ir::SectionKind::Vector);
    emit(first, "");
    emit(second, "");
    EXPECT_EQ(first.Emitted(), second.Emitted());

    emit(first, "next_");
    EXPECT_EQ(first.Emitted(),
              ReadVfCodegenGolden("temporary_names.pypto.cce", {broadcast, load, store, broadcast, load, store}));
}

TEST(BackendCCEVFOpsTest, EmitsGatherAndUnalignedDataMovement)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto tile8 = MakeTile("tile8", ir::DataType::UINT8);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto tile_u64 = MakeTile("tile_u64", ir::DataType::UINT64);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto u64 = MakeRegVar("u64", ir::DataType::UINT64);
    auto index = MakeRegVar("index", ir::DataType::UINT32);
    auto index_u16 = MakeRegVar("index_u16", ir::DataType::UINT16);
    auto mask = MakeMaskVar("mask");
    auto ureg = MakeUnalignRegVar("ureg");

    // b16 src + uint16 index -> vgather2
    ExpectInvoke(codegen, VF_GATHER, {"vgather2("}, {tile, index_u16, mask}, {}, "fp16");
    // b16 src + uint32 index -> vgather2_bc
    ExpectInvoke(codegen, VF_GATHER, {"vgather2_bc("}, {tile, index, mask}, {}, "fp16");
    ExpectInvoke(codegen, VF_GATHER, {"vgatherb("}, {tile, index, mask},
                 {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_LOAD)}}, "fp16");
    ExpectInvoke(codegen, VF_GATHER, {"vselr("}, {fp16, index_u16}, {}, "fp16", fp16->GetType());
    // reg→reg gather requires src and dst to have the same type.
    auto dst32Type = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT32);
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {fp16, index_u16}, {}, "dst32", dst32Type));
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter("}, {tile, fp16, index_u16, mask});
    ExpectInvoke(codegen, VF_LOAD, {"UnalignReg __ureg_ld_", "vldas(", "vldus("}, {tile}, {}, "fp16");
    ExpectInvoke(codegen, VF_LOAD, {"UnalignReg __ureg_ld_", "vldas(", "vldus(", "POST_UPDATE"}, {tile64, Int(4)}, {},
                 "i64");
    ExpectInvoke(codegen, VF_STORE, {"UnalignReg __ureg_st_", "vstus(", "vstas("}, {tile, fp16});
    ExpectInvoke(codegen, VF_STORE, {"UnalignReg __ureg_st_", "vstus(", "vstas("}, {tile64, i64, Int(7)});

    ExpectInvoke(codegen, VF_UNALIGN_REG_FOR_STORE, {"UnalignReg store_ureg;", "UnalignReg store_ureg__st;"}, {}, {},
                 "store_ureg");
    ExpectInvoke(codegen, VF_LOAD_UNALIGN_INIT, {"UnalignReg load_ureg;", "UnalignReg load_ureg__st;"}, {}, {},
                 "load_ureg");
    ExpectInvoke(codegen, VF_LOAD_UNALIGN_PRE, {"vldas(ureg,"}, {ureg, tile});
    ExpectInvoke(codegen, VF_LOAD_UNALIGN, {"vldus(", ", ureg,"}, {ureg, tile}, {}, "fp16");
    ExpectInvoke(codegen, VF_LOAD_UNALIGN, {"vldus(", ", ureg,", "4, POST_UPDATE"}, {ureg, tile64, Int(4)}, {}, "i64");
    // b64 load_unalign (AscendC DataCopyUnAlignImpl): b32 vldas, b32 pairs with
    // a doubled stride, or an int64_t reinterpretation for the stride-less form.
    ExpectInvoke(codegen, VF_LOAD_UNALIGN_PRE, {"vldas(", "(__ubuf__ uint32_t *)tile_u64"}, {ureg, tile_u64});
    ExpectInvoke(codegen, VF_LOAD_UNALIGN,
                 {"vldus(", "(RegTensor<uint32_t>&)", "(__ubuf__ uint32_t *&)", "* 2", "POST_UPDATE"},
                 {ureg, tile_u64, Int(4)}, {}, "u64", u64->GetType());
    ExpectInvoke(codegen, VF_LOAD_UNALIGN, {"vldus(", "(RegTensor<int64_t>&)", "(__ubuf__ int64_t *)"},
                 {ureg, tile_u64}, {}, "u64", u64->GetType());
    ExpectInvoke(codegen, VF_SQUEEZE_STORE_UNALIGN, {"vstur(", "ureg__st"}, {tile8, u8, ureg});
    ExpectInvoke(codegen, VF_STORE_UNALIGN, {"vstus(", "POST_UPDATE", "ureg__st"}, {tile8, u8, ureg, Int(2)},
                 {{"post_update", true}});
    ExpectInvoke(codegen, VF_SQUEEZE_STORE_UNALIGN_POST, {"vstar(", "ureg__st"}, {tile8, ureg});
    ExpectInvoke(codegen, VF_STORE_UNALIGN_POST, {"vstas(", "POST_UPDATE", "ureg__st"}, {tile8, ureg, Int(2)},
                 {{"post_update", true}});
    ExpectInvoke(codegen, VF_CLEAR_SPR, {"sprclr(SPR_AR)"});
}

TEST(BackendCCEVFOpsTest, EmitsScatterWithVariousDtypes)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto mask = MakeMaskVar("mask");
    auto fp16_reg = MakeRegVar("fp16_reg", ir::DataType::FP16);
    auto int8_reg = MakeRegVar("int8_reg", ir::DataType::INT8);
    auto uint8_reg = MakeRegVar("uint8_reg", ir::DataType::UINT8);
    auto int16_reg = MakeRegVar("int16_reg", ir::DataType::INT16);
    auto int32_reg = MakeRegVar("int32_reg", ir::DataType::INT32);
    auto uint32_reg = MakeRegVar("uint32_reg", ir::DataType::UINT32);
    auto fp32_reg = MakeRegVar("fp32_reg", ir::DataType::FP32);
    auto int64_reg = MakeRegVar("int64_reg", ir::DataType::INT64);
    auto uint64_reg = MakeRegVar("uint64_reg", ir::DataType::UINT64);
    auto idx_u16 = MakeRegVar("idx_u16", ir::DataType::UINT16);
    auto idx_u32 = MakeRegVar("idx_u32", ir::DataType::UINT32);
    auto idx_u64 = MakeRegVar("idx_u64", ir::DataType::UINT64);

    // b8 src + u16 index → vscatter with uint16_t index cast
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint16_t>"}, {MakeTile("t8"), int8_reg, idx_u16, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint16_t>"},
                 {MakeTile("tu8"), uint8_reg, idx_u16, mask});
    // b16 src + u16 index → vscatter with uint16_t index cast
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint16_t>"},
                 {MakeTile("t16"), int16_reg, idx_u16, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint16_t>"},
                 {MakeTile("th16"), fp16_reg, idx_u16, mask});
    // b32 src + u32 index → vscatter with uint32_t index cast
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("ti32"), int32_reg, idx_u32, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("tu32"), uint32_reg, idx_u32, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("tf32"), fp32_reg, idx_u32, mask});
    // b64 src + u32 index → vscatter with uint32_t index cast
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("ti64"), int64_reg, idx_u32, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("tu64"), uint64_reg, idx_u32, mask});
    // b64 src + u64 index → vscatter with uint32_t index cast
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("ti64b"), int64_reg, idx_u64, mask});
    ExpectInvoke(codegen, VF_SCATTER, {"vscatter(", "RegTensor<uint32_t>"},
                 {MakeTile("tu64b"), uint64_reg, idx_u64, mask});
}

TEST(BackendCCEVFOpsTest, EmitsStoreWithUint64Reinterpret)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto u64_tile = MakeTile("tile_u64", ir::DataType::UINT64);
    auto u64_reg = MakeRegVar("reg_u64", ir::DataType::UINT64);
    auto i64_tile = MakeTile("tile_i64", ir::DataType::INT64);
    auto i64_reg = MakeRegVar("reg_i64", ir::DataType::INT64);

    // UINT64: vstus/vstas must reinterpret src as uint32_t pairs and double count
    ExpectInvoke(
        codegen, VF_STORE,
        {"UnalignReg __ureg_st_", "vstus(", "vstas(", "POST_UPDATE", "(RegTensor<uint32_t>&)", "uint32_t", "* 2"},
        {u64_tile, u64_reg, Int(7)});
    // INT64: same b64 path as UINT64 (u32 reinterpret + count doubling).
    ExpectInvoke(codegen, VF_STORE,
                 {"UnalignReg __ureg_st_", "vstus(", "vstas(", "POST_UPDATE", "(RegTensor<uint32_t>&)", "* 2"},
                 {i64_tile, i64_reg, Int(7)});
    // Verify UINT64 uses uint32_t ptr cast (tile is uint64_t, cast to uint32_t)
    auto u64_out = Invoke(codegen, VF_STORE, {u64_tile, u64_reg, Int(7)});
    EXPECT_NE(u64_out.find("__ubuf__ uint32_t"), std::string::npos);
}

TEST(BackendCCEVFOpsTest, EmitsStoreWithB8NativeType)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile_u8 = MakeTile("tile_u8", ir::DataType::UINT8);
    auto reg_u8 = MakeRegVar("reg_u8", ir::DataType::UINT8);
    auto tile_i8 = MakeTile("tile_i8", ir::DataType::INT8);
    auto reg_i8 = MakeRegVar("reg_i8", ir::DataType::INT8);

    // INT8/UINT8 have direct vstus/vstas overloads, no reinterpret needed.
    // Pointer type matches the tile's native C type (int8_t / uint8_t).
    auto u8_out = Invoke(codegen, VF_STORE, {tile_u8, reg_u8, Int(64)});
    ExpectContains(u8_out, {"UnalignReg __ureg_st_", "vstus(", "vstas(", "POST_UPDATE", "reg_u8"});
    auto i8_out = Invoke(codegen, VF_STORE, {tile_i8, reg_i8, Int(64)});
    ExpectContains(i8_out, {"UnalignReg __ureg_st_", "vstus(", "vstas(", "POST_UPDATE", "reg_i8"});
}

TEST(BackendCCEVFOpsTest, EmitsStoreWithDefaultCount)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto reg = MakeRegVar("reg", ir::DataType::FP32);

    // Default count = 256/4 = 64 for FP32
    ExpectInvoke(codegen, VF_STORE, {"UnalignReg __ureg_st_", "vstus(", "vstas(", "POST_UPDATE", "64"}, {tile, reg});
}

TEST(BackendCCEVFOpsTest, EmitsStoreRejectsExceedCount)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto reg = MakeRegVar("reg", ir::DataType::FP32);

    // FP32 max count = 256/4 = 64; 1000 exceeds the limit
    EXPECT_THROW(Invoke(codegen, VF_STORE, {tile, reg, Int(1000)}), std::exception);
    // FP32 max count = 64; 65 just exceeds
    EXPECT_THROW(Invoke(codegen, VF_STORE, {tile, reg, Int(65)}), std::exception);
    // FP32 max count = 64; 64 is valid
    ExpectInvoke(codegen, VF_STORE, {"vstus(", "64"}, {tile, reg, Int(64)});
}

TEST(BackendCCEVFOpsTest, EmitsLoadWithUnifiedPointerType)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile_fp16 = MakeTile("tile_fp16", ir::DataType::FP16);
    auto fp16_reg = MakeRegVar("fp16_reg", ir::DataType::FP16);
    auto tile_i64 = MakeTile("tile_i64", ir::DataType::INT64);
    auto i64_reg = MakeRegVar("i64_reg", ir::DataType::INT64);
    auto tile_u8 = MakeTile("tile_u8", ir::DataType::UINT8);
    auto u8_reg = MakeRegVar("u8_reg", ir::DataType::UINT8);
    auto tile_u64 = MakeTile("tile_u64", ir::DataType::UINT64);
    auto u64_reg = MakeRegVar("u64_reg", ir::DataType::UINT64);

    // FP16: vldas and vldus both use the same pointer (native half, no separate int ptr).
    // Value-form: the dst comes from the result target, the call carries [src_ptr, (stride)].
    auto fp16_out = Invoke(codegen, VF_LOAD, {tile_fp16}, {}, "fp16_reg", fp16_reg->GetType());
    ExpectContains(fp16_out, {"UnalignReg __ureg_ld_", "vldas(", "vldus(", "fp16_reg"});

    // B64: AscendC mirrors — vldas takes a b32 pointer, the stride-less vldus
    // reinterprets dst/ptr as int64_t, the strided vldus uses b32 pairs with a
    // doubled stride (there is no unsigned b64 intrinsic overload).
    ExpectInvoke(codegen, VF_LOAD,
                 {"UnalignReg __ureg_ld_", "vldas(", "(__ubuf__ uint32_t *)", "vldus(", "(RegTensor<int64_t>&)",
                  "(__ubuf__ int64_t *)"},
                 {tile_i64}, {}, "i64_reg", i64_reg->GetType());
    auto i64_out = Invoke(codegen, VF_LOAD, {tile_i64, Int(4)}, {}, "i64_reg", i64_reg->GetType());
    ExpectContains(i64_out, {"(RegTensor<uint32_t>&)", "(__ubuf__ uint32_t*&)", "* 2", "POST_UPDATE"});

    ExpectInvoke(codegen, VF_LOAD,
                 {"UnalignReg __ureg_ld_", "vldas(", "(__ubuf__ uint32_t *)", "vldus(", "(RegTensor<int64_t>&)",
                  "(__ubuf__ int64_t *)"},
                 {tile_u64}, {}, "u64_reg", u64_reg->GetType());
    auto u64_out = Invoke(codegen, VF_LOAD, {tile_u64, Int(4)}, {}, "u64_reg", u64_reg->GetType());
    ExpectContains(u64_out, {"(RegTensor<uint32_t>&)", "(__ubuf__ uint32_t*&)", "* 2", "POST_UPDATE"});

    // UINT8: b8 uses uint8_t pointer (tile is UINT8, matches natively)
    auto u8_out = Invoke(codegen, VF_LOAD, {tile_u8}, {}, "u8_reg", u8_reg->GetType());
    ExpectContains(u8_out, {"UnalignReg __ureg_ld_", "vldas(", "vldus(", "u8_reg"});
}

TEST(BackendCCEVFOpsTest, EmitsMaskLogicOperations)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto mask0 = MakeMaskVar("mask0");
    auto mask1 = MakeMaskVar("mask1");
    auto mask2 = MakeMaskVar("mask2");
    auto maskPair = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{mask0->GetType(), mask0->GetType()});

    ExpectInvoke(codegen, VF_AND, {"pand("}, {mask1, mask2, mask0}, {}, "mask0");
    ExpectInvoke(codegen, VF_OR, {"por("}, {mask1, mask2, mask0}, {}, "mask0");
    ExpectInvoke(codegen, VF_XOR, {"pxor("}, {mask1, mask2, mask0}, {}, "mask0");
    ExpectInvoke(codegen, VF_NOT, {"pnot("}, {mask1, mask2}, {}, "mask0");
    auto bf16Mask0 = MakeMaskVar("bf16_mask0", ir::DataType::BF16);
    auto bf16Mask1 = MakeMaskVar("bf16_mask1", ir::DataType::BF16);
    ExpectInvoke(codegen, VF_NOT, {"pnot("}, {bf16Mask1, bf16Mask0}, {}, "bf16_mask0");
    ExpectInvoke(codegen, VF_MOVE, {"pmov("}, {mask1, mask2}, {}, "mask0");
    ExpectInvoke(codegen, VF_SELECT, {"psel("}, {mask1, mask2, mask0}, {}, "mask0");
    ExpectInvoke(codegen, VF_PACK, {"ppack(mask0, mask1, HIGHER)"}, {mask1}, {{"part", EnumValue(ir::PackPart::UPPER)}},
                 "mask0");
    ExpectInvoke(codegen, VF_UNPACK, {"punpack(mask0, mask1, LOWER)"}, {mask1}, {}, "mask0");
    ExpectInvoke(codegen, VF_INTERLEAVE, {"pintlv_b8("}, {mask1, mask2}, {{"dtype", ir::DataType::UINT8}}, "mask0",
                 maskPair);
    ExpectInvoke(codegen, VF_DE_INTERLEAVE, {"pdintlv_b16("}, {mask1, mask2}, {{"dtype", ir::DataType::FP16}}, "mask0",
                 maskPair);
}

TEST(BackendCCEVFOpsTest, EmitsMaskMemoryAndSpecialRegisterOperations)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::UINT32);
    auto reg = MakeRegVar("reg", ir::DataType::UINT16);
    auto mask0 = MakeMaskVar("mask0");
    auto mask1 = MakeMaskVar("mask1");
    auto addr = MakeAddrRegVar("addr");
    auto ureg = MakeUnalignRegVar("ureg");

    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"plds(mask0"}, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::DS)}},
                 "mask0", mask0->GetType());
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"pld(mask1"}, {tile, addr}, {}, "mask1", mask1->GetType());
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"psts(mask0"}, {tile, mask0, mask1},
                 {{"dist", EnumValue(ir::StoreDist::NORM)}});
    // A scalar third argument is an immediate byte offset for the mask store
    // (AscendC asc_storealign(dst, mask, int32_t offset)), not a dropped value.
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"psts(mask0", ", 32, NORM"}, {tile, mask0, Int(32)},
                 {{"dist", EnumValue(ir::StoreDist::NORM)}});
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"pst(mask0"}, {tile, mask0, addr});
    ExpectInvoke(codegen, VF_STORE_UNALIGN, {"pstu(", "ureg__st"}, {tile, mask0, ureg});
    ExpectInvoke(codegen, VF_MASK_GEN_WITH_REG_TENSOR, {"movvp(generated_mask, (RegTensor<uint16_t> &)reg, 4)"}, {reg},
                 {{"offset", 4}}, "generated_mask");
    ExpectInvoke(codegen, VF_GET_MASK_SPR, {"spr_mask16 = movp_b16()"}, {}, {{"width", EnumValue(ir::MaskWidth::B16)}},
                 "spr_mask16");
    ExpectInvoke(codegen, VF_GET_MASK_SPR, {"spr_mask32 = movp_b32()"}, {}, {}, "spr_mask32");
}

TEST(BackendCCEVFOpsTest, BitCastEmitsReferenceCastAssignment)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto src = MakeRegVar("src", ir::DataType::FP8E4M3FN);

    // Value-form: the reinterpret cast is emitted as an assignment to the
    // result target register declared by the value-form synthesis.
    ExpectInvoke(codegen, VF_BIT_CAST, {"dst = (RegTensor<float>&)src;"}, {src}, {{"dtype", ir::DataType::FP32}},
                 "dst");
}

TEST(BackendCCEVFOpsTest, EmitsB64LoadStoreAndNewCastPaths)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto tile64u = MakeTile("tile64u", ir::DataType::UINT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto u64 = MakeRegVar("u64", ir::DataType::UINT64);
    auto i32 = MakeRegVar("i32", ir::DataType::INT32);
    auto u32 = MakeRegVar("u32", ir::DataType::UINT32);
    auto u16 = MakeRegVar("u16", ir::DataType::UINT16);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto i16 = MakeRegVar("i16", ir::DataType::INT16);
    auto i8 = MakeRegVar("i8", ir::DataType::INT8);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto bf16 = MakeRegVar("bf16", ir::DataType::BF16);
    auto mask = MakeMaskVar("mask");

    // B64 load_align with post_update: b32 vlds simulation (RegTensor<uint32_t>&)
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"RegTensor<uint32_t>&", "POST_UPDATE"}, {tile64, Int(2)},
                 {{"post_update", true}}, "i64",
                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT64));

    // B64 store_align with post_update: b32 vsts simulation (ppack + pintlv_b32 + vsts)
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"RegTensor<uint32_t>&", "POST_UPDATE"}, {tile64, i64, mask, Int(2)},
                 {{"post_update", true}});

    // INT32→UINT8 (4x int narrowing); default saturate is OFF
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, i32, mask, RS_DISABLE, PART_P0, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::UINT8}}, "u8");

    // UINT32→UINT8 (4x int narrowing)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, u32, mask, RS_DISABLE, PART_P0, MODE_ZEROING);"}, {u32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::UINT8}}, "u8");

    // INT8→INT32 (4x int widening): vcvt(dst, src, mask, PART_PP, MODE_ZEROING) — 5 args
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, i8, mask, PART_P0, MODE_ZEROING);"}, {i8, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::INT32}}, "i32");

    // FP16→INT8 (float_to_narrower_int): vcvt(dst, src, mask, ROUND, SAT, PART, MODE) — 7 args
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i8, fp16, mask, ROUND_F, RS_ENABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT8}},
                 "i8");

    // BF16→INT8/UINT8 has no vcvt/Cast overload (only FP16 sources) → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {bf16, mask},
                            {{"layout", EnumValue(ir::CastLayout::ZERO)},
                             {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                             {"saturate", EnumValue(ir::SaturateMode::ON)},
                             {"dtype", ir::DataType::INT8}},
                            "i8"));

    // INT16→UINT8 (2x int narrowing)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, i16, mask, RS_DISABLE, PART_EVEN, MODE_ZEROING);"}, {i16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::UINT8}}, "u8");

    // INT32→INT16 (2x int narrowing)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i16, i32, mask, RS_DISABLE, PART_EVEN, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::INT16}}, "i16");

    // INT64→INT32 (2x int narrowing)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, i64, mask, RS_DISABLE, PART_EVEN, MODE_ZEROING);"}, {i64, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::INT32}}, "i32");

    // INT16→INT4: typed vcvt (AscendC Reg::Cast s162s4x2 path)
    auto s4 = MakeRegVar("s4", ir::DataType::INT4);
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(s4, i16, mask, RS_DISABLE, PART_P0, MODE_ZEROING);"}, {i16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)}, {"dtype", ir::DataType::INT4}}, "s4");

    // UINT32→INT8: three-step u32→(s32)→f32→f16→s8
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i8_f32_tmp, (RegTensor<int32_t> &)u32, mask, ROUND_R, MODE_ZEROING);",
                  "vcvt(i8_f16_tmp, i8_f32_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i8, i8_f16_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {u32, mask}, {{"dtype", ir::DataType::INT8}}, "i8");
    // UINT16→INT8: four-step u16→u32→f32→f16→s8
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i8_u32_tmp, u16, mask, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i8_f32_tmp, (RegTensor<int32_t> &)i8_u32_tmp, mask, ROUND_R, MODE_ZEROING);",
                  "vcvt(i8_f16_tmp, i8_f32_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i8, i8_f16_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {u16, mask}, {{"dtype", ir::DataType::INT8}}, "i8");
    // INT16→INT8: two-step s16→f16→s8
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i8_f16_tmp, i16, mask, ROUND_R, MODE_ZEROING);",
                  "vcvt(i8, i8_f16_tmp, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {i16, mask}, {{"dtype", ir::DataType::INT8}}, "i8");

    // Same-width cross-sign int conversion has no vcvt/Cast overload in AscendC
    // (absent from the Cast data-type tables) → reject; vf.bit_cast is the
    // supported reinterpretation path.
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u16, mask}, {{"dtype", ir::DataType::INT16}}, "i16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i16, mask}, {{"dtype", ir::DataType::UINT16}}, "u16"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i8, mask}, {{"dtype", ir::DataType::UINT8}}, "u8"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u8, mask}, {{"dtype", ir::DataType::INT8}}, "i8"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u32, mask}, {{"dtype", ir::DataType::INT32}}, "i32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {i32, mask}, {{"dtype", ir::DataType::UINT32}}, "u32"));

    // FP16→INT8 with saturate=OFF (float_to_narrower_int, no saturation)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i8, fp16, mask, ROUND_F, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp16, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"saturate", EnumValue(ir::SaturateMode::OFF)},
                  {"dtype", ir::DataType::INT8}},
                 "i8");

    // INT32→UINT8 (4x int narrowing) without explicit saturate → default OFF (RS_DISABLE)
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, i32, mask, RS_DISABLE, PART_P1, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::UINT8}}, "u8");
    // INT32→UINT8 with explicit saturate=ON → RS_ENABLE
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, i32, mask, RS_ENABLE, PART_P1, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ONE)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::UINT8}},
                 "u8");

    // INT8→INT32 (4x int widening) with layout TWO
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, i8, mask, PART_P2, MODE_ZEROING);"}, {i8, mask},
                 {{"layout", EnumValue(ir::CastLayout::TWO)}, {"dtype", ir::DataType::INT32}}, "i32");

    // INT8→INT32 (4x int widening) with layout THREE
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, i8, mask, PART_P3, MODE_ZEROING);"}, {i8, mask},
                 {{"layout", EnumValue(ir::CastLayout::THREE)}, {"dtype", ir::DataType::INT32}}, "i32");

    // FP32→INT16 (float narrowing): vcvt(dst, src, mask, ROUND, SAT, PART, MODE) — 7 args
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i16, fp32, mask, ROUND_F, RS_ENABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT16}},
                 "i16");

    // FP32→INT32 (float_to_same_int with saturate=OFF): vcvt(dst, src, mask, ROUND, RS, MODE) — 5 args
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i32, fp32, mask, ROUND_F, RS_DISABLE, MODE_ZEROING);"}, {fp32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_FLOOR)},
                  {"saturate", EnumValue(ir::SaturateMode::OFF)},
                  {"dtype", ir::DataType::INT32}},
                 "i32");

    // INT32→UINT8 (4x int narrowing) with explicit saturate=OFF is supported
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(u8, i32, mask, RS_DISABLE, PART_P0, MODE_ZEROING);"}, {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"saturate", EnumValue(ir::SaturateMode::OFF)},
                  {"dtype", ir::DataType::UINT8}},
                 "u8");

    // INT32→INT8 with saturate=ON: three-step s32→f32→f16→s8
    ExpectInvoke(codegen, VF_ASTYPE,
                 {"vcvt(i8_f32_tmp, i32, mask, ROUND_R, MODE_ZEROING);",
                  "vcvt(i8_f16_tmp, i8_f32_tmp, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);",
                  "vcvt(i8, i8_f16_tmp, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);"},
                 {i32, mask},
                 {{"layout", EnumValue(ir::CastLayout::ZERO)},
                  {"round_mode", EnumValue(ir::VFRoundMode::CAST_RINT)},
                  {"saturate", EnumValue(ir::SaturateMode::ON)},
                  {"dtype", ir::DataType::INT8}},
                 "i8");
}

// ============================================================================
// ============================================================================
// B64 arithmetic/shift/arange emulation sequences (INT64/UINT64 lowering).
// ============================================================================

TEST(BackendCCEVFOpsTest, EmitsB64ArithmeticShiftAndArangeSequences)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst64 = MakeRegVar("dst64", ir::DataType::INT64);
    auto src64a = MakeRegVar("src64a", ir::DataType::INT64);
    auto src64b = MakeRegVar("src64b", ir::DataType::INT64);
    auto dstu64 = MakeRegVar("dstu64", ir::DataType::UINT64);
    auto srcu64 = MakeRegVar("srcu64", ir::DataType::UINT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);

    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // Add: ppack mask + deinterleave both sources + vaddc/vaddcs carry chain.
    ExpectInvoke(codegen, VF_ADD,
                 {"ppack(dst64_add__pm_, mask64, LOWER)", "vdintlv(dst64_add_s0_lo_", "vaddc(dst64_add__carry_",
                  "vaddcs(dst64_add__carry_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    // Sub: borrow chain via vsubc/vsubcs.
    ExpectInvoke(codegen, VF_SUB, {"vsubc(dst64_sub__", "vsubcs(dst64_sub__", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    // Mul: vmull (32x32->64) + two vmula cross-terms (int32 view for INT64).
    ExpectInvoke(codegen, VF_MUL,
                 {"vmull((RegTensor<uint32_t>&)dst64_mul__lod_", "vmula((RegTensor<int32_t>&)dst64_mul__hid_",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    // Max/Min: per-half compare + vsel + interleave.
    ExpectInvoke(codegen, VF_MAX,
                 {"vdintlv(dst64_max_s0_lo_", "vcmp_gt(", "vsel(", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_MIN, {"vdintlv(dst64_min_s0_lo_", "vcmp", "vsel(", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, zeroing, "dst64");
    // Neg: ppack mask + borrow chain (0 - src) + interleave.
    ExpectInvoke(codegen, VF_NEG,
                 {"ppack(dst64_neg__pm_, mask64, LOWER)", "vsubc(", "vsubcs(", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, mask64}, zeroing, "dst64");
    // Abs (INT64): sign compare on the hi half + neg borrow chain + vsel.
    ExpectInvoke(codegen, VF_ABS, {"vdintlv(dst64_abs_s_lo_", "vcmp_lt(", "vsubc(", "vsubcs(", "vsel("},
                 {src64a, mask64}, zeroing, "dst64");
    // Adds: 64-bit scalar broadcast to b32 halves + carry chain.
    ExpectInvoke(
        codegen, VF_ADDS,
        {"vdup(dst64_adds__losc_, (int32_t)((int64_t)(5))", "vaddc(", "vaddcs(", "vintlv((RegTensor<uint32_t>&)dst64"},
        {src64a, Int(5), mask64}, zeroing, "dst64");
    // Muls: scalar broadcast + vmull/vmula cross-terms.
    ExpectInvoke(codegen, VF_MULS, {"ppack(dst64_muls__pm_, mask64, LOWER)", "vmull(", "vmula("},
                 {src64a, Int(5), mask64}, zeroing, "dst64");
    // Maxs: scalar broadcast + per-half compare + vsel.
    ExpectInvoke(codegen, VF_MAXS, {"vdup(dst64_maxs__losc_", "vcmp", "vsel(", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(5), mask64}, zeroing, "dst64");

    // Shift right (INT64), constant amount 2 (< 32): the arithmetic hi-half shift
    // must use int32 views; the low half takes the cross-half carry.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vdintlv(dst64_shift_s_lo_", "vshrs((RegTensor<int32_t>&)dst64_shift__hid_",
                  "vshls(dst64_shift__carry_", "vor(dst64_shift__lod_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(2), mask64}, zeroing, "dst64");
    // Shift left (INT64), constant amount 2 (< 32): logical u32 halves + vor carry.
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vshls(dst64_shift__lod_", "vshls(dst64_shift__hid_", "vshrs(dst64_shift__carry_",
                  "vor(dst64_shift__hid_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(2), mask64}, zeroing, "dst64");
    // Shift right (UINT64), constant amount 2 (< 32): logical u32 hi-half shift.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs(dstu64_shift__hid_", "vshls(dstu64_shift__carry_", "vor(dstu64_shift__lod_",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(2), mask64}, zeroing, "dstu64");
    // Shift right > 32 (INT64), constant amount 33: single branch, lo = arith(hi) >> 1,
    // hi = arithmetic sign fill. Regression for the old 0xFFFFFFFF00000000 bug.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)(1)",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__hid_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(33), mask64}, zeroing, "dst64");
    // Shift right > 32 (UINT64), constant amount 33: lo = logical(hi) >> 1, hi = 0.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs(dstu64_shift__lod_, dstu64_shift_s_hi_, (int16_t)(1)", "vdup(dstu64_shift__hid_, 0",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(33), mask64}, zeroing, "dstu64");
    // Shift right 32 (INT64): boundary; lo = hi >> 0, hi = sign fill.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)(0)",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__hid_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(32), mask64}, zeroing, "dst64");
    // Shift right 63 (INT64): maximum; lo = hi >> 31 (sign), hi = sign fill.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)(31)",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__hid_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(63), mask64}, zeroing, "dst64");
    // Shift right 32 (UINT64): boundary; lo = hi >> 0, hi = 0.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs(dstu64_shift__lod_, dstu64_shift_s_hi_, (int16_t)(0)", "vdup(dstu64_shift__hid_, 0",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(32), mask64}, zeroing, "dstu64");
    // Shift right 63 (UINT64): maximum; lo = hi >> 31 (logical), hi = 0.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs(dstu64_shift__lod_, dstu64_shift_s_hi_, (int16_t)(31)", "vdup(dstu64_shift__hid_, 0",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(63), mask64}, zeroing, "dstu64");
    // Shift left 64/65 (INT64): amount >= width saturates to 0 in both halves.
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dst64_shift__lod_, 0", "vdup(dst64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(64), mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dst64_shift__lod_, 0", "vdup(dst64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(65), mask64}, zeroing, "dst64");
    // Shift left 64/65 (UINT64): amount >= width saturates to 0 in both halves.
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dstu64_shift__lod_, 0", "vdup(dstu64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(64), mask64}, zeroing, "dstu64");
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dstu64_shift__lod_, 0", "vdup(dstu64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(65), mask64}, zeroing, "dstu64");
    // Shift right 64/65 (INT64): amount >= width saturates to the sign bit.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__hid_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(64), mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vshrs((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__hid_, (RegTensor<int32_t>&)dst64_shift_s_hi_, (int16_t)31",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, Int(65), mask64}, zeroing, "dst64");
    // Shift right 64/65 (UINT64): amount >= width saturates to 0 in both halves.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vdup(dstu64_shift__lod_, 0", "vdup(dstu64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(64), mask64}, zeroing, "dstu64");
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vdup(dstu64_shift__lod_, 0", "vdup(dstu64_shift__hid_, 0", "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, Int(65), mask64}, zeroing, "dstu64");

    // Cast: FP32->INT64 cross-width uses the 7-arg vcvt (ROUND, RS, PART, MODE).
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(i64, fp32, mask64, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);"},
                 {fp32, mask64}, {{"dtype", ir::DataType::INT64}}, "i64");
    // Cast: INT64->FP32 keeps the 6-arg (ROUND, PART, MODE) form
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, i64, mask64, ROUND_R, PART_EVEN, MODE_ZEROING);"}, {i64, mask64},
                 {{"dtype", ir::DataType::FP32}}, "fp32");
    // INT64->FP32 supports layout ONE as well (PART_ODD half).
    ExpectInvoke(codegen, VF_ASTYPE, {"vcvt(fp32, i64, mask64, ROUND_R, PART_ODD, MODE_ZEROING);"}, {i64, mask64},
                 {{"layout", EnumValue(ir::CastLayout::ONE)}, {"dtype", ir::DataType::FP32}}, "fp32");

    // Arange (INT64): vci index + vdup hi + 64-bit start fold via vaddc/vaddcs
    // carry chain + vintlv.
    ExpectInvoke(codegen, VF_ARANGE,
                 {"vci(dst64_b64_lo_", "vdup(dst64_b64_hi_, 0", "vdup(dst64_b64_sclo_, (int32_t)((int64_t)(5))",
                  "vaddc(dst64_b64_carry_", "vaddcs(dst64_b64_carry_", "vintlv((RegTensor<uint32_t> &)dst64"},
                 {Int(5)}, {{"dtype", ir::DataType::INT64}}, "dst64");
    // Arange (INT64, DECREASE_ORDER): vneg the index and fold start + (N - 1)
    // into the scalar so the sequence ends at start (vci termination value).
    ExpectInvoke(
        codegen, VF_ARANGE,
        {"vneg(dst64_b64_lo_", "vdup(dst64_b64_sclo_, (int32_t)(((int64_t)(5) + 31))", "vaddcs(dst64_b64_carry_"},
        {Int(5)}, {{"index_order", EnumValue(ir::IndexOrder::DECREASE_ORDER)}, {"dtype", ir::DataType::INT64}},
        "dst64");
}

// 64-bit shifts accept a per-lane shift-amount register: the counts are read
// from the register's low 32-bit words (mirrors AscendC ShiftLeftB64Impl /
// ShiftRightB64Impl/ShiftL/ShiftR), so the b64 path must not require a scalar.
TEST(BackendCCEVFOpsTest, AcceptsInt64RegisterShiftCount)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto src64 = MakeRegVar("src64", ir::DataType::INT64);
    auto shift64 = MakeRegVar("shift64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    auto left = Invoke(codegen, VF_SHIFT_LEFT, {src64, shift64, mask}, {}, "dst64");
    ExpectContains(left, {"vdintlv(dst64_shift_sh_lo_", "vcmp_lt(", "vsel(", "vintlv((RegTensor<uint32_t>&)dst64"});
    EXPECT_EQ(left.find("vbr(dst64_shift__cnt_"), std::string::npos)
        << "a register count must not be broadcast through vbr: " << left;

    auto right = Invoke(codegen, VF_SHIFT_RIGHT, {src64, shift64, mask}, {}, "dst64");
    ExpectContains(right, {"vdintlv(dst64_shift_sh_lo_", "vcmp_lt(", "vsel("});
    EXPECT_EQ(right.find("vbr(dst64_shift__cnt_"), std::string::npos)
        << "a register count must not be broadcast through vbr: " << right;

    // A non-64-bit shift register is still rejected for a 64-bit source.
    auto shift32 = MakeRegVar("shift32", ir::DataType::INT32);
    EXPECT_ANY_THROW(Invoke(codegen, VF_SHIFT_LEFT, {src64, shift32, mask}, {}, "dst64"));
}

// A rebinding assignment keeps the implicit op name and passes the old value as
// a leading operand; direct calls to the *_acc alias keep reporting their own
// name. Each spelling must report the API it was called with.
TEST(BackendCCEVFOpsTest, AccDiagnosticsKeepCalledApiName)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i8 = MakeRegVar("i8", ir::DataType::INT8);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    try {
        Invoke(codegen, VF_MUL_ADD_DST_ACC, {i8, i8, i8, mask}, {}, "dst");
        FAIL() << "expected INT8 to be rejected for vf.mul_add_dst_acc";
    } catch (const std::exception& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("vf.mul_add_dst_acc src0 only supports"), std::string::npos) << message;
    }

    try {
        Invoke(codegen, VF_MUL_ADD_DST, {i8, i8, i8, mask}, {}, "dst");
        FAIL() << "expected INT8 to be rejected for the rebinding vf.mul_add_dst form";
    } catch (const std::exception& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("vf.mul_add_dst src0 only supports"), std::string::npos) << message;
        EXPECT_EQ(message.find("vf.mul_add_dst_acc"), std::string::npos) << message;
    }
}

// ============================================================================
// B64 div / reduce max/min / relu emulation sequences (INT64/UINT64 lowering).
// ============================================================================

TEST(BackendCCEVFOpsTest, EmitsB64DivReduceAndReluSequences)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst64 = MakeRegVar("dst64", ir::DataType::INT64);
    auto src64a = MakeRegVar("src64a", ir::DataType::INT64);
    auto src64b = MakeRegVar("src64b", ir::DataType::INT64);
    auto dstu64 = MakeRegVar("dstu64", ir::DataType::UINT64);
    auto srcu64a = MakeRegVar("srcu64a", ir::DataType::UINT64);
    auto srcu64b = MakeRegVar("srcu64b", ir::DataType::UINT64);
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // Div (INT64): ppack mask + deinterleave + signed abs (vsubc/vsubcs borrow
    // chain) + f32 reciprocal + B128Calc refinement rounds + sign restore.
    // The reciprocal vintlv/vdintlv must use the s32 element view on ALL four
    // arguments (mixing s32 dsts with u32 srcs matches no bisheng overload).
    // The s64->f32 vcvt lands results on even f32 lanes only — the compacting
    // vdintlv before the vdiv is mandatory (mirrors Int64ToFloat).
    ExpectInvoke(
        codegen, VF_DIV,
        {"ppack(dst64_div__pm_, mask64, LOWER)", "vdintlv((RegTensor<uint32_t>&)dst64_div_s0_lo", "vsubc(dst64_div_ac1",
         "vmull((RegTensor<uint32_t>&)dst64_div_r1m0l", "vintlv((RegTensor<int32_t>&)dst64_div_prl",
         "vcvt(dst64_div_t2f, dst64_div_prl", "vcvt(dst64_div_t2o, dst64_div_prh",
         "vdintlv((RegTensor<float>&)dst64_div_t2c", "vdiv(dst64_div_t3f, dst64_div_t3f, dst64_div_t2c",
         "vdintlv((RegTensor<int32_t>&)dst64_div_t5_lo", "vintlv((RegTensor<uint32_t>&)dst64"},
        {src64a, src64b, mask64}, zeroing, "dst64");
    // Div (UINT64): abs is a vmov copy, plus the large-divisor (u1m) bypass.
    ExpectInvoke(codegen, VF_DIV,
                 {"vmov((RegTensor<int32_t>&)dstu64_div_abs0_lo", "vcmp_lt(dstu64_div_u1m,", "vcmp_ge(dstu64_div_nlm,",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64a, srcu64b, mask64}, zeroing, "dstu64");

    // Reduce max/min (b64): per-half vcmax/vcmin + 5-arg register broadcast
    // (mask + POS + MODE; the 4-arg form only accepts a scalar) + eq-mask
    // second pass (no native b64 reduce). The hi-half reduce compares SIGNED
    // for INT64 (negative int64 hi halves are huge when viewed as u32).
    ExpectInvoke(codegen, VF_REDUCE_MAX,
                 {"ppack(dst64_b64rm_pm, mask, LOWER)", "vcmax((RegTensor<int32_t>&)dst64_b64rm_hir_",
                  "vdup(dst64_b64rm_bc_, dst64_b64rm_hir_, dst64_b64rm_pm, POS_LOWEST, MODE_ZEROING);",
                  "vcmp_eq(dst64_b64rm_eqm_", "vcmax(dst64_b64rm_lor_", "vintlv((RegTensor<uint32_t>&)dst64",
                  "pset_b32(PAT_VL1)", "vand("},
                 {src64a, mask}, {}, "dst64");
    ExpectInvoke(codegen, VF_REDUCE_MIN,
                 {"vcmin((RegTensor<int32_t>&)dst64_b64rm_hir_", "vcmp_eq(dst64_b64rm_eqm_", "vcmin(dst64_b64rm_lor_",
                  "pset_b32(PAT_VL1)", "vand("},
                 {src64a, mask}, {}, "dst64");

    // Relu (INT64): ppack mask + hi/lo two-stage compare vs scalar(0) + vsel +
    // interleave + b64 zeroing (no native b64 vrelu).
    ExpectInvoke(codegen, VF_RELU,
                 {"ppack(dst64_relu__pm_, mask64, LOWER)", "vdup(dst64_relu__losc_, (int32_t)0",
                  "vcmp_gt(dst64_relu__higt_", "vcmp_eq(dst64_relu__hieq_", "vsel(dst64_relu__lod_",
                  "ppack(dst64_relu__zero_pm_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, mask64}, zeroing, "dst64");
}

TEST(BackendCCEVFOpsTest, EmitsB64DivLargeDivisorBypass)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst64 = MakeRegVar("dst64", ir::DataType::INT64);
    auto src64a = MakeRegVar("src64a", ir::DataType::INT64);
    auto src64b = MakeRegVar("src64b", ir::DataType::INT64);
    auto dstu64 = MakeRegVar("dstu64", ir::DataType::UINT64);
    auto srcu64a = MakeRegVar("srcu64a", ir::DataType::UINT64);
    auto srcu64b = MakeRegVar("srcu64b", ir::DataType::UINT64);
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);

    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // Signed b64 div: |divisor| >= 2^63 is only INT64_MIN. The large-divisor
    // mask is derived from the abs hi half, those lanes are excluded from the
    // f32-Newton work mask, and the precomputed 0/1 quotient is applied by the
    // final sign-agnostic bypass select.
    auto signedDiv = Invoke(codegen, VF_DIV, {src64a, src64b, mask64}, zeroing, "dst64");
    ExpectContains(signedDiv, {"vcmp_lt(dst64_div_u1m, (RegTensor<int32_t>&)dst64_div_abs1_hi",
                               "vsel((RegTensor<uint32_t>&)dst64_div_q_lo, (RegTensor<uint32_t>&)dst64_div_c1_lo, "
                               "(RegTensor<uint32_t>&)dst64_div_z_lo, dst64_div_cdm",
                               "vcmp_ge(dst64_div_nlm, (RegTensor<int32_t>&)dst64_div_abs1_hi",
                               "pand(dst64_div_wm, dst64_div_wm, dst64_div_nlm",
                               "vsel((RegTensor<uint32_t>&)dst64_div_t6_lo, (RegTensor<uint32_t>&)dst64_div_q_lo, "
                               "(RegTensor<uint32_t>&)dst64_div_t6_lo, dst64_div_u1m"});
    // The signed path keeps q = 1 only for |src0| >= |src1|; the unsigned
    // two-step compare (q = 0 for src0 < src1) must not be emitted for it.
    EXPECT_EQ(signedDiv.find("vsel((RegTensor<uint32_t>&)dst64_div_q_lo, (RegTensor<uint32_t>&)dst64_div_z_lo, "
                             "(RegTensor<uint32_t>&)dst64_div_c1_lo, dst64_div_cdm"),
              std::string::npos);

    // Unsigned b64 div keeps the two-step quotient (>= -> 1, < -> 0) and the
    // divisor hi-half large test.
    auto unsignedDiv = Invoke(codegen, VF_DIV, {srcu64a, srcu64b, mask64}, zeroing, "dstu64");
    ExpectContains(unsignedDiv, {"vcmp_lt(dstu64_div_u1m, (RegTensor<int32_t>&)dstu64_div_s1_hi",
                                 "vcmp_ge(dstu64_div_nlm, (RegTensor<int32_t>&)dstu64_div_s1_hi",
                                 "pand(dstu64_div_wm, dstu64_div_nzm, dstu64_div_nlm",
                                 "vsel((RegTensor<uint32_t>&)dstu64_div_q_lo, (RegTensor<uint32_t>&)dstu64_div_z_lo, "
                                 "(RegTensor<uint32_t>&)dstu64_div_c1_lo, dstu64_div_cdm",
                                 "vsel((RegTensor<uint32_t>&)dstu64_div_t6_lo, (RegTensor<uint32_t>&)dstu64_div_q_lo, "
                                 "(RegTensor<uint32_t>&)dstu64_div_t6_lo, dstu64_div_u1m"});
}

// ============================================================================
// B64 select / compare / interleave / abs_sub / full / move emulation
// sequences (INT64 lowering).
// ============================================================================

TEST(BackendCCEVFOpsTest, EmitsB64SelectCompareAndMiscSequences)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst64 = MakeRegVar("dst64", ir::DataType::INT64);
    auto dst64b = MakeRegVar("dst64b", ir::DataType::INT64);
    auto src64a = MakeRegVar("src64a", ir::DataType::INT64);
    auto src64b = MakeRegVar("src64b", ir::DataType::INT64);
    auto src64u = MakeRegVar("src64u", ir::DataType::UINT64);
    auto dst64u = MakeRegVar("dst64u", ir::DataType::UINT64);
    auto cmp_dst = MakeRegVar("cmp_dst", ir::DataType::INT64);
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    auto int64RegPair = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{src64a->GetType(), src64a->GetType()});

    // Select (b64): deinterleave both sources + ppack mask + vsel per half +
    // interleave back (no native b64 vsel over b64 pairs).
    ExpectInvoke(codegen, VF_SELECT,
                 {"ppack(dst64_sel__pm_, mask64, LOWER)", "vdintlv(dst64_sel_t_lo_", "vdintlv(dst64_sel_f_lo_",
                  "vsel(dst64_sel__lod_", "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64a, src64b, mask64}, {}, "dst64");

    // Compare (b64, vector EQ): ppack mask + per-half vcmp_eq (signed int32
    // views on the SOURCES for INT64) + pand + punpack (the b64 result mask is
    // expanded back to 2-bit-per-element granularity).
    ExpectInvoke(codegen, VF_EQ,
                 {"ppack(cmp_dst_cmpv__pm_, mask, LOWER)", "vdintlv(cmp_dst_cmpv_s0_lo_",
                  "vcmp_eq(cmp_dst_cmpv__hir_, (RegTensor<int32_t>&)cmp_dst_cmpv_s0_hi_",
                  "pand(cmp_dst, cmp_dst_cmpv__hieq_, cmp_dst_cmpv__lor_", "punpack(cmp_dst, cmp_dst, LOWER)"},
                 {src64a, src64b, mask}, {}, "cmp_dst");

    // Compare (b64, scalar GT): scalar broadcast to b32 halves + SIGNED hi-half
    // compare (int32 views on the SOURCES for INT64) + psel tie-break via hi_eq
    // (mirrors CompareScalarImpl b64 path).
    ExpectInvoke(codegen, VF_GT,
                 {"ppack(cmp_dst_cmps__pm_, mask, LOWER)", "vdup(cmp_dst_cmps__losc_, (int32_t)((int64_t)(5))",
                  "vcmp_gt(cmp_dst_cmps__hir_, (RegTensor<int32_t>&)cmp_dst_cmps_s_hi_",
                  "psel(cmp_dst, cmp_dst_cmps__lor_", "punpack(cmp_dst, cmp_dst, LOWER)"},
                 {src64a, Int(5), mask}, {}, "cmp_dst");

    // Interleave/de_interleave (b64): split low/high 32-bit halves, gather the
    // element-level even/odd lanes, then recombine.
    ExpectInvoke(codegen, VF_INTERLEAVE, {"vdintlv(", "vintlv(", "_ilv"}, {src64a, src64b}, {}, "dst64", int64RegPair);
    ExpectInvoke(codegen, VF_DE_INTERLEAVE, {"vselr(", "vintlv((RegTensor<uint32_t>&)dst64"}, {src64a, src64b}, {},
                 "dst64", int64RegPair);

    // AbsSub (b64): borrow-chain sub + signed sign-check + negate + vsel +
    // interleave + b64 zeroing (no native b64 vabsdif).
    ExpectInvoke(
        codegen, VF_ABS_SUB,
        {"vdintlv(dst64_abssub_s0_lo_", "vsubc(dst64_abssub__borrow_, dst64_abssub__dl_", "vcmp_lt(dst64_abssub__sign_",
         "vsel(dst64_abssub__lod_", "ppack(dst64_abssub__zero_pm_", "vintlv((RegTensor<uint32_t>&)dst64"},
        {src64a, src64b, mask64}, {}, "dst64");

    // Full (b64): scalar broadcast duplicates the value into two b32 halves
    // then interleaves (masked: vdup halves; unmasked: vbr halves).
    auto dst64Type = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT64);
    ExpectInvoke(codegen, VF_FULL,
                 {"ppack(dst64_dup__pm_, mask, LOWER)", "vdup(dst64_dup__lo_, (uint32_t)((int64_t)(5))",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {Int(5), mask}, {}, "dst64", dst64Type);
    ExpectInvoke(codegen, VF_FULL, {"vbr(dst64_br__lo_, (uint32_t)((int64_t)(5))"}, {Int(5)}, {}, "dst64", dst64Type);

    // The fill width follows the destination: an int literal (INT64) must not
    // force the b64 split when the destination is b16.
    auto dst16Type = std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT16);
    ExpectInvoke(codegen, VF_FULL, {"vdup(dst16, 5, mask, MODE_ZEROING"}, {Int(5), mask}, {}, "dst16", dst16Type);

    // Move (b64): the b64 mask is expanded via pintlv_b32 so both b32 halves
    // share the element's mask bit, then vmov runs on the u32 view.
    ExpectInvoke(
        codegen, VF_MOVE,
        {"ppack(dst64_mov_tm_, mask64, LOWER)", "pintlv_b32(dst64_mov_m0_", "vmov((RegTensor<uint32_t>&)dst64"},
        {src64a, mask64}, {}, "dst64");
    // Move (b64, unmasked): vector_u64 has no plain vmov overload in the legacy
    // intrinsic set, so the copy also goes through the u32 view (AscendC
    // CopyImpl's unmasked b64 branch).
    ExpectInvoke(codegen, VF_MOVE, {"vmov((RegTensor<uint32_t>&)dst64u", "(RegTensor<uint32_t>&)src64u"}, {src64u}, {},
                 "dst64u", dst64u->GetType());
}

// Tests for load_align/store_align validation CHECKs
// ============================================================================

TEST(BackendCCEVFOpsTest, LoadAlignDataBlockRequiresMaskRegNotOffset)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);

    // DataBlock mode with integer offset instead of mask → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}, "fp16"));
}

TEST(BackendCCEVFOpsTest, LoadAlignDataBlockRejectsNonMaskVar)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);

    // DataBlock mode with a RegTensor (not MaskReg) as args[1] → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, fp16},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}, "fp16"));
}

TEST(BackendCCEVFOpsTest, LoadAlignDataBlockRejectsMaskRegDst)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::UINT32);
    auto mask = MakeMaskVar("mask");

    // DataBlock mode with MaskReg dst → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, mask},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}, "mask",
                            mask->GetType()));
}

TEST(BackendCCEVFOpsTest, LoadAlignSingleDstRejectsDintlvDist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);

    // Single-dst load_align with DINTLV_B16 dist → should reject
    // (use dst0, dst1 = vf.load_align(...DINTLV...)).
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}}, "fp16"));
}

TEST(BackendCCEVFOpsTest, LoadAlign4ArgRejectsNonDintlvDist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);

    // DINTLV requires a 2-element tuple target; a single-register target rejects.
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}},
                            "fp16", fp16->GetType()));
}

TEST(BackendCCEVFOpsTest, LoadAlign4ArgRejectsMaskRegDst)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::UINT32);
    auto mask = MakeMaskVar("mask");
    auto mask2 = MakeMaskVar("mask2");

    // DINTLV with MaskReg tuple elements → should reject
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}}, "pair",
               std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{mask->GetType(), mask2->GetType()})));
}

TEST(BackendCCEVFOpsTest, StoreAlignDataBlockRejectsNonMaskArg)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);

    // DataBlock mode with RegTensor (not MaskReg) as args[2] → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, fp16},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
}

TEST(BackendCCEVFOpsTest, StoreAlignIntlvRejectsNonMaskArg3)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);

    // INTLV mode with RegTensor (not MaskReg) as args[3] → should reject
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, fp16b, fp16}, {{"dist", EnumValue(ir::StoreDist::INTLV)}}));
}

TEST(BackendCCEVFOpsTest, StoreAlign4ArgNonIntlvRejectsRegArg)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);

    // 4-arg non-INTLV, non-post_update with RegTensor as args[2] → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, fp16b, fp16}));
}

TEST(BackendCCEVFOpsTest, StoreAlignPostUpdateAccepts4Args)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::INT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask");

    // 4-arg post_update path (dst, src, mask, stride) → should succeed
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"POST_UPDATE"}, {tile, i64, mask, Int(2)}, {{"post_update", true}});
}

TEST(BackendCCEVFOpsTest, StoreAlignExplicitNormDistExpandsToWidthQualified)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask");

    auto emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp32, mask}, {{"dist", EnumValue(ir::StoreDist::NORM)}});
    ExpectContains(emitted, {"vsts(", "NORM_B32"});
    EXPECT_EQ(emitted.find("NORM,"), std::string::npos)
        << "Should expand NORM to NORM_B32, not emit bare NORM: " << emitted;
}

TEST(BackendCCEVFOpsTest, StoreAlignExplicitWidthQualifiedDist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask");

    // Width-qualified dists select the granularity explicitly and are not
    // overridden by the src dtype (fp16 src + explicit NORM_B8 stays NORM_B8).
    auto emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask}, {{"dist", EnumValue(ir::StoreDist::NORM_B8)}});
    ExpectContains(emitted, {"vsts(", "NORM_B8"});

    // FIRST_ELEMENT_Bx maps to the ONEPT_Bx CCE DistVST constant
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask},
                     {{"dist", EnumValue(ir::StoreDist::FIRST_ELEMENT_B16)}});
    ExpectContains(emitted, {"ONEPT_B16"});

    // PACK_Bx maps to the PK_Bx CCE DistVST constant
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask}, {{"dist", EnumValue(ir::StoreDist::PACK_B32)}});
    ExpectContains(emitted, {"PK_B32"});

    // PACK4_B32 maps to the PK4_B32 CCE DistVST constant
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask}, {{"dist", EnumValue(ir::StoreDist::PACK4_B32)}});
    ExpectContains(emitted, {"PK4_B32"});

    // INTLV_Bx dual-source with explicit granularity
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, fp16b, mask},
                     {{"dist", EnumValue(ir::StoreDist::INTLV_B8)}});
    ExpectContains(emitted, {"vsts(", "INTLV_B8"});
}

TEST(BackendCCEVFOpsTest, StoreAlignAddrRegHonorsDist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask");
    auto addr = MakeAddrRegVar("addr");

    // Default (no dist): auto-select NORM_B16 by src dtype
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vst(fp16", "NORM_B16"}, {tile, fp16, mask, addr});
    // Explicit coarse dist expands by dtype (previously ignored in this path)
    auto emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, addr},
                          {{"dist", EnumValue(ir::StoreDist::FIRST_ELEMENT)}});
    ExpectContains(emitted, {"vst(", "ONEPT_B16"});
    // Explicit width-qualified dist passes through (previously ignored)
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, addr}, {{"dist", EnumValue(ir::StoreDist::PACK_B32)}});
    ExpectContains(emitted, {"vst(", "PK_B32"});
    // INTLV dist requires two source registers → reject with single-source AddrReg
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, addr}, {{"dist", EnumValue(ir::StoreDist::INTLV)}}));
    // vst has no post mode → reject post_update with AddrReg
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask, addr}, {{"post_update", true}}));
    // b64: vst simulated via int32 reinterpret + ppack/pintlv_b32 mask expansion
    emitted = Invoke(codegen, VF_STORE_ALIGN, {tile64, i64, mask, addr});
    ExpectContains(emitted, {"ppack(", "pintlv_b32(", "(RegTensor<int32_t>&)i64", "NORM_B32"});
}

TEST(BackendCCEVFOpsTest, LoadUnalignB64SimAndSqueezeDstWhitelist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto bf16 = MakeRegVar("bf16", ir::DataType::BF16);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    auto ureg = MakeUnalignRegVar("ureg");

    // load_unalign b64 with stride: simulated as uint32_t with stride*2
    // (mirrors AscendC DataCopyUnAlignImpl)
    auto emitted = Invoke(codegen, VF_LOAD_UNALIGN, {ureg, tile64, Int(4)}, {}, "i64",
                          std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT64));
    ExpectContains(emitted, {"(RegTensor<uint32_t>&)i64", "(__ubuf__ uint32_t", "(4) * 2"});
}

TEST(BackendCCEVFOpsTest, LoadAlignDualDstWidthAndB64Dist)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto tile64 = MakeTile("tile64", ir::DataType::INT64);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto bf16 = MakeRegVar("bf16", ir::DataType::BF16);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto u32 = MakeRegVar("u32", ir::DataType::UINT32);

    // 4-arg (de-interleave) form: dst1 is loaded at dst0's element width, so a
    // dst0/dst1 bit width mismatch is rejected
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}}, "pair",
               std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{fp16->GetType(), u32->GetType()})));
    // equal-width reinterpreting views stay legal
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vlds(", "DINTLV_B16"}, {tile, Int(0)},
                 {{"dist", EnumValue(ir::LoadDist::DINTLV_B16)}}, "pair",
                 std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{fp16->GetType(), bf16->GetType()}));
    // load_align b64: the resolved dist is passed through (not forced to NORM),
    // mirroring the AscendC DataCopyImpl b64 path
    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"(RegTensor<uint32_t>&)i64", "BRC_B32"}, {tile64, Int(0)},
                 {{"dist", EnumValue(ir::LoadDist::BRC)}}, "i64",
                 std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT64));
}

TEST(BackendCCEVFOpsTest, RejectsDistOutsideOpEnum)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // The dist kwarg is type-erased to int at the Python/C++ boundary, so the
    // backend validates that the value is a valid enumerator of the op's own
    // dist enum: load-only values beyond the StoreDist range (DINTLV_B8 = 20)
    // and out-of-range garbage are rejected. In-range cross-enum values are
    // undetectable here (the enum type is lost at the int boundary).
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, mask}, {{"dist", 20}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {{"dist", 30}}, "fp16"));
}

TEST(BackendCCEVFOpsTest, RejectsCreateMaskPatternOutsideEnum)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);

    // The pattern kwarg is type-erased to int: an out-of-enum value must not
    // silently fall back to PAT_ALL. (In-range values that alias another
    // enum's numeric value, e.g. MaskWidth.B16 == 1 == MaskPattern.ALLF, are
    // indistinguishable after type erasure and are treated as legal
    // MaskPattern members.)
    EXPECT_ANY_THROW(Invoke(codegen, VF_CREATE_MASK, {}, {{"pattern", 99}}, "mask"));
}

TEST(BackendCCEVFOpsTest, RejectsAstypeUint64)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto u64 = MakeRegVar("u64", ir::DataType::UINT64);
    auto f32 = MakeRegVar("f32", ir::DataType::FP32);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // vcvt has no uint64 overloads, and the AscendC Cast micro instruction
    // doesn't support uint64 either — reject early instead of failing late
    // in bisheng.
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u64, mask}, {{"dtype", ir::DataType::FP32}}, "f32"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {f32, mask}, {{"dtype", ir::DataType::UINT64}}, "u64"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {u64, mask}, {{"dtype", ir::DataType::INT64}}, "i64"));
}

TEST(BackendCCEVFOpsTest, StoreAlignInt64NormalStoreEmitsB32Simulation)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::INT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask");

    auto emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, i64, mask});
    ExpectContains(emitted, {"ppack(", "pintlv_b32(", "RegTensor<uint32_t>&", "NORM_B32", "vsts("});
    EXPECT_EQ(emitted.find("vector_2xvl_s64"), std::string::npos) << "Should not use __VF_VSTS_B64: " << emitted;
}

TEST(BackendCCEVFOpsTest, StoreAlignInt64PostUpdateEmitsB32Simulation)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::INT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask");

    auto emitted = Invoke(codegen, VF_STORE_ALIGN, {tile, i64, mask, Int(2)}, {{"post_update", true}});
    ExpectContains(emitted, {"ppack(", "pintlv_b32(", "RegTensor<uint32_t>&", "POST_UPDATE", "vsts("});
    EXPECT_EQ(emitted.find("vector_2xvl_s64"), std::string::npos) << "Should not use __VF_VSTS_B64: " << emitted;
}

TEST(BackendCCEVFOpsTest, StoreAlignRejectsTooFewArgs)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);

    // Only 2 args (dst_ptr, src_reg) without MaskReg src → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16}));
}

// ============================================================================
// CoerceScalarToInt: float-constant scalar coerced to int literal for int src
// ============================================================================

TEST(BackendCCEVFOpsTest, CoercesFloatScalarToInt64Minimum)
{
    // -2^63 is exactly representable as a double and is a valid int64 value.
    auto minimum = Float(-9223372036854775808.0);
    EXPECT_EQ(cce::CoerceScalarToInt(minimum, ir::DataType::INT64, "unused"), "(-9223372036854775807LL - 1LL)");
    EXPECT_EQ(cce::CoerceScalarToInt(Float(-3.5), ir::DataType::INT64, "unused"), "-3");
    EXPECT_EQ(cce::CoerceScalarToInt(minimum, ir::DataType::UINT64, "unused"), "9223372036854775808u");
}

TEST(BackendCCEVFOpsTest, CoercesFloatScalarToIntForInt32Src)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::INT32);
    auto i32_src = MakeRegVar("i32_src", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // Float 3.5 should be truncated to 3 in the emitted code, not "3.500000"
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 3, "}, {i32_src, Float(3.5), mask}, zeroing, "i32_dst");
    ExpectInvoke(codegen, VF_ADDS, {"vadds(", ", 3, "}, {i32_src, Float(3.5), mask}, zeroing, "i32_dst");
    ExpectInvoke(codegen, VF_MINS, {"vmins(", ", 3, "}, {i32_src, Float(3.5), mask}, zeroing, "i32_dst");
    ExpectInvoke(codegen, VF_MAXS, {"vmaxs(", ", 3, "}, {i32_src, Float(3.5), mask}, zeroing, "i32_dst");
    // 0.9 should be truncated to 0
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 0, "}, {i32_src, Float(0.9), mask}, zeroing, "i32_dst");
    // 1e10 should wrap to int32: static_cast<int32_t>(10000000000) = 1410065408
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 1410065408, "}, {i32_src, Float(1e10), mask}, zeroing, "i32_dst");
}

TEST(BackendCCEVFOpsTest, CoercesFloatScalarForUintAndInt16)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto u16_dst = MakeRegVar("u16_dst", ir::DataType::UINT16);
    auto u16_src = MakeRegVar("u16_src", ir::DataType::UINT16);
    auto u32_dst = MakeRegVar("u32_dst", ir::DataType::UINT32);
    auto u32_src = MakeRegVar("u32_src", ir::DataType::UINT32);
    auto i16_dst = MakeRegVar("i16_dst", ir::DataType::INT16);
    auto i16_src = MakeRegVar("i16_src", ir::DataType::INT16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // UINT16: 3.5→3, emitted with "u" suffix
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 3u, "}, {u16_src, Float(3.5), mask}, zeroing, "u16_dst");
    // UINT32: 3.5→3u
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 3u, "}, {u32_src, Float(3.5), mask}, zeroing, "u32_dst");
    // INT16: 3.5→3 (no suffix)
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 3, "}, {i16_src, Float(3.5), mask}, zeroing, "i16_dst");
    // INT16: 700.0 wraps to static_cast<int16_t>(700) = 700
    ExpectInvoke(codegen, VF_MULS, {"vmuls(", ", 700, "}, {i16_src, Float(700.0), mask}, zeroing, "i16_dst");
}

TEST(BackendCCEVFOpsTest, DoesNotCoerceForFloatSrc)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp32_dst = MakeRegVar("fp32_dst", ir::DataType::FP32);
    auto fp32_src = MakeRegVar("fp32_src", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // FP32 src: float scalar should NOT be coerced — stays as float literal
    auto emitted = Invoke(codegen, VF_MULS, {fp32_src, Float(3.5), mask}, zeroing, "fp32_dst");
    ExpectContains(emitted, {"vmuls("});
    // Should contain the float value, not truncated integer
    EXPECT_NE(emitted.find("3.5"), std::string::npos) << emitted;
}

TEST(BackendCCEVFOpsTest, MulsAcceptsInt64ScalarConvertedToSrcType)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::INT32);
    auto i32_src = MakeRegVar("i32_src", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    ExpectInvoke(codegen, VF_MULS, {"vmuls("}, {i32_src, Int(3), mask}, zeroing, "i32_dst");
}

TEST(BackendCCEVFOpsTest, MulsRejectsUnlistedIntTypes)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i8_src = MakeRegVar("i8_src", ir::DataType::INT8);
    auto u8_src = MakeRegVar("u8_src", ir::DataType::UINT8);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // INT8/UINT8 src not in the supported type list (b16/b32/b64 int + FP16/FP32)
    // → should reject. INT64/UINT64 are supported via the b64 emulation path.
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS, {i8_src, Float(2.0), mask}, zeroing));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS, {u8_src, Float(2.0), mask}, zeroing));
}

TEST(BackendCCEVFOpsTest, CompareScalarCoercesFloatToInt)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::UINT32);
    auto i32_src = MakeRegVar("i32_src", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // vcmps_eq with INT32 src + float 3.5 scalar → should emit "3" not "3.500000"
    ExpectInvoke(codegen, VF_EQ, {"vcmps_eq("}, {i32_src, Float(3.5), mask}, {}, "i32_dst");
    auto emitted = Invoke(codegen, VF_EQ, {i32_src, Float(3.5), mask}, {}, "i32_dst");
    EXPECT_NE(emitted.find(", 3,"), std::string::npos) << "Expected int 3 in: " << emitted;
    EXPECT_EQ(emitted.find("3.5"), std::string::npos) << "Should not have float literal: " << emitted;
}

TEST(BackendCCEVFOpsTest, StoreAlignAcceptsCompatibleIntDtypes)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile_i32 = MakeTile("tile_i32", ir::DataType::INT32);
    auto u32_reg = MakeRegVar("u32_reg", ir::DataType::UINT32);
    auto mask = MakeMaskVar("mask");

    // INT32 dst + UINT32 src: GetUBufPtr casts dst pointer to src type
    ExpectInvoke(codegen, VF_STORE_ALIGN, {"vsts("}, {tile_i32, u32_reg, mask});
}

TEST(BackendCCEVFOpsTest, AxpyAcceptsInt64Scalar)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i64_dst = MakeRegVar("i64_dst", ir::DataType::INT64);
    auto i64_src = MakeRegVar("i64_src", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // Python int 2 → ConstInt(INT64) → allowed for axpy. B64 axpy lowers to
    // the Muls+Add emulation (no native b64 vaxpy): scalar broadcast +
    // MulB64 + AddB64 carry chain + interleave.
    ExpectInvoke(codegen, VF_AXPY,
                 {"ppack(i64_dst_axpy__pm_", "vdup(i64_dst_axpy__losc_, (int32_t)((int64_t)(2))",
                  "vmull((RegTensor<uint32_t>&)i64_dst_axpy__mul_lo_", "vaddc(i64_dst_axpy__carry_",
                  "vintlv((RegTensor<uint32_t>&)i64_dst"},
                 {i64_src, Int(2), mask}, zeroing, "i64_dst");
}

TEST(BackendCCEVFOpsTest, AxpyCoercesFloatScalarToInt64)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i64_dst = MakeRegVar("i64_dst", ir::DataType::INT64);
    auto i64_src = MakeRegVar("i64_src", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};

    // INT64 src + float 3.5 → coerced to int 3 in the b64 scalar broadcast
    auto emitted = Invoke(codegen, VF_AXPY, {i64_src, Float(3.5), mask}, zeroing, "i64_dst");
    ExpectContains(emitted, {"vdup(i64_dst_axpy__losc_, (int32_t)((int64_t)(3))", "vaddc(i64_dst_axpy__carry_"});
    EXPECT_EQ(emitted.find("3.5"), std::string::npos) << "Scalar should be coerced to int: " << emitted;
}

TEST(BackendCCEVFOpsTest, StoreAlignAddrRegRejectsNonMaskArg2)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP16);
    auto fp16 = MakeRegVar("fp16", ir::DataType::FP16);
    auto fp16b = MakeRegVar("fp16b", ir::DataType::FP16);

    // AddrReg path: 4 args with RegTensor (not MaskReg) as args[2] → reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, fp16, fp16b, fp16b}));
}

// ============================================================================
// ReduceSum: INT16/UINT16 32-bit accumulator, INT64/UINT64 lowering
// ============================================================================

TEST(BackendCCEVFOpsTest, ReduceSumInt16UsesInt32Accumulator)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i16_src = MakeRegVar("i16_src", ir::DataType::INT16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // vcadd has no (int16,int16) form: the dst is a b32 accumulator, so the IR
    // declares it as int32 (DeduceVFReduceSumType) and no cast is emitted.
    auto emitted = Invoke(codegen, VF_REDUCE_SUM, {i16_src, mask}, {}, "sum_dst", ScalarType(ir::DataType::INT32));
    ExpectContains(emitted, {"RtWrap<int32_t> sum_dst;", "vcadd(sum_dst, i16_src"});
    EXPECT_EQ(emitted.find("RegTensor<int32_t>&"), std::string::npos) << "unexpected dst cast: " << emitted;
}

TEST(BackendCCEVFOpsTest, ReduceSumUint16UsesUint32Accumulator)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto u16_src = MakeRegVar("u16_src", ir::DataType::UINT16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    auto emitted = Invoke(codegen, VF_REDUCE_SUM, {u16_src, mask}, {}, "sum_dst", ScalarType(ir::DataType::UINT32));
    ExpectContains(emitted, {"RtWrap<uint32_t> sum_dst;", "vcadd(sum_dst, u16_src"});
    EXPECT_EQ(emitted.find("RegTensor<uint32_t>&"), std::string::npos) << "unexpected dst cast: " << emitted;
}

TEST(BackendCCEVFOpsTest, ReduceSumInt32NoCast)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::INT32);
    auto i32_src = MakeRegVar("i32_src", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // INT32 src: same-type, no cast needed
    auto emitted = Invoke(codegen, VF_REDUCE_SUM, {i32_src, mask}, {}, "i32_dst");
    ExpectContains(emitted, {"vcadd("});
    EXPECT_EQ(emitted.find("RegTensor<int32_t>&"), std::string::npos) << "INT32 should not need cast: " << emitted;
}

TEST(BackendCCEVFOpsTest, ReduceSumFp32NoCast)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto fp32_dst = MakeRegVar("fp32_dst", ir::DataType::FP32);
    auto fp32_src = MakeRegVar("fp32_src", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    auto emitted = Invoke(codegen, VF_REDUCE_SUM, {fp32_src, mask}, {}, "fp32_dst");
    ExpectContains(emitted, {"vcadd("});
    EXPECT_EQ(emitted.find("RegTensor<"), std::string::npos) << "FP32 should not need cast: " << emitted;
}

TEST(BackendCCEVFOpsTest, ReduceSumDatablockInt16UsesInt32Accumulator)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i16_src = MakeRegVar("i16_src", ir::DataType::INT16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // Datablock SUM widens too: vcgadd supports the (int32,int16) pair, and the
    // documented datablock contract is a 32-bit accumulator.
    auto emitted = Invoke(codegen, VF_REDUCE_SUM, {i16_src, mask}, {{"datablock", true}}, "sum_dst",
                          ScalarType(ir::DataType::INT32));
    ExpectContains(emitted, {"RtWrap<int32_t> sum_dst;", "vcgadd(sum_dst, i16_src"});
    EXPECT_EQ(emitted.find("RegTensor<int32_t>&"), std::string::npos) << "unexpected dst cast: " << emitted;
}

TEST(BackendCCEVFOpsTest, ReduceSumAcceptsInt64)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i64_dst = MakeRegVar("i64_dst", ir::DataType::INT64);
    auto i64_src = MakeRegVar("i64_src", ir::DataType::INT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // B64 sum lowers to the 16-bit carry decomposition (no native b64 vcadd).
    ExpectInvoke(codegen, VF_REDUCE_SUM,
                 {"ppack(i64_dst_b64rs_pm, mask, LOWER)", "vdup(i64_dst_b64rs_lowf_, (int32_t)0xFFFF",
                  "vcadd(i64_dst_b64rs_lowr_", "vintlv((RegTensor<uint32_t>&)i64_dst"},
                 {i64_src, mask}, {}, "i64_dst");
}

TEST(BackendCCEVFOpsTest, ReduceSumAcceptsUint64)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto u64_dst = MakeRegVar("u64_dst", ir::DataType::UINT64);
    auto u64_src = MakeRegVar("u64_src", ir::DataType::UINT64);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    ExpectInvoke(
        codegen, VF_REDUCE_SUM,
        {"ppack(u64_dst_b64rs_pm, mask, LOWER)", "vcadd(u64_dst_b64rs_lowr_", "vintlv((RegTensor<uint32_t>&)u64_dst"},
        {u64_src, mask}, {}, "u64_dst");
}

TEST(BackendCCEVFOpsTest, ReduceSumRejectsBf16)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto bf16_dst = MakeRegVar("bf16_dst", ir::DataType::BF16);
    auto bf16_src = MakeRegVar("bf16_src", ir::DataType::BF16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    EXPECT_ANY_THROW(Invoke(codegen, VF_REDUCE_SUM, {bf16_src, mask}, {}, "bf16_dst"));
}

TEST(BackendCCEVFOpsTest, ReduceSumRejectsInt8)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i8_dst = MakeRegVar("i8_dst", ir::DataType::INT8);
    auto i8_src = MakeRegVar("i8_src", ir::DataType::INT8);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    EXPECT_ANY_THROW(Invoke(codegen, VF_REDUCE_SUM, {i8_src, mask}, {}, "i8_dst"));
}

// ============================================================================
// SqueezeStoreUnAlign / SqueezeStoreUnAlignPost — vstur/vstar squeeze path
// ============================================================================

TEST(BackendCCEVFOpsTest, SqueezeStoreUnAlignEmitsVstur)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");

    auto emitted = Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN, {tile, fp32, ureg});
    ExpectContains(emitted, {"vstur(", "POST_UPDATE", "RegTensor<int32_t>", "(__ubuf__ int32_t *)"});
}

TEST(BackendCCEVFOpsTest, SqueezeStoreUnAlignRejectsWrongArgCount)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);

    // 2 args (missing align_reg) → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN, {tile, fp32}));
}

TEST(BackendCCEVFOpsTest, SqueezeStoreUnAlignPostEmitsVstar)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");

    auto emitted = Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN_POST, {tile, ureg});
    ExpectContains(emitted, {"vstar(", "(__ubuf__ int32_t *)"});
}

TEST(BackendCCEVFOpsTest, SqueezeStoreUnAlignPostRejectsWrongArgCount)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");
    auto extra = MakeRegVar("extra", ir::DataType::UINT32);

    // 3 args (extra) → should reject
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN_POST, {tile, ureg, extra}));
}

TEST(BackendCCEVFOpsTest, StoreUnAlignStrideRejectsPostUpdateFalse)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");

    // stride requires post_update=True (vstus postUpdateStride advances the pointer)
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_UNALIGN, {tile, fp32, ureg, Int(2)}));
}

TEST(BackendCCEVFOpsTest, StoreUnAlignPostNormEmitsVstasThreeArgs)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");

    // post_update=False (NORM): vstas takes 3 args (no POST_UPDATE suffix)
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, Int(2)});
    ExpectContains(emitted, {"vstas(", "(__ubuf__ int32_t *&)"});
    // NORM mode must NOT emit POST_UPDATE as 4th arg
    EXPECT_EQ(emitted.find("POST_UPDATE"), std::string::npos);
}

TEST(BackendCCEVFOpsTest, StoreUnAlignAddrRegEmitsVstu)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");
    auto addr = MakeAddrRegVar("addr");

    // AddrReg as 4th arg → vstu(ureg, areg, vreg, dst, POST_UPDATE)
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN, {tile, fp32, ureg, addr}, {{"post_update", true}});
    ExpectContains(emitted, {"vstu(", "POST_UPDATE", "(__ubuf__ int32_t *&)"});
}

TEST(BackendCCEVFOpsTest, StoreUnAlignAddrRegNormEmitsVstuWithNorm)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto fp32 = MakeRegVar("fp32", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");
    auto addr = MakeAddrRegVar("addr");

    // vstu (AddrReg form) supports NORM mode; the strided vstus form does not
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN, {tile, fp32, ureg, addr}, {{"post_update", false}});
    ExpectContains(emitted, {"vstu(", "NORM", "(__ubuf__ int32_t *&)"});
}

TEST(BackendCCEVFOpsTest, StoreUnAlignPostAddrRegEmitsVsta)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");
    auto addr = MakeAddrRegVar("addr");

    // AddrReg as 3rd arg → vsta(ureg, dst, areg)
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, addr});
    ExpectContains(emitted, {"vsta(", "(__ubuf__ int32_t *&)"});
    // vsta has no POST_UPDATE suffix
    EXPECT_EQ(emitted.find("POST_UPDATE"), std::string::npos);
}

TEST(BackendCCEVFOpsTest, StoreUnAlignPostAddrRegRejectsPostUpdate)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto ureg = MakeUnalignRegVar("ureg");
    auto addr = MakeAddrRegVar("addr");

    // vsta has no post mode; post_update kwarg should be rejected
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, addr}, {{"post_update", true}}));
}

TEST(BackendCCEVFOpsTest, StoreUnAlignB64EmitsVstusWithInt32CastAndDoubledStride)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::INT64);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto ureg = MakeUnalignRegVar("ureg");

    // b64 strided: cast to int32_t, stride doubled (mirrors AscendC b64 vstus path)
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN, {tile, i64, ureg, Int(4)}, {{"post_update", true}});
    ExpectContains(emitted, {"vstus(", "(4) * 2", "RegTensor<int32_t>", "(__ubuf__ int32_t *&)"});
}

TEST(BackendCCEVFOpsTest, StoreUnAlignPostB64EmitsVstasWithInt32CastAndDoubledStride)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::INT64);
    auto ureg = MakeUnalignRegVar("ureg");

    // b64 strided post: cast to int32_t, stride doubled
    auto emitted = Invoke(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, Int(4)}, {{"post_update", true}});
    ExpectContains(emitted, {"vstas(", "(4) * 2", "(__ubuf__ int32_t *&)"});
}

// ============================================================================
// High-precision mode: subnormal threshold, union declaration, temp regs
// ============================================================================

TEST(BackendCCEVFOpsTest, HighPrecisionEmitsSubnormalThreshold)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // All unary high-precision ops must emit the subnormal threshold 0x007FFFFF
    ExpectInvoke(codegen, VF_EXP, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LN, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_SQRT, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG2, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG10, {"0x007FFFFF"}, {src, mask}, {{"precision", true}}, "dst");
}

TEST(BackendCCEVFOpsTest, HighPrecisionEmitsUnionAndTempRegs)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // exp: union + MaskReg + RtWrap<float> temps
    ExpectInvoke(codegen, VF_EXP, {"union { uint32_t i; float f; }", "MaskReg ", "RtWrap<float> "}, {src, mask},
                 {{"precision", true}}, "dst");
    // sqrt: same pattern
    ExpectInvoke(codegen, VF_SQRT, {"union { uint32_t i; float f; }", "RtWrap<float> "}, {src, mask},
                 {{"precision", true}}, "dst");
    // ln: same pattern
    ExpectInvoke(codegen, VF_LN, {"union { uint32_t i; float f; }", "MaskReg ", "RtWrap<float> "}, {src, mask},
                 {{"precision", true}}, "dst");
}

TEST(BackendCCEVFOpsTest, HighPrecisionDivEmitsTempRegsAndInstructions)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src0 = MakeRegVar("src0");
    auto src1 = MakeRegVar("src1");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // div high-precision: emits RegTensor<float> temps + full DivPrecisionImpl
    // sequence (bypass mask, subnormal scaling, +/-1 ulp rounding correction)
    auto emitted = Invoke(codegen, VF_DIV, {src0, src1, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"RegTensor<float>", "vmuls(", "vmula(", "vdiv(", "vcmps_ge(", "vabs("});
    // Should NOT emit a subnormal threshold constant (div scales via exponent
    // extraction, not a fixed threshold)
    EXPECT_EQ(emitted.find("0x007FFFFF"), std::string::npos) << emitted;
}

TEST(BackendCCEVFOpsTest, HighPrecisionDivFp16EmitsIeee754HalfImpl)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst", ir::DataType::FP16);
    auto src0 = MakeRegVar("src0", ir::DataType::FP16);
    auto src1 = MakeRegVar("src1", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // FP16 high-precision mirrors AscendC DivIEEE754HalfImpl: subnormal
    // normalization (threshold 0x03FF, scale 2^10), exponent standardization
    // (0x83FF mask, 0x3C00 bias), raw vdiv on normalized operands, compensation
    // and overflow/underflow clamping on the exponent difference.
    auto emitted = Invoke(codegen, VF_DIV, {src0, src1, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"union { uint16_t i; half f; }", "0x03FF", "0x83FF", "0x3C00", "RegTensor<half>",
                             "RegTensor<int16_t>", "vcmps_lt(", "vcmp_le(", "vdiv(", "vmuls(", "vshr("});
    EXPECT_EQ(emitted.find("0x007FFFFF"), std::string::npos) << "FP16 should use 0x03FF, not 0x007FFFFF: " << emitted;
}

TEST(BackendCCEVFOpsTest, HighPrecisionDivRejectsNonFloat)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto i32_dst = MakeRegVar("i32_dst", ir::DataType::INT32);
    auto i32_src0 = MakeRegVar("i32_src0", ir::DataType::INT32);
    auto i32_src1 = MakeRegVar("i32_src1", ir::DataType::INT32);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // INT32 src + precision=True → should reject (only FP16/FP32 supported)
    EXPECT_ANY_THROW(Invoke(codegen, VF_DIV, {i32_src0, i32_src1, mask}, {{"precision", true}}, "i32_dst"));
}

TEST(BackendCCEVFOpsTest, PrecisionFalseBehavesAsDefault)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}, {"precision", false}};

    // precision=False should emit standard single-instruction, not multi-instruction
    ExpectInvoke(codegen, VF_EXP, {"vexp("}, {src, mask}, zeroing, "dst");
    ExpectInvoke(codegen, VF_LN, {"vln("}, {src, mask}, zeroing, "dst");
    ExpectInvoke(codegen, VF_SQRT, {"vsqrt("}, {src, mask}, zeroing, "dst");
    auto emitted = Invoke(codegen, VF_SQRT, {src, mask}, zeroing, "dst");
    EXPECT_EQ(emitted.find("vcmps_lt("), std::string::npos) << "precision=False should not emit high-precision";
}

TEST(BackendCCEVFOpsTest, HighPrecisionLog2EmitsCorrectCompensation)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // log2 high-precision: compensation is -23 (integer), scale factor 1/ln2
    auto emitted = Invoke(codegen, VF_LOG2, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"vcmps_lt(", "8388608.0f", "1.4426950408889634f", "-23.0f", "vsel("});
    // Should NOT have the default-mode 0.434294 constant (that's log10)
    EXPECT_EQ(emitted.find("0.434294"), std::string::npos) << emitted;
}

TEST(BackendCCEVFOpsTest, HighPrecisionLog10EmitsCorrectCompensation)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // log10 high-precision: compensation is -6.923689900271567f, scale 1/ln10
    auto emitted = Invoke(codegen, VF_LOG10, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"vcmps_lt(", "8388608.0f", "0.43429448190325176f", "-6.923689900271567f", "vsel("});
    // Should NOT have the log2 constant 1/ln2
    EXPECT_EQ(emitted.find("1.442695"), std::string::npos) << emitted;
}

TEST(BackendCCEVFOpsTest, HighPrecisionHalfEmitsHalfSubnormalThreshold)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst", ir::DataType::FP16);
    auto src = MakeRegVar("src", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    ExpectInvoke(codegen, VF_EXP, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LN, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_SQRT, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG2, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
    ExpectInvoke(codegen, VF_LOG10, {"0x03FF"}, {src, mask}, {{"precision", true}}, "dst");
}

TEST(BackendCCEVFOpsTest, HighPrecisionHalfEmitsHalfTypeRegsAndConstants)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst", ir::DataType::FP16);
    auto src = MakeRegVar("src", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    auto emitted = Invoke(codegen, VF_LN, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"RtWrap<half>", "1024.0f", "-6.931471805599453094172f"});

    emitted = Invoke(codegen, VF_LOG2, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"RtWrap<half>", "1024.0f", "-10.0f", "1.4426950408889634f"});

    emitted = Invoke(codegen, VF_LOG10, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"RtWrap<half>", "1024.0f", "-3.01029995663981f", "0.43429448190325176f"});

    emitted = Invoke(codegen, VF_SQRT, {src, mask}, {{"precision", true}}, "dst");
    // Scale-down compensation is 2^-6 (sqrt(2^12) = 2^6), mirroring AscendC 0x2400.
    ExpectContains(emitted, {"RtWrap<half>", "4096.0f", "0.015625f"});

    emitted = Invoke(codegen, VF_EXP, {src, mask}, {{"precision", true}}, "dst");
    ExpectContains(emitted, {"RtWrap<half>"});
    EXPECT_EQ(emitted.find("0x007FFFFF"), std::string::npos) << "FP16 should use 0x03FF, not 0x007FFFFF: " << emitted;
}

TEST(BackendCCEVFOpsTest, Log2Log10HalfPrecisionWidensToFloat)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto src = MakeRegVar("src", ir::DataType::FP16);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);

    // High-precision FP16 promotes half to fp32 (vintlv + 2x vcvt), runs
    // vln/vmuls in fp32, then narrows back with a single CAST_RINT rounding
    // (punpack + 2x vcvt + 2x vdintlv + vsel), mirroring AscendC LogXImpl.
    const std::vector<std::string> widen = {"punpack(", "vintlv(", "RtWrap<float>", "vcvt(",    "vln(",
                                            "vmuls(",   "ROUND_R", "RS_DISABLE",    "vdintlv(", "vsel("};
    const auto fp16 = ScalarType(ir::DataType::FP16);
    ExpectContains(Invoke(codegen, VF_LOG2, {src, mask}, {{"precision", true}}, "dst", fp16), widen);
    ExpectContains(Invoke(codegen, VF_LOG10, {src, mask}, {{"precision", true}}, "dst", fp16), widen);

    // Standard FP16 keeps the single-instruction vln path (FTZ on subnormals).
    auto log2Std = Invoke(codegen, VF_LOG2, {src, mask}, {}, "dst", fp16);
    ExpectContains(log2Std, {"vln(", "1.4426950408889634f"});
    EXPECT_EQ(log2Std.find("vintlv("), std::string::npos) << log2Std;
    auto log10Std = Invoke(codegen, VF_LOG10, {src, mask}, {}, "dst", fp16);
    ExpectContains(log10Std, {"vln(", "0.4342944819032518f"});
    EXPECT_EQ(log10Std.find("vintlv("), std::string::npos) << log10Std;
}

TEST(BackendCCEVFOpsTest, CompareRejectsMixedDtypeSources)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT32);
    auto i32_src = MakeRegVar("i32_src", ir::DataType::INT32);
    auto u32_src = MakeRegVar("u32_src", ir::DataType::UINT32);
    auto fp32_src = MakeRegVar("fp32_src", ir::DataType::FP32);

    // AscendC CompareImpl takes both sources as one register type U — mixed
    // dtypes (even equal bit width) are rejected, no reinterpret casts.
    EXPECT_ANY_THROW(Invoke(codegen, VF_EQ, {i32_src, u32_src, mask}, {}, "mask"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LT, {i32_src, u32_src, mask}, {}, "mask"));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EQ, {fp32_src, i32_src, mask}, {}, "mask"));
    // Same-type positive control still takes the vector form.
    ExpectInvoke(codegen, VF_EQ, {"vcmp_eq("}, {i32_src, i32_src, mask}, {}, "mask");
}

TEST(BackendCCEVFOpsTest, BitCastEmitsReferenceCast)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto bf16_reg = MakeRegVar("bf16_reg", ir::DataType::BF16);
    auto u32_reg = MakeRegVar("u32_reg", ir::DataType::UINT32);
    auto view = MakeRegVar("view", ir::DataType::UINT16);
    const auto* info = BackendCCE::Instance().GetOpInfo(VF_BIT_CAST);
    ASSERT_NE(info, nullptr);

    // Value-form: the reinterpret cast is emitted as an assignment to the
    // result target register.
    ExpectInvoke(codegen, VF_BIT_CAST, {"view = (RegTensor<uint16_t>&)bf16_reg;"}, {bf16_reg},
                 {{"dtype", ir::DataType::UINT16}}, "view");
    ExpectInvoke(codegen, VF_BIT_CAST, {"u32_reg = (RegTensor<uint32_t>&)u32_reg;"}, {u32_reg},
                 {{"dtype", ir::DataType::UINT32}}, "u32_reg");
}

TEST(BackendCCEVFOpsTest, BitCastViewFeedsVectorCompare)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto preg_b8 = MakeMaskVar("preg_b8", ir::DataType::UINT8);
    auto vreg_high = MakeRegVar("vreg_high", ir::DataType::UINT8);
    auto idx_high = MakeRegVar("idx_high", ir::DataType::UINT32);
    auto idx_view = MakeRegVar("idx_high_view", ir::DataType::UINT8);

    // The parser materializes a nested bit_cast into a temp register; the compare
    // must dispatch the temp to the vector form (vcmp_eq), not vcmps_eq.
    Invoke(codegen, VF_BIT_CAST, {idx_high}, {{"dtype", ir::DataType::UINT8}}, "idx_view");
    ExpectInvoke(codegen, VF_EQ, {"vcmp_eq("}, {vreg_high, idx_view, preg_b8}, {}, "preg_b8");
    EXPECT_EQ(Invoke(codegen, VF_EQ, {vreg_high, idx_view, preg_b8}, {}, "preg_b8").find("vcmps_"), std::string::npos)
        << "u8 register source must not take the scalar compare path";
}

TEST(BackendCCEVFOpsTest, UsesAddrRegElementViewForB8)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile8 = MakeTile("tile8", ir::DataType::INT8);
    auto i8 = MakeRegVar("i8", ir::DataType::INT8);
    auto mask = MakeMaskVar("mask", ir::DataType::UINT8);
    auto addr = MakeAddrRegVar("addr");

    ExpectInvoke(codegen, VF_LOAD_ALIGN, {"vld((RegTensor<uint8_t>&)i8", "(__ubuf__ uint8_t *)tile8", "addr", "NORM"},
                 {tile8, addr}, {}, "i8", i8->GetType());
    ExpectInvoke(codegen, VF_STORE_ALIGN,
                 {"vst((RegTensor<uint8_t>&)i8", "(__ubuf__ uint8_t *)tile8", "addr", "NORM_B8", "mask"},
                 {tile8, i8, mask, addr});
}

ir::ExprPtr WrongOperandKind(const ir::ExprPtr& operand)
{
    return ir::As<ir::TileType>(operand->GetType()) != nullptr ? MakeRegVar("bad_reg") : MakeTile("bad_tile");
}

// Every operand position of a valid baseline call is replaced by a
// different-kind operand; the emitter must reject each substitution. This
// drives the false branch of the per-interface operand-kind checks.
void ExpectRejectsOperandKind(CapturingCCECodegen& codegen, const std::string& name, std::vector<ir::ExprPtr> args,
                              Kwargs kwargs = {}, const std::string& target = "result",
                              ir::TypePtr targetType = nullptr)
{
    for (size_t i = 0; i < args.size(); ++i) {
        auto mutated = args;
        mutated[i] = WrongOperandKind(args[i]);
        EXPECT_ANY_THROW(Invoke(codegen, name, std::move(mutated), kwargs, target, targetType))
            << name << " position " << i;
    }
}

TEST(BackendCCEVFOpsTest, EmitsAccumulatorAndMergeAliases)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto dst = MakeRegVar("dst");
    auto old = MakeRegVar("old");
    auto src = MakeRegVar("src");
    auto mask = MakeMaskVar("mask");
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto u16 = MakeRegVar("u16", ir::DataType::UINT16);

    ExpectInvoke(codegen, VF_AXPY_ACC, {"dst = old;", "vaxpy("}, {old, src, Float(0.5), mask}, {}, "dst");
    ExpectInvoke(codegen, VF_MUL_DST_ADD_ACC, {"dst = old;", "vmadd("}, {old, src, src, mask}, {}, "dst");
    ExpectInvoke(codegen, VF_HISTOGRAM_ACC, {"u16 = old;", "chistv2("}, {old, u8, mask},
                 {{"bin_type", EnumValue(ir::BinType::BIN0)}}, "u16", u16->GetType());
    ExpectInvoke(codegen, VF_MOVE_MERG, {"dst = old;", "vmov("}, {old, src, mask}, {}, "dst");
}

TEST(BackendCCEVFOpsTest, RejectsWrongOperandKindsAcrossEmitters)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    const ir::DataType badDt(static_cast<uint8_t>(0xFF));
    auto tile = MakeTile("tile");
    auto tile8 = MakeTile("tile8", ir::DataType::INT8);
    auto reg = MakeRegVar("reg");
    auto f16 = MakeRegVar("f16", ir::DataType::FP16);
    auto i8 = MakeRegVar("i8", ir::DataType::INT8);
    auto i16 = MakeRegVar("i16", ir::DataType::INT16);
    auto i32 = MakeRegVar("i32", ir::DataType::INT32);
    auto i64 = MakeRegVar("i64", ir::DataType::INT64);
    auto u8 = MakeRegVar("u8", ir::DataType::UINT8);
    auto u32 = MakeRegVar("u32", ir::DataType::UINT32);
    auto fp8 = MakeRegVar("fp8", ir::DataType::FP8E4M3FN);
    auto badReg = MakeRegVar("bad_dtype_reg", badDt);
    auto mask = MakeMaskVar("mask");
    auto mask2 = MakeMaskVar("mask2");
    auto addr = MakeAddrRegVar("addr");
    auto ureg = MakeUnalignRegVar("ureg");
    auto pairType = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{reg->GetType(), reg->GetType()});
    auto i16Scalar = std::make_shared<const ir::ConstInt>(1, ir::DataType::INT16, ir::Span::Unknown());
    auto badScalar = std::make_shared<const ir::ConstFloat>(0.5, badDt, ir::Span::Unknown());

    // Broadcast / move.
    ExpectRejectsOperandKind(codegen, VF_FULL, {Float(0.5), mask});
    ExpectRejectsOperandKind(codegen, VF_MOVE, {reg, mask});
    ExpectRejectsOperandKind(codegen, VF_MOVE, {mask, mask2});
    ExpectRejectsOperandKind(codegen, VF_MOVE_MERG, {reg, reg, mask});
    ExpectRejectsOperandKind(codegen, VF_MOVE_MERG, {mask, mask2, mask});

    // Binary elementwise.
    ExpectRejectsOperandKind(codegen, VF_MAX, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAX, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAX, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAX, {i32, u32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MIN, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MIN, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MIN, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_ADD, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_SUB, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUB, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUB, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_AND, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_AND, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_AND, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_AND, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_XOR, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_XOR, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_XOR, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_XOR, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_OR, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_OR, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_OR, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_OR, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_MUL, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL, {reg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_DIV, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_DIV, {i8, i8, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_DIV, {i32, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_ABS_SUB, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_ABS_SUB, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ABS_SUB, {f16, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_EXP_SUB, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_EXP_SUB, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EXP_SUB, {f16, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EXP_SUB, {f16, f16, mask}, {}, "result", f16->GetType()));

    // Reduce / pair-reduce.
    ExpectRejectsOperandKind(codegen, VF_REDUCE_SUM, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_REDUCE_SUM, {badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_REDUCE_SUM, {badReg, mask}, {{"datablock", true}}));
    ExpectRejectsOperandKind(codegen, VF_REDUCE_MAX, {reg, mask});
    ExpectRejectsOperandKind(codegen, VF_REDUCE_MIN, {reg, mask});
    ExpectRejectsOperandKind(codegen, VF_PAIR_REDUCE_SUM, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_PAIR_REDUCE_SUM, {i8, mask}));

    // Scalar and unary elementwise.
    ExpectRejectsOperandKind(codegen, VF_MULS, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS, {badReg, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS, {reg, badScalar, mask}));
    ExpectRejectsOperandKind(codegen, VF_ADDS, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADDS, {badReg, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADDS, {reg, badScalar, mask}));
    ExpectRejectsOperandKind(codegen, VF_MINS, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MINS, {badReg, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MINS, {reg, badScalar, mask}));
    ExpectRejectsOperandKind(codegen, VF_MAXS, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAXS, {badReg, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAXS, {reg, badScalar, mask}));
    ExpectRejectsOperandKind(codegen, VF_LEAKY_RELU, {reg, Float(0.1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_LEAKY_RELU, {badReg, Float(0.1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LEAKY_RELU, {reg, Int(1), mask}));
    ExpectRejectsOperandKind(codegen, VF_LN, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_LN, {i32, mask}));
    ExpectRejectsOperandKind(codegen, VF_LOG, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOG, {i32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EXP, {i32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ABS, {u32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQRT, {i32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_RELU, {i8, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_NEG, {u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_NOT, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_NOT, {badReg, mask}));
    ExpectRejectsOperandKind(codegen, VF_TRUNCATE, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_TRUNCATE, {i32, mask}));
    ExpectRejectsOperandKind(codegen, VF_LOG2, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOG2, {i32, mask}));
    ExpectRejectsOperandKind(codegen, VF_LOG10, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOG10, {i32, mask}));
    ExpectRejectsOperandKind(codegen, VF_MULS_CAST, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS_CAST, {badReg, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS_CAST, {reg, badScalar, mask}, {}, "result", f16->GetType()));

    // Dual-destination and carry-pair value forms.
    ExpectRejectsOperandKind(codegen, VF_INTERLEAVE, {reg, reg}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_INTERLEAVE, {f16, reg}, {}, "result", pairType));
    ExpectRejectsOperandKind(codegen, VF_INTERLEAVE, {mask, mask2}, {{"dtype", ir::DataType::INT64}});
    ExpectRejectsOperandKind(codegen, VF_DE_INTERLEAVE, {reg, reg}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_DE_INTERLEAVE, {f16, reg}, {}, "result", pairType));
    ExpectRejectsOperandKind(codegen, VF_MULL, {reg, reg, mask}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULL, {badReg, badReg, mask}, {}, "result", pairType));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULL, {i32, u32, mask}, {}, "result", pairType));
    ExpectRejectsOperandKind(codegen, VF_ADDC, {reg, reg, mask, mask2}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADDC, {badReg, badReg, mask, mask2}, {}, "result", pairType));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADDC, {i32, u32, mask, mask2}, {}, "result", pairType));
    ExpectRejectsOperandKind(codegen, VF_SUBC, {reg, reg, mask, mask2}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUBC, {badReg, badReg, mask, mask2}, {}, "result", pairType));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUBC, {i32, u32, mask, mask2}, {}, "result", pairType));

    // Accumulating value forms (also the _acc aliases).
    ExpectRejectsOperandKind(codegen, VF_AXPY, {reg, Float(0.5), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_AXPY, {badReg, Float(0.5), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_AXPY, {reg, badScalar, mask}));
    ExpectRejectsOperandKind(codegen, VF_AXPY_ACC, {reg, reg, Float(0.5), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_AXPY_ACC, {reg, badReg, Float(0.5), mask}));
    ExpectRejectsOperandKind(codegen, VF_MUL_ADD_DST, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST, {badReg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST, {i8, i8, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST, {f16, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_MUL_ADD_DST_ACC, {reg, reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST_ACC, {reg, badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_ADD_DST_ACC, {reg, i8, i8, mask}));
    ExpectRejectsOperandKind(codegen, VF_MUL_DST_ADD, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_DST_ADD, {badReg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_DST_ADD, {i8, i8, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_DST_ADD, {f16, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_MUL_DST_ADD_ACC, {reg, reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL_DST_ADD_ACC, {reg, badReg, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_PRELU, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_PRELU, {badReg, badReg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_PRELU, {f16, reg, mask}));

    // Shifts, packs, casts, selects, compares.
    ExpectRejectsOperandKind(codegen, VF_SHIFT_LEFT, {reg, Int(1), mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SHIFT_LEFT, {i32, f16, mask}));
    ExpectRejectsOperandKind(codegen, VF_SHIFT_RIGHT, {reg, Int(1), mask});
    ExpectRejectsOperandKind(codegen, VF_PACK, {reg});
    EXPECT_ANY_THROW(Invoke(codegen, VF_PACK, {i8}));
    ExpectRejectsOperandKind(codegen, VF_UNPACK, {reg});
    EXPECT_ANY_THROW(Invoke(codegen, VF_UNPACK, {i16}));
    ExpectRejectsOperandKind(codegen, VF_ASTYPE, {reg, mask}, {{"dtype", ir::DataType::FP16}});
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {reg, mask}, {{"dtype", ir::DataType::FP32}}));
    ExpectRejectsOperandKind(codegen, VF_SELECT, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SELECT, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SELECT, {f16, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_EQ, {reg, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_EQ, {badReg, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EQ, {fp8, fp8, mask}));
    ExpectInvoke(codegen, VF_EQ, {"vcmps_eq("}, {reg, i16Scalar, mask});

    // Scalar/mask/aux-register interfaces.
    ExpectRejectsOperandKind(codegen, VF_UPDATE_MASK, {Int(1)});
    EXPECT_ANY_THROW(Invoke(codegen, VF_UPDATE_MASK, {Int(1)}, {{"dtype", ir::DataType::INT4}}));
    ExpectRejectsOperandKind(codegen, VF_ARANGE, {Int(0)});
    EXPECT_ANY_THROW(Invoke(codegen, VF_ARANGE, {Int(0)}, {{"dtype", ir::DataType::UINT64}}));
    ExpectRejectsOperandKind(codegen, VF_SQUEEZE, {reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQUEEZE, {i64, mask}));
    ExpectRejectsOperandKind(codegen, VF_HISTOGRAMS, {u8, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_HISTOGRAMS, {reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_HISTOGRAM_ACC, {reg, u8, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_HISTOGRAM_ACC, {reg, reg, mask}));
    ExpectRejectsOperandKind(codegen, VF_UNSQUEEZE, {mask}, {}, "result", u8->GetType());
    EXPECT_ANY_THROW(Invoke(codegen, VF_UNSQUEEZE, {mask}));
    ExpectRejectsOperandKind(codegen, VF_MASK_GEN_WITH_REG_TENSOR, {reg});
    EXPECT_ANY_THROW(Invoke(codegen, VF_MASK_GEN_WITH_REG_TENSOR, {i8}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MASK_GEN_WITH_REG_TENSOR, {reg}, {{"offset", 32}}));
    ExpectRejectsOperandKind(codegen, VF_CREATE_ADDR_REG, {Int(0), Int(0), Int(0), Int(0)});
    EXPECT_ANY_THROW(Invoke(codegen, VF_CREATE_ADDR_REG, {Int(1), Int(1), Int(1), Int(1), Int(1)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_CREATE_ADDR_REG, {Int(0)}, {{"dtype", ir::DataType::INT4}}));

    // Data movement.
    ExpectRejectsOperandKind(codegen, VF_LOAD_ALIGN, {tile, Int(0)});
    ExpectRejectsOperandKind(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {}, "result", pairType);
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_LOAD_ALIGN, {tile}, {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile}, {{"block_stride", 1}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile}, {{"repeat_stride", 1}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile}, {{"post_update", true}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask}, {{"post_update", true}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask, Int(0)}, {{"block_stride", 1}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask, Int(0)}, {{"repeat_stride", 1}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, mask, addr}, {{"post_update", true}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg}, {{"post_update", true}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, Int(0)}, {{"post_update", true}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, Int(0)},
                            {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, Int(0), addr}));
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_STORE_ALIGN, {tile, reg, mask, addr}, {{"dist", EnumValue(ir::StoreDist::INTLV)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, reg, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, mask}, {{"dist", EnumValue(ir::StoreDist::INTLV)}}));
    ExpectRejectsOperandKind(codegen, VF_STORE_ALIGN, {tile, reg, mask});
    ExpectRejectsOperandKind(codegen, VF_STORE_ALIGN, {tile, mask, Int(0)});
    ExpectRejectsOperandKind(codegen, VF_STORE_ALIGN, {tile, reg, mask},
                             {{"data_copy_mode", EnumValue(ir::DataCopyMode::DATA_BLOCK_COPY)}});
    ExpectRejectsOperandKind(codegen, VF_STORE_ALIGN, {tile, reg, reg, mask},
                             {{"dist", EnumValue(ir::StoreDist::INTLV)}});
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, reg, mask},
                            {{"dist", EnumValue(ir::StoreDist::INTLV)}, {"post_update", true}}));
    EXPECT_ANY_THROW(
        Invoke(codegen, VF_STORE_ALIGN, {tile, reg, mask, Int(0)}, {{"dist", EnumValue(ir::StoreDist::INTLV)}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE, {tile, f16, Int(0)}));
    ExpectRejectsOperandKind(codegen, VF_LOAD, {tile, Int(0)});
    ExpectRejectsOperandKind(codegen, VF_STORE, {tile, reg, Int(0)});
    ExpectRejectsOperandKind(codegen, VF_GATHER, {tile, reg, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {tile, tile, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {tile, reg, tile}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {i64, i64}, {}, "result", i64->GetType()));
    ExpectRejectsOperandKind(codegen, VF_SCATTER, {tile, reg, u32, mask});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SCATTER, {tile, badReg, u32, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SCATTER, {tile, i16, u32, mask}));
    ExpectRejectsOperandKind(codegen, VF_STORE_UNALIGN, {tile, reg, ureg, Int(0)});
    ExpectRejectsOperandKind(codegen, VF_STORE_UNALIGN, {tile8, mask, ureg});
    ExpectRejectsOperandKind(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, Int(0)});
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_UNALIGN_POST, {tile, ureg, addr}, {{"post_update", true}}));
    ExpectRejectsOperandKind(codegen, VF_SQUEEZE_STORE_UNALIGN, {tile, reg, ureg});
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN, {tile, badReg, ureg}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SQUEEZE_STORE_UNALIGN, {tile, mask, ureg}));
    ExpectRejectsOperandKind(codegen, VF_SQUEEZE_STORE_UNALIGN_POST, {tile, ureg});
    ExpectRejectsOperandKind(codegen, VF_LOAD_UNALIGN_PRE, {ureg, tile});
    ExpectRejectsOperandKind(codegen, VF_LOAD_UNALIGN, {ureg, tile, Int(0)});
}

TEST(BackendCCEVFOpsTest, ValidatesVfOperandKinds)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    auto tile = MakeTile("tile", ir::DataType::FP32);
    auto reg = MakeRegVar("reg", ir::DataType::FP32);
    auto mask = MakeMaskVar("mask");
    auto addr = MakeAddrRegVar("addr");
    auto pairType = std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{reg->GetType(), reg->GetType()});
    auto pair = std::make_shared<const ir::Var>("pair", pairType, ir::Span::Unknown());

    EXPECT_NO_THROW(Invoke(codegen, VF_ADD, {reg, reg, mask}));
    EXPECT_NO_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}));
    EXPECT_NO_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, addr}));
    EXPECT_NO_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, reg, mask, Int(0)}));
    // A tuple-typed result that carries no dst pair is not a valid dual-dst form.
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, Int(0)}, {}, "pair",
                            std::make_shared<const ir::TupleType>(std::vector<ir::TypePtr>{})));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {tile, reg}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ADD, {pair, reg, mask}));
    // New per-emitter operand-kind checks: each negative hits a check failure
    // branch (the positive paths are covered by the op tests above).
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD_ALIGN, {reg, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {reg, reg, mask, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE_ALIGN, {tile, tile, mask, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAX, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SUB, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MUL, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_DIV, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MULS, {tile, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MINS, {tile, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MAXS, {tile, Int(1), mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_INTERLEAVE, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_SELECT, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_EQ, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_GATHER, {tile, reg, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_LOAD, {reg, tile, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE, {reg, reg, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE, {tile, tile, Int(0)}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_STORE, {tile, reg, reg}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_MOVE, {tile, mask}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_ASTYPE, {tile, mask}, {{"dtype", ir::DataType::FP32}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_CREATE_MASK, {},
                            {{"pattern", EnumValue(ir::MaskPattern::ALL)}, {"dtype", ir::DataType::INT4}}));
    EXPECT_ANY_THROW(Invoke(codegen, VF_CREATE_ADDR_REG, {}));
}

// Coverage for the 64-bit shift paths not reached by the compile-time-constant
// cases above: (1) the compile-time left shift with norm >= 32 (lo = 0, hi =
// lo << (norm - 32)) and (2) the runtime scalar shift amount, which emits the
// broadcast / norm-cm-c32 split / vcmp_lt / vsel branch instead of the single
// const-selected branch. Both INT64 and UINT64, left and right, are exercised so
// the new lines in EmitVFShift are covered.
TEST(BackendCCEVFOpsTest, EmitsInt64ShiftRuntimeScalarAndWideConstLeft)
{
    CapturingCCECodegen codegen(ir::SectionKind::Vector);
    const Kwargs zeroing = {{"mode", EnumValue(ir::MergeMode::ZEROING)}};
    auto mask64 = MakeMaskVar("mask64", ir::DataType::UINT64);
    auto src64 = MakeRegVar("src64", ir::DataType::INT64);
    auto srcu64 = MakeRegVar("srcu64", ir::DataType::UINT64);
    // A non-ConstInt scalar Var makes EmitVFShift take the runtime-scalar path.
    auto shift_amt = std::make_shared<const ir::Var>("samt", ScalarType(ir::DataType::INT32), ir::Span::Unknown());

    // Compile-time left shift, norm >= 32: lo = 0, hi = lo << (norm - 32).
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dst64_shift__lod_, 0", "vshls(dst64_shift__hid_, dst64_shift_s_lo_, (int16_t)(1)",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64, Int(33), mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vdup(dst64_shift__lod_, 0", "vshls(dst64_shift__hid_, dst64_shift_s_lo_, (int16_t)(31)",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64, Int(63), mask64}, zeroing, "dst64");

    // Runtime scalar amount, right shift: INT64 arithmetic and UINT64 logical
    // both go through broadcast + vand/vsub/vcmp_lt + dual vsel. The count
    // saturation (count >= 64) must emit its own mask and override vsel.
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vdintlv(", "vbr(", "vand(", "vsub(", "vcmp_lt(", "vshr((RegTensor<int32_t>&)", "vsel(",
                  "vcmp_lt(dst64_shift__lt64_, (RegTensor<int32_t>&)dst64_shift__cnt_,",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__satlo_, (RegTensor<int32_t>&)dst64_shift_s_hi_,",
                  "vshrs((RegTensor<int32_t>&)dst64_shift__sathi_, (RegTensor<int32_t>&)dst64_shift_s_hi_,",
                  "vsel((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift__lod_,",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64, shift_amt, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_SHIFT_RIGHT,
                 {"vbr(", "vand(", "vsub(", "vcmp_lt(", "vshl(", "vor(", "vsel(",
                  "vcmp_lt(dstu64_shift__lt64_, (RegTensor<int32_t>&)dstu64_shift__cnt_,",
                  "vdup(dstu64_shift__satlo_, 0", "vdup(dstu64_shift__sathi_, 0",
                  "vsel((RegTensor<int32_t>&)dstu64_shift__lod_, (RegTensor<int32_t>&)dstu64_shift__lod_,",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, shift_amt, mask64}, zeroing, "dstu64");
    // Runtime scalar amount, left shift: INT64 and UINT64 share the bit path.
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vbr(", "vshl(", "vshr(", "vcmp_lt(", "vsel(",
                  "vcmp_lt(dst64_shift__lt64_, (RegTensor<int32_t>&)dst64_shift__cnt_,", "vdup(dst64_shift__satlo_, 0",
                  "vdup(dst64_shift__sathi_, 0",
                  "vsel((RegTensor<int32_t>&)dst64_shift__lod_, (RegTensor<int32_t>&)dst64_shift__lod_,",
                  "vintlv((RegTensor<uint32_t>&)dst64"},
                 {src64, shift_amt, mask64}, zeroing, "dst64");
    ExpectInvoke(codegen, VF_SHIFT_LEFT,
                 {"vbr(", "vshl(", "vsel(", "vcmp_lt(dstu64_shift__lt64_, (RegTensor<int32_t>&)dstu64_shift__cnt_,",
                  "vdup(dstu64_shift__satlo_, 0", "vdup(dstu64_shift__sathi_, 0",
                  "vsel((RegTensor<int32_t>&)dstu64_shift__lod_, (RegTensor<int32_t>&)dstu64_shift__lod_,",
                  "vintlv((RegTensor<uint32_t>&)dstu64"},
                 {srcu64, shift_amt, mask64}, zeroing, "dstu64");
}

} // namespace
} // namespace backend
} // namespace pypto
