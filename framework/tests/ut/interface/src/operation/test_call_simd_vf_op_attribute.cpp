/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_call_simd_vf_op_attribute.cpp
 * \brief UT for CallSimdVfOpAttribute (the OP_CALL_SIMD_VF fused-op attribute) and the OP_CALL_SIMD_VF registration.
 */

#include <gtest/gtest.h>

#include <any>
#include <memory>
#include <string>
#include <vector>

#include "interface/operation/opcode.h"
#include "interface/operation/call_simd_vf_op_attribute.h"
#include "tilefwk/error_manager.h"

#include "ir/expr.h"
#include "ir/function.h"
#include "ir/stmt.h"
#include "ir/transforms/io_text.h"

namespace {
pypto::ir::Span Sp() { return pypto::ir::Span::Unknown(); }

pypto::ir::FunctionPtr MakeVfFunc(const std::string& name)
{
    return std::make_shared<const pypto::ir::Function>(
        name, std::vector<pypto::ir::VarPtr>{}, std::vector<pypto::ir::TypePtr>{},
        std::make_shared<pypto::ir::ReturnStmt>(std::vector<pypto::ir::ExprPtr>{}, Sp()), Sp(),
        pypto::ir::FunctionType::SIMD_VF);
}
} // namespace

namespace npu {
namespace tile_fwk {

TEST(CallSimdVfOpAttributeTest, ConstructorHashesIrTextWhenHashIsZero)
{
    auto vfFunc = MakeVfFunc("vf_callee");
    CallSimdVfOpAttribute attr(vfFunc, {}, {11, 22}, {"EXP", "SQRT"}, 0);
    EXPECT_EQ(attr.GetVfFunc(), vfFunc);
    EXPECT_EQ(attr.GetCalleeName(), "vf_callee");
    EXPECT_EQ(attr.GetIrContentHash(), CallSimdVfOpAttribute::HashIrText(pypto::ir::TextDump(vfFunc)));
    EXPECT_NE(attr.GetIrContentHash(), 0U);
}

TEST(CallSimdVfOpAttributeTest, ConstructorKeepsExplicitHash)
{
    auto vfFunc = MakeVfFunc("vf_callee");
    constexpr uint64_t explicitHash = 0x1234ABCD;
    CallSimdVfOpAttribute attr(vfFunc, {}, {}, {}, explicitHash);
    EXPECT_EQ(attr.GetIrContentHash(), explicitHash);
}

TEST(CallSimdVfOpAttributeTest, ParamKindStr)
{
    EXPECT_STREQ(CallSimdVfOpAttribute::ParamKindStr(CallSimdVfOpAttribute::ParamKind::INPUT), "INPUT");
    EXPECT_STREQ(CallSimdVfOpAttribute::ParamKindStr(CallSimdVfOpAttribute::ParamKind::OUTPUT), "OUTPUT");
    EXPECT_STREQ(CallSimdVfOpAttribute::ParamKindStr(static_cast<CallSimdVfOpAttribute::ParamKind>(99)), "UNKNOWN");
}

TEST(CallSimdVfOpAttributeTest, CloneSharesFunctionAndCopiesBindings)
{
    auto vfFunc = MakeVfFunc("vf_callee");
    CallSimdVfOpAttribute::ParamBinding binding;
    binding.kind = CallSimdVfOpAttribute::ParamKind::INPUT;
    binding.operandIndex = 3;
    binding.dynamicValidAxes = {1, 2};
    CallSimdVfOpAttribute attr(vfFunc, {binding}, {11}, {"EXP"}, 7);
    auto clone = std::dynamic_pointer_cast<CallSimdVfOpAttribute>(attr.Clone());
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->GetVfFunc(), vfFunc); // Clone shares the IR reference
    ASSERT_EQ(clone->GetParams().size(), 1U);
    EXPECT_EQ(clone->GetParams()[0].kind, CallSimdVfOpAttribute::ParamKind::INPUT);
    EXPECT_EQ(clone->GetParams()[0].operandIndex, 3);
    EXPECT_EQ(clone->GetParams()[0].dynamicValidAxes, (std::vector<int>{1, 2}));
    EXPECT_EQ(clone->GetOriginalOpMagics(), (std::vector<int>{11}));
    EXPECT_EQ(clone->GetOriginalOpCodes(), (std::vector<std::string>{"EXP"}));
    EXPECT_EQ(clone->GetIrContentHash(), 7U);
}

TEST(CallSimdVfOpAttributeTest, DumpAndDumpDynJsonCarryCalleeAndParams)
{
    auto vfFunc = MakeVfFunc("vf_callee");
    CallSimdVfOpAttribute::ParamBinding in;
    in.kind = CallSimdVfOpAttribute::ParamKind::INPUT;
    in.operandIndex = 0;
    CallSimdVfOpAttribute::ParamBinding out;
    out.kind = CallSimdVfOpAttribute::ParamKind::OUTPUT;
    out.operandIndex = 1;
    CallSimdVfOpAttribute attr(vfFunc, {in, out}, {11, 22}, {"EXP", "SQRT"}, 0);

    const std::string dump = attr.Dump();
    EXPECT_NE(dump.find("SIMD_VF(callee=vf_callee"), std::string::npos);
    EXPECT_NE(dump.find("EXP"), std::string::npos);

    const auto json = attr.DumpDynJson();
    EXPECT_EQ(json.at("callee").get<std::string>(), "vf_callee");
    EXPECT_NE(json.at("ir_hash").get<uint64_t>(), 0U);
    EXPECT_EQ(json.at("params").size(), 2U);
    EXPECT_EQ(json.at("params")[0].at("kind").get<std::string>(), "INPUT");
    EXPECT_EQ(json.at("params")[1].at("kind").get<std::string>(), "OUTPUT");
}

TEST(CallSimdVfOpAttributeTest, LoadJsonIsRejectedWithCatchableError)
{
    // The attribute cannot be deserialized: loading throws a catchable error and loaders fall
    // back to re-expanding the function.
    auto vfFunc = MakeVfFunc("vf_callee");
    CallSimdVfOpAttribute attr(vfFunc, {}, {11}, {"EXP"}, 7);
    EXPECT_THROW(attr.LoadJson(Json::object()), npu::tile_fwk::Error);
    // The rejection reports an ERROR: flush the queue so it cannot leak into later tests.
    npu::tile_fwk::ErrorManager::Instance().OutputErrorMessage(true);
}

TEST(CallSimdVfOpAttributeTest, DumpCalleeIRIndentsEveryLineOfTheCallee)
{
    auto vfFunc = MakeVfFunc("vf_callee");
    CallSimdVfOpAttribute attr(vfFunc, {}, {}, {}, 0);
    // TextDump of the callee, every line moved under the given indent.
    EXPECT_EQ(attr.DumpCalleeIR("    "), "    function vf_callee incast() outcast() #entry(false) #type(SimdVF) {\n"
                                         "        return;\n"
                                         "    }\n");
    EXPECT_EQ(attr.DumpCalleeIR(""), pypto::ir::TextDump(vfFunc) + "\n");
}

TEST(CallSimdVfOpAttributeTest, SimdVfOpcodeIsRegistered)
{
    auto& manager = OpcodeManager::Inst();
    EXPECT_EQ(manager.GetOpcodeStr(Opcode::OP_CALL_SIMD_VF), "SIMD_VF");
    EXPECT_NE(SUPPORT_TILETENSOR_OPS.find(Opcode::OP_CALL_SIMD_VF), SUPPORT_TILETENSOR_OPS.end());
}

} // namespace tile_fwk
} // namespace npu
