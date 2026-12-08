/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file codegen_cloudnpu.cpp
 * \brief
 */
#include "codegen_cloudnpu.h"

#include "codegen_op_cloudnpu.h"
#include "codegen/utils/codegen_utils.h"
#include "codegen/utils/parallel_execute.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/operation/call_simd_vf_op_attribute.h"
#include "interface/utils/common.h"
#include "pypto_pro/codegen/cce/cce_codegen.h"
#include "utils/file_utils.h"

namespace npu::tile_fwk {

const int PMU_ID_FROM_FUNC_HASH_LEN = 3;

// One standalone __simd_vf__ definition per fused op, emitted at file scope between the includes and the
// kernel entry (definitions must precede the call sites in the same translation unit).
void CodeGenCloudNPU::GenFileScopeDefinitions(Function& subFunc, std::ostringstream& oss) const
{
    for (const auto& op : subFunc.Operations(false)) {
        if (op.GetOpcode() != Opcode::OP_CALL_SIMD_VF) {
            continue;
        }
        auto attr = std::dynamic_pointer_cast<CallSimdVfOpAttribute>(op.GetOpAttribute());
        ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, attr != nullptr)
            << "OP_CALL_SIMD_VF op[" << op.GetOpMagic() << "] carries no CallSimdVfOpAttribute";
        pypto::codegen::CCECodegen codegen(pypto::ir::SectionKind::Vector);
        oss << codegen.GenerateSimdVFFunction(attr->GetVfFunc(), platform_, pypto::ir::FunctionType::SIMD_VF) << "\n";
    }
}

void CodeGenCloudNPU::BuildIncludes(std::ostringstream& oss) const
{
    CodeGenNPU::BuildIncludes(oss);

    if (!IsAicorePrintEnabled()) {
        return;
    }
    auto isPtoDebugRoot = [](const std::string& root) {
        return IsPathExist(root + "/impl/utils/debug/pto_aicore_printf_impl.h") &&
               IsPathExist(root + "/include/utils/debug/pto_dump.h");
    };
    std::string ptoDebugRoot = GetPyptoLibPath() + "/include/tilefwk/pto_debug";
    if (!isPtoDebugRoot(ptoDebugRoot)) {
        // Source-tree: .../codegen/npu/cloudnpu -> .../interface/machine/device/tilefwk/pto_debug
        std::string srcDir(__FILE__);
        const auto pos = srcDir.find_last_of('/');
        if (pos != std::string::npos) {
            srcDir.resize(pos);
        }
        ptoDebugRoot = srcDir + "/../../../interface/machine/device/tilefwk/pto_debug";
        if (!isPtoDebugRoot(ptoDebugRoot)) {
            return;
        }
    }
    oss << "-D__ENABLE_PTO_PRINTF__ -DPYPTO_PTO_DEBUG=1 "
        << "-I" << QuoteShellArg(ptoDebugRoot) << " "
        << "-I" << QuoteShellArg(ptoDebugRoot + "/include") << " ";
}

bool CodeGenCloudNPU::IsEnablePMUTrace() const
{
    if (platform_ != NPUArch::DAV_3510 && platform_ != NPUArch::DAV_9201) {
        return false;
    }
    return config::GetCodeGenOption<bool>(ENABLE_PMU_TRACE);
}

std::string CodeGenCloudNPU::GenPMUId(const Function& subFunc) const
{
    std::string id;
    if (ctx.isMainBlock) {
        id += "1";
    }
    std::string funcHash = subFunc.GetFunctionHash();
    ASSERT(FwkErr::INVALID_FUNCTION, funcHash.size() >= PMU_ID_FROM_FUNC_HASH_LEN)
        << "funcHash size is less than PMU_ID_FROM_FUNC_HASH_LEN";
    funcHash = funcHash.substr(funcHash.size() - PMU_ID_FROM_FUNC_HASH_LEN);
    id += funcHash; // the max value supported by bisheng is 4096

    // Emit canonical decimal to avoid C++ octal literal parsing (e.g. 058, 095).
    constexpr unsigned kMaxPmuId = 4096;
    unsigned idVal = std::stoul(id);
    idVal %= kMaxPmuId;
    return std::to_string(idVal);
}

void CodeGenCloudNPU::PrintPMUTraceAhead(const Function& subFunc, std::ostringstream& oss)
{
    if (!IsEnablePMUTrace()) {
        return;
    }

    pmuId_ = GenPMUId(subFunc);

    static const std::string pmuTraceAhead = R"!!!(
// ------------------- For PMU Trace Start -------------------
__asm__ volatile("bar.all");
bisheng::cce::mark_stamp<PIPE_MTE2, ${id_value}$>();
__asm__ volatile(".rept 100\n\tNOP \n\t.endr");
bisheng::cce::mark_stamp<PIPE_MTE2, ${id_value}$>();
// ------------------- For PMU Trace End -------------------
)!!!";
    oss << StringSubstitute(pmuTraceAhead, {{"id_value", pmuId_}}) << "\n";
}

void CodeGenCloudNPU::PrintPMUTraceAfter(std::ostringstream& oss) const
{
    if (!IsEnablePMUTrace()) {
        return;
    }

    static const std::string pmuTraceAhead = R"!!!(
// ------------------- For PMU Trace Start -------------------
__asm__ volatile("bar.all");
bisheng::cce::mark_stamp<PIPE_MTE3, ${id_value}$>();
__asm__ volatile(".rept 1000\n\tNOP \n\t.endr");
bisheng::cce::mark_stamp<PIPE_MTE3, ${id_value}$>();
// ------------------- For PMU Trace End -------------------
)!!!";
    oss << StringSubstitute(pmuTraceAhead, {{"id_value", pmuId_}});
}

void CodeGenCloudNPU::GenFuncBody(Function& subFunc, Function& topFunc, std::ostringstream& oss)
{
    GenFuncBodyImpl(subFunc, topFunc, oss, nullptr);
}

void CodeGenCloudNPU::GenFuncBodyForSplit(Function& subFunc, Function& topFunc, std::ostringstream& oss,
                                          CceOriginalFunctionBody& body)
{
    const bool supportedArch = platform_ == NPUArch::DAV_2201 || platform_ == NPUArch::DAV_3510 ||
                               platform_ == NPUArch::DAV_1001;
    if (!supportedArch || config::IsFixedCceMode() || IsAicorePrintEnabled() || IsEnablePMUTrace() ||
        config::GetDebugOption<int64_t>(CFG_RUNTIME_DBEUG_MODE) != CFG_DEBUG_NONE ||
        config::GetDebugOption<int64_t>(CFG_COMPILE_DBEUG_MODE) != CFG_DEBUG_NONE ||
        !ConfigManager::Instance().GetCodeGenConfig(KEY_FORCE_OVERWRITE, true)) {
        body.supported = false;
        GenFuncBody(subFunc, topFunc, oss);
        return;
    }
    GenFuncBodyImpl(subFunc, topFunc, oss, &body);
}

void CodeGenCloudNPU::GenFuncBodyImpl(Function& subFunc, Function& topFunc, std::ostringstream& oss,
                                      CceOriginalFunctionBody* body)
{
    if (body != nullptr) {
        // The split planner rebuilds each part as a standalone TU from `body`: it needs the file-scope
        // SIMD VF callees too (GenFuncBodyBefore already streamed them into the unsplit original).
        std::ostringstream definitions;
        GenFileScopeDefinitions(subFunc, definitions);
        body->fileScopeDefinitions = definitions.str();
    }

    PrintPMUTraceAhead(subFunc, oss);

    OperationsViewer operationList = subFunc.Operations(false);
    if (operationList.IsEmpty()) {
        CODEGEN_LOGW("operationList from PASS is empty, func magic name: %s, func hash: %s",
                     subFunc.GetMagicName().c_str(), subFunc.GetFunctionHash().c_str());
    }

    CODEGEN_LOGI("TopFunc Type is %s\nFunction to codegen:\n %s\n", topFunc.GetFunctionTypeStr().c_str(),
                 subFunc.Dump().c_str());

    std::shared_ptr<SymbolManager> symbolMgr = std::make_shared<SymbolManager>();
    std::shared_ptr<ForBlockManager> forBlkMgr = std::make_shared<ForBlockManager>(symbolMgr);
    FloatSpecValMgr floatSpecValMgr;
    std::string tileOpSourceRegion;
    tileOpSourceRegion.reserve(CODE_RESERVED_SIZE);
    for (const auto& op : operationList) {
        CODEGEN_LOGD_FULL("Start codegen for op %d: %s", op.GetOpMagic(), EscapeCodegenLogNewlines(op.Dump()).c_str());
        // Skip ops (VIEW/RESHAPE/ALLOC/...) emit no TileOp, but may carry needAlloc on
        // in/out tensors; still register symbols before ignoring instruction codegen.
        GenAllocForLocalBuffer(op, symbolMgr);
        if (SKIP_OPCODE_FOR_CODEGEN.find(op.GetOpcode()) != SKIP_OPCODE_FOR_CODEGEN.end()) {
            CODEGEN_LOGD("Skip instruction codegen for op %d", op.GetOpMagic());
            continue;
        }

        floatSpecValMgr.UpdateByOp(op);

        CodeGenOpCloudNPU cop({symbolMgr, topFunc, subFunc, op, ctx.isMainBlock, ctx.isDynamicAligned, forBlkMgr});
        CceSplitRegion region;
        if (body != nullptr) {
            // GenOpCode closes loops and clears their symbol mappings. Snapshot dependencies first.
            region = cop.GetSplitRegion();
        }
        std::string tileOpSourceCode = cop.GenOpCode();
        ASSERT(GenCodeErr::GEN_OP_CODE_FAILED, tileOpSourceCode.find(CG_ERROR) == tileOpSourceCode.npos)
            << "Generate code of op failed, op is " << op.Dump();

        if (body != nullptr) {
            region.code = tileOpSourceCode;
            body->regions.push_back(std::move(region));
        }

        tileOpSourceRegion.append(symbolMgr->GenNewTileTensorDefs());
        tileOpSourceRegion.append(tileOpSourceCode);
        CODEGEN_LOGD("Finish codegen for op %d", op.GetOpMagic());
    }

    std::ostringstream preamble;
    auto* definitions = body == nullptr ? nullptr : &body->preambleDefinitions;
    floatSpecValMgr.PrintFloatSpecVal(preamble, definitions);
    symbolMgr->PrintAddrAllocs(preamble, definitions);
    GenDynParamForExpr(preamble, subFunc, definitions);
    symbolMgr->GenUsingList(preamble, definitions);
    oss << preamble.str();
    oss << tileOpSourceRegion;

    PrintPMUTraceAfter(oss);
}

} // namespace npu::tile_fwk
