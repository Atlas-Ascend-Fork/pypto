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
 * \file codegen_fusenpu.cpp
 * \brief Codegen implementation for the fuse NPU architecture.
 */

#include <cstdio>
#include <cstdlib>

#include "codegen_fusenpu.h"
#include "codegen/utils/parallel_execute.h"
#include "codegen/npu/cce_split.h"
#include "utils/file_utils.h"
#include "interface/function/function.h"
#include "interface/configs/config_manager.h"
#include "interface/configs/config_manager_ng.h"
#include "tilefwk/platform.h"

namespace npu::tile_fwk {

static std::map<int, int> GenRealizeIdMap(const SubfuncParam& subFuncParam)
{
    auto& tensorInvokeArgs = subFuncParam.tensorsArgs_;
    auto& incastInvokeArgs = subFuncParam.inCastArgs_;
    auto& outcastInvokeArgs = subFuncParam.outCastArgs_;

    std::map<int, int> idMap;
    auto f = [&idMap](size_t offset, auto& invokeArgs) {
        for (size_t i = 0; i < invokeArgs.size(); i++) {
            size_t paramOff = (offset + i);
            uint32_t paramLoc = invokeArgs[i].paramLoc;
            idMap.insert({paramLoc, paramOff});
        }
    };

    f(0, tensorInvokeArgs);
    f(tensorInvokeArgs.size(), incastInvokeArgs);
    f(tensorInvokeArgs.size() + incastInvokeArgs.size(), outcastInvokeArgs);
    return idMap;
}

std::string CodeGenFuseNpu::GenFuncHeader(uint64_t programId, Function& subFunc, Function& topFunc,
                                          CompileInfo& compileInfo) const
{
    (void)programId;
    (void)subFunc;
    std::ostringstream funcHeader;
    funcHeader << "extern \"C\" [aicore] void ";
    // kernel name
    auto kernelName = GenKernelName(topFunc, compileInfo);
    compileInfo.SetKernelName(kernelName);
    funcHeader << kernelName;
    // kernel func param
    // Keep parameter names and order in sync with the entry calls in PlanCceSplit (cce_split.cpp).
    std::string paramType = GetParamType(topFunc);
    funcHeader << "(" << paramType
               << "* param, int64_t GMStackBase, __gm__ int64_t *hcclContext, __gm__ FedProfLeafTaskProf* taskStat)";
    auto funcDec = funcHeader.str() + ";";
    compileInfo.SetFuncDeclare(funcDec);
    funcHeader << " {\n";
    return funcHeader.str();
}

std::string CodeGenFuseNpu::GenFuncBodyBefore(const std::pair<uint64_t, Function*>& subFuncPair, Function& topFunc,
                                              CompileInfo& compileInfo) const
{
    std::ostringstream codeBefore;
    GenInclude(topFunc, codeBefore);
    GenCommentBeforeFuncHeader(*subFuncPair.second, codeBefore);
    GenFileScopeDefinitions(*subFuncPair.second, codeBefore);
    GenDDRChecker(codeBefore);
    codeBefore << GenFuncHeader(subFuncPair.first, *subFuncPair.second, topFunc, compileInfo);
    return codeBefore.str();
}

void CodeGenFuseNpu::GenFuncBody(Function& subFunc, Function& topFunc, std::ostringstream& oss)
{
    OperationsViewer operationList = subFunc.Operations(false);
    if (operationList.IsEmpty()) {
        CODEGEN_LOGE(0, "operationList is empty");
        return;
    }

    CODEGEN_LOGI("TopFunc Type is %s\nFunction to codegen:\n %s\n", topFunc.GetFunctionTypeStr().c_str(),
                 topFunc.Dump().c_str());

    std::shared_ptr<SymbolManager> symbolMgr = std::make_shared<SymbolManager>();
    std::string allocSourceRegion;
    std::string tileOpSourceRegion;
    std::shared_ptr<ForBlockManager> forBlkMgr = std::make_shared<ForBlockManager>(symbolMgr);
    auto locToOffsetMap = GenRealizeIdMap(subFunc.GetParameter());

    if (topFunc.GetFunctionType() == FunctionType::STATIC) {
        std::string paramType = GetParamType(topFunc);
        bool paramIsGm = paramType.find("__gm__") != std::string::npos;
        const int PARAM_BYTE = 8;
        const int PAGE_CACHE_LINE_SIZE = 64;
        const int DATA_CACHE_MAX_SIZE = 32 * 1024;
        const int DC_PRELOAD_IMM_MAX_SIZE = 2047; // 2^(12 - 1) - 1
        const int CACHE_ACCESS_MULTIPLIER = 2;
        int preloadRounds = (static_cast<int>(locToOffsetMap.size()) * PARAM_BYTE + PAGE_CACHE_LINE_SIZE - 1) /
                            PAGE_CACHE_LINE_SIZE;
        for (int i = 0; i < preloadRounds; i++) {
            if (i * PAGE_CACHE_LINE_SIZE * CACHE_ACCESS_MULTIPLIER > DATA_CACHE_MAX_SIZE) {
                break;
            }
            std::ostringstream ossPreload;
            std::string paramCast = paramIsGm ? "(__gm__ uint64_t *)param" : "(uint64_t *)param";
            if (i * PAGE_CACHE_LINE_SIZE > DC_PRELOAD_IMM_MAX_SIZE) {
                ossPreload << "int64_t dc_offset_" << i * PAGE_CACHE_LINE_SIZE << " = " << i * PAGE_CACHE_LINE_SIZE
                           << ";\n";
                ossPreload << "dc_preload(" << paramCast << ", dc_offset_" << i * PAGE_CACHE_LINE_SIZE << ");\n";
            } else {
                ossPreload << "dc_preload(" << paramCast << ", " << i * PAGE_CACHE_LINE_SIZE << ");\n";
            }
            allocSourceRegion += ossPreload.str();
        }
        allocSourceRegion += "dsb(DSB_ALL);\n";
    }

    // Same symbol convention as the shared printer FormatFloat: definitions (union form) of
    // symbols such as float_inf_pos.f / half_nan.f are emitted for +/-Inf/NaN scalars.
    FloatSpecValMgr floatSpecValMgr;
    for (const auto& op : operationList) {
        CODEGEN_LOGI("======================== Op CodeGenFuseNpu Start ========================\nGen OP IS: %s",
                     op.Dump().c_str());
        // Skip ops (VIEW/RESHAPE/ALLOC/...) emit no TileOp, but may carry needAlloc on
        // in/out tensors; still register symbols before ignoring instruction codegen.
        GenAllocForLocalBuffer(op, symbolMgr);
        Opcode opcode = op.GetOpcode();
        if (SKIP_OPCODE_FOR_CODEGEN.find(opcode) != SKIP_OPCODE_FOR_CODEGEN.end()) {
            CODEGEN_LOGD("Skip instruction codegen for op %d", op.GetOpMagic());
            continue;
        }

        CodeGenOpFuseNpu cop({symbolMgr, topFunc, subFunc, op, ctx.isMainBlock, ctx.isDynamicAligned, forBlkMgr},
                             locToOffsetMap);
        floatSpecValMgr.UpdateByOp(op);
        std::string tileOpSourceCode = cop.GenOpCode();
        ASSERT(tileOpSourceCode.find("CG_ERROR") == tileOpSourceCode.npos) << "gen op invalid" << op.Dump();

        for (auto& c : op.GetCommentList()) {
            tileOpSourceRegion += "/*" + c + "*/\n";
        }
        tileOpSourceRegion += tileOpSourceCode;

        CODEGEN_LOGI(": op codegen result: \n, %s", tileOpSourceCode.c_str());
        CODEGEN_LOGI("------------------------ Op CodeGenFuseNpu Finish -----------------------");
    }

    std::ostringstream usingList;
    symbolMgr->GenUsingList(usingList);
    floatSpecValMgr.PrintFloatSpecVal(oss);
    oss << allocSourceRegion << GenDynParamForExpr(subFunc);
    symbolMgr->PrintAddrAllocs(oss);
    oss << usingList.str() << symbolMgr->GenTileTensorDefList() << tileOpSourceRegion;
}

// GET_PARAM_OFFSET_BY_IDX(param, n, base, dim, idx)
// GET_PARAM_VALID_SHAPE_BY_IDX(param, n, base, dim, idx)
std::string CodeGenFuseNpu::GenDynParamForExpr(const Function& func) const
{
    if (!func.IsUnderDynamicFunction() || config::GetCodeGenOption<bool>(SUPPORT_DYNAMIC_ALIGNED)) {
        return {};
    }
    std::ostringstream oss;
    CodeGenNPU::GenDynParamForExpr(oss, func);
    return oss.str();
}

std::string CodeGenFuseNpu::GetParamType(const Function& func) const
{
    // The entry dispatch (CallSubFuncTask in aicore_compiler.cpp) passes CoreFuncParam*, so the
    // kernel declaration must use the same type; inside a static kernel GenGmParamVar casts it
    // to GMTensorInfo* explicitly.
    (void)func;
    return GM_PARAM_TYPE_FOR_DYN;
}

void CodeGenFuseNpu::GenCode(Function& topFunc)
{
    std::deque<std::function<void(void)>> tasks;
    for (auto& subFuncPair : topFunc.rootFunc_->programs_) {
        std::function task = [this, subFuncPair, &topFunc]() {
            CODEGEN_LOGI(" ----- subprogram id [%lu] -----", subFuncPair.first);
            auto subFunc = subFuncPair.second;
            if (HandleForAICpuSubFunc(*subFunc)) {
                return;
            }
            bool isCube = subFunc->IsCube();
            CompileInfo compileInfo(topFunc, ctx, subFuncPair, isCube);
            std::ostringstream leafKernelFunc;
            leafKernelFunc << GenFuncBodyBefore(subFuncPair, topFunc, compileInfo);
            GenFuncBody(*subFunc, topFunc, leafKernelFunc);
            GenFuncEnd(leafKernelFunc);
            UpdateSubFunc(subFuncPair, compileInfo);
#ifdef BUILD_WITH_CANN
            DumpCCE(compileInfo.GetCCEAbsPath(), leafKernelFunc.str());
            if (std::getenv(ENV_ASCEND_HOME_PATH.c_str()) != nullptr) {
                std::string compileOpts;
                if (ConfigManager::Instance().GetCodeGenConfig(KEY_CODEGEN_SUPPORT_TILE_TENSOR, false)) {
                    compileOpts = "-DSUPPORT_TILE_TENSOR -DPTO_NPU_ARCH_A6";
                }
                DoCompileCCE(compileInfo, compileOpts);
            }
#endif
        };
        tasks.push_back(task);
    }
    unsigned threadNum = ConfigManager::Instance().GetCodeGenConfig(KEY_PARALLEL_COMPILE, 1u);
    ParallelExecuteAndWait(threadNum, tasks);
}

void CodeGenFuseNpu::DumpCCE(const std::string& fileName, const std::string& code) const
{
    // UnitFlag  MFIX  op GenSyncSetOp/GenSyncWaitOp  Fixpipe
    // UNIT_FLAG_UF  conv  matmul  MFIX
    if (!IsNeedDumpCode(RealPath(fileName))) {
        return;
    }

    std::ofstream file;
    file.open(fileName);
    file << code;
    bool ret = !file.fail();
    ASSERT(ret) << "Dump cce code failed!!";
}

void CodeGenFuseNpu::DoCompileCCE(const CompileInfo& compileInfo, const std::string& compileOptions) const
{
    int errCode = CompileCCE(compileInfo, compileOptions);
    ASSERT(errCode == 0) << "CompileCCE failed. errCode = " << errCode << ", cce file: " << compileInfo.GetCCEAbsPath();
}

static std::string GetIncludePathByRelative()
{
    std::string curExePath = GetCwd();
    CODEGEN_LOGI("curExePath is %s", curExePath.c_str());
    std::string includePath = curExePath + "/../../../../framework/include";
    CODEGEN_LOGI("includePath relative is %s", includePath.c_str());
    // Returning an empty path keeps the fallback ASSERT in GetIncludePathForCompileCCE effective.
    if (!IsPathExist(includePath)) {
        return "";
    }
    return includePath;
}

static std::string GetIncludePathByEnv()
{
    const char* homePath = std::getenv(ENV_ASCEND_HOME_PATH.c_str());
    if (homePath == nullptr) {
        return "";
    }

    std::string includePath = std::string(homePath) + "/include";
    if (IsPathExist(includePath)) {
        return includePath;
    }

    return "";
}

std::string CodeGenFuseNpu::GetIncludePathForCompileCCE() const
{
    if (!ctx.IsIncludePathEmpty()) {
        CODEGEN_LOGI("include path from ctx is %s", ctx.includePath.c_str());
        return ctx.includePath;
    }

    std::string includePathByLib = GetIncludePathByLib();
    CODEGEN_LOGI("includePathByLib is %s", includePathByLib.c_str());
    if (!includePathByLib.empty()) {
        return includePathByLib;
    }

    std::string includePathByEnv = GetIncludePathByEnv();
    CODEGEN_LOGI("includePathByEnv is %s", includePathByEnv.c_str());
    if (!includePathByEnv.empty()) {
        return includePathByEnv;
    }

    std::string includePathByRel = GetIncludePathByRelative();
    CODEGEN_LOGI("includePathByRel is %s", includePathByRel.c_str());
    if (!includePathByRel.empty()) {
        return includePathByRel;
    }

    ASSERT(false) << "include path for compiling cce is unavailable";
    return "";
}

void CodeGenFuseNpu::BuildIncludes(std::ostringstream& oss) const
{
    // used for compiling cce
    std::string ptoTileLibPath = GetPtoTileLibPathByEnv();
    if (!ptoTileLibPath.empty()) {
        oss << "-I" << QuoteCceBuildArg(ptoTileLibPath) << " ";
    }
    std::string includePath = GetIncludePathForCompileCCE();
    // Placeholder stub, to be replaced by the platform ini [version] configuration.
    std::string tileOpPath = "";
    oss << "-I" << QuoteCceBuildArg(includePath + "/tileop/" + tileOpPath) << " "
        << "-I" << QuoteCceBuildArg(includePath + "/tilefwk") << " "
        << "-I" << QuoteCceBuildArg(includePath) << " ";
}

void CodeGenFuseNpu::BuildLLVMParams(std::ostringstream& oss) const
{
    oss << "-mllvm -cce-aicore-function-stack-size=16384 "
        << "-mllvm -cce-aicore-record-overflow=false "
        << "-mllvm -cce-aicore-addr-transform "
        << "-mllvm -cce-aicore-dcci-insert-for-scalar=false "
        << "-mllvm -cce-aicore-addr-transform=true ";
}

int CodeGenFuseNpu::CompileCCE(const CompileInfo& compileInfo, const std::string& compileOptions) const
{
    const std::string srcFile = compileInfo.GetCCEAbsPath();
    const std::string objFile = compileInfo.GetBinAbsPath();

    // Placeholder stub, to be replaced by the platform ini [version] configuration.
    std::string coreType = "";

    std::ostringstream oss;
    oss << "ccec " << compileOptions << " -c -O2 -g -x cce -std=c++17 "
        << "--cce-aicore-only "
        << "--cce-aicore-arch=" << coreType << " ";

    BuildLLVMParams(oss);
#if defined(L2_CACHE_MANAGE)
    oss << "-DL2_CACHE_MANAGE=1 ";
#endif
    BuildIncludes(oss);

    oss << "-o " << QuoteCceBuildArg(objFile) << " " << QuoteCceBuildArg(srcFile);
    std::cout << oss.str() << std::endl;

    std::string ccecCmd = oss.str();

    CODEGEN_LOGI("compile kernel...\n%s", ccecCmd.c_str());

    int ret = CheckInjectStr(ccecCmd.c_str(), ccecCmd.length());
    ASSERT(ret == 0) << "CheckInjectStr failed. errCode = " << ret;

    ret = std::system(ccecCmd.c_str());
    if (ret != 0) {
        CODEGEN_LOGE(0, "CompileCce ccec failed %d: %s", ret, ccecCmd.c_str());
    }
    return ret;
}

} // namespace npu::tile_fwk
