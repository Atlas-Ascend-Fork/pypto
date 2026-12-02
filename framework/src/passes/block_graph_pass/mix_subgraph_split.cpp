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
 * \file mix_subgraph_split.cpp
 * \brief
 */

#include "passes/block_graph_pass/mix_subgraph_split.h"
#include "passes/pass_utils/pass_token_utils.h"
#include "passes/pass_utils/pass_utils.h"
#include "interface/utils/id_gen.h"

namespace npu {
namespace tile_fwk {
// 初始化静态成员
std::unordered_map<FunctionHash, GlobalSplitRecord> MixSubgraphSplit::globalSplitRecords_;
std::atomic<uint64_t> MixSubgraphSplit::globalNextMixId_{0};

Status MixSubgraphSplit::RunOnFunction(Function& function)
{
    APASS_LOG_INFO_F(Elements::Function,
                     "===============================================================> Start MixSubgraphSplit.");
    // 获取rootFunc和programs
    auto rootFunc = function.rootFunc_;
    if (rootFunc == nullptr) {
        APASS_LOG_ERROR_F(Elements::Function, "Get root function failed.");
        return FAILED;
    }

    auto& programs = rootFunc->programs_;
    // 收集所有需要拆分的Mix子图及其内部组件信息
    std::vector<MixSubgraphInfo> mixSubgraphs;
    std::set<uint64_t> mixSubgraphIDsToDelete;
    std::vector<Operation*> callOpsToDelete;
    if (GatherSubGraphInfo(function, mixSubgraphs, mixSubgraphIDsToDelete, callOpsToDelete) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "GatherSubGraphInfo failed");
        return FAILED;
    }
    APASS_LOG_INFO_F(Elements::Function, "Found %zu leaf function(s) to process", programs.size());

    if (mixSubgraphs.empty()) {
        APASS_LOG_INFO_F(Elements::Function, "No mix subgraph found, jump MixSubgraphSplit.");
        return SUCCESS;
    }
    std::unordered_map<uint64_t, std::vector<uint64_t>> mixSubgraphNewIDs;
    std::unordered_map<uint64_t, uint64_t> programIDRemap;
    if (CalculateSplit(function, mixSubgraphs, mixSubgraphIDsToDelete, mixSubgraphNewIDs, programIDRemap) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "CalculateSplit failed");
        return FAILED;
    }
    if (ExecuteSplit(function, mixSubgraphs, callOpsToDelete, mixSubgraphNewIDs, programIDRemap) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "ExecuteSplit failed");
        return FAILED;
    }
    APASS_LOG_INFO_F(Elements::Function,
                     "===============================================================> Finish MixSubgraphSplit.");
    return SUCCESS;
}

Status MixSubgraphSplit::GatherSubGraphInfo(Function& function, std::vector<MixSubgraphInfo>& mixSubgraphs,
                                            std::set<uint64_t>& mixSubgraphIDsToDelete,
                                            std::vector<Operation*>& callOpsToDelete)
{
    auto rootFunc = function.rootFunc_;
    auto callOps = rootFunc->GetCallopList();

    // 按哈希值分组callOp
    std::unordered_map<FunctionHash, std::vector<Operation*>> hashToCallOps;
    for (auto* callOp : callOps) {
        auto callAttr = dynamic_cast<CallOpAttribute*>(callOp->GetOpAttribute().get());
        if (callAttr != nullptr) {
            FunctionHash calleeHash = callAttr->GetCalleeHash();
            hashToCallOps[calleeHash].push_back(callOp);
        }
    }
    // 为每个哈希值查找对应的cacheFunction并判断是否为Mix子图
    for (auto& pair : hashToCallOps) {
        const FunctionHash& calleeHash = pair.first;
        std::vector<Operation*>& callOpList = pair.second;
        if (callOpList.empty()) {
            continue;
        }
        // 从全局缓存中获取function
        auto cacheValue = Program::GetInstance().TryHitCahce(calleeHash);
        Function* cacheFunc = cacheValue->GetFunction();
        // 检查是否是Mix子图
        if (!IsMixSubgraph(*cacheFunc)) {
            continue;
        }
        // 分析内部scope
        std::vector<InternalComponentInfo> components;
        auto status = componentsAnalyzer_.AnalyzeInternalComponents(*cacheFunc, components);
        if (status != SUCCESS || components.size() <= 1) {
            APASS_LOG_ERROR_F(Elements::Function, "AnalyzeInternalComponents failed for mix subgraph");
            return FAILED;
        }
        // 确定programID（仅在当前function中查找）
        uint64_t localProgramID = INVALID_PROGRAM_ID;
        bool isInCurrentFunc = false;
        // 检查这个function是否在当前function的programs中
        for (const auto& program : rootFunc->programs_) {
            if (program.second == cacheFunc) {
                localProgramID = program.first;
                isInCurrentFunc = true;
                break;
            }
        }
        // 添加到待处理列表
        mixSubgraphs.push_back(
            MixSubgraphInfo(localProgramID, cacheFunc, components, callOpList, calleeHash, isInCurrentFunc));
        // 如果需要删除当前function中的原leaffunction
        if (isInCurrentFunc) {
            mixSubgraphIDsToDelete.insert(localProgramID);
        }
        callOpsToDelete.insert(callOpsToDelete.end(), callOpList.begin(), callOpList.end());
        APASS_LOG_INFO_F(Elements::Function, "Found mix subgraph: local=%d, programID=%lu, callOps=%zu, components=%zu",
                         isInCurrentFunc, localProgramID, callOpList.size(), components.size());
    }
    return SUCCESS;
}

Status MixSubgraphSplit::CalculateSplit(Function& function, std::vector<MixSubgraphInfo>& mixSubgraphs,
                                        std::set<uint64_t>& mixSubgraphIDsToDelete,
                                        std::unordered_map<uint64_t, std::vector<uint64_t>>& mixSubgraphNewIDs,
                                        std::unordered_map<uint64_t, uint64_t>& programIDRemap)
{
    // 计算最终的programID分配
    auto rootFunc = function.rootFunc_;
    size_t originalCount = rootFunc->programs_.size();
    size_t deleteCount = mixSubgraphIDsToDelete.size();
    size_t newSubgraphCount = 0;
    for (const auto& mixInfo : mixSubgraphs) {
        if (mixInfo.isLocalFunction) {
            // 只有本地function的拆分才会在当前function中添加新program
            newSubgraphCount += mixInfo.components.size();
        }
    }
    size_t finalCount = originalCount - deleteCount + newSubgraphCount;
    APASS_LOG_INFO_F(Elements::Function, "Program count: original= %zu, delete=%zu, new=%zu, final=%zu", originalCount,
                     deleteCount, newSubgraphCount, finalCount);
    // 构建programID重映射表
    uint64_t nextProgramID = 0; // 从0开始重新分配连续ID

    // 首先映射保留的子图（非Mix子图）
    for (auto& program : rootFunc->programs_) {
        if (mixSubgraphIDsToDelete.find(program.first) == mixSubgraphIDsToDelete.end()) {
            programIDRemap[program.first] = nextProgramID++;
            APASS_LOG_DEBUG_F(Elements::Function, "Remap preserved program: %lu ->  %lu", program.first,
                              programIDRemap[program.first]);
        }
    }
    // 为新创建的子图分配连续的ID
    for (const auto& mixInfo : mixSubgraphs) {
        if (!mixInfo.isLocalFunction) {
            continue; // 跳过跨function
        }
        std::vector<uint64_t> newProgramIDs;
        for (size_t i = 0; i < mixInfo.components.size(); ++i) {
            newProgramIDs.push_back(nextProgramID++);
        }
        mixSubgraphNewIDs[mixInfo.programID] = newProgramIDs;
        APASS_LOG_INFO_F(Elements::Function, "Allocated %zu new programIDs for local mix subgraph %lu",
                         newProgramIDs.size(), mixInfo.programID);
    }
    return SUCCESS;
}

Status MixSubgraphSplit::ExecuteSplit(Function& function, std::vector<MixSubgraphInfo>& mixSubgraphs,
                                      std::vector<Operation*> callOpsToDelete,
                                      std::unordered_map<uint64_t, std::vector<uint64_t>>& mixSubgraphNewIDs,
                                      std::unordered_map<uint64_t, uint64_t>& programIDRemap)
{
    // 执行实际的拆分
    std::vector<MixSubgraphSplitResult> splitResults;
    auto rootFunc = function.rootFunc_;
    for (const auto& mixInfo : mixSubgraphs) {
        std::vector<uint64_t> newProgramIDs;
        if (mixInfo.isLocalFunction) {
            // 本地function：使用预分配的programID
            auto it = mixSubgraphNewIDs.find(mixInfo.programID);
            if (it != mixSubgraphNewIDs.end()) {
                newProgramIDs = it->second;
            } else {
                APASS_LOG_ERROR_F(Elements::Function, "No programIDs allocated for local mix subgraph %lu",
                                  mixInfo.programID);
                return FAILED;
            }
        } else {
            // 跨function：创建虚拟的programID（不添加到programs中）
            static uint64_t tempIDBase = 0xFFFFFFFF00000000ULL;
            for (size_t i = 0; i < mixInfo.components.size(); ++i) {
                newProgramIDs.push_back(tempIDBase++);
            }
        }
        // 统一调用ProcessLeafFunction
        if (ProcessLeafFunction(*rootFunc, mixInfo, newProgramIDs, splitResults) != SUCCESS) {
            APASS_LOG_ERROR_F(Elements::Function, "ProcessLeafFunction failed for function %s",
                              mixInfo.function->GetRawName().c_str());
            return FAILED;
        }
    }
    // 删除原始Mix子图的callOp
    DeleteOriginalMixCallOps(*rootFunc, callOpsToDelete);
    APASS_LOG_INFO_F(Elements::Function, "Found %zu mix subgraphs to split", mixSubgraphs.size());

    // 应用拆分结果并重新映射所有programID
    auto status = ApplySplitResultsWithRemap(function, splitResults, programIDRemap, mixSubgraphNewIDs);
    if (status != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "ApplySplitResultsWithRemap failed.");
        return status;
    }
    return SUCCESS;
}

bool MixSubgraphSplit::IsMixSubgraph(Function& function) const
{
    auto operations = function.Operations(false);
    for (size_t idx = 0; idx < operations.size(); idx++) {
        auto& op = operations[idx];
        if (op.IsNOP())
            continue;
        // 只要有一个op有有效的internalSubgraphID，就认为是Mix子图
        int internalSubgraphID = op.GetInternalSubgraphID();
        if (internalSubgraphID > 0) {
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Function %s identified as mix subgraph: op %s has internalSubgraphID=%d",
                              function.GetRawName().c_str(), op.GetOpcodeStr().c_str(), internalSubgraphID);
            return true;
        }
    }
    APASS_LOG_DEBUG_F(Elements::Function, "Function %s is not a mix subgraph: no ops with internalSubgraphID",
                      function.GetRawName().c_str());
    return false;
}

MixResourceType MixSubgraphSplit::GetMixResourceType(Function& mixFunc) const
{
    bool hasAIV0 = false;
    bool hasAIV1 = false;
    auto operations = mixFunc.Operations(false);
    for (size_t idx = 0; idx < operations.size(); idx++) {
        auto& op = operations[idx];
        if (op.IsNOP())
            continue;
        auto aivCore = op.GetAIVCore();
        if (aivCore == AIVCore::AIV0) {
            hasAIV0 = true;
        } else if (aivCore == AIVCore::AIV1) {
            hasAIV1 = true;
        }
        if (hasAIV0 && hasAIV1) {
            return MixResourceType::ONE_CUBE_TWO_VECTOR;
        }
    }
    if (hasAIV0 || hasAIV1) {
        return MixResourceType::ONE_CUBE_ONE_VECTOR;
    }
    return MixResourceType::UNKNOWN;
}

Status MixSubgraphSplit::ApplySplitResultsWithRemap(
    Function& function, const std::vector<MixSubgraphSplitResult>& splitResults,
    const std::unordered_map<uint64_t, uint64_t>& programIDRemap,
    const std::unordered_map<uint64_t, std::vector<uint64_t>>& mixSubgraphNewIDs)
{
    auto rootFunc = function.rootFunc_;
    if (rootFunc == nullptr) {
        return FAILED;
    }
    size_t originalCount = rootFunc->programs_.size();
    // 构建新的programs映射
    std::map<uint64_t, Function*> newPrograms;
    // 添加保留的子图
    for (auto& program : rootFunc->programs_) {
        if (programIDRemap.find(program.first) != programIDRemap.end()) {
            uint64_t newID = programIDRemap.at(program.first);
            newPrograms[newID] = program.second;
            // 更新function的programID
            if (program.second != nullptr) {
                program.second->SetProgramId(newID);
                APASS_LOG_DEBUG_F(Elements::Function, "Updated preserved program: oldID=%lu -> newID=%lu",
                                  program.first, newID);
            }
        }
    }
    // 添加新创建的子图
    for (const auto& result : splitResults) {
        if (result.originalProgramID == INVALID_PROGRAM_ID) {
            APASS_LOG_DEBUG_F(Elements::Function, "Skip cross-function result: originalProgramID=INVALID");
            continue;
        }
        auto it = mixSubgraphNewIDs.find(result.originalProgramID);
        if (it == mixSubgraphNewIDs.end()) {
            APASS_LOG_WARN_F(Elements::Function, "No programIDs found for result with originalProgramID=%lu",
                             result.originalProgramID);
            continue;
        }
        const auto& newProgramIDs = it->second;
        for (size_t i = 0; i < result.newFunctions.size(); i++) {
            uint64_t newProgramID = newProgramIDs[i];
            Function* newFunc = result.newFunctions[i];
            if (newFunc != nullptr) {
                newPrograms[newProgramID] = newFunc;
                newFunc->SetProgramId(newProgramID);
                APASS_LOG_DEBUG_F(Elements::Function, "Added new subgraph: programID=%lu, function=%s", newProgramID,
                                  newFunc->GetRawName().c_str());
            }
        }
    }
    // 更新rootFunc的programs
    rootFunc->programs_ = std::move(newPrograms);
    APASS_LOG_INFO_F(Elements::Function, "Program mapping completed: original count=%lu, new count=%zu", originalCount,
                     rootFunc->programs_.size());
    return SUCCESS;
}

void MixSubgraphSplit::DisplayComponents(const std::vector<InternalComponentInfo>& components)
{
    for (size_t i = 0; i < components.size(); i++) {
        const auto& component = components[i];
        APASS_LOG_DEBUG_F(Elements::Function, "Component[%zu]: internalID=%d, suffix=%s, aivCore=%d, operations=%zu", i,
                          component.internalSubgraphID, component.suffix.c_str(), static_cast<int>(component.aivCore),
                          component.operations.size());
        // 打印component中的operations
        for (size_t j = 0; j < component.operations.size(); j++) {
            auto* op = component.operations[j];
            if (op != nullptr) {
                APASS_LOG_DEBUG_F(Elements::Operation, "  Operation[%zu]: magic=%d, opcode=%s, internalSubgraphID=%d",
                                  j, op->GetOpMagic(), op->GetOpcodeStr().c_str(), op->GetInternalSubgraphID());
            }
        }
    }
}

Status MixSubgraphSplit::GenNewFunctions(Function& rootFunc, Function* originalMixFunc,
                                         const std::vector<InternalComponentInfo>& components,
                                         const std::vector<uint64_t>& newProgramIDs,
                                         SubgraphToFunction& subgraphToFunction, std::vector<Function*>& newFunctions,
                                         uint64_t mixId, MixResourceType resourceType)
{
    for (size_t i = 0; i < components.size(); i++) {
        FunctionClone functionClone(rootFunc, originalMixFunc);
        auto newFunc = functionClone.CloneFunctionByComponent(components[i], newProgramIDs[i], i);
        if (newFunc == nullptr) {
            APASS_LOG_ERROR_F(Elements::Function, "CloneFunctionByComponent failed for function: %s",
                              originalMixFunc->GetRawName().c_str());
            return FAILED; // 或者适当的错误处理
        }
        subgraphToFunction.InsertParameter(i, *newFunc);
        // 在ComputeHash之前设置mixId和resourceType
        auto leafAttr = newFunc->GetLeafFuncAttribute();
        if (leafAttr == nullptr) {
            APASS_LOG_ERROR_F(Elements::Function, "LeafFuncAttribute not set for new function %s (programID=%lu)",
                              newFunc->GetRawName().c_str(), newProgramIDs[i]);
            return FAILED;
        }
        leafAttr->mixId = mixId;
        leafAttr->mixResourceType = resourceType;
        APASS_LOG_DEBUG_F(Elements::Function, "Set mixId=%lu to leaf function %s (component %zu)", mixId,
                          newFunc->GetRawName().c_str(), i);
        newFunc->ComputeHash();
        FunctionHash funcHash = newFunc->GetFunctionHash();
        APASS_LOG_DEBUG_F(Elements::Function, "Function %s computed hash: %lu (mixId=%lu)",
                          newFunc->GetMagicName().c_str(), funcHash.GetHash(), mixId);
        Program::GetInstance().GetFunctionCache().Insert(funcHash, *newFunc);
        Program::GetInstance().InsertFuncToFunctionMap(newFunc->GetMagicName(), functionClone.cloneFunc);
        newFunctions.push_back(newFunc);
    }
    return SUCCESS;
}

// 本地Mix函数的拆分流程：依赖分析、生成新leaf、应用外部依赖并记录全局拆分结果
Status MixSubgraphSplit::SplitLocalMixFunction(Function& rootFunc, const MixSubgraphInfo& mixInfo,
                                               const std::vector<uint64_t>& newProgramIDs,
                                               std::vector<Function*>& newFunctions,
                                               SubgraphToFunction& subgraphToFunction,
                                               std::shared_ptr<AnalyzerOutput>& analyzerOutput)
{
    auto* originalMixFunc = mixInfo.function;
    AnalyzerInput analyzerInput(mixInfo.components, originalMixFunc);
    analyzerOutput = std::make_shared<AnalyzerOutput>(SubgraphToFunction{}, std::vector<InternalDependencyInfo>(),
                                                      std::unordered_map<int, std::vector<SimpleTensorParam>>(),
                                                      std::unordered_map<int, std::vector<SimpleTensorParam>>());
    if (dependencyAnalyzer_.ProcessDependencyAnalyzer(analyzerInput, *analyzerOutput) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "Dependency analyzer failed for function %s",
                          originalMixFunc->GetRawName().c_str());
        return FAILED;
    }
    uint64_t mixId = globalNextMixId_++;
    APASS_LOG_DEBUG_F(Elements::Function, "Assigning mixId=%lu for original mix function programID=%lu", mixId,
                      mixInfo.programID);
    MixResourceType resourceType = GetMixResourceType(*originalMixFunc);
    APASS_LOG_DEBUG_F(Elements::Function, "Mix resource type: %d for programID=%lu", static_cast<int>(resourceType),
                      mixInfo.programID);
    // 为每个scope创建leaf function
    if (GenNewFunctions(rootFunc, originalMixFunc, mixInfo.components, newProgramIDs,
                        analyzerOutput->subgraphToFunction, newFunctions, mixId, resourceType) != SUCCESS) {
        return FAILED;
    }
    APASS_LOG_INFO_F(Elements::Function, "Applying final dependencies to leaf functions...");
    ApplyFinalDependencies(newFunctions, analyzerOutput->allIncasts, analyzerOutput->allOutcasts);
    // op迁移到新leaf后，重映射GetTensorData符号的(ioType, ioTypeIndex)到新leaf自己的incast下标
    if (RemapGetTensorDataIO(originalMixFunc, newFunctions) != SUCCESS) {
        return FAILED;
    }
    // 记录到全局（仅本地function）
    RecordSplitResult(originalMixFunc, newFunctions, newProgramIDs, mixInfo.components, mixId, analyzerOutput);
    subgraphToFunction = analyzerOutput->subgraphToFunction;
    return SUCCESS;
}

// 非本地function：从全局拆分记录恢复新leaf函数与分析结果
Status MixSubgraphSplit::LoadNonLocalSplitRecord(const MixSubgraphInfo& mixInfo, std::vector<Function*>& newFunctions,
                                                 std::shared_ptr<AnalyzerOutput>& analyzerOutput,
                                                 SubgraphToFunction& subgraphToFunction)
{
    auto it = globalSplitRecords_.find(mixInfo.hashValue);
    if (it == globalSplitRecords_.end()) {
        APASS_LOG_ERROR_F(Elements::Function, "No global split record found for non-local function %s",
                          mixInfo.function->GetRawName().c_str());
        return FAILED;
    }
    const auto& splitRecord = it->second;
    newFunctions = splitRecord.splitFunctions;
    analyzerOutput = splitRecord.analyzerOutput;
    if (analyzerOutput != nullptr) {
        subgraphToFunction = analyzerOutput->subgraphToFunction;
    }
    return SUCCESS;
}

// 每个mixLeafFunction的处理
Status MixSubgraphSplit::ProcessLeafFunction(Function& rootFunc, const MixSubgraphInfo& mixInfo,
                                             const std::vector<uint64_t>& newProgramIDs,
                                             std::vector<MixSubgraphSplitResult>& splitResults)
{
    auto* originalMixFunc = mixInfo.function;
    APASS_LOG_INFO_F(Elements::Function, "Processing %s function %s (programID=%lu, components=%zu)",
                     mixInfo.isLocalFunction ? "local" : "non-local", originalMixFunc->GetRawName().c_str(),
                     mixInfo.programID, mixInfo.components.size());
    APASS_LOG_DEBUG_F(Elements::Function, "=== Component Details ===");
    DisplayComponents(mixInfo.components);
    // 1. 本地function走拆分流程，非本地function复用全局拆分记录
    std::shared_ptr<AnalyzerOutput> analyzerOutput = nullptr;
    std::vector<Function*> newFunctions;
    SubgraphToFunction subgraphToFunction;
    if (mixInfo.isLocalFunction) {
        if (SplitLocalMixFunction(rootFunc, mixInfo, newProgramIDs, newFunctions, subgraphToFunction, analyzerOutput) !=
            SUCCESS) {
            return FAILED;
        }
    } else if (LoadNonLocalSplitRecord(mixInfo, newFunctions, analyzerOutput, subgraphToFunction) != SUCCESS) {
        return FAILED;
    }
    // 2. 为每个原始CallOp创建一组新的callOp, 每个原始callOp使用不同的wrapId（包含dummyTensor依赖）
    APASS_LOG_DEBUG_F(Elements::Operation, "Creating call operations for %zu components", mixInfo.components.size());
    if (callOpBuilder_.CreateCallOps(rootFunc, mixInfo.originalCallOps, originalMixFunc, mixInfo.components,
                                     newProgramIDs, subgraphToFunction, newFunctions) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "Failed to create call ops for function %s",
                          originalMixFunc->GetRawName().c_str());
        return FAILED;
    }
    // 3. 保存结果
    MixSubgraphSplitResult result;
    result.originalProgramID = mixInfo.isLocalFunction ? mixInfo.programID : INVALID_PROGRAM_ID;
    result.originalFunction = originalMixFunc;
    result.newProgramIDs = newProgramIDs;
    result.newFunctions = newFunctions;
    result.components = mixInfo.components;
    result.originalCallOps = mixInfo.originalCallOps;
    splitResults.push_back(result);
    APASS_LOG_INFO_F(Elements::Function, "Successfully processed %s function %s: %zu sub-functions",
                     mixInfo.isLocalFunction ? "local" : "non-local", originalMixFunc->GetRawName().c_str(),
                     newFunctions.size());
    return SUCCESS;
}

void MixSubgraphSplit::RecordSplitResult(Function* leafFunc, const std::vector<Function*>& newFunctions,
                                         const std::vector<uint64_t>& newProgramIDs,
                                         const std::vector<InternalComponentInfo>& components, uint64_t mixId,
                                         const std::shared_ptr<AnalyzerOutput>& analyzerOutput)
{
    // 检查输入参数的有效性
    if (leafFunc == nullptr) {
        APASS_LOG_ERROR_F(Elements::Function, "Cannot record split result: leafFunc is null");
        return;
    }
    // 计算函数的哈希值
    FunctionHash funcHash = leafFunc->ComputeHash();
    auto existingIt = globalSplitRecords_.find(funcHash);
    if (existingIt != globalSplitRecords_.end()) {
        // 已经存在记录，检查是否是同一个函数
        if (existingIt->second.originalLeafFunc == leafFunc) {
            APASS_LOG_WARN_F(Elements::Function,
                             "Split result already recorded for function %s (hash: %lu), overwriting",
                             leafFunc->GetRawName().c_str(), funcHash.GetHash());
        } else {
            // 哈希冲突：不同函数有相同哈希值
            APASS_LOG_ERROR_F(
                Elements::Function, "Hash collision for function %s (hash: %lu) with existing function %s",
                leafFunc->GetRawName().c_str(), funcHash.GetHash(),
                existingIt->second.originalLeafFunc ? existingIt->second.originalLeafFunc->GetRawName().c_str() :
                                                      "null");
        }
    }
    // 创建记录
    GlobalSplitRecord record;
    record.originalLeafFunc = leafFunc;
    record.splitFunctions = newFunctions;
    record.programIDs = newProgramIDs;
    record.components = components;
    record.mixId = mixId;
    record.analyzerOutput = analyzerOutput;
    // 记录到全局映射
    globalSplitRecords_[funcHash] = record;
    // 打印详细信息
    APASS_LOG_INFO_F(Elements::Function, "Recorded split result for leaf function %s", leafFunc->GetRawName().c_str());
    APASS_LOG_INFO_F(Elements::Function, "  - Hash: %lu", funcHash.GetHash());
    APASS_LOG_INFO_F(Elements::Function, "  - MixId: %lu", mixId);
    APASS_LOG_INFO_F(Elements::Function, "  - Sub-functions: %zu", newFunctions.size());
    APASS_LOG_INFO_F(Elements::Function, "  - Components: %zu", components.size());
    APASS_LOG_INFO_F(Elements::Function, "  - Has analyzer output: %s", analyzerOutput ? "yes" : "no");
    // 记录子函数的详细信息
    for (size_t i = 0; i < newFunctions.size(); i++) {
        Function* subFunc = newFunctions[i];
        if (subFunc) {
            uint64_t programID = (i < newProgramIDs.size()) ? newProgramIDs[i] : INVALID_PROGRAM_ID;
            APASS_LOG_DEBUG_F(Elements::Function, "  Sub-function[%zu]: %s (programID=%lu)", i,
                              subFunc->GetRawName().c_str(), programID);
        }
    }
    // 记录scope信息
    for (size_t i = 0; i < components.size(); i++) {
        const auto& component = components[i];
        APASS_LOG_DEBUG_F(Elements::Function, "  Component[%zu]: internalID=%d, aivCore=%d, ops=%zu", i,
                          component.internalSubgraphID, static_cast<int>(component.aivCore),
                          component.operations.size());
    }
}

void MixSubgraphSplit::ApplyFinalDependencies(
    const std::vector<Function*>& newFunctions,
    const std::unordered_map<int, std::vector<SimpleTensorParam>>& allIncasts,
    const std::unordered_map<int, std::vector<SimpleTensorParam>>& allOutcasts) const
{
    APASS_LOG_INFO_F(Elements::Function, "Applying final dependencies to %zu leaf functions", newFunctions.size());
    for (size_t i = 0; i < newFunctions.size(); i++) {
        Function* leafFunc = newFunctions[i];
        if (!leafFunc)
            continue;
        // 应用incast依赖
        auto incastIt = allIncasts.find(i);
        if (incastIt != allIncasts.end()) {
            ApplyIncastDependencies(leafFunc, i, incastIt->second);
        }
        // 应用outcast依赖
        auto outcastIt = allOutcasts.find(i);
        if (outcastIt != allOutcasts.end()) {
            ApplyOutcastDependencies(leafFunc, i, outcastIt->second);
        }
    }
}

// 应用incast依赖
void MixSubgraphSplit::ApplyIncastDependencies(Function* leafFunc, int componentId,
                                               const std::vector<SimpleTensorParam>& incastParams) const
{
    if (!leafFunc)
        return;
    // 获取当前已有的incast，用于去重
    const auto& existingIncasts = leafFunc->GetIncast();
    std::unordered_set<uint32_t> existingMagicSet;

    for (const auto& tensor : existingIncasts) {
        if (tensor) {
            existingMagicSet.insert(tensor->magic);
        }
    }
    for (const auto& param : incastParams) {
        if (!param.tensor) {
            APASS_LOG_WARN_F(Elements::Tensor, "Component %d: Null tensor in incast params, skipping", componentId);
            continue;
        }
        // 检查是否已经存在相同tensor（按magic）
        if (existingMagicSet.find(param.tensor->magic) != existingMagicSet.end()) {
            APASS_LOG_DEBUG_F(Elements::Tensor, "Component %d: Tensor %d already in incast list, skipping", componentId,
                              param.tensor->GetRawMagic());
            continue;
        }
        // 添加新的incast
        leafFunc->AppendIncast(param.tensor, param.opMagic, param.operandIdx);
        existingMagicSet.insert(param.tensor->magic);
        APASS_LOG_DEBUG_F(Elements::Tensor, "Component %d: Added incast - tensor %d (opMagic=%d, operandIdx=%d)",
                          componentId, param.tensor->GetRawMagic(), param.opMagic, param.operandIdx);
    }
}

// 应用outcast依赖
void MixSubgraphSplit::ApplyOutcastDependencies(Function* leafFunc, int componentId,
                                                const std::vector<SimpleTensorParam>& outcastParams) const
{
    if (!leafFunc)
        return;
    // 获取当前已有的outcast，用于去重
    const auto& existingOutcasts = leafFunc->GetOutcast();
    std::unordered_set<uint32_t> existingMagicSet;

    for (const auto& tensor : existingOutcasts) {
        if (tensor) {
            existingMagicSet.insert(tensor->magic);
        }
    }
    for (const auto& param : outcastParams) {
        if (!param.tensor) {
            APASS_LOG_WARN_F(Elements::Tensor, "Component %d: Null tensor in outcast params, skipping", componentId);
            continue;
        }

        // 检查是否已经存在相同tensor（按magic）
        if (existingMagicSet.find(param.tensor->magic) != existingMagicSet.end()) {
            APASS_LOG_DEBUG_F(Elements::Tensor, "Component %d: Tensor %d already in outcast list, skipping",
                              componentId, param.tensor->GetRawMagic());
            continue;
        }

        // 添加新的outcast
        leafFunc->AppendOutcast(param.tensor, param.opMagic, param.operandIdx);
        existingMagicSet.insert(param.tensor->magic);
        APASS_LOG_DEBUG_F(Elements::Tensor, "Component %d: Added outcast - tensor %d (opMagic=%d, operandIdx=%d)",
                          componentId, param.tensor->GetRawMagic(), param.opMagic, param.operandIdx);
    }
}

namespace {
// GetTensorData调用当前的(ioType, ioTypeIndex, address)信息
struct GetTensorDataCallInfo {
    int ioType{-1};
    int ioTypeIndex{-1};
    SymbolicScalar address;
};

// 收集单个符号中GetTensorData调用信息，按tensorDataIndex记录（同一index的io信息相同，取首个有效调用）
void CollectGetTensorDataCallFromScalar(const SymbolicScalar& scalar, std::map<int, GetTensorDataCallInfo>& callInfos)
{
    for (const auto& [tensorDataIndex, callList] : GetTensorDataDict(scalar)) {
        if (callInfos.count(tensorDataIndex) > 0) {
            continue;
        }
        for (const auto& call : callList) {
            const auto& operandList = call->GetExpressionOperandList();
            if (operandList.size() <= GET_TENSOR_DATA_OPERAND_INDEX_ADDRESS ||
                !operandList[GET_TENSOR_DATA_OPERAND_INDEX_IOTYPE]->IsImmediate() ||
                !operandList[GET_TENSOR_DATA_OPERAND_INDEX_IOTYPE_INDEX]->IsImmediate()) {
                continue;
            }
            GetTensorDataCallInfo info;
            info.ioType = static_cast<int>(operandList[GET_TENSOR_DATA_OPERAND_INDEX_IOTYPE]->GetImmediateValue());
            info.ioTypeIndex = static_cast<int>(
                operandList[GET_TENSOR_DATA_OPERAND_INDEX_IOTYPE_INDEX]->GetImmediateValue());
            if (info.ioType != GET_TENSOR_DATA_OPERAND_IOTYPE_INCAST &&
                info.ioType != GET_TENSOR_DATA_OPERAND_IOTYPE_OUTCAST) {
                continue;
            }
            info.address = SymbolicScalar(operandList[GET_TENSOR_DATA_OPERAND_INDEX_ADDRESS]);
            callInfos[tensorDataIndex] = info;
            break;
        }
    }
}

// 收集函数内所有GetTensorData调用信息，扫描范围与Function::GetTensorDataRefreshIO的改写范围保持一致：
// op动态属性、incast/outcast/op操作数tensor的dvs与dynOffset、DynParamTable
void CollectGetTensorDataCalls(Function& func, std::map<int, GetTensorDataCallInfo>& callInfos)
{
    for (auto& op : func.Operations(false)) {
        for (auto& attr : op.GetDynamicAttributeList()) {
            CollectGetTensorDataCallFromScalar(attr.get(), callInfos);
        }
    }
    // 指针作有序容器key会带来遍历顺序不确定，改用vector保持插入序，unordered_set仅做去重
    std::vector<std::shared_ptr<LogicalTensor>> tensorList;
    std::unordered_set<LogicalTensor*> visitedTensors;
    auto appendTensor = [&tensorList, &visitedTensors](const std::shared_ptr<LogicalTensor>& tensor) {
        if (tensor == nullptr || !visitedTensors.insert(tensor.get()).second) {
            return;
        }
        tensorList.push_back(tensor);
    };
    for (auto& incast : func.GetIncast()) {
        appendTensor(incast);
    }
    for (auto& outcast : func.GetOutcast()) {
        appendTensor(outcast);
    }
    for (auto& op : func.Operations(false)) {
        for (auto& iOperand : op.GetIOperands()) {
            appendTensor(iOperand);
        }
        for (auto& oOperand : op.GetOOperands()) {
            appendTensor(oOperand);
        }
    }
    for (auto& tensor : tensorList) {
        for (auto& shape : tensor->GetDynValidShape()) {
            CollectGetTensorDataCallFromScalar(shape, callInfos);
        }
        for (auto& offset : tensor->GetDynOffset()) {
            CollectGetTensorDataCallFromScalar(offset, callInfos);
        }
    }
    for (auto& [name, info] : func.GetDynParamTable()) {
        (void)name;
        if (info.dim.IsValid()) {
            CollectGetTensorDataCallFromScalar(info.dim, callInfos);
        }
    }
}

// 判断张量是否同时被其它新leaf持有：其dvs被任一leaf改写后对其它leaf不再成立
bool IsTensorHeldByOtherLeaf(const std::shared_ptr<LogicalTensor>& tensor, const std::vector<Function*>& newFunctions,
                             size_t currentLeafIdx)
{
    for (size_t j = 0; j < newFunctions.size(); j++) {
        if (j == currentLeafIdx || newFunctions[j] == nullptr) {
            continue;
        }
        std::shared_ptr<LogicalTensor> tensorCopy = tensor;
        if (newFunctions[j]->GetIncastIndex(tensorCopy) != INVALID_IOINDEX ||
            newFunctions[j]->GetOutcastIndex(tensorCopy) != INVALID_IOINDEX) {
            return true;
        }
    }
    return false;
}

// 张量的dvs/dynOffset是否携带指定集合内的GetTensorData符号
bool TensorDvsCarriesAnyIndex(const std::shared_ptr<LogicalTensor>& tensor, const GetTensorDataIODescDict& iodescDict)
{
    for (const auto& shape : tensor->GetDynValidShape()) {
        for (const auto& [index, callList] : GetTensorDataDict(shape)) {
            (void)callList;
            if (iodescDict.count(index) > 0) {
                return true;
            }
        }
    }
    for (const auto& offset : tensor->GetDynOffset()) {
        for (const auto& [index, callList] : GetTensorDataDict(offset)) {
            (void)callList;
            if (iodescDict.count(index) > 0) {
                return true;
            }
        }
    }
    return false;
}

// 校验单个新leaf收集到的GetTensorData调用并构建重映射表；未锚定/OUTCAST跳过，解析失败返回FAILED
Status BuildLeafIoDescDict(Function* originalMixFunc, Function* newFunc,
                           const std::map<int, GetTensorDataCallInfo>& callInfos, GetTensorDataIODescDict& iodescDict)
{
    const auto& originalIncasts = originalMixFunc->GetIncast();
    for (const auto& [tensorDataIndex, callInfo] : callInfos) {
        // 锚定校验：address为COA参数地址调用⟺符号经Pass_30 depend链锚定到本函数IO空间，immediate占位符跳过
        if (callInfo.address.IsImmediate()) {
            APASS_LOG_WARN_F(Elements::Tensor,
                             "GetTensorData index %d of function %s is not anchored to function IO space, skip remap",
                             tensorDataIndex, originalMixFunc->GetRawName().c_str());
            continue;
        }
        // Pass_30锚定构造上只写INCAST绑定，OUTCAST属未锚定残留，跳过
        if (callInfo.ioType != GET_TENSOR_DATA_OPERAND_IOTYPE_INCAST) {
            APASS_LOG_WARN_F(Elements::Tensor,
                             "GetTensorData index %d of function %s has unexpected ioType %d, skip remap",
                             tensorDataIndex, originalMixFunc->GetRawName().c_str(), callInfo.ioType);
            continue;
        }
        if (callInfo.ioTypeIndex < 0 || static_cast<size_t>(callInfo.ioTypeIndex) >= originalIncasts.size()) {
            APASS_LOG_ERROR_F(
                Elements::Tensor,
                "GetTensorData index %d has invalid incast index %d (valid range [0, %zu)) of function %s",
                tensorDataIndex, callInfo.ioTypeIndex, originalIncasts.size(), originalMixFunc->GetRawName().c_str());
            return FAILED;
        }
        auto tensor = originalIncasts[callInfo.ioTypeIndex];
        if (tensor == nullptr) {
            APASS_LOG_WARN_F(Elements::Tensor,
                             "GetTensorData index %d of function %s resolves to null incast tensor, skip remap",
                             tensorDataIndex, originalMixFunc->GetRawName().c_str());
            continue;
        }
        int newIncastIndex = newFunc->GetIncastIndex(tensor);
        if (newIncastIndex == INVALID_IOINDEX) {
            // 已锚定符号的源张量不在新leaf，旧下标语义未知，编译期报错
            APASS_LOG_ERROR_F(
                Elements::Tensor, "GetTensorData incast tensor %d of function %s not found in new leaf %s",
                tensor->GetRawMagic(), originalMixFunc->GetRawName().c_str(), newFunc->GetRawName().c_str());
            return FAILED;
        }
        if (newIncastIndex != callInfo.ioTypeIndex) {
            iodescDict[tensorDataIndex] = GetTensorDataIODesc(callInfo.ioType, newIncastIndex, callInfo.address);
        }
    }
    return SUCCESS;
}

// 将重映射表应用到新leaf：RefreshIO改写常规载体，DynParamTable不在其改写范围须单独按下标重写
void RefreshLeafTensorDataIO(Function* newFunc, const GetTensorDataIODescDict& iodescDict)
{
    newFunc->GetTensorDataRefreshIO(iodescDict);
    for (const auto& [name, info] : newFunc->GetDynParamTable()) {
        if (info.dim.IsValid()) {
            newFunc->GetMutableDynParam(name).dim = GetTensorDataFillIO(iodescDict, info.dim);
        }
    }
}

// leaf间共享的tensor其dvs/dynOffset改写后对其它leaf可能不成立，打印告警
void WarnSharedTensorDvsRemap(Function* newFunc, const std::vector<Function*>& newFunctions, size_t leafIdx,
                              const GetTensorDataIODescDict& iodescDict)
{
    for (auto& tensor : newFunc->GetIncast()) {
        if (tensor == nullptr || !TensorDvsCarriesAnyIndex(tensor, iodescDict) ||
            !IsTensorHeldByOtherLeaf(tensor, newFunctions, leafIdx)) {
            continue;
        }
        APASS_LOG_WARN_F(Elements::Tensor,
                         "Tensor %d is shared by multiple split leaves, its dvs/dynOffset remapped for leaf %s "
                         "may not hold for other leaves",
                         tensor->GetRawMagic(), newFunc->GetRawName().c_str());
    }
}
} // namespace

// op迁入新leaf后，其GetTensorData符号的(ioType, ioTypeIndex)仍指向原Mix函数下标，verify解释器
// 按新leaf的I/O视图取数会越界，此处重映射到新leaf自己的incast下标；设备端宏忽略下标仅按address取数
Status MixSubgraphSplit::RemapGetTensorDataIO(Function* originalMixFunc,
                                              const std::vector<Function*>& newFunctions) const
{
    if (originalMixFunc == nullptr) {
        return SUCCESS;
    }
    // 两阶段：先全部收集再逐leaf改写，leaf间共享LogicalTensor且RefreshIO就地改写，边收集边改写会解析错下标
    std::vector<std::map<int, GetTensorDataCallInfo>> leafCallInfos(newFunctions.size());
    for (size_t i = 0; i < newFunctions.size(); i++) {
        if (newFunctions[i] != nullptr) {
            CollectGetTensorDataCalls(*newFunctions[i], leafCallInfos[i]);
        }
    }
    for (size_t i = 0; i < newFunctions.size(); i++) {
        Function* newFunc = newFunctions[i];
        if (newFunc == nullptr || leafCallInfos[i].empty()) {
            continue;
        }
        GetTensorDataIODescDict iodescDict;
        if (BuildLeafIoDescDict(originalMixFunc, newFunc, leafCallInfos[i], iodescDict) != SUCCESS) {
            return FAILED;
        }
        if (iodescDict.empty()) {
            continue;
        }
        RefreshLeafTensorDataIO(newFunc, iodescDict);
        APASS_LOG_DEBUG_F(Elements::Tensor, "Remapped %zu GetTensorData symbol(s) to function %s", iodescDict.size(),
                          newFunc->GetRawName().c_str());
        WarnSharedTensorDvsRemap(newFunc, newFunctions, i, iodescDict);
    }
    return SUCCESS;
}

void MixSubgraphSplit::DeleteOriginalMixCallOps(Function& rootFunc, const std::vector<Operation*>& callOpsToDelete)
{
    if (callOpsToDelete.empty()) {
        return;
    }
    PassTokenUtils::CleanupDeletedTokenDependency(rootFunc, callOpsToDelete);
    for (auto* callOp : callOpsToDelete) {
        if (callOp != nullptr && !callOp->IsDeleted()) {
            callOp->SetAsDeleted();
            APASS_LOG_DEBUG_F(Elements::Operation, "Deleted callOp with magic=%d", callOp->GetOpMagic());
        }
    }
    // 执行实际删除
    rootFunc.EraseOperations(false);
    APASS_LOG_INFO_F(Elements::Operation, "Deleted %zu original mix subgraph callOps", callOpsToDelete.size());
}

void MixSubgraphSplit::Reset()
{
    APASS_LOG_INFO_F(Elements::Function, "MixSubgraphSplit::Reset() called, clearing cache");
    // 清理所有缓存记录
    globalSplitRecords_.clear();
    globalNextMixId_ = 0;
}
} // namespace tile_fwk
} // namespace npu
