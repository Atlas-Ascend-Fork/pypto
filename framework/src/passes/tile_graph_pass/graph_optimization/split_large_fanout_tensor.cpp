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
 * \file split_large_fanout_tensor.cpp
 * \brief
 */

#include <algorithm>
#include <numeric>
#include "split_large_fanout_tensor.h"
#include "interface/tensor/irbuilder.h"
#include "passes/pass_utils/graph_utils.h"
#include "passes/pass_utils/pass_token_utils.h"
#include "passes/pass_utils/merge_view_assemble_utils.h"
#include "passes/pass_utils/pass_operation_utils.h"
#include "passes/pass_log/pass_log.h"
#include "passes/pass_utils/remove_redundant_op_utils.h"
#include "interface/configs/config_manager_ng.h"

#define MODULE_NAME "SplitLargeFanoutTensor"

namespace npu::tile_fwk {
namespace {
// pto-isa仅支持不超过5维的tensor copyout；6维assemble=>view大tensor一旦拆分，会拆出一个tensor对应多个
// assemble的结构，后续必然产生多个copyout而不被支持，因此维度超过该值的场景直接跳过拆分。
constexpr size_t MAX_SPLIT_LARGE_FANOUT_TENSOR_DIM = 5;
constexpr size_t MIN_MTO_M_WRITERS = 2;

Operation* FindAssembleFamilyProducer(const LogicalTensorPtr& input, const LogicalTensorPtr& output)
{
    Operation* result = nullptr;
    for (const auto& consumerOp : input->GetConsumers()) {
        if (consumerOp == nullptr || !IsAssembleLike(consumerOp->GetOpcode())) {
            continue;
        }
        if (std::find(consumerOp->GetOOperands().begin(), consumerOp->GetOOperands().end(), output) ==
            consumerOp->GetOOperands().end()) {
            continue;
        }
        if (result == nullptr || result->GetOpMagic() > consumerOp->GetOpMagic()) {
            result = consumerOp;
        }
    }
    return result;
}

Operation* FindViewFamilyProducer(const LogicalTensorPtr& output, const LogicalTensorPtr& expectedInput)
{
    if (!config::EnableSlice()) {
        return output->GetProducers().empty() ? nullptr : *output->GetProducers().begin();
    }
    Operation* result = nullptr;
    for (const auto& producerOp : output->GetProducers()) {
        if (producerOp == nullptr || !IsViewLike(producerOp->GetOpcode()) || producerOp->GetIOperands().empty()) {
            continue;
        }
        auto input = producerOp->GetIOperands().front();
        const bool sameInput = input == expectedInput;
        const bool sameRaw = input != nullptr && expectedInput != nullptr && input->tensor != nullptr &&
                             expectedInput->tensor != nullptr &&
                             input->tensor->rawmagic == expectedInput->tensor->rawmagic;
        if (!sameInput && !sameRaw) {
            continue;
        }
        if (result == nullptr || result->GetOpMagic() > producerOp->GetOpMagic()) {
            result = producerOp;
        }
    }
    return result;
}

Operation* FindAssembleFamilyConsumer(const LogicalTensorPtr& input)
{
    Operation* result = nullptr;
    for (const auto& consumerOp : input->GetConsumers()) {
        if (consumerOp == nullptr || !IsAssembleLike(consumerOp->GetOpcode())) {
            continue;
        }
        if (result == nullptr || result->GetOpMagic() > consumerOp->GetOpMagic()) {
            result = consumerOp;
        }
    }
    return result;
}

// 检查显式依赖以及 Call、Atomic、RMW 或 Inplace 等阻止拆分块共享的约束。
bool HasSplitRegionSideEffects(const Operation& op)
{
    if (PassOperationUtils::HasExplicitOrderDependency(op) || op.IsCall()) {
        return true;
    }
    if (op.GetAtomicScopeId() != -1 || op.HasAttribute(OpAttributeKey::rmwMode)) {
        return true;
    }
    for (size_t i = 0; i < op.GetOOperands().size(); ++i) {
        if (op.GetInplaceIndex(i) >= 0) {
            return true;
        }
    }
    return false;
}

// 仅允许无副作用、且通用属性不超出 NeedCopy 的写入参与共享。
bool IsShareableSplitWriter(const Operation& op)
{
    if (HasSplitRegionSideEffects(op)) {
        return false;
    }
    const auto attributes = op.GetAllAttribute();
    return std::all_of(attributes.begin(), attributes.end(),
                       [](const auto& entry) { return entry.first == OpAttributeKey::needCopy; });
}

// 图清理前沿 View 和 Assemble 追溯写入源，检查共享资格。
// 遇到带副作用或含未知属性的 Operation 时，拒绝共享该拆分块。
bool CollectSplitRegionRequirements(Operation* writer)
{
    std::vector<Operation*> pending{writer};
    std::unordered_set<Operation*> visited;
    while (!pending.empty()) {
        auto* op = pending.back();
        pending.pop_back();
        if (op == nullptr || !IsShareableSplitWriter(*op)) {
            return false;
        }
        if (!visited.insert(op).second) {
            continue;
        }
        for (const auto& input : op->GetIOperands()) {
            if (input == nullptr) {
                return false;
            }
            for (auto* producer : input->GetProducers()) {
                if (producer == nullptr) {
                    return false;
                }
                if (IsViewLike(producer->GetOpcode()) || IsAssembleLike(producer->GetOpcode())) {
                    pending.push_back(producer);
                }
            }
        }
    }
    return true;
}

// 简化动态偏移或有效形状中的符号表达式，再按维度顺序序列化为 JSON。
Json SplitRegionDynShape(const std::vector<SymbolicScalar>& values)
{
    Json result = Json::array();
    for (const auto& value : values) {
        result.push_back(ToJson(value.Simplify()));
    }
    return result;
}

// 检查写入是否落在目标 Tensor 内，以及动态偏移是否等于对应的静态偏移。
bool IsSplitWriteInBounds(const LogicalTensorPtr& input, const LogicalTensorPtr& tensor,
                          const AssembleOpAttribute& attr)
{
    const auto& offset = attr.GetToOffset();
    const auto& dynOffset = attr.GetToDynOffset();
    const auto& shape = tensor->GetShape();
    if (offset.size() != shape.size() || input->GetShape().size() != shape.size() ||
        (!dynOffset.empty() && dynOffset.size() != offset.size())) {
        return false;
    }
    for (size_t d = 0; d < shape.size(); ++d) {
        if (offset[d] < 0 || input->GetShape()[d] <= 0 || input->GetShape()[d] > shape[d] ||
            offset[d] > shape[d] - input->GetShape()[d]) {
            return false;
        }
        if (!dynOffset.empty()) {
            auto value = dynOffset[d].Simplify();
            if (!value.ConcreteValid() || value.Concrete() != offset[d]) {
                return false;
            }
        }
    }
    return true;
}

// 将已验证的 CONTRACT 源 Tensor、写入属性及 Scope 信息编码为等价比较用的签名。
Json BuildSplitWriteSignature(const Operation& writer)
{
    const auto& input = writer.GetIOperands().front();
    const auto& scope = writer.GetScopeInfo();
    Json signature = {input->GetMagic(),
                      input->GetOffset(),
                      SplitRegionDynShape(input->GetDynOffset()),
                      input->GetShape(),
                      SplitRegionDynShape(input->GetDynValidShape()),
                      writer.GetOpAttribute()->DumpDynJson(),
                      scope.scopeId,
                      scope.allowParallelMerge,
                      scope.allowCrossScopeMerge,
                      scope.cvFuseId};
    return signature;
}

} // namespace

void InheritTokenFromOldAssemble(Function& function, const Operation& oldAssemble, Operation& newAssemble);
void RemoveObsoleteTokensAfterSplit(Function& function);

Status SplitLargeFanoutTensor::RunOnFunction(Function& function)
{
    APASS_LOG_INFO_F(Elements::Function, "===> Start SplitLargeFanoutTensor.");
    Init();
    function.RefreshVarDependency();
    CollectLargeTensor(function);
    SplitLargeTensor(function);
    EraseRedundantAssembleOp(function);
    if (config::EnableSlice()) {
        bool contractSliceUpdated = false;
        if (RemoveRedundantOpUtils::ProcessContractSlice(function, addedOps_, contractSliceUpdated) != SUCCESS) {
            APASS_LOG_ERROR_F(Elements::Function, "SplitLargeFanoutTensor ProcessContractSlice call failed.");
            return FAILED;
        }
    } else {
        EraseRedundantViewOp(function);
    }
    Status status = MergeViewAssembleUtils::MergeViewAssemble(function);
    if (status != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "Merge assemble and view failed.");
        return status;
    }
    RemoveObsoleteTokensAfterSplit(function);
    if (!addedOps_.empty()) {
        if (InferShapeUtils::InferShape(function, addedOps_) != SUCCESS) {
            APASS_LOG_ERROR_F(Elements::Function, "InferShape for added ops failed.");
            return FAILED;
        }
    }
    if (!config::EnableSlice()) {
        APASS_LOG_INFO_F(Elements::Function, "===> End SplitLargeFanoutTensor (slice disabled).");
        return SUCCESS;
    }
    // VIEW 链合并和有效形状推导可能形成新的 SLICE-CONTRACT-SLICE，完成后再次清理。
    bool contractSliceUpdated = false;
    if (RemoveRedundantOpUtils::ProcessContractSlice(function, addedOps_, contractSliceUpdated) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "ProcessContractSlice after view merge failed.");
        return FAILED;
    }
    if (contractSliceUpdated && !addedOps_.empty() && InferShapeUtils::InferShape(function, addedOps_) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "InferShape after ProcessContractSlice failed.");
        return FAILED;
    }
    // 图清理后按实际写入源比较新建的 M-to-M 拆分块。
    if (mtoMSplitTensors_.size() > 1) {
        MergeEquivalentMtoMRegions(function);
    }
    APASS_LOG_INFO_F(Elements::Function, "===> End SplitLargeFanoutTensor.");
    return SUCCESS;
}

void SplitLargeFanoutTensor::Init()
{
    addedOps_.clear();
    mtoMSplitTensors_.clear();
    toInfoMap_.clear();
    fromInfoMap_.clear();
    toInfoIndexMap_.clear();
    fromInfoIndexMap_.clear();
    largeTensors_.clear();
    toShapes_.clear();
    fromShapes_.clear();
    mixedConsumerTensors_.clear();
}

// 求最大公约数
int64_t SplitLargeFanoutTensor::GCD(int64_t x, int64_t y)
{
    int temp = 0;
    while (y != 0) {
        temp = x;
        x = y;
        y = temp % y;
    }
    return x;
}
// 求最小公倍数
Status SplitLargeFanoutTensor::LCM(int64_t x, int64_t y, int64_t& lcm)
{
    auto gcd = GCD(x, y);
    if (gcd == 0) {
        APASS_LOG_ERROR_F(Elements::Tensor, "gcd of x=%ld and y=%ld is 0; gcd can't be 0, expected gcd > 0.",
                          static_cast<long>(x), static_cast<long>(y));
        return FAILED;
    } else {
        lcm = x * y / gcd;
        return SUCCESS;
    }
}

// 求两个shape的最小公倍数shape
Status SplitLargeFanoutTensor::CalLcmShape(const Shape& toShape, const Shape& fromShape, Shape& lcmShape)
{
    if (toShape.size() != fromShape.size()) {
        APASS_LOG_ERROR_F(Elements::Tensor,
                          "Incorrect shapes dim, toShape dim is %zu, fromShape dim is %zu; "
                          "Please make sure they are the same.",
                          toShape.size(), fromShape.size());
        return FAILED;
    }
    for (size_t i = 0; i < toShape.size(); i++) {
        if (LCM(toShape[i], fromShape[i], lcmShape[i]) != SUCCESS) {
            APASS_LOG_ERROR_F(Elements::Tensor,
                              "Shape's dim %zu, %ld and %ld cal LCM failed; "
                              "LCM is calculated to be zero, please check.",
                              i, toShape[i], fromShape[i]);
            return FAILED;
        } else {
            APASS_LOG_DEBUG_F(Elements::Tensor, "Shape's dim %zu, shape: %ld and %ld, LCM is %ld.", i, toShape[i],
                              fromShape[i], lcmShape[i]);
        }
    }
    return SUCCESS;
}

// 求两个shape的最大公约数shape
Status SplitLargeFanoutTensor::CalGcdShape(const Shape& toShape, const Shape& fromShape, Shape& lcmShape)
{
    if (toShape.size() != fromShape.size()) {
        APASS_LOG_ERROR_F(Elements::Tensor, "Incorrect shapes dim, toShape dim is %zu, fromShape dim is %zu.",
                          toShape.size(), fromShape.size());
        return FAILED;
    }
    for (size_t i = 0; i < toShape.size(); i++) {
        lcmShape[i] = GCD(toShape[i], fromShape[i]);
        APASS_LOG_DEBUG_F(Elements::Tensor, "Shape's dim is %zu, toShape is %ld, fromShape is %ld, GCD is %ld.", i,
                          toShape[i], fromShape[i], lcmShape[i]);
    }
    return SUCCESS;
}

// 递归函数, 根据maxsShape和stepsShape生成offset
void SplitLargeFanoutTensor::GenerateOffset(const Shape& maxs, const Shape& steps, Shape& current,
                                            std::vector<Shape>& result, size_t dim)
{
    if (dim == maxs.size()) {
        // 生成一个offset
        Shape offset;
        for (size_t i = 0; i < current.size(); ++i) {
            offset.push_back(current[i]);
        }
        result.push_back(offset);
        return;
    }
    for (int val = 0; val < maxs[dim]; val += steps[dim]) {
        current[dim] = val;
        GenerateOffset(maxs, steps, current, result, dim + 1);
    }
}

// 按各维起点排序索引二分查询，返回候选 tensor 数量最少的索引区间。
// 包含查询的起点范围为 [tileStart, tileEnd)；
// 相交查询将下界向前扩展该维最大跨度，并限制为非负，以涵盖起点在 tile 之前的相交 tensor。
// 返回区间仅用于筛选候选，调用方仍需执行多维精确判断；调用前须保证索引非空。
std::pair<SplitLargeFanoutTensor::CandidateIterator, SplitLargeFanoutTensor::CandidateIterator>
SplitLargeFanoutTensor::FindSmallestCandidateRange(const Shape& tileShape, const Offset& tileOffset,
                                                   const OverlapSearchIndex& index, bool extendStartByMaxSpan) const
{
    const auto& tensorInfos = *index.tensorInfos;
    auto bestLower = index.orderByDim.front().begin();
    auto bestUpper = index.orderByDim.front().end();
    size_t bestCandidateCount = tensorInfos.size();
    for (size_t dim = 0; dim < index.orderByDim.size(); ++dim) {
        const auto& order = index.orderByDim[dim];
        int64_t tileStart = tileOffset[dim];
        int64_t tileEnd = tileStart + tileShape[dim];
        int64_t candidateStart = extendStartByMaxSpan ? std::max<int64_t>(0, tileStart - index.maxSpanByDim[dim]) :
                                                        tileStart;
        auto lower = std::lower_bound(
            order.begin(), order.end(), candidateStart,
            [&](size_t tensorIndex, int64_t start) { return tensorInfos[tensorIndex].second[dim] < start; });
        auto upper = std::lower_bound(lower, order.end(), tileEnd, [&](size_t tensorIndex, int64_t end) {
            return tensorInfos[tensorIndex].second[dim] < end;
        });
        auto candidateCount = static_cast<size_t>(std::distance(lower, upper));
        if (candidateCount < bestCandidateCount) {
            bestCandidateCount = candidateCount;
            bestLower = lower;
            bestUpper = upper;
        }
    }
    return {bestLower, bestUpper};
}

// 收集完全位于候选 lcmTile 内或与其完全匹配的写入、读取 tensor，
// 分别追加到 overlaps 和 dualOverlaps，保持各侧 tensorInfos 的原始顺序。
// 若存在与候选相交且超出其边界的写入，则返回 false，放弃该候选的拆分。
bool SplitLargeFanoutTensor::CollectOverlaps(const LogicalTensorPtr& largeTensor, const Shape& lcmTileShape,
                                             const Offset& lcmTileOffset, const OverlapSearchIndex& toIndex,
                                             const OverlapSearchIndex& fromIndex, LogicalTensors& overlaps,
                                             LogicalTensors& dualOverlaps)
{
    if (toIndex.tensorInfos == nullptr || toIndex.tensorInfos->empty() || toIndex.orderByDim.empty()) {
        return false;
    }
    const auto& tensorInfos = *toIndex.tensorInfos;
    auto [lower, upper] = FindSmallestCandidateRange(lcmTileShape, lcmTileOffset, toIndex, true);
    std::vector<size_t> coveredIndexes;
    coveredIndexes.reserve(static_cast<size_t>(std::distance(lower, upper)));
    for (auto iter = lower; iter != upper; ++iter) {
        const auto& [tensor, offset] = tensorInfos[*iter];
        auto status = CalcOverlapByOffsetShape(offset, tensor->shape, lcmTileOffset, lcmTileShape);
        if (status == OverlapStatus::PARTIAL_OVERLAP || status == OverlapStatus::COVERED) {
            // 部分重叠和覆盖候选的写入均超出候选边界，不能将完整写入直接重定向到候选尺寸的新 tensor；
            // 仅收集候选内的写入又会遗漏这些相交写入，因此放弃整个候选。
            const char* statusName = status == OverlapStatus::PARTIAL_OVERLAP ? "PARTIAL_OVERLAP" : "COVERED";
            APASS_LOG_DEBUG_F(
                Elements::Tensor, "Skip lcmTile(shape %s, offset %s) for raw tensor[%d]: write tensor[%d] has %s.",
                CommonUtils::ContainerToStr(lcmTileShape).c_str(), CommonUtils::ContainerToStr(lcmTileOffset).c_str(),
                largeTensor->GetRawMagic(), tensor->GetMagic(), statusName);
            return false;
        }
        if (status == OverlapStatus::BE_COVERED || status == OverlapStatus::PERFECTLY_MATCH) {
            coveredIndexes.push_back(*iter);
        }
    }
    std::sort(coveredIndexes.begin(), coveredIndexes.end());
    for (auto tensorIndex : coveredIndexes) {
        overlaps.push_back(tensorInfos[tensorIndex].first);
    }
    CollectCoveredTensors(lcmTileShape, lcmTileOffset, fromIndex, dualOverlaps);
    return true;
}

void SplitLargeFanoutTensor::BuildOverlapSearchIndex(
    const std::vector<std::pair<LogicalTensorPtr, Offset>>& tensorInfos, OverlapSearchIndex& index) const
{
    index.tensorInfos = &tensorInfos;
    index.orderByDim.clear();
    index.maxSpanByDim.clear();
    if (tensorInfos.empty() || tensorInfos.front().second.empty()) {
        return;
    }
    size_t ndim = tensorInfos.front().second.size();
    index.orderByDim.resize(ndim);
    index.maxSpanByDim.resize(ndim, 0);
    for (const auto& tensorInfo : tensorInfos) {
        for (size_t dim = 0; dim < ndim; ++dim) {
            index.maxSpanByDim[dim] = std::max(index.maxSpanByDim[dim], tensorInfo.first->shape[dim]);
        }
    }
    for (auto& order : index.orderByDim) {
        order.resize(tensorInfos.size());
        std::iota(order.begin(), order.end(), 0);
    }
    for (size_t dim = 0; dim < ndim; ++dim) {
        std::sort(index.orderByDim[dim].begin(), index.orderByDim[dim].end(), [&](size_t lhs, size_t rhs) {
            const auto& lhsInfo = tensorInfos[lhs];
            const auto& rhsInfo = tensorInfos[rhs];
            if (lhsInfo.second[dim] != rhsInfo.second[dim]) {
                return lhsInfo.second[dim] < rhsInfo.second[dim];
            }
            return lhsInfo.first->GetMagic() < rhsInfo.first->GetMagic();
        });
    }
}

bool SplitLargeFanoutTensor::IsTensorCoveredByTile(const Offset& tensorOffset, const Shape& tensorShape,
                                                   const Offset& tileOffset, const Shape& tileShape) const
{
    if (tensorOffset.size() != tensorShape.size() || tileOffset.size() != tileShape.size() ||
        tensorOffset.size() != tileOffset.size()) {
        return false;
    }
    for (size_t dim = 0; dim < tensorOffset.size(); ++dim) {
        if (tensorOffset[dim] < tileOffset[dim] ||
            tensorOffset[dim] + tensorShape[dim] > tileOffset[dim] + tileShape[dim]) {
            return false;
        }
    }
    return true;
}

/*
 * Collect tensors that are fully covered by the given lcm tile.
 *
 * The overlap index keeps tensor indexes sorted by offset for each dimension. This function first finds the
 * dimension that produces the smallest candidate range by binary search on [tileStart, tileEnd), then verifies
 * those candidates with a full multi-dimensional containment check. Matched indexes are sorted before emitting
 * tensors so the output follows the original tensorInfos order instead of the selected dimension order.
 */
void SplitLargeFanoutTensor::CollectCoveredTensors(const Shape& lcmTileShape, const Offset& lcmTileOffset,
                                                   const OverlapSearchIndex& index, LogicalTensors& tensors) const
{
    if (index.tensorInfos == nullptr || index.tensorInfos->empty() || index.orderByDim.empty()) {
        return;
    }
    const auto& tensorInfos = *index.tensorInfos;
    auto [lower, upper] = FindSmallestCandidateRange(lcmTileShape, lcmTileOffset, index, false);
    std::vector<size_t> coveredIndexes;
    coveredIndexes.reserve(static_cast<size_t>(std::distance(lower, upper)));
    for (auto iter = lower; iter != upper; ++iter) {
        const auto& tensorInfo = tensorInfos[*iter];
        if (IsTensorCoveredByTile(tensorInfo.second, tensorInfo.first->shape, lcmTileOffset, lcmTileShape)) {
            coveredIndexes.emplace_back(*iter);
        }
    }
    std::sort(coveredIndexes.begin(), coveredIndexes.end());
    for (auto tensorIndex : coveredIndexes) {
        tensors.push_back(tensorInfos[tensorIndex].first);
    }
}

void InheritTokenFromOldAssemble(Function& function, const Operation& oldAssemble, Operation& newAssemble)
{
    for (const auto& token : oldAssemble.tokens_) {
        PassTokenUtils::AddTokenConsumer(function, token, newAssemble);
    }
    if (oldAssemble.result_token_.empty()) {
        return;
    }
    IRBuilder builder;
    auto newToken = builder.CreateTokenVar(newAssemble.GetSpan());
    newAssemble.result_token_.push_back(newToken);

    auto& varDependency = function.GetVarDependency();
    varDependency.AddProducer(newToken, std::static_pointer_cast<const ir::Stmt>(newAssemble.shared_from_this()));

    auto oldConsumers = oldAssemble.ConsumerOpsByToken();
    for (auto* consumer : oldConsumers) {
        PassTokenUtils::AddTokenConsumer(function, newToken, *consumer);
    }
}

static const Operation* FindLastTokenAssemble(const std::unordered_set<ir::StmtPtr>& statements)
{
    const Operation* assemble = nullptr;
    for (auto& stmt : statements) {
        auto* op = static_cast<const Operation*>(stmt.get());
        if (op != nullptr && op->GetOpcode() == Opcode::OP_ASSEMBLE) {
            assemble = op;
        }
    }
    return assemble;
}

void RemoveObsoleteTokensAfterSplit(Function& function)
{
    auto& varDependency = function.GetVarDependency();
    std::vector<ir::VarPtr> tokensToRemove;

    for (auto& [token, entry] : varDependency.GetAllDependencies()) {
        const auto* producerAssemble = FindLastTokenAssemble(entry.producers);
        const auto* consumerAssemble = FindLastTokenAssemble(entry.consumers);
        if (producerAssemble != nullptr && consumerAssemble != nullptr) {
            auto producerOutput = producerAssemble->oOperand.empty() ? nullptr : producerAssemble->oOperand.front();
            auto consumerOutput = consumerAssemble->oOperand.empty() ? nullptr : consumerAssemble->oOperand.front();
            if (producerOutput != nullptr && consumerOutput != nullptr &&
                producerOutput->tensor != consumerOutput->tensor &&
                producerOutput->tensor->memoryId != consumerOutput->tensor->memoryId) {
                tokensToRemove.push_back(token);
            }
        }
    }

    for (const auto& token : tokensToRemove) {
        const auto& entry = varDependency.GetAllDependencies().find(token);
        if (entry == varDependency.GetAllDependencies().end()) {
            continue;
        }
        for (auto& stmt : entry->second.consumers) {
            auto* op = const_cast<Operation*>(static_cast<const Operation*>(stmt.get()));
            if (op != nullptr) {
                op->tokens_.erase(std::remove(op->tokens_.begin(), op->tokens_.end(), token), op->tokens_.end());
            }
        }
        varDependency.RemoveVar(token);
    }
}

// 根据原有assembleOp增加新的assembleOp。寻找原assembleOp时，由于tensor->assemble->largeTensor中assemble可以不唯一并指向其他tensor，
// 或assemble位置为其他种类op(op_view)。所以需要找到largeTensor的生产者op来确认。
Operation* AddNewAssembleOp(Function& function, LogicalTensorPtr overlap, LogicalTensorPtr largeTensor,
                            Offset lcmTileOffset, LogicalTensorPtr& newTensor)
{
    Operation* oldAssembleOp = FindAssembleFamilyProducer(overlap, largeTensor);
    if (oldAssembleOp == nullptr) {
        APASS_LOG_WARN_F(Elements::Operation,
                         "No valid assemble-family op found between tensor[%d] and tensor[%d], skip.",
                         overlap->GetMagic(), largeTensor->GetMagic());
        return nullptr;
    }
    auto oldAssembleOpAttr = dynamic_cast<AssembleOpAttribute*>(oldAssembleOp->GetOpAttribute().get());
    if (oldAssembleOpAttr == nullptr) {
        APASS_LOG_WARN_F(Elements::Operation, "%s[%d] has no valid assemble-family attribute, skip.",
                         oldAssembleOp->GetOpcodeStr().c_str(), oldAssembleOp->GetOpMagic());
        return nullptr;
    }
    Shape newAssembleOffset = oldAssembleOpAttr->GetToOffset();
    if (newAssembleOffset.size() != lcmTileOffset.size()) {
        APASS_LOG_WARN_F(Elements::Tensor, "Assemble offset dim %zu mismatches lcm tile offset dim %zu, skip.",
                         newAssembleOffset.size(), lcmTileOffset.size());
        return nullptr;
    }
    for (size_t j = 0; j < newAssembleOffset.size(); j++) {
        newAssembleOffset[j] -= lcmTileOffset[j];
    }
    if (config::EnableSlice()) {
        auto newAssembleOp = AssembleOp{
            oldAssembleOpAttr->GetFrom(), newAssembleOffset, overlap, newTensor, oldAssembleOp,
            oldAssembleOp->GetOpcode()};
        auto& newOp = GraphUtils::AddAssembleOperation(function, newAssembleOp);
        InheritTokenFromOldAssemble(function, *oldAssembleOp, newOp);
        return &newOp;
    }
    auto newAssembleOp = AssembleOp{
        overlap->GetMemoryTypeOriginal(), newAssembleOffset, overlap, newTensor, nullptr, Opcode::OP_ASSEMBLE};
    auto& newOp = GraphUtils::AddAssembleOperation(function, newAssembleOp);
    InheritTokenFromOldAssemble(function, *oldAssembleOp, newOp);
    return &newOp;
}

void SplitLargeFanoutTensor::CreateIndependentFanoutViews(Function& function, const LogicalTensorPtr& largeTensor,
                                                          const Shape& lcmTileShape, const Offset& lcmTileOffset,
                                                          const LogicalTensorPtr& overlap,
                                                          const LogicalTensors& dualOverlaps)
{
    for (const auto& dualOverlap : dualOverlaps) {
        auto viewOp = *dualOverlap->GetProducers().begin();
        if (viewOp->GetIOperands().empty() ||
            viewOp->GetIOperands().front()->tensor->rawmagic != largeTensor->tensor->rawmagic) {
            APASS_LOG_DEBUG_F(Elements::Tensor, "ViewOp[%d]'s input has been replaced, don't deal with this ViewOp.",
                              viewOp->GetOpMagic());
            continue;
        }
        auto newTensor = irBuilder_.CreateTensorVar(largeTensor->Datatype(), lcmTileShape,
                                                    std::vector<SymbolicScalar>{}, largeTensor->Format());
        if (AddNewAssembleOp(function, overlap, largeTensor, lcmTileOffset, newTensor) == nullptr) {
            continue;
        }
        auto assembleOp = *newTensor->GetProducers().begin();
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "In one-to-multiple situation, create an AssembleOp[%d], input is an "
                          "overlap[%d], output is a newTensor[%d].",
                          assembleOp->GetOpMagic(), overlap->GetMagic(), newTensor->GetMagic());
        auto viewOpAttr = dynamic_cast<ViewOpAttribute*>(viewOp->GetOpAttribute().get());
        Shape newViewOffset = viewOpAttr->GetFromOffset();
        for (size_t j = 0; j < newViewOffset.size(); j++) {
            newViewOffset[j] -= lcmTileOffset[j];
        }
        viewOpAttr->SetFromOffset(newViewOffset);
        GraphUtils::UpdateViewAttr(function, *viewOp);
        viewOp->ReplaceInput(newTensor, largeTensor);
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "In one-to-multiple situation, "
                          "ViewOp[%d]'s input[%d] has been replaced with newTensor[%d].",
                          viewOp->GetOpMagic(), largeTensor->GetMagic(), newTensor->GetMagic());
    }
}

void SplitLargeFanoutTensor::ReplaceSharedFanoutViews(Function& function, const LogicalTensorPtr& largeTensor,
                                                      const Offset& lcmTileOffset, const LogicalTensorPtr& newTensor,
                                                      const LogicalTensors& dualOverlaps)
{
    for (const auto& dualOverlap : dualOverlaps) {
        auto viewOp = FindViewFamilyProducer(dualOverlap, largeTensor);
        if (viewOp == nullptr) {
            APASS_LOG_DEBUG_F(Elements::Tensor, "No view-family producer found for dualOverlap[%d], skip.",
                              dualOverlap->GetMagic());
            continue;
        }
        if (viewOp->GetIOperands().empty() ||
            viewOp->GetIOperands().front()->tensor->rawmagic != largeTensor->tensor->rawmagic) {
            APASS_LOG_DEBUG_F(Elements::Tensor, "%s[%d]'s input has been replaced, skip.",
                              viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic());
            continue;
        }
        auto viewOpAttr = dynamic_cast<ViewOpAttribute*>(viewOp->GetOpAttribute().get());
        if (viewOpAttr == nullptr) {
            APASS_LOG_WARN_F(Elements::Operation, "%s[%d] has no valid view-family attribute, skip.",
                             viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic());
            continue;
        }
        Shape newViewOffset = viewOpAttr->GetFromOffset();
        for (size_t j = 0; j < newViewOffset.size(); j++) {
            newViewOffset[j] -= lcmTileOffset[j];
        }
        viewOpAttr->SetFromOffset(newViewOffset);
        GraphUtils::UpdateViewAttr(function, *viewOp);
        viewOp->ReplaceInput(newTensor, largeTensor);
        APASS_LOG_DEBUG_F(Elements::Operation,
                          "In one-to-multiple situation, "
                          "%s[%d]'s input[%d] has been replaced to newTensor[%d].",
                          viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic(), largeTensor->GetMagic(),
                          newTensor->GetMagic());
    }
}

// 对于一对一、一对多场景创建新的AssembleOp和Tensor
void SplitLargeFanoutTensor::CreateOpFor1toM(Function& function, const LogicalTensorPtr& largeTensor,
                                             const Shape& lcmTileShape, const Offset& lcmTileOffset,
                                             const LogicalTensors& overlaps, const LogicalTensors& dualOverlaps)
{
    if (overlaps.empty()) {
        return;
    }
    auto overlap = overlaps[0];
    auto oldAssemble = FindAssembleFamilyProducer(overlap, largeTensor);
    auto isPureAlias = [](Operation* op, Opcode opcode) {
        bool needCopy = false;
        return op != nullptr && op->GetOpcode() == opcode && op->tokens_.empty() && op->result_token_.empty() &&
               !(op->GetAttr<bool>(OpAttributeKey::needCopy, needCopy) && needCopy) &&
               !op->HasAttribute(OpAttributeKey::inplaceIdx) && !op->HasAttribute(OpAttributeKey::rmwMode);
    };
    const bool aliasFanout = isPureAlias(oldAssemble, Opcode::OP_ASSEMBLE) &&
                             std::all_of(dualOverlaps.begin(), dualOverlaps.end(), [&](const LogicalTensorPtr& tensor) {
                                 auto view = FindViewFamilyProducer(tensor, largeTensor);
                                 return isPureAlias(view, Opcode::OP_VIEW);
                             });
    // Independent alias consumers need independent buffers so cube tiles can be
    // partitioned separately. Copy operations and token contracts retain sharing.
    if (!config::EnableSlice() || aliasFanout) {
        CreateIndependentFanoutViews(function, largeTensor, lcmTileShape, lcmTileOffset, overlap, dualOverlaps);
        return;
    }
    auto newTensor = irBuilder_.CreateTensorVar(largeTensor->Datatype(), lcmTileShape, std::vector<SymbolicScalar>{},
                                                largeTensor->Format());
    auto assembleOp = AddNewAssembleOp(function, overlap, largeTensor, lcmTileOffset, newTensor);
    if (assembleOp == nullptr) {
        return;
    }
    addedOps_.push_back(assembleOp);
    APASS_LOG_DEBUG_F(Elements::Operation,
                      "In one-to-multiple situation, create a %s[%d], input is an "
                      "overlap[%d], output is a newTensor[%d].",
                      assembleOp->GetOpcodeStr().c_str(), assembleOp->GetOpMagic(), overlap->GetMagic(),
                      newTensor->GetMagic());
    ReplaceSharedFanoutViews(function, largeTensor, lcmTileOffset, newTensor, dualOverlaps);
}

void SplitLargeFanoutTensor::ExtractDualOverlapTiles(Function& function, const LogicalTensorPtr& largeTensor,
                                                     const LogicalTensors& dualOverlaps,
                                                     std::vector<std::pair<Offset, Shape>>& dualOverlapTileInfos,
                                                     LogicalTensors& filteredDualOverlaps)
{
    (void)function;
    for (const auto& dualOverlap : dualOverlaps) {
        Offset dualOverlapOffset;
        for (const auto& producerOp : dualOverlap->GetProducers()) {
            if (producerOp != nullptr && IsViewLike(producerOp->GetOpcode()) && !producerOp->GetIOperands().empty() &&
                producerOp->GetIOperands().front() == largeTensor) {
                auto opAttr = dynamic_cast<ViewOpAttribute*>(producerOp->GetOpAttribute().get());
                if (opAttr != nullptr) {
                    dualOverlapOffset = opAttr->GetFromOffset();
                    break;
                }
            }
        }
        if (dualOverlapOffset.size() == 0) {
            continue;
        }
        dualOverlapTileInfos.emplace_back(dualOverlapOffset, dualOverlap->shape);
        filteredDualOverlaps.push_back(dualOverlap);
    }
}

bool SplitLargeFanoutTensor::HasIntersectionWithAnyDualOverlap(
    const Offset& overlapOffset, const Shape& overlapShape,
    const std::vector<std::pair<Offset, Shape>>& dualOverlapTileInfos)
{
    for (const auto& [dualOffset, dualShape] : dualOverlapTileInfos) {
        auto status = CalcOverlapByOffsetShape(overlapOffset, overlapShape, dualOffset, dualShape);
        if (status == OverlapStatus::BE_COVERED || status == OverlapStatus::PERFECTLY_MATCH ||
            status == OverlapStatus::PARTIAL_OVERLAP || status == OverlapStatus::COVERED) {
            return true;
        }
    }
    return false;
}

void SplitLargeFanoutTensor::FilterOverlaps(Function& function, const LogicalTensorPtr& largeTensor,
                                            LogicalTensors& overlaps, const LogicalTensors& dualOverlaps)
{
    (void)function;
    LogicalTensors filteredOverlaps;
    LogicalTensors filteredDualOverlaps;
    std::vector<std::pair<Offset, Shape>> dualOverlapTileInfos;
    ExtractDualOverlapTiles(function, largeTensor, dualOverlaps, dualOverlapTileInfos, filteredDualOverlaps);
    for (const auto& overlap : overlaps) {
        Offset overlapOffset;
        for (const auto& consumerOp : overlap->GetConsumers()) {
            if (consumerOp != nullptr && IsAssembleLike(consumerOp->GetOpcode()) &&
                !consumerOp->GetOOperands().empty() && consumerOp->GetOOperands().front() == largeTensor) {
                auto opAttr = dynamic_cast<AssembleOpAttribute*>(consumerOp->GetOpAttribute().get());
                if (opAttr != nullptr) {
                    overlapOffset = opAttr->GetToOffset();
                    break;
                }
            }
        }
        if (overlapOffset.size() == 0) {
            return;
        }
        if (HasIntersectionWithAnyDualOverlap(overlapOffset, overlap->shape, dualOverlapTileInfos)) {
            filteredOverlaps.push_back(overlap);
        }
    }
    overlaps = filteredOverlaps;
}

void SplitLargeFanoutTensor::ReplaceManyToManyViews(Function& function, const LogicalTensorPtr& largeTensor,
                                                    const Offset& lcmTileOffset, const LogicalTensorPtr& newTensor,
                                                    const LogicalTensors& dualOverlaps)
{
    for (const auto& dualOverlap : dualOverlaps) {
        auto viewOp = FindViewFamilyProducer(dualOverlap, largeTensor);
        if (viewOp == nullptr) {
            APASS_LOG_INFO_F(Elements::Operation,
                             "No view-family producer found for dualOverlap[%d] in multiple-to-multiple split, skip.",
                             dualOverlap->GetMagic());
            continue;
        }
        if (viewOp->GetIOperands().front()->tensor->rawmagic != largeTensor->tensor->rawmagic) {
            APASS_LOG_INFO_F(Elements::Operation,
                             "%s[%d]'s input has been replaced in multiple-to-multiple split, skip.",
                             viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic());
        } else {
            auto viewOpAttr = dynamic_cast<ViewOpAttribute*>(viewOp->GetOpAttribute().get());
            if (viewOpAttr == nullptr) {
                APASS_LOG_WARN_F(Elements::Operation,
                                 "%s[%d] has no valid view-family attribute in multiple-to-multiple split, skip.",
                                 viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic());
                continue;
            }
            Shape newViewOffset = viewOpAttr->GetFromOffset();
            for (size_t j = 0; j < newViewOffset.size(); j++) {
                newViewOffset[j] -= lcmTileOffset[j];
            }
            viewOpAttr->SetFromOffset(newViewOffset);
            GraphUtils::UpdateViewAttr(function, *viewOp);
            viewOp->ReplaceInput(newTensor, largeTensor);
            APASS_LOG_INFO_F(Elements::Operation,
                             "In multiple-to-multiple situation, %s[%d]'s input[%d] has been "
                             "replaced to newTensor[%d].",
                             viewOp->GetOpcodeStr().c_str(), viewOp->GetOpMagic(), largeTensor->GetMagic(),
                             newTensor->GetMagic());
        }
    }
}

// 对于多对一、多对多场景创建新的AssembleOp和Tensor
void SplitLargeFanoutTensor::CreateOpForMtoM(Function& function, const LogicalTensorPtr& largeTensor,
                                             const Shape& lcmTileShape, const Offset& lcmTileOffset,
                                             const LogicalTensors& overlaps, const LogicalTensors& dualOverlaps)
{
    auto newTensor = irBuilder_.CreateTensorVar(largeTensor->Datatype(), lcmTileShape, std::vector<SymbolicScalar>{},
                                                largeTensor->Format());
    // 仅 slice 路径使用共享候选；清理前检查可能被重写丢失的依赖和未知属性。
    if (config::EnableSlice() && std::all_of(overlaps.begin(), overlaps.end(), [&](const LogicalTensorPtr& input) {
            return CollectSplitRegionRequirements(FindAssembleFamilyProducer(input, largeTensor));
        })) {
        mtoMSplitTensors_.push_back(newTensor);
    }
    for (const auto& overlap : overlaps) {
        auto assembleOp = AddNewAssembleOp(function, overlap, largeTensor, lcmTileOffset, newTensor);
        if (assembleOp == nullptr) {
            continue;
        }
        addedOps_.push_back(assembleOp);
        APASS_LOG_INFO_F(Elements::Operation,
                         "In multiple-to-multiple situation, create a %s[%d], "
                         "input is an overlap[%d], output is a newTensor[%d].",
                         assembleOp->GetOpcodeStr().c_str(), assembleOp->GetOpMagic(), overlap->GetMagic(),
                         newTensor->GetMagic());
    }
    ReplaceManyToManyViews(function, largeTensor, lcmTileOffset, newTensor, dualOverlaps);
    // 进一步拆分, 未来通过旋钮的方式适时打开
    if (enableMoreSplit_) {
        MoreSplit(function, largeTensor, overlaps, dualOverlaps);
    }
}

SplitLargeFanoutTensor::SplitRegionStorageInfo SplitLargeFanoutTensor::CollectSplitRegionStorageInfo(
    Function& function) const
{
    SplitRegionStorageInfo storage;
    storage.versionedRaws = GraphUtils::GetRawMagicsWithMultipleLogicalTensors(function);
    const auto collectMemoryRaws = [&storage](const LogicalTensors& tensors) {
        for (const auto& tensor : tensors) {
            if (tensor != nullptr) {
                storage.memoryRaws[tensor->tensor->memoryId].insert(tensor->GetRawMagic());
            }
        }
    };
    for (const auto& op : function.Operations(false)) {
        collectMemoryRaws(op.GetIOperands());
        collectMemoryRaws(op.GetOOperands());
        collectMemoryRaws(op.GetDependOperands());
    }
    for (const auto& tensor : function.GetIncast()) {
        storage.memoryRaws[tensor->tensor->memoryId].insert(tensor->GetRawMagic());
        storage.externalRaws.insert(tensor->GetRawMagic());
    }
    for (const auto& tensor : function.GetOutcast()) {
        storage.memoryRaws[tensor->tensor->memoryId].insert(tensor->GetRawMagic());
        storage.externalRaws.insert(tensor->GetRawMagic());
    }
    return storage;
}

bool SplitLargeFanoutTensor::HasSplitRegionStorageAlias(const LogicalTensorPtr& tensor,
                                                        const SplitRegionStorageInfo& storage) const
{
    const auto memory = storage.memoryRaws.find(tensor->tensor->memoryId);
    // memoryId 初始值等于 rawMagic；只有多个 rawMagic 共用同一 memoryId 才构成共享存储。
    const bool sharedMemory = tensor->tensor->memoryId >= 0 && memory != storage.memoryRaws.end() &&
                              memory->second.size() > 1;
    const bool explicitAlias = tensor->tensor->actualRawmagic != -1 || tensor->tensor->addrOffset != UINT64_MAX;
    return storage.versionedRaws.count(tensor->GetRawMagic()) != 0 || sharedMemory || explicitAlias;
}

bool SplitLargeFanoutTensor::IsShareableSplitTensor(const LogicalTensorPtr& tensor,
                                                    const SplitRegionStorageInfo& storage) const
{
    if (tensor == nullptr || tensor->GetProducers().empty() || tensor->GetConsumers().empty()) {
        return false;
    }
    if (HasSplitRegionStorageAlias(tensor, storage) || storage.externalRaws.count(tensor->GetRawMagic()) != 0) {
        return false;
    }
    if (!tensor->IsOffsetAllZero() || tensor->GetShape() != tensor->tensor->GetRawShape()) {
        return false;
    }
    const auto memory = tensor->GetMemoryTypeOriginal();
    const auto targetMemory = tensor->GetMemoryTypeToBe();
    const bool supportedMemory = memory == MemoryType::MEM_UNKNOWN || memory == MemoryType::MEM_DEVICE_DDR;
    const bool supportedTarget = targetMemory == MemoryType::MEM_UNKNOWN || targetMemory == MemoryType::MEM_DEVICE_DDR;
    if (!supportedMemory || !supportedTarget) {
        return false;
    }
    return std::all_of(tensor->GetConsumers().begin(), tensor->GetConsumers().end(), [](const auto* reader) {
        if (reader == nullptr || reader->GetOpcode() != Opcode::OP_SLICE) {
            return false;
        }
        return reader->GetIOperands().size() == 1 && !HasSplitRegionSideEffects(*reader);
    });
}

bool SplitLargeFanoutTensor::IsShareableSplitSource(const LogicalTensorPtr& input,
                                                    const SplitRegionStorageInfo& storage)
{
    if (input == nullptr || input->GetProducers().empty() || HasSplitRegionStorageAlias(input, storage)) {
        return false;
    }
    const auto memory = input->GetMemoryTypeOriginal();
    if (memory != MemoryType::MEM_UNKNOWN && memory != MemoryType::MEM_UB) {
        return false;
    }
    for (auto* producer : input->GetProducers()) {
        if (producer == nullptr || HasSplitRegionSideEffects(*producer)) {
            return false;
        }
        if (IsViewLike(producer->GetOpcode()) || IsAssembleLike(producer->GetOpcode()) ||
            !IsOperandUbConfirmed(*producer, input, true)) {
            return false;
        }
    }
    return std::none_of(input->GetConsumers().begin(), input->GetConsumers().end(), [](const auto* consumer) {
        return consumer == nullptr || HasSplitRegionSideEffects(*consumer);
    });
}

bool SplitLargeFanoutTensor::IsShareableSplitWrite(Operation& writer, const LogicalTensorPtr& tensor,
                                                   const SplitRegionStorageInfo& storage)
{
    auto attr = std::dynamic_pointer_cast<AssembleOpAttribute>(writer.GetOpAttribute());
    if (writer.GetOpcode() != Opcode::OP_CONTRACT || writer.GetIOperands().size() != 1 ||
        writer.GetOOperands().size() != 1) {
        return false;
    }
    if (!IsShareableSplitWriter(writer) || attr == nullptr) {
        return false;
    }
    const auto& input = writer.GetIOperands().front();
    return IsShareableSplitSource(input, storage) && IsSplitWriteInBounds(input, tensor, *attr);
}

bool SplitLargeFanoutTensor::BuildSplitRegionCandidate(const LogicalTensorPtr& tensor,
                                                       const SplitRegionStorageInfo& storage,
                                                       EquivalentSplitRegion& candidate, Json& key)
{
    if (!IsShareableSplitTensor(tensor, storage)) {
        return false;
    }
    LogicalTensors inputs;
    std::vector<std::pair<Json, Operation*>> writes;
    for (auto* writer : tensor->GetProducers()) {
        if (writer == nullptr || !IsShareableSplitWrite(*writer, tensor, storage)) {
            return false;
        }
        inputs.push_back(writer->GetIOperands().front());
        writes.emplace_back(BuildSplitWriteSignature(*writer), writer);
    }
    if (inputs.size() < MIN_MTO_M_WRITERS || !CheckOverlapCoverage(tensor, inputs, tensor->GetShape())) {
        return false;
    }
    std::sort(writes.begin(), writes.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    Json signature = {tensor->GetShape(),
                      tensor->Datatype(),
                      tensor->Format(),
                      SplitRegionDynShape(tensor->GetDynValidShape()),
                      tensor->GetMemoryTypeOriginal(),
                      tensor->GetMemoryTypeToBe(),
                      tensor->GetCachePolicy(CachePolicy::PREFETCH),
                      tensor->GetCachePolicy(CachePolicy::NONE_CACHEABLE)};
    candidate = {tensor, {}};
    for (const auto& entry : writes) {
        signature.push_back(entry.first);
        candidate.writes.push_back(entry.second);
    }
    key = std::move(signature);
    return true;
}

void SplitLargeFanoutTensor::MergeSplitRegionReaders(const EquivalentSplitRegion& duplicate,
                                                     const EquivalentSplitRegion& canonical) const
{
    for (size_t i = 0; i < duplicate.writes.size(); ++i) {
        bool needCopy = false;
        if (duplicate.writes[i]->GetAttr<bool>(OpAttributeKey::needCopy, needCopy) && needCopy) {
            canonical.writes[i]->SetAttr(OpAttributeKey::needCopy, true);
        }
    }
    auto readers = duplicate.tensor->GetConsumers();
    for (auto* reader : readers) {
        // 仅替换输入 Tensor，保留 SLICE 的读取偏移、有效形状和其他属性。
        reader->ReplaceInput(canonical.tensor, duplicate.tensor);
    }
}

void SplitLargeFanoutTensor::MergeEquivalentMtoMRegions(Function& function)
{
    const auto storage = CollectSplitRegionStorageInfo(function);
    // Full JSON key equality resolves hash collisions; a hash alone never authorizes sharing.
    std::unordered_map<Json, EquivalentSplitRegion> regions;
    std::vector<Operation*> redundantWrites;
    for (const auto& region : mtoMSplitTensors_) {
        EquivalentSplitRegion candidate;
        Json key;
        if (!BuildSplitRegionCandidate(region, storage, candidate, key)) {
            continue;
        }
        auto [it, inserted] = regions.try_emplace(std::move(key), std::move(candidate));
        if (inserted) {
            continue;
        }
        MergeSplitRegionReaders(candidate, it->second);
        redundantWrites.insert(redundantWrites.end(), candidate.writes.begin(), candidate.writes.end());
    }
    if (!redundantWrites.empty()) {
        RemoveOps(function, redundantWrites);
        function.RefreshVarDependency();
    }
}

void SplitLargeFanoutTensor::MoreSplit(Function& function, const LogicalTensorPtr& largeTensor,
                                       const LogicalTensors& overlaps, const LogicalTensors& dualOverlaps)
{
    int rawMagic = largeTensor->tensor->rawmagic;
    for (const auto& dualOverlap : dualOverlaps) {
        // 如果该dualOverlap已经被进一步拆分, 跳过(进一步拆分的特征是dualOverlap的生产者全是Assemble)
        bool isMoreSplit = true;
        for (const auto& producer : dualOverlap->GetProducers()) {
            if (producer == nullptr || producer->GetOpcode() != Opcode::OP_ASSEMBLE) {
                isMoreSplit = false;
            }
        }
        if (isMoreSplit) {
            continue;
        }
        // 否则, dualOverlap的生产者全是View, 不存在其他场景
        auto toShape = overlaps.front()->shape;
        auto fromShape = dualOverlap->shape;
        Shape gcdShape(toShape.size(), 0);
        CalGcdShape(toShape, fromShape, gcdShape);
        std::vector<Shape> gcdTileOffsets;
        Shape current(gcdShape.size());
        GenerateOffset(dualOverlap->shape, gcdShape, current, gcdTileOffsets, 0);
        auto viewOp = *dualOverlap->GetProducers().begin();
        auto opAttr = dynamic_cast<ViewOpAttribute*>(viewOp->GetOpAttribute().get());
        if (opAttr == nullptr) {
            continue;
        }
        auto viewOpOffset = opAttr->GetFromOffset();
        // 断开viewOp--> tensor: 将tensor的生产者删除viewOp, 将viewOp的输出删除tensor
        dualOverlap->RemoveProducer(viewOp);
        viewOp->GetOOperands().erase(viewOp->GetOOperands().begin(), viewOp->GetOOperands().end());
        auto fromTensorInfos = fromInfoMap_[rawMagic];
        for (const auto& fromTensorInfo : fromTensorInfos) {
            if (dualOverlap == fromTensorInfo.first) {
                viewOpOffset = fromTensorInfo.second;
            }
        }
        CreateOpForMoreSplit(function, largeTensor, overlaps, gcdShape, dualOverlap, gcdTileOffsets, viewOpOffset);
    }
}

void SplitLargeFanoutTensor::FindOverlapAndCreateViewOp(Function& function, const LogicalTensors& overlaps,
                                                        const LogicalTensorPtr& newGcdTensor,
                                                        const Shape& gcdTileOffsetForLarge, Shape& newViewOffset)
{
    for (const auto& overlap : overlaps) {
        auto oldAssembleOp = FindAssembleFamilyConsumer(overlap);
        if (oldAssembleOp == nullptr) {
            APASS_LOG_WARN_F(Elements::Tensor, "No assemble-family consumer found for overlap[%d]; Please check.",
                             overlap->GetMagic());
            continue;
        }
        auto oldAssembleOpAttr = std::dynamic_pointer_cast<AssembleOpAttribute>(oldAssembleOp->GetOpAttribute());
        if (!oldAssembleOpAttr) {
            APASS_LOG_WARN_F(Elements::Tensor, "%s[%d] has no valid assembleOpAttribute; Please check.",
                             oldAssembleOp->GetOpcodeStr().c_str(), oldAssembleOp->GetOpMagic());
            continue;
        }
        auto oldAssembleOffset = oldAssembleOpAttr->GetToOffset();
        auto status = CalcOverlapByOffsetShape(gcdTileOffsetForLarge, newGcdTensor->shape, oldAssembleOffset,
                                               overlap->shape);
        if (status == OverlapStatus::BE_COVERED || status == OverlapStatus::PERFECTLY_MATCH) {
            for (size_t j = 0; j < newViewOffset.size(); j++) {
                newViewOffset[j] -= oldAssembleOffset[j];
            }
            auto& newViewOp = PassOperationUtils::AddOperation(
                function, Opcode::OP_VIEW, {overlap}, {newGcdTensor}, [&newViewOffset, &overlap](Operation& op) {
                    op.SetOpAttribute(
                        std::make_shared<ViewOpAttribute>(newViewOffset, overlap->GetMemoryTypeOriginal()));
                });
            APASS_LOG_INFO_F(Elements::Operation,
                             "For more split situation, create a ViewOp[%d], input is an "
                             "overlapGcdTile[%d], output is a newGcdTensor[%d].",
                             newViewOp.GetOpMagic(), overlap->GetMagic(), newGcdTensor->GetMagic());
        }
    }
}

void SplitLargeFanoutTensor::CreateOpForMoreSplit(Function& function, const LogicalTensorPtr& largeTensor,
                                                  const LogicalTensors& overlaps, const Shape& gcdShape,
                                                  const LogicalTensorPtr& dualOverlap,
                                                  const std::vector<Shape>& gcdTileOffsets, const Offset& viewOpOffset)
{
    for (auto& gcdTileOffset : gcdTileOffsets) {
        auto newGcdTensor = irBuilder_.CreateTensorVar(largeTensor->Datatype(), gcdShape, std::vector<SymbolicScalar>{},
                                                       largeTensor->Format());
        auto& newAssembleOp = PassOperationUtils::AddOperation(
            function, Opcode::OP_ASSEMBLE, {newGcdTensor}, {dualOverlap},
            [&largeTensor, &gcdTileOffset](Operation& op) {
                op.SetOpAttribute(
                    std::make_shared<AssembleOpAttribute>(largeTensor->GetMemoryTypeOriginal(), gcdTileOffset));
            });
        APASS_LOG_INFO_F(Elements::Operation,
                         "For more split situation, create an AssembleOp[%d], input is a newGcdTensor[%d], "
                         "output is a dualOverlap[%d].",
                         newAssembleOp.GetOpMagic(), newGcdTensor->GetMagic(), dualOverlap->GetMagic());
        Shape newViewOffset = gcdTileOffset;
        for (size_t j = 0; j < newViewOffset.size(); j++) {
            newViewOffset[j] += viewOpOffset[j];
        }
        Shape gcdTileOffsetForLarge = gcdTileOffset;
        for (size_t j = 0; j < gcdTileOffsetForLarge.size(); j++) {
            gcdTileOffsetForLarge[j] += viewOpOffset[j];
        }
        FindOverlapAndCreateViewOp(function, overlaps, newGcdTensor, gcdTileOffsetForLarge, newViewOffset);
    }
}

void SplitLargeFanoutTensor::CollectLargeTensorToInfo(const LogicalTensorPtr& largeTensor)
{
    int rawMagic = largeTensor->tensor->rawmagic;
    for (const auto& assembleOp : largeTensor->GetProducers()) {
        if (assembleOp == nullptr || !IsAssembleLike(assembleOp->GetOpcode()) || assembleOp->GetIOperands().empty() ||
            assembleOp->GetIOperands().front() == nullptr) {
            continue;
        }
        // 收集overlaps
        auto input = assembleOp->GetIOperands().front();
        if (toInfoMap_.count(rawMagic) == 0) {
            toInfoMap_.insert({rawMagic, {}});
        }
        auto opAttr = dynamic_cast<AssembleOpAttribute*>(assembleOp->GetOpAttribute().get());
        if (opAttr != nullptr) {
            toInfoMap_[rawMagic].emplace_back(input, opAttr->GetToOffset());
        }
        // 收集overlaps的shape
        if (toShapes_.count(largeTensor) == 0) {
            toShapes_.insert({largeTensor, {}});
        }
        toShapes_[largeTensor].insert(input->shape);
    }
}

void SplitLargeFanoutTensor::CollectLargeTensorFromInfo(const LogicalTensorPtr& largeTensor)
{
    int rawMagic = largeTensor->tensor->rawmagic;
    for (const auto& viewOp : largeTensor->GetConsumers()) {
        if (viewOp == nullptr || !IsViewLike(viewOp->GetOpcode()) || viewOp->GetOOperands().empty() ||
            viewOp->GetOOperands().front() == nullptr) {
            continue;
        }
        // 收集outputs
        auto output = viewOp->GetOOperands().front();
        if (fromInfoMap_.count(rawMagic) == 0) {
            fromInfoMap_.insert({rawMagic, {}});
        }
        auto opAttr = dynamic_cast<ViewOpAttribute*>(viewOp->GetOpAttribute().get());
        if (opAttr == nullptr) { // 不可能为空，否则有问题
            continue;
        }
        if (!opAttr->GetFromDynOffset().empty()) {
            bool hasDynOffset = false;
            for (auto dynOffset : opAttr->GetFromDynOffset()) {
                if (!dynOffset.ConcreteValid()) {
                    hasDynOffset = true;
                    break;
                }
            }
            if (hasDynOffset) { // 当View存在动态offset时，无法进行split，因为不知道会用哪些Assemble
                continue;
            }
        }
        fromInfoMap_[rawMagic].emplace_back(output, opAttr->GetFromOffset());
        // 收集outputs的shape
        if (fromShapes_.count(largeTensor) == 0) {
            fromShapes_.insert({largeTensor, {}});
        }
        fromShapes_[largeTensor].insert(output->shape);
    }
}

bool SplitLargeFanoutTensor::IsUbConfirmed(const LogicalTensorPtr& largeTensor)
{
    if (largeTensor == nullptr) {
        return false;
    }
    for (const auto& assembleOp : largeTensor->GetProducers()) {
        if (assembleOp == nullptr || !IsAssembleLike(assembleOp->GetOpcode()) || assembleOp->GetIOperands().empty()) {
            return false;
        }
        auto inputTensor = assembleOp->GetIOperands().front();
        if (inputTensor == nullptr || inputTensor->GetProducers().empty()) {
            return false;
        }
        for (const auto& upstreamProducer : inputTensor->GetProducers()) {
            if (upstreamProducer == nullptr) {
                return false;
            }
            if (!IsOperandUbConfirmed(*upstreamProducer, inputTensor, true)) {
                return false;
            }
        }
    }
    for (const auto& consumer : largeTensor->GetConsumers()) {
        if (consumer == nullptr || !IsViewLike(consumer->GetOpcode())) {
            continue;
        }
        if (consumer->GetOOperands().empty()) {
            return false;
        }
        auto outputTensor = consumer->GetOOperands().front();
        if (outputTensor == nullptr || outputTensor->GetConsumers().empty()) {
            return false;
        }
        for (const auto& downstreamConsumer : outputTensor->GetConsumers()) {
            if (downstreamConsumer == nullptr) {
                return false;
            }
            if (!IsOperandUbConfirmed(*downstreamConsumer, outputTensor, false)) {
                return false;
            }
        }
    }
    return true;
}

bool SplitLargeFanoutTensor::IsOperandUbConfirmed(const Operation& op, const LogicalTensorPtr& tensor, bool isOutput)
{
    const auto& operands = isOutput ? op.GetOOperands() : op.GetIOperands();
    const auto& memoryTypes = isOutput ? OpcodeManager::Inst().GetOutputsMemType(op.GetOpcode()) :
                                         OpcodeManager::Inst().GetInputsMemType(op.GetOpcode());
    bool found = false;
    for (size_t index = 0; index < operands.size(); ++index) {
        if (operands[index] != tensor) {
            continue;
        }
        found = true;
        // Memory type definitions are positional: check the type of the operand connected to this tensor.
        if (index >= memoryTypes.size() || memoryTypes[index] != MemoryType::MEM_UB) {
            return false;
        }
    }
    return found;
}

// Mixed-consumer splitting is allowed only when the connected producer/consumer paths stay in UB,
// so the split can reuse the local-buffer data path without introducing additional data movement.
bool SplitLargeFanoutTensor::RegisterMixedConsumerTensorIfNeeded(const LogicalTensorPtr& logicalTensor,
                                                                 bool allConsumersView)
{
    if (allConsumersView) {
        return true;
    }
    if (!IsUbConfirmed(logicalTensor)) {
        return false;
    }
    mixedConsumerTensors_.insert(logicalTensor->tensor->rawmagic);
    return true;
}

static std::unordered_set<int> FindAliasedStorage(OperationsViewer& operations)
{
    std::unordered_map<int, int> rawByMemory;
    std::unordered_set<int> aliasedMemory;
    auto recordStorage = [&](const LogicalTensorPtr& tensor) {
        if (tensor == nullptr || tensor->tensor->memoryId < 0) {
            return;
        }
        auto [it, inserted] = rawByMemory.emplace(tensor->tensor->memoryId, tensor->GetRawMagic());
        if (!inserted && it->second != tensor->GetRawMagic()) {
            aliasedMemory.insert(it->first);
        }
    };
    for (const auto& op : operations) {
        for (const auto& tensor : op.GetIOperands()) {
            recordStorage(tensor);
        }
        for (const auto& tensor : op.GetOOperands()) {
            recordStorage(tensor);
        }
    }
    return aliasedMemory;
}

static bool HasAssembleToViewEdges(const LogicalTensorPtr& logicalTensor, bool& allConsumersView)
{
    bool allProducersAssemble = std::all_of(
        logicalTensor->GetProducers().begin(), logicalTensor->GetProducers().end(),
        [](Operation* producer) { return producer != nullptr && IsAssembleLike(producer->GetOpcode()); });
    bool hasAnyViewConsumer = false;
    allConsumersView = true;
    for (const auto& consumer : logicalTensor->GetConsumers()) {
        if (consumer == nullptr) {
            continue;
        }
        if (IsViewLike(consumer->GetOpcode())) {
            hasAnyViewConsumer = true;
        } else {
            allConsumersView = false;
        }
    }
    return allProducersAssemble && hasAnyViewConsumer;
}

void SplitLargeFanoutTensor::CollectSplittableTensor(const LogicalTensorPtr& logicalTensor,
                                                     std::unordered_set<int>& visited,
                                                     const std::unordered_set<int>& aliasedMemory,
                                                     const std::unordered_set<int64_t>& multiLogicalTensorRawMagics)
{
    if (logicalTensor == nullptr || !visited.emplace(logicalTensor->GetMagic()).second ||
        logicalTensor->GetProducers().empty() || logicalTensor->GetConsumers().empty()) {
        return;
    }
    // Splitting one raw tensor independently would disconnect accesses through its storage aliases.
    if (aliasedMemory.count(logicalTensor->tensor->memoryId) != 0) {
        return;
    }
    bool allConsumersView = true;
    if (!HasAssembleToViewEdges(logicalTensor, allConsumersView)) {
        return;
    }
    // 6维及以上大tensor不支持copyout，拆分后必然产生多个copyout，跳过拆分
    if (logicalTensor->GetShape().size() > MAX_SPLIT_LARGE_FANOUT_TENSOR_DIM) {
        APASS_LOG_INFO_F(Elements::Tensor,
                         "Skip SplitLargeTensor for magic[%d] since dim[%zu] exceeds the max copyout "
                         "supported dim[%zu].",
                         logicalTensor->GetMagic(), logicalTensor->GetShape().size(),
                         MAX_SPLIT_LARGE_FANOUT_TENSOR_DIM);
        return;
    }
    // Splitting one version can hide earlier writes from another. Group splitting needs
    // coordinated storage and offset remapping while preserving token dependencies.
    if (multiLogicalTensorRawMagics.count(logicalTensor->GetRawMagic()) > 0) {
        APASS_LOG_DEBUG_F(Elements::Tensor,
                          "Skip splitting large tensor[%d] because raw tensor[%d] has multiple logical tensors.",
                          logicalTensor->GetMagic(), logicalTensor->GetRawMagic());
        return;
    }
    if (!RegisterMixedConsumerTensorIfNeeded(logicalTensor, allConsumersView)) {
        return;
    }
    largeTensors_.push_back(logicalTensor);
    CollectLargeTensorToInfo(logicalTensor);
    CollectLargeTensorFromInfo(logicalTensor);
    APASS_LOG_DEBUG_F(Elements::Tensor, "Large tensor magic is %d.", logicalTensor->GetMagic());
}

// 遍历所有的tensor, 对前序为Assemble后序为View的大Tensor进行拆分
void SplitLargeFanoutTensor::CollectLargeTensor(Function& function)
{
    APASS_LOG_INFO_F(Elements::Function, "---> CollectLargeTensor.");
    std::unordered_set<int> visited;
    const auto multiLogicalTensorRawMagics = GraphUtils::GetRawMagicsWithMultipleLogicalTensors(function);
    auto operations = function.Operations(false);
    auto aliasedMemory = FindAliasedStorage(operations);
    visited.reserve(operations.size());
    for (auto& op : operations) {
        if (!IsAssembleLike(op.GetOpcode())) {
            continue;
        }
        for (const auto& logicalTensor : op.GetOOperands()) {
            CollectSplittableTensor(logicalTensor, visited, aliasedMemory, multiLogicalTensorRawMagics);
        }
    }
    for (const auto& largeTensor : largeTensors_) {
        int rawMagic = largeTensor->tensor->rawmagic;
        BuildOverlapSearchIndex(toInfoMap_[rawMagic], toInfoIndexMap_[rawMagic]);
        BuildOverlapSearchIndex(fromInfoMap_[rawMagic], fromInfoIndexMap_[rawMagic]);
    }
}

bool SplitLargeFanoutTensor::IsBeCovered(Function& function, const LogicalTensorPtr& largeTensor,
                                         const std::vector<std::pair<LogicalTensorPtr, Offset>>& toTensorInfos)
{
    (void)function;
    for (const auto& toTensorInfo : toTensorInfos) {
        auto status = CalcOverlapByOffsetShape(toTensorInfo.second, toTensorInfo.first->shape, largeTensor->offset,
                                               largeTensor->shape);
        if (!(status == OverlapStatus::BE_COVERED || status == OverlapStatus::PERFECTLY_MATCH)) {
            return false;
        }
    }
    return true;
}

bool SplitLargeFanoutTensor::HasDuplicateToTile(const std::vector<std::pair<LogicalTensorPtr, Offset>>& toTensorInfos)
{
    std::map<Offset, int> countMap;
    for (const auto& toTensorInfo : toTensorInfos) {
        countMap[toTensorInfo.second]++;
    }
    for (const auto& pair : countMap) {
        if (pair.second > 1) {
            return true;
        }
    }
    return false;
}

bool SplitLargeFanoutTensor::HasDuplicateToTensor(const std::vector<std::pair<LogicalTensorPtr, Offset>>& toTensorInfos)
{
    // Match logical tensor identity, as FindAssembleFamilyProducer looks up its consumers.
    // Distinct logical tensors sharing a raw tensor need not have ambiguous writes.
    // Writes to another output logical tensor are conservatively rejected by the coverage lookup.
    std::map<LogicalTensorPtr, int> countMap;
    for (const auto& toTensorInfo : toTensorInfos) {
        countMap[toTensorInfo.first]++;
    }
    for (const auto& pair : countMap) {
        if (pair.second > 1) {
            return true;
        }
    }
    return false;
}

void insertShapeIfNotDup(std::multiset<Shape, ShapeComparator>& set, const Shape& shape)
{
    auto range = set.equal_range(shape);
    for (auto it = range.first; it != range.second; ++it) {
        if (*it == shape) {
            return;
        }
    }
    set.insert(shape);
}

bool SplitLargeFanoutTensor::HasSplittableAssembleTiles(Function& function, const LogicalTensorPtr& largeTensor)
{
    int rawMagic = largeTensor->tensor->rawmagic;
    // 验证Assemble成LargeTensor的tileTensor们需要包含于LargeTensor
    if (!IsBeCovered(function, largeTensor, toInfoMap_[rawMagic])) {
        return false;
    }
    // 验证Assemble成LargeTensor的tileTensor们(的Offset)需要彼此不同
    if (HasDuplicateToTile(toInfoMap_[rawMagic])) {
        return false;
    }
    // 同一输入tensor被多个assemble写入同一largeTensor时，写入区域存在歧义，无法可靠判定覆盖，
    // 保守放弃拆分以保留原读取连接，避免拆分出无生产者的tensor导致断图
    if (HasDuplicateToTensor(toInfoMap_[rawMagic])) {
        APASS_LOG_INFO_F(Elements::Tensor,
                         "Skip SplitLargeTensor for magic[%d] since some input tensor is assembled into the "
                         "large tensor more than once.",
                         largeTensor->GetMagic());
        return false;
    }
    return true;
}

// 遍历所有的大tensor, 对前后不同的tileShape计算lcmShape, 并尝试拆分
void SplitLargeFanoutTensor::SplitLargeTensor(Function& function)
{
    for (const auto& largeTensor : largeTensors_) {
        std::multiset<Shape, ShapeComparator> lcmShapes;
        if (!HasSplittableAssembleTiles(function, largeTensor)) {
            continue;
        }
        for (const auto& toShape : toShapes_[largeTensor]) {
            for (const auto& fromShape : fromShapes_[largeTensor]) {
                Shape lcmShape(toShape.size(), 0);
                if (CalLcmShape(toShape, fromShape, lcmShape) != SUCCESS) {
                    APASS_LOG_INFO_F(Elements::Tensor, "Calculate LCM shape failed, don't cal LcmShape.");
                    continue;
                }
                // 当lcmTile的某一维度大于largeTensor时，修改为与largeTensor相等
                for (size_t i = 0; i < lcmShape.size(); i++) {
                    lcmShape[i] = std::min(lcmShape[i], largeTensor->GetShape()[i]);
                }
                // 当lcmTile的每个维度都等于largeTensor时, 仍会聚合到同样大小的Tensor
                // 因此只要有多于一个生产者就不做处理，当只有一个生产者时该生产者可能冗余，仍需处理
                if (lcmShape == largeTensor->GetShape() && largeTensor->GetProducers().size() > 1) {
                    APASS_LOG_INFO_F(Elements::Tensor,
                                     "Skip SplitLargeTensor for magic[%d] since shape to assemble (lcmShape) equals "
                                     "the largeTensor's shape and largeTensor has more than one producer assemble.",
                                     largeTensor->GetMagic());
                    continue;
                }
                insertShapeIfNotDup(lcmShapes, lcmShape);
            }
        }
        for (const auto& lcmShape : lcmShapes) {
            // 当lcmTile的shape小于largeTensor时, 开始尝试拆分
            APASS_LOG_DEBUG_F(Elements::Tensor, "Try to split with shape %s, large tensor magic is %d.",
                              CommonUtils::ContainerToStr(lcmShape).c_str(), largeTensor->GetMagic());
            TryToSplitLargeTensor(function, lcmShape, largeTensor);
        }
    }
}

/*
 * Build candidate lcm tile offsets from existing assemble/write and view/read boundaries.
 *
 * For each dimension, this function collects every tile start offset and every internal tile end offset from both
 * the assemble side and the view side. The Cartesian product of these per-dimension boundaries forms the candidate
 * offsets. The candidates are intentionally conservative: ProcessTileSplit() later checks whether each lcm tile
 * actually has matching assemble/view tensors and is fully covered by assemble inputs.
 */
void SplitLargeFanoutTensor::GetOffsets(std::set<Shape, ShapeDimComparator>& tileOffsets, const Shape& lcmShape,
                                        const LogicalTensorPtr& largeTensor)
{
    auto ndim = lcmShape.size();
    std::vector<std::set<int64_t>> boundaryPerDim(ndim); // Tile boundaries collected for each dimension.
    // Collect boundaries from both the assemble side (toInfoMap_) and the view side (fromInfoMap_).
    auto toIt = toInfoMap_.find(largeTensor->tensor->rawmagic);
    if (toIt != toInfoMap_.end()) {
        for (const auto& [tensor, offset] : toIt->second) {
            for (size_t d = 0; d < ndim; ++d) {
                boundaryPerDim[d].insert(offset[d]);
                if (offset[d] + tensor->shape[d] < largeTensor->shape[d]) {
                    boundaryPerDim[d].insert(offset[d] + tensor->shape[d]);
                }
            }
        }
    }
    auto fromIt = fromInfoMap_.find(largeTensor->tensor->rawmagic);
    if (fromIt != fromInfoMap_.end()) {
        for (const auto& [tensor, offset] : fromIt->second) {
            for (size_t d = 0; d < ndim; ++d) {
                boundaryPerDim[d].insert(offset[d]);
                if (offset[d] + tensor->shape[d] < largeTensor->shape[d]) {
                    boundaryPerDim[d].insert(offset[d] + tensor->shape[d]);
                }
            }
        }
    }
    // Generate every multidimensional offset candidate by Cartesian product.
    std::vector<Shape> results;
    results.push_back(Shape(ndim, 0));
    for (size_t d = 0; d < ndim; ++d) {
        std::vector<Shape> expanded;
        for (const auto& partial : results) {
            for (auto boundVal : boundaryPerDim[d]) {
                Shape newOffset = partial;
                newOffset[d] = boundVal;
                expanded.push_back(std::move(newOffset));
            }
        }
        results = std::move(expanded);
    }
    for (auto& offset : results) {
        tileOffsets.insert(std::move(offset));
    }
    if (!tileOffsets.empty()) {
        APASS_LOG_DEBUG_F(Elements::Tensor, "Skip offset processing for large tensor [%d] due to empty offsets.",
                          largeTensor->GetMagic());
    }
}

Shape SplitLargeFanoutTensor::AdjustLcmTileShapeForTailBlock(const Shape& lcmShape, const Shape& tileOffset,
                                                             const LogicalTensorPtr& largeTensor)
{
    auto lcmTileShape = lcmShape;
    for (size_t i = 0; i < lcmShape.size(); i++) {
        if (tileOffset[i] + lcmTileShape[i] > largeTensor->shape[i]) {
            lcmTileShape[i] = largeTensor->shape[i] - tileOffset[i];
        }
    }
    return lcmTileShape;
}

bool SplitLargeFanoutTensor::CheckOverlapCoverage(const LogicalTensorPtr& largeTensor, const LogicalTensors& overlaps,
                                                  const Shape& lcmTileShape)
{
    auto [lcmTileArea, lcmOverflow] = CommonUtils::SafeMultiplyShape(lcmTileShape);
    if (lcmOverflow || lcmTileArea == -1) {
        return false;
    }
    int64_t overlapTotalArea = 0;
    for (const auto& overlap : overlaps) {
        auto [area, overflow] = CommonUtils::SafeMultiplyShape(overlap->shape);
        if (overflow || area == -1 || overlapTotalArea > INT64_MAX - area) {
            return false;
        }
        overlapTotalArea += area;
    }
    if (overlapTotalArea != lcmTileArea) {
        return false;
    }
    // Collected writes are contained in the tile. Equal total volume proves full
    // coverage only if the writes are disjoint; overlapping writes can hide holes.
    std::vector<Offset> offsets;
    for (const auto& overlap : overlaps) {
        auto assembleOp = FindAssembleFamilyProducer(overlap, largeTensor);
        auto attr = assembleOp == nullptr ? nullptr :
                                            dynamic_cast<AssembleOpAttribute*>(assembleOp->GetOpAttribute().get());
        if (attr == nullptr) {
            APASS_LOG_DEBUG_F(Elements::Tensor,
                              "Skip overlap coverage check for large tensor[%d], overlap[%d]: "
                              "assemble op[%d] has no AssembleOpAttribute or was not found.",
                              largeTensor->GetMagic(), overlap->GetMagic(),
                              assembleOp == nullptr ? -1 : assembleOp->GetOpMagic());
            return false;
        }
        const auto& offset = attr->GetToOffset();
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (CalcOverlapByOffsetShape(offset, overlap->shape, offsets[i], overlaps[i]->shape) !=
                OverlapStatus::NO_OVER_LAP) {
                return false;
            }
        }
        offsets.push_back(offset);
    }
    return true;
}

void SplitLargeFanoutTensor::ProcessTileSplit(Function& function, const LogicalTensorPtr& largeTensor,
                                              const Shape& lcmTileShape, const Shape& tileOffset,
                                              const OverlapSearchIndex& toIndex, const OverlapSearchIndex& fromIndex,
                                              LogicalTensors& overlaps, LogicalTensors& dualOverlaps)
{
    if (!CollectOverlaps(largeTensor, lcmTileShape, tileOffset, toIndex, fromIndex, overlaps, dualOverlaps)) {
        return;
    }
    if (overlaps.size() == 0 || dualOverlaps.size() == 0) {
        APASS_LOG_DEBUG_F(Elements::Tensor,
                          "Split large tensor miss, this lcmTile does NOT have both overlaps([%zu]) "
                          "and dualOverlaps([%zu]) simultaneously.",
                          overlaps.size(), dualOverlaps.size());
        return;
    }
    if (!CheckOverlapCoverage(largeTensor, overlaps, lcmTileShape)) {
        APASS_LOG_DEBUG_F(
            Elements::Tensor,
            "Split large tensor miss, this lcmTile(shape %s, offset %s) of largeTensor %d is not filled up by all "
            "collected overlaps.",
            CommonUtils::ContainerToStr(lcmTileShape).c_str(), CommonUtils::ContainerToStr(tileOffset).c_str(),
            largeTensor->GetMagic());
        return;
    }
    APASS_LOG_DEBUG_F(
        Elements::Tensor,
        "Split large tensor hit, this lcmTile(shape %s, offset %s) has [%zu] overlaps and [%zu] dualOverlaps.",
        CommonUtils::ContainerToStr(lcmTileShape).c_str(), CommonUtils::ContainerToStr(tileOffset).c_str(),
        overlaps.size(), dualOverlaps.size());
    // 对于是否有[多个tensor聚合到一个Tensor]的情况进行不同处理
    bool isMixedConsumer = mixedConsumerTensors_.count(largeTensor->tensor->rawmagic) > 0;
    if (overlaps.size() == 1) {
        CreateOpFor1toM(function, largeTensor, lcmTileShape, tileOffset, overlaps, dualOverlaps);
    } else if (!isMixedConsumer) {
        FilterOverlaps(function, largeTensor, overlaps, dualOverlaps);
        if (overlaps.empty()) {
            return;
        }
        CreateOpForMtoM(function, largeTensor, lcmTileShape, tileOffset, overlaps, dualOverlaps);
    }
}

void SplitLargeFanoutTensor::TryToSplitLargeTensor(Function& function, const Shape& lcmShape,
                                                   const LogicalTensorPtr& largeTensor)
{
    std::set<Shape, ShapeDimComparator> tileOffsets;
    GetOffsets(tileOffsets, lcmShape, largeTensor);
    int rawMagic = largeTensor->tensor->rawmagic;
    const auto& toIndex = toInfoIndexMap_[rawMagic];
    const auto& fromIndex = fromInfoIndexMap_[rawMagic];
    for (const auto& tileOffset : tileOffsets) {
        auto lcmTileShape = AdjustLcmTileShapeForTailBlock(lcmShape, tileOffset, largeTensor);
        LogicalTensors overlaps;
        LogicalTensors dualOverlaps;
        ProcessTileSplit(function, largeTensor, lcmTileShape, tileOffset, toIndex, fromIndex, overlaps, dualOverlaps);
    }
}

void SplitLargeFanoutTensor::RemoveOps(Function& function, std::vector<Operation*>& opList) const
{
    for (const auto& op : opList) {
        function.UpdateOperandBeforeRemoveOp(*op, false);
    }
    for (const auto op : opList) {
        APASS_LOG_DEBUG_F(Elements::Operation, "Remove %s[%d].", op->GetOpcodeStr().c_str(), op->GetOpMagic());
        if (!op->IsDeleted()) {
            op->SetAsDeleted();
        }
    }
    // The function has no operationGroups_ at pass stage, so LIGHTWEIGHT sort is topologically
    // equivalent to GENERAL, and is faster by caching tensor deps to avoid repeated producer scans.
    function.EraseOperations(true, false);
    function.SortOperations(SortOperationsMode::LIGHTWEIGHT);
}

void SplitLargeFanoutTensor::UpdateForRedundantAssemble(Operation& op)
{
    auto output = op.oOperand.front();
    auto input = op.iOperand.front();
    auto consumersBackup = output->GetConsumers();
    for (const auto& childOp : consumersBackup) {
        childOp->ReplaceInput(input, output);
        if (IsViewLike(childOp->GetOpcode())) {
            auto tensorOffset = input->GetTensorOffset();
            auto viewOpAttribute = dynamic_cast<ViewOpAttribute*>(childOp->GetOpAttribute().get());
            if (viewOpAttribute == nullptr) {
                APASS_LOG_WARN_F(Elements::Operation, "%s[%d] has no valid view-family attribute, skip offset update.",
                                 childOp->GetOpcodeStr().c_str(), childOp->GetOpMagic());
                continue;
            }
            auto viewOffset = viewOpAttribute->GetFromTensorOffset();
            auto newStaticOffset = TensorOffset::Add(viewOffset.offset_, tensorOffset.offset_);
            auto newDynOffset = TensorOffset::Add(viewOffset.dynOffset_, tensorOffset.dynOffset_);
            viewOpAttribute->SetFromOffset(newStaticOffset, newDynOffset);
            APASS_LOG_DEBUG_F(Elements::Tensor, "Update offset for %s with opmagic %d.",
                              childOp->GetOpcodeStr().c_str(), childOp->GetOpMagic());
        }
    }
}

void SplitLargeFanoutTensor::CollectRedundantAssemble(Operation& op, const LogicalTensorPtr& input,
                                                      const LogicalTensorPtr& output,
                                                      std::vector<Operation*>& redundantCopyOuts)
{
    if (op.GetOpcode() != Opcode::OP_ASSEMBLE) {
        return;
    }
    if (output->GetProducers().size() != 1 || output->GetConsumers().size() != 1) {
        return;
    }
    auto consumerOp = *(output->GetConsumers().begin());
    // Assemble输入和输出的raw tensor大小不相等，意味着要做拷贝
    bool requireCopy = (input->tensor->GetRawShapeSize() != output->tensor->GetRawShapeSize());
    if (consumerOp != nullptr && consumerOp->GetOpcode() == Opcode::OP_VIEW && !requireCopy) {
        /*
        Before: input --> Assmeble --> output --> View
        After:  input --> View
        因为input和output的raw shape相同，所以View上的offset不需要修改
        */
        redundantCopyOuts.push_back(&op);
        return;
    }
    if (input->shape == output->shape && input->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR &&
        output->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR) {
        /* 因为input和output raw shape size不同，但shape相同，因此删除前需要重新计算View的offset */
        UpdateForRedundantAssemble(op);
        redundantCopyOuts.push_back(&op);
    }
}

void SplitLargeFanoutTensor::EraseRedundantAssembleOp(Function& function)
{
    APASS_LOG_INFO_F(Elements::Operation, "---> Remove redundant Assemble op.");
    // Splitting rewrites token-bearing operations; rebuild the cache before testing token liveness.
    function.RefreshVarDependency();
    std::vector<Operation*> redundantCopyOuts;
    std::unordered_set<int> outCastMagics;
    for (const auto& outCast : function.GetOutcast()) {
        outCastMagics.insert(outCast->GetRawMagic());
    }
    for (auto& op : function.Operations(false)) {
        if (!IsAssembleLike(op.GetOpcode())) {
            continue;
        }
        auto output = op.oOperand.front();
        auto input = op.iOperand.front();
        if ((input == nullptr) || (output == nullptr)) {
            APASS_LOG_ERROR_F(Elements::Operation,
                              "%s[%d] has nullptr input/output; "
                              "Please ensure input and output are valid. %s",
                              op.GetOpcodeStr().c_str(), op.GetOpMagic(), GetFormatBacktrace(op).c_str());
            continue;
        }
        // Alias writes can have token-only consumers reading the same storage through another raw tensor.
        if (outCastMagics.count(output->GetRawMagic()) == 0 && output->GetConsumers().empty() &&
            op.ConsumerOpsByToken().empty()) {
            /* input --> Assemble/Contract --> output(非OCAST, 且没有consumer) */
            redundantCopyOuts.push_back(&op);
        }
        CollectRedundantAssemble(op, input, output, redundantCopyOuts);
    }
    if (!redundantCopyOuts.empty()) {
        RemoveOps(function, redundantCopyOuts);
    }
}

void SplitLargeFanoutTensor::UpdateForRedundantView(Operation& op, Operation& consumer)
{
    auto viewAttr = dynamic_cast<ViewOpAttribute*>(op.GetOpAttribute().get());
    auto newOffset = viewAttr->GetFromOffset();
    auto nextViewAttr = dynamic_cast<ViewOpAttribute*>(consumer.GetOpAttribute().get());
    // Preserve consumer's explicit toDynValidShape: it may encode tighter constraints
    // (e.g. Min(cur_seq, remaining)) not recoverable from parent view's toDynValidShape alone.
    const auto consumerToDynValidShape = nextViewAttr->GetToDynValidShape();
    auto nextViewOffset = nextViewAttr->GetFromOffset();
    auto nextViewDynOffset = nextViewAttr->GetFromDynOffset();
    auto newDynOffset = viewAttr->GetFromDynOffset();
    auto ret = TensorOffset::Add(newOffset, newDynOffset, nextViewOffset, nextViewDynOffset);
    if (!ret.first.empty()) {
        newOffset = ret.first;
        newDynOffset = ret.second;
    }
    nextViewAttr->SetFromOffset(newOffset, newDynOffset);
    if (consumerToDynValidShape.empty()) {
        auto viewDynShape = GetViewValidShape(viewAttr->GetToDynValidShape(), nextViewOffset, nextViewDynOffset,
                                              consumer.oOperand.front()->GetShape());
        nextViewAttr->SetToDynValidShape(viewDynShape);
    }
    if (newDynOffset.size() == 0) {
        return;
    }
    auto consumerOOperand = consumer.oOperand.front();
    std::vector<SymbolicScalar> dynValidShape;
    if (!nextViewAttr->GetToDynValidShape().empty()) {
        dynValidShape = nextViewAttr->GetToDynValidShape();
    } else if (!consumerOOperand->GetDynValidShape().empty()) {
        dynValidShape = consumerOOperand->GetDynValidShape();
    } else {
        dynValidShape = CommonUtils::CreateConstIntVector(consumerOOperand->GetShape());
    }
    if (nextViewAttr->GetToDynValidShape().empty()) {
        nextViewAttr->SetToDynValidShape(dynValidShape);
    }
    if (consumerOOperand->GetDynValidShape().empty()) {
        consumerOOperand->UpdateDynValidShape(dynValidShape);
    }
}

/*
before:
tensor -> View1 -> tensor1 -> View2 -> tesnor2

after:
tensor -> View2_new -> tensor2
*/
static bool CanBypassViewConsumer(const Operation* opNext, bool isViewToL1)
{
    if (opNext == nullptr || !IsViewLike(opNext->GetOpcode())) {
        return false;
    }
    auto viewOpAttribute = dynamic_cast<ViewOpAttribute*>(opNext->GetOpAttribute().get());
    bool isL1MultiLoad = (viewOpAttribute->GetTo() == MemoryType::MEM_L1);
    // 大包搬运场景下前端插入的view输入和输出shape相同
    auto inTensor = opNext->GetIOperands().front();
    auto outTensor = opNext->GetOOperands().front();
    isL1MultiLoad &= (inTensor->GetShape() == outTensor->GetShape());
    if (isViewToL1 || isL1MultiLoad) {
        return false;
    }
    return true;
}

void SplitLargeFanoutTensor::EraseRedundantViewOp(Function& function)
{
    APASS_LOG_INFO_F(Elements::Operation, "---> Remove redundant View op.");
    std::vector<Operation*> redundantView;
    for (auto& op : function.Operations(false)) {
        if (!IsViewLike(op.GetOpcode())) {
            continue;
        }
        /*
        case1. split_large_fanout_tensor 在AssignmemType 之前，view op GetOpAttribute()->GetTo() ==
        MemoryType::MEM_L1的view op一定是tile op展开时插入的，不能删； case2. 框架在tile
        展开插入的view之前还插入了一个view，目前不删除，后续优化可以考虑删除。
        */
        bool isViewToL1 = dynamic_cast<ViewOpAttribute*>(op.GetOpAttribute().get())->GetTo() == MemoryType::MEM_L1;
        auto viewAttr = dynamic_cast<ViewOpAttribute*>(op.GetOpAttribute().get());
        auto consumers = op.oOperand.front()->GetConsumers();
        if (consumers.empty()) {
            continue;
        }
        bool allChildrenView = std::all_of(consumers.begin(), consumers.end(), [=](const Operation* opNext) {
            return CanBypassViewConsumer(opNext, isViewToL1);
        });
        if (allChildrenView) {
            GraphUtils::UpdateViewAttr(function, op);
            for (auto& consumer : consumers) {
                UpdateForRedundantView(op, *consumer);
            }
            auto input = op.GetIOperands().front();
            auto output = op.GetOOperands().front();
            APASS_LOG_DEBUG_F(Elements::Operation,
                              "Found redundant view and remove it, "
                              "opmagic: %d, to: %s. Input mem: %s, Output mem: %s.",
                              op.GetOpMagic(), BriefMemoryTypeToString(viewAttr->GetTo()).c_str(),
                              BriefMemoryTypeToString(input->GetMemoryTypeOriginal()).c_str(),
                              BriefMemoryTypeToString(output->GetMemoryTypeOriginal()).c_str());
            redundantView.push_back(&op);
        }
    }
    if (!redundantView.empty()) {
        RemoveOps(function, redundantView);
    }
}

void SplitLargeFanoutTensor::SetEnableMoreSplit(bool enableMoreSplit) { enableMoreSplit_ = enableMoreSplit; }

} // namespace npu::tile_fwk
