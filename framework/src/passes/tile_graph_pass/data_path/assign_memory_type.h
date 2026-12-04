/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file assign_memory_type.h
 * \brief
 */

#ifndef TILE_FWK_ASSIGN_MEMORY_TYPE_H
#define TILE_FWK_ASSIGN_MEMORY_TYPE_H

#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>
#include "passes/pass_interface/pass.h"
#include "interface/operation/opcode.h"
#include "passes/tile_graph_pass/data_path/convert_op_inserter.h"
#include "passes/pass_utils/graph_utils.h"
#include "tilefwk/platform.h"
#include "tilefwk/data_type.h"
#include "passes/pass_check/assign_memory_type_checker.h"
#include "passes/pass_utils/infer_shape_utils.h"

namespace npu::tile_fwk {
class AssignMemoryType : public Pass {
public:
    AssignMemoryType() : Pass("AssignMemoryType") {}

private:
    Status PreCheck(Function& function) override;
    Status PostCheck(Function& function) override;
    Status RunOnFunction(Function& function) override;
    void Init(Function& function);
    Status InsertConvertOpsAndInferShape(Function& function);

    Status AssignConfirmedMemoryTypes(Function& function);

    Status AssignDynamicShapeOutputMemoryType(Operation& operation);

    Status AssignMatmulInputRequirements(Operation& operation);

    Status AssignViewAttrMemoryType(Operation& operation);

    Status AssignSliceInputRequirement(Operation& operation);

    Status AssignAssembleAttrMemoryType(Operation& operation);

    Status InferUncertainMemoryTypes(Function& function);

    Status InferViewMemoryType(Operation& operation);

    Status InferSliceMemoryType(Operation& operation);

    Status InferContractMemoryType(Operation& operation);

    MemoryType InferOriginalFromOutputRequirements(const LogicalTensorPtr& tensor) const;

    MemoryType InferOriginalFromOutputRequirements(const LogicalTensorPtr& tensor,
                                                   std::unordered_set<const LogicalTensor*>& visitedTensors) const;

    MemoryType InferRequirementFromInputOriginals(const LogicalTensorPtr& tensor) const;

    MemoryType InferRequirementFromInputOriginals(const LogicalTensorPtr& tensor,
                                                  std::unordered_set<const LogicalTensor*>& visitedTensors) const;

    bool CanUseDirectViewPath(Operation& operation, MemoryType from, MemoryType to);

    bool TryHandleSpecialDirectMemoryPath(Operation& operation, MemoryType from, MemoryType to, bool& directPath);
    void SetA5UbToL1DirectPath(Operation& operation, const LogicalTensorPtr& input, MemoryType from, MemoryType to,
                               bool& directPath);

    bool HasParallelDifferentConsumerRequirement(const LogicalTensorPtr& tensor, MemoryType targetType) const;

    bool HasParallelDifferentConsumerRequirementStandard(const LogicalTensorPtr& tensor, MemoryType targetType) const;

    bool HasParallelDifferentConsumerRequirementLegacy(const LogicalTensorPtr& tensor, MemoryType targetType) const;

    bool HasDifferentConsumerRequirement(const LogicalTensorPtr& tensor, MemoryType targetType) const;

    Status InferAssembleMemoryType(Operation& operation, std::unordered_set<LogicalTensorPtr>& inferredAssembleOutputs);

    void PropagateMemoryTypeToRawTensorSiblings(const LogicalTensorPtr& output,
                                                std::unordered_set<LogicalTensorPtr>& inferredAssembleOutputs);

    Status ResolveInconsistentRawTensorMemoryTypes(Function& function);
    void ResolveRawTensorSiblingMemoryTypes(int64_t rawMagic);

    Status ResolveWritableReshapeMemoryTypes(Function& function);
    Status InferWritableReshapeStorageType(const TensorSet& tensors, const TensorSet& interfaceTensors,
                                           MemoryType& storageType);
    void ApplyWritableReshapeStorageType(
        const TensorSet& tensors, MemoryType storageType, const std::vector<Operation*>& reshapes,
        const std::unordered_map<int, std::vector<size_t>>& reshapeIndicesByInputMagic);

    Status InferAssembleMemoryType(Operation& operation);

    MemoryType InferParallelAssembleInputRequirement(const LogicalTensorPtr& output) const;

    Status SetParallelAssembleInputRequirements(const LogicalTensorPtr& output, MemoryType memoryType,
                                                const std::string& reason);

    bool CanUseDirectAssemblePath(Operation& operation, MemoryType from, MemoryType to);

    Status IsAssembleToOffsetAligned(Operation& operation, const LogicalTensorPtr& output, bool& aligned);
    Status IsPaddedAssembleOffsetAligned(const Shape& rawShape, const Offset& toOffset, int64_t tensorBytes,
                                         int64_t alignmentBytes, size_t padIdx, bool& padAligned);

    Status InferReshapeMemoryType(Operation& operation);

    Status InferReshapeL0C2UBAndUB2L1PatternLiteNPU(Operation& op);
    bool TryUpgradeCubeToVecReshape(Operation& op, const LogicalTensorPtr& input, const LogicalTensorPtr& output);

    MemoryType InferCubeToVecSourceType(Operation& op);
    bool CheckCubeReshapeProducers(const std::set<Operation*, LogicalTensor::CompareOp>& producers,
                                   bool& allMacroInstrCube) const;

    void ApplyReshapeCubeToVecUpgrade(Operation& op, const LogicalTensorPtr& output,
                                      const std::set<Operation*, LogicalTensor::CompareOp>& producers,
                                      const std::set<Operation*, LogicalTensor::CompareOp>& consumers,
                                      MemoryType cubeOutputType);

    void ApplyReshapeVecToCubeUpgrade(Operation& op, const std::set<Operation*, LogicalTensor::CompareOp>& producers,
                                      const std::set<Operation*, LogicalTensor::CompareOp>& consumers);
    void SetVecToCubeReshapeConsumersToL1(const std::set<Operation*, LogicalTensor::CompareOp>& consumers);

    bool IsReshapeVecToCubeUB2L1Pattern(Operation& op);

    bool IsReshapeVecToCubeUB2L1ProducerPattern(const std::set<Operation*, LogicalTensor::CompareOp>& producers);

    bool IsReshapeVecToCubeUB2L1ConsumerPattern(const std::set<Operation*, LogicalTensor::CompareOp>& consumers);

    bool IsReshapeVecToCubeUB2L1MacroConsumerPattern(const std::set<Operation*, LogicalTensor::CompareOp>& consumers);

    bool AreAllMoveOpsInputOutputShapeIdentical(const std::set<Operation*, LogicalTensor::CompareOp>& moveOps);

    Status InferViewTypeMemoryType(Operation& operation);

    Status TryInferViewTypeFromProducerMoveIn(Operation& operation, const LogicalTensorPtr& input,
                                              const LogicalTensorPtr& output, MemoryType targetType, bool& handled);

    Status CanKeepContractProducersInUb(const LogicalTensorPtr& tensor, bool& canKeep);

    Status IsSliceFromOffsetAligned(Operation& sliceOp, const LogicalTensorPtr& input, bool& aligned);

    Status CanKeepSliceConsumersInUb(const LogicalTensorPtr& tensor, bool& canKeep);

    Status HasNonZeroSliceFromOffset(const LogicalTensorPtr& tensor, bool& hasNonZero);

    Status ShouldSkipDirectPathUpgradeForBothSideOffsets(Operation& op, MemoryType sourceType, MemoryType targetType,
                                                         const std::string& reason, bool& skip);
    Status ShouldSkipSliceUpgradeForOffsets(Operation& op, MemoryType sourceType, MemoryType targetType,
                                            const std::string& reason, bool& skip);
    Status ShouldSkipContractUpgradeForOffsets(Operation& op, MemoryType sourceType, MemoryType targetType,
                                               const std::string& reason, bool& skip);

    Status HasDirectAssembleConsumerDownstream(const LogicalTensorPtr& tensor, bool& hasDirect);

    Status HasNonZeroViewFromOffsetUpstream(const LogicalTensorPtr& tensor, bool& hasNonZero);

    Status KeepSplitReshapeUb(Operation& operation, const LogicalTensorPtr& input, const LogicalTensorPtr& output,
                              bool& kept);
    Status InferParallelSplitReshapeSlices(Operation& operation, const LogicalTensorPtr& input, bool& compatible);
    Status TrySetSplitReshapeUb(Operation& operation, const LogicalTensorPtr& input, const LogicalTensorPtr& output,
                                bool allProducersContract, bool allConsumersSlice, bool& kept);

    Status ApplyOversizedLocalBufferFallback(Function& function);

    Status ApplyOversizedLocalBufferFallback(Operation& operation);

    Status ApplyOversizedLocalBufferFallbackStandard(Operation& operation);
    Status ApplyOversizedContractInputFallback(Operation& operation, const LogicalTensorPtr& input);

    Status ApplyOversizedLocalBufferFallbackLegacy(Operation& operation);

    Status DowngradeOversizedMoveInInputRequirement(Operation& operation);

    Status ApplyPlatformPathUpgradeRules(Function& function);

    Status ResolveMemoryUnknowns(Function& function);

    bool ShouldResolveExplicitUnknownRequirementToDdr(const Function& function, const LogicalTensorPtr& tensor) const;

    Status SyncViewAssembleMemoryAttrs(Function& function);

    Status FixViewAssembleSemanticMismatch(Function& function);

    Status SyncViewMemoryAttr(Operation& operation);

    Status SyncAssembleMemoryAttr(Operation& operation);

    Status MarkSimtOps(Function& function);

    Status NormalizeViewAssembleOpcodes(Function& function);

    Status ResolveUnalignedUbMoves(Function& function);

    Status ProcessL0C2L1SmallToLarge(const std::vector<Operation*>& slices);
    Status ProcessL0C2L1LargeToSmall(const std::vector<Operation*>& contracts);
    bool CheckConsumerMoveInShapeMultiple(const LogicalTensorPtr& output, const LogicalTensorPtr& input);
    bool AreAllSliceConsumerShapesPreserved(const LogicalTensorPtr& tensor) const;
    bool IsUbOffsetPathEdge(const LogicalTensorPtr& input, const Operation& consumer) const;
    const Operation* FindL0C2UBAssembleWithSourceOffset(const Operation& slice) const;
    bool ShouldSkipEqualShapeL0C2UB(const Operation& contract, const std::string& reason) const;
    Status ProcessL0C2UBEqualShape(const std::vector<Operation*>& contracts);
    Status ProcessL0C2UBSmallToLarge(const std::vector<Operation*>& slices);
    Status ProcessL0C2UBLargeToSmall(const std::vector<Operation*>& contracts);
    Status TryUpgradeL0C2UBContractSlice(Operation& contract, const std::string& reason);
    Status ProcessL12UBSmallToLarge(const std::vector<Operation*>& slices);
    Status ProcessL12UBLargeToSmall(const std::vector<Operation*>& contracts);
    Status ProcessUB2UBContractSlice(const std::vector<Operation*>& contracts);
    Status ProcessUB2L1SmallToLarge(const std::vector<Operation*>& slices);
    Status ProcessUB2L1LargeToSmall(const std::vector<Operation*>& contracts);
    Status ProcessL1DdrL1(const std::vector<Operation*>& contracts);
    bool AreAllContractInputsFromL1(const LogicalTensorPtr& middle) const;
    Status ProcessDdrMultiReshape(const std::vector<Operation*>& contracts);
    struct DdrReshapeBranches {
        std::vector<Operation*> branchViews;
        std::vector<Operation*> branchReshapes;
        std::vector<Operation*> branchSlices;
        std::vector<Operation*> directSlices;
    };
    bool CollectDdrReshapeViewBranch(Operation& branch, const LogicalTensorPtr& input,
                                     DdrReshapeBranches& branches) const;
    bool CollectDdrReshapeBranches(const LogicalTensorPtr& input, DdrReshapeBranches& branches) const;
    Status ApplyDdrMultiReshapeUpgrade(Operation& contract, Operation& firstReshape,
                                       const DdrReshapeBranches& branches);
    bool ShouldSkipUB2L1SmallToLarge(const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand) const;
    Status TryUpgradeSliceContractPath(Operation& sliceOp, MemoryType sourceType, MemoryType targetType,
                                       const std::string& reason, bool requireMatrixShape, bool checkUbTileShape,
                                       bool checkUb2L1Constraints);
    struct SliceContractPath {
        Operation& sliceOp;
        const LogicalTensorPtr& middle;
        const LogicalTensorPtr& target;
        MemoryType sourceType;
        MemoryType targetType;
        const std::string& reason;
        bool requireMatrixShape;
        bool checkUbTileShape;
        bool checkUb2L1Constraints;
    };
    bool CheckSliceContractMiddle(const SliceContractPath& path);
    bool CheckSliceContractProducer(const SliceContractPath& path, Operation& producer, const LogicalTensorPtr& input,
                                    bool isLiteNpu);
    bool CheckSliceContractConsumers(const SliceContractPath& path);
    bool CheckSliceContractInputCompatibility(const SliceContractPath& path, const LogicalTensorPtr& input);
    Status TryUpgradeSingleContractSlicePath(Operation& contractOp, MemoryType sourceType, MemoryType targetType,
                                             const std::string& reason, bool requireMatrixShape, bool checkUbTileShape,
                                             bool checkUb2L1Constraints);
    struct ContractSlicePath {
        Operation& contract;
        LogicalTensorPtr input;
        LogicalTensorPtr middle;
        MemoryType sourceType;
        MemoryType targetType;
        const std::string& reason;
        bool requireMatrixShape;
        bool checkUbTileShape;
        bool checkUb2L1Constraints;
        bool isConvConsumer = false;
        bool isConvProducer = false;
    };
    bool CheckContractSliceTopology(const ContractSlicePath& path) const;
    bool CheckContractSliceStorage(ContractSlicePath& path, bool isLiteNpu) const;
    bool CheckContractSliceProducers(const ContractSlicePath& path, bool isLiteNpu);
    bool IsContractSliceSourceDtypeSupported(const LogicalTensorPtr& input, MemoryType sourceType,
                                             MemoryType targetType, bool isLiteNpu) const;
    bool CollectCompatibleContractSlices(const ContractSlicePath& path, std::vector<Operation*>& compatibleSlices);
    bool CheckContractSliceUB2L1(const ContractSlicePath& path, const Operation& slice) const;
    Status TryPartialContractSliceUpgrade(const ContractSlicePath& path,
                                          const std::vector<Operation*>& compatibleSlices);
    bool CanUseMiddleTensorForUpgrade(const LogicalTensorPtr& middle, MemoryType targetType) const;
    bool IsOutCastTensor(const LogicalTensorPtr& tensor) const;
    bool HasOnlyContractProducers(const LogicalTensorPtr& tensor) const;
    bool HasOnlySliceConsumers(const LogicalTensorPtr& tensor) const;
    bool IsSliceOutputTarget(const Operation& sliceOp, MemoryType targetType) const;
    Status EnsureSliceOutputTarget(Operation& sliceOp, MemoryType targetType, const std::string& reason);
    Status ApplySliceContractUpgrade(Operation& sliceOp, MemoryType sourceType, MemoryType targetType,
                                     const std::string& reason);
    Status ApplySingleContractSliceUpgrade(Operation& contractOp, MemoryType sourceType, MemoryType targetType,
                                           const std::string& reason);
    bool CanUseL0C2L1UpgradePath(Operation& operation);
    size_t CalcNZTensorSize(const LogicalTensorPtr& tensor, bool isConv) const;
    size_t CalcNzStorageSize(const LogicalTensorPtr& tensor, bool isConv) const;
    size_t CalcNzAlignedSize(const LogicalTensorPtr& tensor, bool isConv) const;
    Status CalcLineOffset(const Shape& shape, const Offset& offset, int64_t& lineOffset) const;

    bool HasNonZeroOffsetElement(const Offset& offset) const;

    Status AssignConfirmedMemoryTypesLegacy(Function& function);
    Status AssignViewAttrMemoryTypeLegacy(Operation& operation);
    Status AssignAssembleAttrMemoryTypeLegacy(Operation& operation);
    Status InferUncertainMemoryTypesLegacy(Function& function);
    Status InferViewMemoryTypeLegacy(Operation& operation);
    Status InferViewOutputFromRequirement(const LogicalTensorPtr& output, MemoryType& outputOriginal);
    Status InferViewKnownInputOutput(Operation& operation, const LogicalTensorPtr& input, MemoryType inputOriginal,
                                     MemoryType outputOriginal);
    Status InferViewKnownInputUnknownOutput(Operation& operation, const LogicalTensorPtr& input,
                                            const LogicalTensorPtr& output, MemoryType inputOriginal);
    bool TryHandleUnalignedView(Operation& operation, const LogicalTensorPtr& input, MemoryType inputOriginal,
                                MemoryType outputOriginal);
    bool IsViewFromOffsetAligned(Operation& operation) const;
    bool HasDynOffsetViewAndReshape(Operation& operation, const LogicalTensorPtr& output) const;
    bool HasTransDataConsumer(const LogicalTensorPtr& tensor) const;
    bool HasPermuteProducerAndTransDataDownstream(const LogicalTensorPtr& input, const LogicalTensorPtr& output) const;
    Status InferAssembleMemoryTypeLegacy(Function& function, Operation& operation,
                                         std::unordered_set<LogicalTensorPtr>& inferredAssembleOutputs);
    Status InferAssembleMemoryTypeLegacy(Operation& operation);
    Status AssignAssembleToOutCastRequirement(Operation& operation);
    Status InferAssembleOutputMemoryType(const LogicalTensorPtr& output);
    bool HasAssembleInputOutputElementCountMismatch(const LogicalTensorPtr& output) const;
    Status TryInferAssembleOutputByTempOriginal(const LogicalTensorPtr& output, MemoryType tempOriginal, bool& handled);
    bool AreAssembleDirectPathsSupported(const LogicalTensorPtr& output, MemoryType targetOriginal);
    Status ApplyAssembleDirectOutputOriginal(const LogicalTensorPtr& output, MemoryType targetOriginal);
    Status SyncAssembleInputRequirementAndAttr(Operation& operation, MemoryType fallbackType,
                                               const std::string& reason);
    Status ApplyAssembleDdrOutputWithInputOriginals(const LogicalTensorPtr& output, const std::string& originalReason,
                                                    const std::string& inputReason);
    Status FillAssembleInputRequirementsFromOriginal(const LogicalTensorPtr& output, const std::string& reason);
    Status TryInferAssembleOutputByProducerCandidate(const LogicalTensorPtr& output, bool& handled);
    MemoryType InferAssembleProducerCandidate(const LogicalTensorPtr& output, bool& hasConflict) const;
    Status ApplyAssembleProducerCandidate(const LogicalTensorPtr& output, MemoryType producerCandidate);
    MemoryType InferAssembleTempOriginal(const LogicalTensorPtr& output) const;
    bool AreAllConsumersL1Views(const LogicalTensorPtr& output) const;
    bool IsAssembleToOffsetAlignedLegacy(Operation& operation, const LogicalTensorPtr& output);
    Status InferReshapeMemoryTypeLegacy(Operation& operation);
    bool KeepSplitReshapeUbLegacy(Operation& operation, const LogicalTensorPtr& input, const LogicalTensorPtr& output);
    Status ApplyPlatformPathFallbackRules(Function& function);
    bool AreAllConsumerRequirements(const LogicalTensorPtr& tensor, MemoryType memoryType) const;
    void DowngradeConsumerRequirements(const LogicalTensorPtr& tensor, MemoryType fromType);
    void ProcessL0C2L1SmallToLargeLegacy(Function& function);
    void ProcessL0C2L1LargeToSmallLegacy(Function& function);
    bool CanAssembleL0CToUb(const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand, bool isConvTile);
    bool ConsumersAllowUbAssemble(const LogicalTensorPtr& input, const LogicalTensorPtr& output);
    void AssignUbToL1Assemble(const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand);
    void CheckUbToL1ViewTile(Operation& op, const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand);
    bool IsOnChipShapeTransport(Operation& op, const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand,
                                MemoryType fromType, MemoryType& toType, bool isCVMixArch);
    bool CheckEndpointTransports(const std::vector<LogicalTensorPtr>& prodOutputs,
                                 const std::vector<LogicalTensorPtr>& consInputs, Shape& firstBadProdShape,
                                 Shape& firstBadConsShape) const;
    void CheckShapeTransportEndpoints(Operation& op, const LogicalTensorPtr& iOperand, const LogicalTensorPtr& oOperand,
                                      MemoryType fromType, MemoryType toType);
    void ProcessL0C2UBSmallToLargeLegacy(Function& function);
    void ProcessL0C2UBLargeToSmallLegacy(Function& function);
    void ProcessUB2L1SmallToLargeLegacy(Function& function);
    void ProcessUB2L1LargeToSmallLegacy(Function& function);
    void ProcessShapeTransportFallback(Function& function);
    bool IsAllowedTransport(const LogicalTensorPtr& prodOut, const LogicalTensorPtr& consIn) const;
    size_t CalcNZTensorSizeLegacy(const LogicalTensorPtr& tensor) const;
    int64_t CalcLineOffsetLegacy(const Shape& shape, const Offset& offset) const;
    bool IsSliceMode() const { return mode_ == AssignMemoryTypeMode::SLICE_CONTRACT; }
    AssignMemoryTypeMode mode_ = AssignMemoryTypeMode::SLICE_CONTRACT;
    ConvertInserter inserter{mode_};
    AssignMemoryTypeChecker checker;

    // 按物理 rawmagic 索引当前函数的逻辑张量，供 assemble 推导传播内存类型。
    // 每次运行由 Init 按当前函数的逻辑张量建表，供 assemble 推导和 raw 类型一致性处理复用。
    // 期间只更新内存类型和需求，张量归属与物理 rawmagic 不变。
    RawMagicTensorMap assembleTensorsByRaw_;

    // Init 按 GetRawMagic 记录当前函数的 outcast（含 actualRawmagic 别名），保护同 raw 张量的 DDR 边界。
    // 未初始化与当前函数没有 outcast 是两种状态。
    std::optional<std::unordered_set<int>> outcastRawMagics_;
};
static constexpr double UB_THRESHOLD_ASSEMBLE = 0.35;
static constexpr double UB_THRESHOLD_NORMAL = 1.0;
static constexpr double L0C_THRESHOLD = 1.0;
static constexpr double L1_THRESHOLD = 0.5;
static constexpr uint16_t L0C_TILE_SIZE = 16;
static constexpr uint16_t INT8_ALIGN_SIZE = 32;
} // namespace npu::tile_fwk

#endif // TILE_FWK_ASSIGN_MEMORY_TYPE_H
