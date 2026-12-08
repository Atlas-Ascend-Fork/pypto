/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// PGOVF pass implementation. The leaf lifecycle lives in this module: split each live leaf into the
// VF fusion groups VFFusionClusterIdentify stamped, adapt each group into its own tensor-form ir
// view, feed the view through the plugin's full pass chain (PGOVFRun - the chain's own selection
// decides the output), and restore the output into the live leaf as one OP_SIMD_VF op per group.
// One group in, one VF op out; an unselected or unfitting output reverts the group.

#include "pgo_vf.h"

#include <algorithm>
#include <any>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "interface/configs/config_manager.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/operation/opcode.h"
#include "interface/operation/vf_op_attribute.h"
#include "interface/plugin/plugin.h"
#include "interface/tensor/logical_tensor.h"

#include "ir/expr.h"
#include "ir/function.h"
#include "ir/memref.h"
#include "ir/reg_op.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/stmt.h"
#include "ir/transforms/base/visitor.h"
#include "ir/transforms/io_text.h"
#include "ir/type.h"

#include "passes/block_graph_pass/pgo_vf/pgo_vf_api.h"
#include "passes/pass_log/pass_log.h"
#include "passes/pass_utils/pass_common_defs.h"

#undef MODULE_NAME
#define MODULE_NAME "PGOVF"

namespace npu::tile_fwk {
namespace {

constexpr char kBoundaryReadTilesAttr[] = "pgo_boundary_read_tiles";
constexpr const char* OP_TAG_KWARG = "op_tag";

// ---------------------------------------------------------------------------------------------
// Leaf splitting: VF fusion groups and tensor-form views.
// ---------------------------------------------------------------------------------------------

// One tile referenced by a fusion group: live tensor, adapted Var (free variable for group-internal
// tiles, function parameter for boundary tiles) and the view axes whose valid extent stays dynamic.
struct TileParam {
    LogicalTensorPtr tensor;
    pypto::ir::VarPtr var;
    std::vector<int> dynamicValidAxes;
};

template <typename T>
bool IntersectsOps(const T& ops, const std::set<const Operation*>& group)
{
    for (auto* op : ops) {
        if (group.count(op) > 0) {
            return true;
        }
    }
    return false;
}

// Op classification of one leaf: boundary ops stay with the pipeline, the remaining ops form the
// cluster candidate set.
struct LeafOpGroups {
    std::vector<Operation*> originalOps; // full leaf op list, original order (rebuild anchor)
    std::vector<Operation*> boundaryOps; // boundary-family ops, original order
    std::vector<Operation*> computeOps;  // non-boundary ops, original order (cluster candidates)
};

// One group's restore payload: operand lists, per-tile parameter bindings and the self-contained VF
// callee (group-internal intermediates must stay in registers, so the callee references no tile
// free variable).
struct VFRestorePayload {
    LogicalTensors iOperands;
    LogicalTensors oOperands;
    std::vector<VFOpAttribute::ParamBinding> bindings;
    pypto::ir::FunctionPtr vfFunc;
};

// One adapted VF fusion group of a leaf: the live function to write back, the whole-leaf restore
// context, the cluster identify stamp of the group, its ops and its tensor-form ir view.
struct LeafView {
    Function* leaf;
    LeafOpGroups groups;
    int clusterId;
    std::vector<Operation*> groupOps;
    std::vector<TileParam> tiles;
    pypto::ir::FunctionPtr view;
    // Operand layout and tile bindings are precomputed while every leaf op is still alive: later
    // restores erase the ops of earlier groups, so op-pointer classification is only safe before
    // the first restore (BuildGroupPayload reuses this layout verbatim).
    LogicalTensors iOperands;
    LogicalTensors oOperands;
    std::vector<VFOpAttribute::ParamBinding> bindings;
    std::vector<pypto::ir::VarPtr> paramVars;
};

// Maps a tilefwk DataType onto the ir-level DataType the expansion consumes.
bool ToIrDataType(DataType dtype, pypto::ir::DataType& out)
{
    using TileDtype = npu::tile_fwk::DataType;
    using IrDtype = pypto::ir::DataType;
    static const std::unordered_map<TileDtype, IrDtype> kDtypeMap = {
        {TileDtype::DT_INT4, IrDtype::INT4},     {TileDtype::DT_INT8, IrDtype::INT8},
        {TileDtype::DT_INT16, IrDtype::INT16},   {TileDtype::DT_INT32, IrDtype::INT32},
        {TileDtype::DT_INT64, IrDtype::INT64},   {TileDtype::DT_UINT8, IrDtype::UINT8},
        {TileDtype::DT_UINT16, IrDtype::UINT16}, {TileDtype::DT_UINT32, IrDtype::UINT32},
        {TileDtype::DT_UINT64, IrDtype::UINT64}, {TileDtype::DT_BOOL, IrDtype::BOOL},
        {TileDtype::DT_FP16, IrDtype::FP16},     {TileDtype::DT_FP32, IrDtype::FP32},
        {TileDtype::DT_BF16, IrDtype::BF16},     {TileDtype::DT_DOUBLE, IrDtype::FP64},
        {TileDtype::DT_HF4, IrDtype::HF4},       {TileDtype::DT_HF8, IrDtype::HF8}};
    auto found = kDtypeMap.find(dtype);
    if (found == kDtypeMap.end()) {
        return false;
    }
    out = found->second;
    return true;
}

pypto::ir::ExprPtr ConstInt64(int64_t value, const pypto::ir::Span& span)
{
    return std::make_shared<pypto::ir::ConstInt>(value, pypto::ir::DataType::INT64, span);
}

// The callee name becomes a C identifier in codegen: sanitize instead of trusting pipeline naming.
std::string SanitizeCIdentifier(const std::string& name)
{
    std::string sanitized;
    sanitized.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            sanitized.push_back(c);
        } else {
            sanitized.push_back('_');
        }
    }
    if (sanitized.empty() || std::isdigit(static_cast<unsigned char>(sanitized[0]))) {
        sanitized = "vf_" + sanitized;
    }
    return sanitized;
}

// Resolves one symbol name: symbols bound in the symbol dict fold to their value, "name(value)"
// forms fold to the literal, anything else becomes the shared Var of this leaf (structural mask
// comparison relies on the symbol identity).
pypto::ir::ExprPtr ResolveShapeSymbol(const std::string& name, const pypto::ir::Span& span,
                                      std::unordered_map<std::string, pypto::ir::VarPtr>& shapeSymbolVars)
{
    const auto& dict = SymbolicScalarTracker::GetSymbolDict();
    auto bound = dict.find(name);
    if (bound != dict.end()) {
        return ConstInt64(bound->second, span);
    }
    auto open = name.rfind('(');
    auto close = name.rfind(')');
    if (open != std::string::npos && close == name.size() - 1 && close > open) {
        try {
            return ConstInt64(std::stoll(name.substr(open + 1, close - open - 1)), span);
        } catch (const std::exception&) {
        }
    }
    // Share the Var within this leaf so structural mask comparison sees the same symbol identity.
    auto [symbol, inserted] = shapeSymbolVars.try_emplace(name);
    if (inserted) {
        symbol->second = std::make_shared<pypto::ir::Var>(
            name, std::make_shared<pypto::ir::ScalarType>(pypto::ir::DataType::INT64), span);
    }
    return symbol->second;
}

// Folds one symbolic expression's converted operands into an IR tree; unsupported opcodes and
// empty operand lists fold to null.
pypto::ir::ExprPtr FoldSymbolicExpr(const RawSymbolicExpression& expr, std::vector<pypto::ir::ExprPtr> operands,
                                    const pypto::ir::Span& span)
{
    if (operands.empty()) {
        return nullptr;
    }
    auto foldBinary = [&](auto maker) -> pypto::ir::ExprPtr {
        pypto::ir::ExprPtr acc = operands[0];
        for (size_t i = 1; i < operands.size(); i++) {
            acc = maker(acc, operands[i], span);
        }
        return acc;
    };
    switch (expr.Opcode()) {
        case SymbolicOpcode::T_MOP_MIN:
            return foldBinary(pypto::ir::MakeMin);
        case SymbolicOpcode::T_MOP_MAX:
            return foldBinary(pypto::ir::MakeMax);
        case SymbolicOpcode::T_BOP_ADD:
            return foldBinary(pypto::ir::MakeAdd);
        case SymbolicOpcode::T_BOP_SUB:
            return foldBinary(pypto::ir::MakeSub);
        case SymbolicOpcode::T_BOP_MUL:
            return foldBinary(pypto::ir::MakeMul);
        default:
            return nullptr;
    }
}

// Converts one symbolic operand into IR: immediates fold, symbols resolve or stay symbolic, trees recurse.
pypto::ir::ExprPtr SymbolicOperandToIrExpr(const RawSymbolicScalarPtr& raw, const pypto::ir::Span& span,
                                           std::unordered_map<std::string, pypto::ir::VarPtr>& shapeSymbolVars)
{
    if (raw == nullptr) {
        return nullptr;
    }
    if (raw->IsImmediate()) {
        return ConstInt64(std::static_pointer_cast<RawSymbolicImmediate>(raw)->Immediate(), span);
    }
    if (raw->IsSymbol()) {
        return ResolveShapeSymbol(std::static_pointer_cast<RawSymbolicSymbol>(raw)->Name(), span, shapeSymbolVars);
    }
    if (!raw->IsExpression()) {
        return nullptr;
    }
    auto expr = std::static_pointer_cast<RawSymbolicExpression>(raw);
    std::vector<pypto::ir::ExprPtr> operands;
    operands.reserve(expr->OperandList().size());
    for (const auto& operand : expr->OperandList()) {
        auto converted = SymbolicOperandToIrExpr(operand, span, shapeSymbolVars);
        if (converted == nullptr) {
            return nullptr;
        }
        operands.push_back(converted);
    }
    return FoldSymbolicExpr(*expr, std::move(operands), span);
}

// Builds the valid-extent IR expr in post-INFER forms (concrete, symbolic, or min/max tree).
pypto::ir::ExprPtr ValidExtentExpr(const SymbolicScalar& scalar, const pypto::ir::Span& span,
                                   std::unordered_map<std::string, pypto::ir::VarPtr>& shapeSymbolVars)
{
    if (!scalar.IsValid()) {
        return ConstInt64(-1, span);
    }
    if (scalar.ConcreteValid()) {
        return ConstInt64(scalar.Concrete(), span);
    }
    auto converted = SymbolicOperandToIrExpr(scalar.Raw(), span, shapeSymbolVars);
    return converted != nullptr ? converted : ConstInt64(-1, span);
}

// Splits a leaf into boundary ops and the cluster candidate set. Ops without a cluster stamp never
// enter a view (they stay with the pipeline); ops without an expander rule fail their own group's
// chain run and the group reverts (the framework cannot ask the plugin which ops its expander
// covers, so expandability is enforced per group at run time).
void CollectLeafOpGroups(Function& leaf, LeafOpGroups& groups, size_t& boundaryOps)
{
    auto& opcodeManager = OpcodeManager::Inst();
    groups.originalOps.clear();
    groups.boundaryOps.clear();
    groups.computeOps.clear();
    boundaryOps = 0;
    for (auto* op : leaf.Operations(false).DuplicatedOpList()) {
        groups.originalOps.push_back(op);
        if (opcodeManager.IsBoundaryIn(op->GetOpcode()) || opcodeManager.IsBoundaryOut(op->GetOpcode())) {
            groups.boundaryOps.push_back(op);
            boundaryOps++;
            continue;
        }
        groups.computeOps.push_back(op);
    }
}

// Splits the non-boundary ops into the VF fusion groups VFFusionClusterIdentify stamped on the leaf
// (AtomicScopeId >= VF_CLUSTER_ID_START, cluster members kept contiguous in the schedule). Ops
// without a cluster stamp (dissolved singletons, non-fusable) stay with the pipeline untouched.
void IdentifyVFGroups(const std::vector<Operation*>& computeOps, std::vector<std::vector<Operation*>>& vfGroups,
                      size_t& ungroupedOps)
{
    vfGroups.clear();
    ungroupedOps = 0;
    std::unordered_map<int, std::vector<Operation*>> clusterOps;
    std::vector<int> clusterOrder;
    for (auto* op : computeOps) {
        int clusterId = op->GetAtomicScopeId();
        if (clusterId < VF_CLUSTER_ID_START) {
            ungroupedOps++;
            continue;
        }
        auto [iter, inserted] = clusterOps.try_emplace(clusterId);
        if (inserted) {
            clusterOrder.push_back(clusterId);
        }
        iter->second.push_back(op);
    }
    std::unordered_map<const Operation*, size_t> positionOf;
    for (size_t i = 0; i < computeOps.size(); i++) {
        positionOf[computeOps[i]] = i;
    }
    for (int clusterId : clusterOrder) {
        const auto& ops = clusterOps[clusterId];
        bool contiguous = true;
        for (size_t k = 0; k < ops.size(); k++) {
            if (positionOf[ops[k]] != positionOf[ops.front()] + k) {
                contiguous = false;
                break;
            }
        }
        if (!contiguous) {
            // One VF op replaces the whole run, so a split cluster would reorder the leaf: skip it.
            APASS_LOG_WARN_F(Elements::Function,
                             "PGOVF found VF cluster %d split in the leaf op order; the "
                             "cluster stays untouched.",
                             clusterId);
            ungroupedOps += ops.size();
            continue;
        }
        vfGroups.push_back(ops);
    }
}

// The memref of a full UB tile. PGOVF runs before address assignment, but SrcDstBufferMerge has
// assigned buffer IDs: each ID maps to a synthetic 4 GiB slot for alias analysis (equal IDs share
// a base, buffers smaller than the slot cannot overlap across different IDs).
std::optional<pypto::ir::MemRefPtr> BuildTileMemRef(const LogicalTensorPtr& tensor, const pypto::ir::Span& span)
{
    constexpr int64_t kAllocationStride = int64_t{1} << 32;
    const auto& range = tensor->memoryrange;
    const auto bytes = tensor->GetRawTensor()->GetRawDataSize();
    // A full UB tile is addressed from its allocation base by the VF loads and stores.
    if (tensor->GetMemoryTypeOriginal() == MEM_UB && range.memId >= 0 && range.IsEmpty() && bytes > 0 &&
        bytes < kAllocationStride && tensor->GetShape() == tensor->GetRawTensor()->GetRawShape() &&
        tensor->IsOffsetAllZero()) {
        auto offset = std::make_shared<pypto::ir::ConstInt>(range.memId * kAllocationStride, pypto::ir::DataType::INT64,
                                                            span);
        return std::make_optional<pypto::ir::MemRefPtr>(
            std::make_shared<pypto::ir::MemRef>(pypto::ir::MemorySpace::Vec, offset, bytes, span));
    }
    return std::nullopt;
}

// Adapts one tile into its view Var: N-D stays N-D (one loop per dim, innermost = vector lanes),
// the valid extents keep their dynamic symbolic form and the dynamic axes are recorded.
pypto::ir::VarPtr MakeTileVar(const LogicalTensorPtr& tensor, const pypto::ir::Span& span,
                              std::unordered_map<std::string, pypto::ir::VarPtr>& shapeSymbolVars,
                              std::vector<int>& dynamicAxes)
{
    const auto& rawShape = tensor->GetShape();
    const auto& dynValid = tensor->GetDynValidShape();
    std::vector<int64_t> shape;
    shape.assign(rawShape.begin(), rawShape.end());
    std::vector<pypto::ir::ExprPtr> viewDims;
    for (size_t axis = 0; axis < rawShape.size(); axis++) {
        pypto::ir::ExprPtr dim = ConstInt64(-1, span);
        if (axis < dynValid.size()) {
            dim = ValidExtentExpr(dynValid[axis], span, shapeSymbolVars);
        }
        auto constant = std::dynamic_pointer_cast<const pypto::ir::ConstInt>(dim);
        if (constant == nullptr || constant->value_ < 0) {
            dynamicAxes.push_back(static_cast<int>(axis));
        }
        viewDims.push_back(dim);
    }
    pypto::ir::DataType dtype = pypto::ir::DataType::FP32;
    if (!ToIrDataType(tensor->Datatype(), dtype)) {
        APASS_LOG_WARN_F(Elements::Function, "PGOVF skips a leaf operand with unsupported dtype.");
        return nullptr;
    }
    auto tileType = std::make_shared<pypto::ir::TileType>(shape, dtype, BuildTileMemRef(tensor, span),
                                                          std::make_optional<pypto::ir::TileView>(std::move(viewDims)));
    return std::make_shared<pypto::ir::Var>(tensor->name_, tileType, span);
}

using TileVarCache = std::unordered_map<const LogicalTensor*, std::pair<pypto::ir::VarPtr, std::vector<int>>>;

// First pass over the compute group: build the tile Vars in first-appearance order. Returns false
// (with a debug log naming the op) when an operand cannot be adapted.
bool AdaptGroupTileVars(const LeafOpGroups& groups, const pypto::ir::Span& span, TileVarCache& tileVars,
                        std::unordered_map<std::string, pypto::ir::VarPtr>& shapeSymbolVars,
                        std::vector<LogicalTensorPtr>& appearanceOrder)
{
    for (auto* op : groups.computeOps) {
        for (const auto& operandList : {op->GetOOperands(), op->GetIOperands()}) {
            for (const auto& tensor : operandList) {
                auto cached = tileVars.find(tensor.get());
                if (cached != tileVars.end()) {
                    continue;
                }
                std::vector<int> dynamicAxes;
                auto var = MakeTileVar(tensor, span, shapeSymbolVars, dynamicAxes);
                if (var == nullptr) {
                    APASS_LOG_DEBUG_F(Elements::Function, "PGOVF skips op[%s] with an unsupported operand.",
                                      OpcodeManager::Inst().GetOpcodeStr(op->GetOpcode()).c_str());
                    return false;
                }
                tileVars.emplace(tensor.get(), std::make_pair(var, std::move(dynamicAxes)));
                appearanceOrder.push_back(tensor);
            }
        }
    }
    return true;
}

// Boundary moves remain outside the VF body, but still read the stored tile. Only tiles the group
// itself touches count: with per-group views a boundary-out op may read a tile produced by another
// group, which must not leak into this view.
std::vector<pypto::ir::ExprPtr> CollectBoundaryReadTiles(const LeafOpGroups& groups, const TileVarCache& tileVars)
{
    std::vector<pypto::ir::ExprPtr> boundaryReadTiles;
    for (auto* op : groups.boundaryOps) {
        if (!OpcodeManager::Inst().IsBoundaryOut(op->GetOpcode())) {
            continue;
        }
        for (const auto& operand : op->GetIOperands()) {
            auto cached = tileVars.find(operand.get());
            if (cached != tileVars.end()) {
                boundaryReadTiles.push_back(cached->second.first);
            }
        }
    }
    return boundaryReadTiles;
}

// Leaf-level tile classification context: boundary tiles become view parameters, internal tiles
// stay free variables. `nonCompute` covers the boundary ops plus the ops of the leaf's other groups.
struct TileBoundaryClassifier {
    std::set<const Operation*> compute;
    std::set<const Operation*> nonCompute;
    std::unordered_set<const LogicalTensor*> outCasts;

    bool IsBoundaryTile(const LogicalTensorPtr& tensor) const
    {
        if (!IntersectsOps(tensor->GetProducers(), compute)) {
            return true;
        }
        return outCasts.count(tensor.get()) > 0 || IntersectsOps(tensor->GetConsumers(), nonCompute);
    }
};

TileBoundaryClassifier MakeBoundaryClassifier(Function& leaf, const LeafOpGroups& groups)
{
    TileBoundaryClassifier classifier;
    classifier.compute.insert(groups.computeOps.begin(), groups.computeOps.end());
    for (auto* op : groups.originalOps) {
        if (classifier.compute.count(op) == 0) {
            classifier.nonCompute.insert(op);
        }
    }
    for (auto& tensor : leaf.GetOutcast()) {
        classifier.outCasts.insert(tensor.get());
    }
    return classifier;
}

// Scalars ride the argument list: floats as FP32, ints as INT64 (Element is the live carrier).
void EmitScalarArgument(const Operation& op, std::vector<pypto::ir::ExprPtr>& args, const pypto::ir::Span& span)
{
    const auto& opAttrs = op.GetAllAttr();
    auto scalar = opAttrs.find("SCALAR");
    if (scalar == opAttrs.end() || !scalar->second.has_value()) {
        return;
    }
    if (auto* element = std::any_cast<Element>(&scalar->second)) {
        if (element->IsFloat()) {
            args.push_back(
                std::make_shared<pypto::ir::ConstFloat>(element->GetFloatData(), pypto::ir::DataType::FP32, span));
        } else if (element->IsSigned()) {
            args.push_back(
                std::make_shared<pypto::ir::ConstInt>(element->GetSignedData(), pypto::ir::DataType::INT64, span));
        } else if (element->IsUnsigned()) {
            args.push_back(std::make_shared<pypto::ir::ConstInt>(static_cast<int64_t>(element->GetUnsignedData()),
                                                                 pypto::ir::DataType::INT64, span));
        }
    } else if (auto* intValue = std::any_cast<int64_t>(&scalar->second)) {
        args.push_back(std::make_shared<pypto::ir::ConstInt>(*intValue, pypto::ir::DataType::INT64, span));
    } else if (auto* doubleValue = std::any_cast<double>(&scalar->second)) {
        args.push_back(std::make_shared<pypto::ir::ConstFloat>(*doubleValue, pypto::ir::DataType::FP32, span));
    }
}

// Emits one op's tensor-form statement: results and args mirror the op's operand lists (erased
// inputs must not leak as free tile variables), the source op magic rides the statement so the
// expander can tag the per-op barrier.
pypto::ir::StmtPtr EmitTensorOpStmt(Operation& op, const TileVarCache& tileVars, const pypto::ir::Span& span)
{
    std::vector<pypto::ir::VarPtr> results;
    for (const auto& tensor : op.GetOOperands()) {
        results.push_back(tileVars.at(tensor.get()).first);
    }
    std::vector<pypto::ir::ExprPtr> args;
    for (const auto& tensor : op.GetIOperands()) {
        args.push_back(tileVars.at(tensor.get()).first);
    }
    EmitScalarArgument(op, args, span);
    std::vector<std::pair<std::string, std::any>> irAttrs;
    irAttrs.emplace_back("op_magic", static_cast<int64_t>(op.GetOpMagic()));
    const auto& opAttrs = op.GetAllAttr();
    auto axis = opAttrs.find("op_attr_AXIS");
    if (axis != opAttrs.end() && axis->second.has_value()) {
        irAttrs.emplace_back("AXIS", std::any_cast<int64_t>(axis->second));
    }
    return std::make_shared<pypto::ir::TensorOpStmt>(
        std::move(results), std::vector<pypto::ir::VarPtr>{}, OpcodeManager::Inst().GetOpcodeStr(op.GetOpcode()),
        std::move(args), std::vector<pypto::ir::VarPtr>{}, std::move(irAttrs), op.span_);
}

// Second pass: emit the tensor-form statements, reusing the tile Vars.
std::vector<pypto::ir::StmtPtr> EmitGroupStatements(const LeafOpGroups& groups, const TileVarCache& tileVars,
                                                    const pypto::ir::Span& span)
{
    std::vector<pypto::ir::StmtPtr> stmts;
    for (auto* op : groups.computeOps) {
        stmts.push_back(EmitTensorOpStmt(*op, tileVars, span));
    }
    stmts.push_back(std::make_shared<pypto::ir::ReturnStmt>(span));
    return stmts;
}

// Collects the view's tile params in appearance order; boundary tiles additionally become params.
std::vector<pypto::ir::VarPtr> AssembleTileParams(const TileVarCache& tileVars,
                                                  const std::vector<LogicalTensorPtr>& appearanceOrder,
                                                  const TileBoundaryClassifier& classifier,
                                                  std::vector<TileParam>& tiles)
{
    std::vector<pypto::ir::VarPtr> paramVars;
    paramVars.reserve(appearanceOrder.size());
    for (const auto& tensor : appearanceOrder) {
        const auto& adapted = tileVars.at(tensor.get());
        TileParam tile;
        tile.tensor = tensor;
        tile.var = adapted.first;
        tile.dynamicValidAxes = adapted.second;
        if (classifier.IsBoundaryTile(tensor)) {
            paramVars.push_back(adapted.first);
        }
        tiles.push_back(std::move(tile));
    }
    return paramVars;
}

// Classifies one tensor against a single group: external producer -> INPUT, observable product ->
// OUTPUT, everything else is internal to the group (no operand, no binding, stays a free ir
// variable).
std::optional<VFOpAttribute::ParamKind> ClassifyTensor(const LogicalTensorPtr& tensor,
                                                       const std::set<const Operation*>& group,
                                                       const std::set<const Operation*>& externalOps,
                                                       const std::unordered_set<const LogicalTensor*>& outCasts)
{
    if (!IntersectsOps(tensor->GetProducers(), group)) {
        return VFOpAttribute::ParamKind::INPUT;
    }
    if (outCasts.count(tensor.get()) > 0 || IntersectsOps(tensor->GetConsumers(), externalOps)) {
        return VFOpAttribute::ParamKind::OUTPUT;
    }
    return std::nullopt;
}

// The callee name becomes a C identifier: sanitize the magic name and keep it unique among the
// views.
std::string UniqueCalleeName(const Function& leaf, std::set<std::string>& usedCallees)
{
    std::string calleeName = SanitizeCIdentifier(leaf.GetMagicName()) + "_vf";
    if (usedCallees.insert(calleeName).second) {
        return calleeName;
    }
    size_t suffix = 2;
    std::string candidate;
    do {
        candidate = calleeName + "_" + std::to_string(suffix++);
    } while (!usedCallees.insert(candidate).second);
    return candidate;
}

// Adapts one VF fusion group of a leaf into its tensor-form IR view: tiles produced or observed
// outside the group become params, group-internal tiles stay free variables. `groups` carries the
// group's compute ops (computeOps) plus the whole-leaf op lists for the boundary classification.
pypto::ir::FunctionPtr MakeTensorFormView(Function& leaf, const LeafOpGroups& groups, std::vector<TileParam>& tiles,
                                          std::set<std::string>& usedCallees)
{
    const auto& span = leaf.span_;
    tiles.clear();
    TileVarCache tileVars;
    std::unordered_map<std::string, pypto::ir::VarPtr> shapeSymbolVars;
    std::vector<LogicalTensorPtr> appearanceOrder;
    if (!AdaptGroupTileVars(groups, span, tileVars, shapeSymbolVars, appearanceOrder)) {
        return nullptr;
    }
    auto boundaryReadTiles = CollectBoundaryReadTiles(groups, tileVars);
    auto classifier = MakeBoundaryClassifier(leaf, groups);
    auto stmts = EmitGroupStatements(groups, tileVars, span);
    auto paramVars = AssembleTileParams(tileVars, appearanceOrder, classifier, tiles);
    if (paramVars.empty()) {
        return nullptr;
    }
    auto body = std::make_shared<pypto::ir::SeqStmts>(std::move(stmts), span);
    std::vector<std::pair<std::string, std::any>> attrs;
    if (!boundaryReadTiles.empty()) {
        attrs.emplace_back(kBoundaryReadTilesAttr, std::move(boundaryReadTiles));
    }
    return std::make_shared<const pypto::ir::Function>(UniqueCalleeName(leaf, usedCallees), std::move(paramVars),
                                                       leaf.returnTypes_, body, span,
                                                       pypto::ir::FunctionType::SIMD_TILE_VF, false, std::move(attrs));
}

// Precomputes the operand layout of one group view while every leaf op is alive: external producer
// -> INPUT, observable product -> OUTPUT, internal tiles get no operand or binding (the layout
// feeds both the view's param list and the later restore payload).
void ClassifyViewTiles(LeafView& view)
{
    auto classifier = MakeBoundaryClassifier(*view.leaf, view.groups);
    for (const auto& tile : view.tiles) {
        auto kind = ClassifyTensor(tile.tensor, classifier.compute, classifier.nonCompute, classifier.outCasts);
        if (!kind.has_value()) {
            continue;
        }
        VFOpAttribute::ParamBinding binding;
        binding.kind = *kind;
        binding.dynamicValidAxes = tile.dynamicValidAxes;
        if (*kind == VFOpAttribute::ParamKind::INPUT) {
            binding.operandIndex = static_cast<int>(view.iOperands.size());
            view.iOperands.push_back(tile.tensor);
        } else {
            binding.operandIndex = static_cast<int>(view.oOperands.size());
            view.oOperands.push_back(tile.tensor);
        }
        view.bindings.push_back(std::move(binding));
        view.paramVars.push_back(tile.var);
    }
}

// Part 1: collect the root's leaves, read the VF fusion groups of each leaf and adapt each group
// into its own tensor-form ir view.
void CollectLeafViews(Function& root, std::vector<LeafView>& views)
{
    std::set<std::string> usedCallees;
    for (auto& programEntry : root.rootFunc_->programs_) {
        Function* leaf = programEntry.second; // GCC 7 warns about unused structured-binding elements.
        if (leaf == nullptr) {
            continue;
        }
        LeafOpGroups groups;
        size_t boundaryOps = 0;
        CollectLeafOpGroups(*leaf, groups, boundaryOps);
        std::vector<std::vector<Operation*>> vfGroups;
        size_t ungroupedOps = 0;
        IdentifyVFGroups(groups.computeOps, vfGroups, ungroupedOps);
        if (vfGroups.empty()) {
            APASS_LOG_DEBUG_F(Elements::Function,
                              "PGOVF leaves leaf function[%s] untouched: no VF fusion group "
                              "was identified (%zu vector ops).",
                              leaf->GetMagicName().c_str(), groups.computeOps.size());
            continue;
        }
        size_t clusteredOps = groups.computeOps.size() - ungroupedOps;
        APASS_LOG_INFO_F(Elements::Function,
                         "PGOVF identified %zu VF fusion group(s) in leaf function[%s]: "
                         "%zu ops clustered, %zu ops ungrouped (%zu boundary ops skipped).",
                         vfGroups.size(), leaf->GetMagicName().c_str(), clusteredOps, ungroupedOps, boundaryOps);
        for (auto& groupOps : vfGroups) {
            LeafView view;
            view.leaf = leaf;
            view.groups = groups;
            // The view covers only this group: tiles crossing the group boundary become view params.
            view.groups.computeOps = groupOps;
            view.clusterId = groupOps.front()->GetAtomicScopeId();
            view.groupOps = std::move(groupOps);
            view.view = MakeTensorFormView(*leaf, view.groups, view.tiles, usedCallees);
            if (view.view == nullptr) {
                APASS_LOG_WARN_F(Elements::Function,
                                 "PGOVF skips VF fusion group %d of leaf function[%s]: the "
                                 "tensor-form view cannot be built (%zu ops).",
                                 view.clusterId, leaf->GetMagicName().c_str(), view.groupOps.size());
                continue;
            }
            ClassifyViewTiles(view);
            APASS_LOG_DEBUG_F(Elements::Function,
                              "PGOVF feeds VF fusion group %d of leaf function[%s] with %zu "
                              "vector ops.",
                              view.clusterId, leaf->GetMagicName().c_str(), view.groupOps.size());
            views.push_back(std::move(view));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Restore: one group in, one OP_SIMD_VF out.
// ---------------------------------------------------------------------------------------------

// One VF fusion group the chain expanded into a single unit: the absorbed ops plus the top-level
// statements of that unit (the VF callee body is sliced from them).
struct VFFusedGroup {
    std::vector<Operation*> ops;
    std::vector<pypto::ir::StmtPtr> units;
};

// Collects the op-tag set (source op magics carried on the per-op vf.mem_bar barriers) of one
// subtree.
std::set<int64_t> CollectOpTags(const pypto::ir::StmtPtr& stmt)
{
    std::set<int64_t> tags;
    if (auto seq = std::dynamic_pointer_cast<const pypto::ir::SeqStmts>(stmt)) {
        for (const auto& child : seq->stmts_) {
            auto childTags = CollectOpTags(child);
            tags.insert(childTags.begin(), childTags.end());
        }
        return tags;
    }
    if (auto loop = std::dynamic_pointer_cast<const pypto::ir::ForStmt>(stmt)) {
        auto bodyTags = CollectOpTags(loop->body_);
        tags.insert(bodyTags.begin(), bodyTags.end());
        return tags;
    }
    if (auto branch = std::dynamic_pointer_cast<const pypto::ir::IfStmt>(stmt)) {
        auto thenTags = CollectOpTags(branch->thenBody_);
        tags.insert(thenTags.begin(), thenTags.end());
        if (branch->elseBody_.has_value()) {
            auto elseTags = CollectOpTags(branch->elseBody_.value());
            tags.insert(elseTags.begin(), elseTags.end());
        }
        return tags;
    }
    auto assign = std::dynamic_pointer_cast<const pypto::ir::AssignStmt>(stmt);
    if (assign == nullptr) {
        return tags;
    }
    auto call = std::dynamic_pointer_cast<const pypto::ir::Call>(assign->value_);
    if (call == nullptr || call->name_ != VF_MEM_BAR) {
        return tags;
    }
    for (const auto& [key, value] : call->kwargs_) {
        if (key == OP_TAG_KWARG) {
            if (auto* magic = std::any_cast<int64_t>(&value)) {
                tags.insert(*magic);
            }
        }
    }
    return tags;
}

// Non-return top-level children of the expanded body: one unit per op after plain expand.
std::vector<pypto::ir::StmtPtr> TopLevelUnits(const pypto::ir::FunctionPtr& function)
{
    std::vector<pypto::ir::StmtPtr> units;
    auto body = std::dynamic_pointer_cast<const pypto::ir::SeqStmts>(function->body_);
    if (body == nullptr) {
        return units;
    }
    for (const auto& child : body->stmts_) {
        if (std::dynamic_pointer_cast<const pypto::ir::ReturnStmt>(child) != nullptr) {
            continue;
        }
        units.push_back(child);
    }
    return units;
}

// A bare vf.mem_bar at the top level: the flattened remnant of one op's wrapper (Seq([loop,
// barrier])).
bool IsBareBarrierStmt(const pypto::ir::StmtPtr& stmt)
{
    auto assign = std::dynamic_pointer_cast<const pypto::ir::AssignStmt>(stmt);
    if (assign == nullptr || !assign->targets_.empty()) {
        return false;
    }
    auto call = std::dynamic_pointer_cast<const pypto::ir::Call>(assign->value_);
    return call != nullptr && call->name_ == VF_MEM_BAR;
}

// Collects every Var referenced in the body, mapped to its shared handle.
class ReferencedVars : public pypto::ir::IRVisitor {
public:
    using pypto::ir::IRVisitor::VisitExpr_;
    std::unordered_map<const pypto::ir::Var*, pypto::ir::VarPtr> handles;

private:
    void VisitExpr_(const pypto::ir::VarPtr& var) override { handles[var.get()] = var; }
};

// Collects every Var a statement defines: assign targets, the for loop variable with its iteration
// and return variables, and the if return variables (mirrors the def-use definition sites).
class DefinedVars : public pypto::ir::IRVisitor {
public:
    using pypto::ir::IRVisitor::VisitStmt_;
    std::set<const pypto::ir::Var*> defined;

private:
    void VisitStmt_(const pypto::ir::AssignStmtPtr& stmt) override
    {
        pypto::ir::IRVisitor::VisitStmt_(stmt);
        for (const auto& target : stmt->targets_) {
            defined.insert(target.get());
        }
    }
    void VisitStmt_(const pypto::ir::ForStmtPtr& stmt) override
    {
        pypto::ir::IRVisitor::VisitStmt_(stmt);
        defined.insert(stmt->loopVar_.get());
        for (const auto& iterArg : stmt->iterArgs_) {
            defined.insert(iterArg->iterVar_.get());
        }
        for (const auto& var : stmt->returnVars_) {
            defined.insert(var.get());
        }
    }
    void VisitStmt_(const pypto::ir::IfStmtPtr& stmt) override
    {
        pypto::ir::IRVisitor::VisitStmt_(stmt);
        for (const auto& var : stmt->returnVars_) {
            defined.insert(var.get());
        }
    }
};

// The emitted callee is self-contained: free int64 symbolic scalars (the leaf's runtime valid dims
// referenced by the body masks) are promoted to trailing params. The kernel call site passes the
// matching dynParam locals by name, so the promoted order only needs to be deterministic. Any other
// free variable cannot be forwarded at the call site: returning null skips this output instead of
// failing late in bisheng with an undeclared identifier.
pypto::ir::FunctionPtr PromoteFreeScalars(const pypto::ir::FunctionPtr& func)
{
    ReferencedVars referenced;
    referenced.VisitStmt(func->body_);
    DefinedVars defs;
    defs.VisitStmt(func->body_);
    std::set<const pypto::ir::Var*> params;
    for (const auto& param : func->params_) {
        params.insert(param.get());
    }
    std::vector<pypto::ir::VarPtr> freeScalars;
    for (const auto& entry : referenced.handles) {
        const pypto::ir::Var* var = entry.first;
        if (defs.defined.count(var) > 0 || params.count(var) > 0) {
            continue;
        }
        auto scalar = std::dynamic_pointer_cast<const pypto::ir::ScalarType>(var->GetType());
        if (scalar == nullptr || scalar->dtype_ != pypto::ir::DataType::INT64) {
            APASS_LOG_DEBUG_F(Elements::Function,
                              "PGOVF cannot use the chain output: free variable[%s] of "
                              "callee[%s] is not an int64 scalar symbol.",
                              var->name_.c_str(), func->name_.c_str());
            return nullptr;
        }
        freeScalars.push_back(entry.second);
    }
    if (freeScalars.empty()) {
        return func;
    }
    std::sort(freeScalars.begin(), freeScalars.end(),
              [](const pypto::ir::VarPtr& a, const pypto::ir::VarPtr& b) { return a->name_ < b->name_; });
    std::vector<pypto::ir::VarPtr> promoted = func->params_;
    promoted.insert(promoted.end(), freeScalars.begin(), freeScalars.end());
    APASS_LOG_INFO_F(Elements::Function, "PGOVF promoted %zu free scalar symbol(s) to params of VF callee[%s].",
                     freeScalars.size(), func->name_.c_str());
    return std::make_shared<const pypto::ir::Function>(func->name_, std::move(promoted), func->returnTypes_,
                                                       func->body_, func->span_, func->funcType_, func->entry_,
                                                       func->attrs_);
}

// Slices the group's VF callee from the chain's selected output; the whole-view case reuses it
// unchanged.
pypto::ir::FunctionPtr BuildGroupFunction(const pypto::ir::FunctionPtr& out, const VFFusedGroup& group,
                                          const std::vector<pypto::ir::VarPtr>& paramVars)
{
    auto allUnits = TopLevelUnits(out);
    bool sameUnits = allUnits.size() == group.units.size();
    for (size_t i = 0; sameUnits && i < allUnits.size(); i++) {
        sameUnits = allUnits[i].get() == group.units[i].get();
    }
    bool sameParams = paramVars.size() == out->params_.size();
    for (size_t i = 0; sameParams && i < paramVars.size(); i++) {
        sameParams = paramVars[i].get() == out->params_[i].get();
    }
    if (sameUnits && sameParams) {
        return out;
    }
    std::vector<pypto::ir::StmtPtr> stmts = group.units;
    stmts.push_back(std::make_shared<pypto::ir::ReturnStmt>(out->span_));
    auto body = std::make_shared<pypto::ir::SeqStmts>(std::move(stmts), out->span_);
    return std::make_shared<const pypto::ir::Function>(out->name_, paramVars, out->returnTypes_, body, out->span_,
                                                       out->funcType_);
}

// Completes the precomputed restore payload with the group's VF callee; internal tiles stay in
// registers, so the callee references no tile free variable (group-internal intermediates must not
// leak as call-site operands). Null when the callee cannot be made self-contained.
std::optional<VFRestorePayload> BuildGroupPayload(const LeafView& view, const VFFusedGroup& group,
                                                  const pypto::ir::FunctionPtr& outFunction)
{
    VFRestorePayload payload;
    payload.iOperands = view.iOperands;
    payload.oOperands = view.oOperands;
    payload.bindings = view.bindings;
    payload.vfFunc = PromoteFreeScalars(BuildGroupFunction(outFunction, group, view.paramVars));
    if (payload.vfFunc == nullptr) {
        return std::nullopt;
    }
    return payload;
}

// A wrapper-flattened bare barrier attaches to the unit right before it: later passes may flatten
// the per-op wrapper, leaving the op's tagged barrier as a separate top-level statement.
bool AttachBareBarrier(const pypto::ir::StmtPtr& child, VFFusedGroup& group, std::set<int64_t>& tags, bool hasUnit)
{
    auto childTags = CollectOpTags(child);
    if (!hasUnit || childTags.empty()) {
        APASS_LOG_DEBUG_F(Elements::Function, "PGOVF found an unattributable top-level barrier; the output is "
                                              "skipped.");
        return false;
    }
    group.units.push_back(child);
    tags.insert(childTags.begin(), childTags.end());
    return true;
}

std::set<int64_t> GroupOpMagics(const std::vector<Operation*>& groupOps)
{
    std::set<int64_t> expected;
    for (auto* op : groupOps) {
        expected.insert(static_cast<int64_t>(op->GetOpMagic()));
    }
    return expected;
}

// One group in, one VF op out: verifies the chain output fused the whole group into exactly one
// top-level unit. Every top-level statement must attribute to the group's ops through the op_tag
// magics carried on the per-op vf.mem_bar barriers (a wrapper-flattened bare barrier attaches to
// the unit before it), and the tag union must equal the group's op magics. Returns the fused group;
// nullopt means the chain left the output split (unmerged loops, hoisted or untagged statements).
std::optional<VFFusedGroup> PlanVFRestore(const pypto::ir::FunctionPtr& outFunction,
                                          const std::vector<Operation*>& groupOps)
{
    auto body = std::dynamic_pointer_cast<const pypto::ir::SeqStmts>(outFunction->body_);
    if (body == nullptr) {
        return std::nullopt;
    }
    VFFusedGroup group;
    group.ops = groupOps;
    std::set<int64_t> tags;
    bool hasUnit = false;
    for (const auto& child : body->stmts_) {
        if (std::dynamic_pointer_cast<const pypto::ir::ReturnStmt>(child) != nullptr) {
            continue;
        }
        if (IsBareBarrierStmt(child)) {
            if (!AttachBareBarrier(child, group, tags, hasUnit)) {
                return std::nullopt;
            }
            continue;
        }
        // One group in, one VF op out: a second top-level unit means the chain left the group split
        // (unmerged loops or hoisted statements). The unit itself may carry no tags: fully flattened
        // candidates keep every barrier at the top level, so its tags arrive with the bare barriers.
        if (hasUnit) {
            APASS_LOG_DEBUG_F(Elements::Function, "PGOVF found a second top-level unit; the output is skipped.");
            return std::nullopt;
        }
        hasUnit = true;
        group.units.push_back(child);
        auto childTags = CollectOpTags(child);
        tags.insert(childTags.begin(), childTags.end());
    }
    if (!hasUnit || tags.empty()) {
        APASS_LOG_DEBUG_F(Elements::Function, "PGOVF found no attributable top-level unit; the output is skipped.");
        return std::nullopt;
    }
    if (tags != GroupOpMagics(groupOps)) {
        APASS_LOG_DEBUG_F(Elements::Function,
                          "PGOVF cannot attribute the expanded unit to the whole group (%zu "
                          "tags for %zu ops).",
                          tags.size(), groupOps.size());
        return std::nullopt;
    }
    return group;
}

// Re-anchors the VF op at the group's first absorbed op in the live op list; survivors (ops of
// other groups, earlier VF ops, boundary ops) keep their relative order.
void ReAnchorVFOp(Function& leaf, const std::vector<Operation*>& liveOps, const std::vector<Operation*>& absorbedOps,
                  Operation* vfOp)
{
    std::unordered_set<const Operation*> absorbed(absorbedOps.begin(), absorbedOps.end());
    std::vector<Operation*> ordered;
    ordered.reserve(liveOps.size());
    bool emitted = false;
    for (auto* op : liveOps) {
        if (absorbed.count(op) > 0) {
            if (!emitted) {
                ordered.push_back(vfOp);
                emitted = true;
            }
            continue;
        }
        ordered.push_back(op);
    }
    leaf.ScheduleBy(ordered);
}

// Backfills one group as exactly one OP_SIMD_VF op into the live leaf and returns 1. The payload
// must come from a successful BuildGroupPayload call; the only failure path is the VF op build
// itself, which rolls back atomically (0 = the group keeps its original tile ops, nothing else
// modified). A leaf with several groups calls this once per group in leaf order: the anchor walk
// follows the leaf's live op list, so earlier restored groups pose no staleness.
size_t ApplyVFRestore(Function& leaf, const VFFusedGroup& group, const VFRestorePayload& payload, int64_t& dumpSeq,
                      const char* dumpDir)
{
    // Live op list captured before the destructive phase: the re-anchor below walks it to place the
    // VF op at the group's position (earlier restored groups may already have swapped their VF ops
    // in).
    std::vector<Operation*> liveOps = leaf.Operations(false).DuplicatedOpList();

    std::vector<int> originalOpMagics;
    std::vector<std::string> originalOpCodes;
    int64_t latencySum = 0;
    for (auto* op : group.ops) {
        originalOpMagics.push_back(op->GetOpMagic());
        originalOpCodes.push_back(OpcodeManager::Inst().GetOpcodeStr(op->GetOpcode()));
        latencySum += op->GetLatency();
    }
    Operation& firstOp = *group.ops.front();
    Operation* vfOp = nullptr;
    try {
        Operation& op = leaf.AddOperation(Opcode::OP_SIMD_VF, payload.iOperands, payload.oOperands);
        vfOp = &op;
        op.SetOpAttribute(
            std::make_shared<VFOpAttribute>(payload.vfFunc, payload.bindings, originalOpMagics, originalOpCodes, 0));
        op.UpdateLatency(static_cast<int>(latencySum));
        op.UpdateSubgraphID(firstOp.GetSubgraphID());
        op.SetScopeInfo(firstOp.GetScopeInfo());
        if (firstOp.GetAIVCoreStr() != "UNKNOWN") {
            op.SetAIVCore(firstOp.GetAIVCore());
        }
    } catch (const std::exception& e) {
        // Rollback atomicity: only the op this call added may be dropped. Matching by opcode would
        // also destroy the VF ops earlier groups backfilled into the same leaf, and the related
        // tensors of the half-built op are the group's live tiles, so they must survive the erase
        // (the group itself is still intact: nothing was deleted before the VF op build).
        APASS_LOG_WARN_F(Elements::Function, "PGOVF restore rolled back leaf[%s]: %s", leaf.GetMagicName().c_str(),
                         e.what());
        if (vfOp != nullptr) {
            vfOp->SetAsDeleted();
            leaf.EraseOperations(false);
        }
        return 0;
    }

    // The VF op is built and validated: the destructive phase comes last.
    for (auto* op : group.ops) {
        op->SetAsDeleted();
    }
    leaf.EraseOperations();
    ReAnchorVFOp(leaf, liveOps, group.ops, vfOp);

    APASS_LOG_INFO_F(Elements::Function, "PGOVF backfilled leaf function[%s]: %zu ops absorbed into 1 SIMD_VF op.",
                     leaf.GetMagicName().c_str(), group.ops.size());
    if (dumpDir != nullptr) {
        std::ofstream out(std::string(dumpDir) + "/" + leaf.GetMagicName() + "_" + std::to_string(dumpSeq++) + ".ssa");
        out << leaf.DumpSSA();
    }
    return 1;
}

// ---------------------------------------------------------------------------------------------
// Orchestration: chain per group view, restore into the live leaf.
// ---------------------------------------------------------------------------------------------

// Lazy-loads the PGO VF plugin entry once per process (same registration as the python binding);
// returns nullptr when the library is unavailable.
const std::shared_ptr<PluginPassPGOVF>& GetExpandPlugin()
{
    static const auto plugin = []() -> std::shared_ptr<PluginPassPGOVF> {
        auto& manager = PluginManager::GetInstance();
        auto plugins = manager.GetPlugin<PluginPassPGOVF>();
        if (plugins.empty()) {
            (void)manager.AddSharedLibraryPlugin<PluginPassPGOVF>("pgo_vf", "pypto_pass_pgo_vf", kPGOVFVersion,
                                                                  "PGOVFRun");
            plugins = manager.GetPlugin<PluginPassPGOVF>();
        }
        return plugins.empty() ? nullptr : plugins.front();
    }();
    return plugin;
}

// Runs one group view through the plugin's chain and restores the selected output into the live
// leaf. One group in, one VF op out: an output the chain left unselected or unfitting reverts the
// group - the live leaf keeps its original tile ops. Returns 1 when a VF op was backfilled.
size_t RestoreLeafView(LeafView& view, const std::shared_ptr<PluginPassPGOVF>& plugin, int64_t& dumpSeq,
                       const char* dumpDir)
{
    Function& leaf = *view.leaf;
    pypto::ir::ProgramPtr outProgram;
    pypto::ir::FunctionPtr outFunction;
    Status status = FAILED;
    try {
        status = plugin->Call(pypto::ir::ProgramPtr{}, view.view, outProgram, outFunction);
    } catch (const std::exception& e) {
        // The chain's own checks throw on unusable input (e.g. a clustered op without an expander
        // rule); the group stays untouched and the leaf continues.
        APASS_LOG_WARN_F(Elements::Function, "PGOVF chain failed on VF fusion group %d of leaf[%s]: %s", view.clusterId,
                         leaf.GetMagicName().c_str(), e.what());
        return 0;
    }
    if (status != SUCCESS || outFunction == nullptr || outFunction->funcType_ == view.view->funcType_) {
        APASS_LOG_WARN_F(Elements::Function,
                         "PGOVF restored VF fusion group %d of leaf function[%s] to the "
                         "original tile ops: the chain selected no fused form.",
                         view.clusterId, leaf.GetMagicName().c_str());
        return 0;
    }
    auto group = PlanVFRestore(outFunction, view.groupOps);
    if (!group.has_value()) {
        APASS_LOG_WARN_F(Elements::Function,
                         "PGOVF restored VF fusion group %d of leaf function[%s] to the "
                         "original tile ops: the output does not fuse the whole group.",
                         view.clusterId, leaf.GetMagicName().c_str());
        return 0;
    }
    auto payload = BuildGroupPayload(view, *group, outFunction);
    if (!payload.has_value()) {
        APASS_LOG_WARN_F(Elements::Function,
                         "PGOVF restored VF fusion group %d of leaf function[%s] to the "
                         "original tile ops: the callee is not self-contained.",
                         view.clusterId, leaf.GetMagicName().c_str());
        return 0;
    }
    if (dumpDir != nullptr) {
        std::ofstream out(std::string(dumpDir) + "/" + leaf.GetMagicName() + "_" + std::to_string(dumpSeq++) +
                          ".pypto");
        out << pypto::ir::TextDump(outFunction) << "\n";
    }
    return ApplyVFRestore(leaf, *group, *payload, dumpSeq, dumpDir);
}

} // namespace

Status PGOVF::RunOnFunction(Function& function)
{
    const std::string ngKey = "global.pass." + KEY_ENABLE_PGO_VF;
    bool enabled = false;
    if (ConfigManagerNg::CurrentScope()->HasConfig(ngKey)) {
        enabled = ConfigManagerNg::CurrentScope()->GetConfigAllType<bool>(ngKey);
    } else {
        enabled = config::GetPassGlobalConfig(KEY_ENABLE_PGO_VF, false);
    }
    if (!enabled) {
        APASS_LOG_DEBUG_F(Elements::Function, "PGOVF is skipped for enable_pgo_vf is false.");
        return SUCCESS;
    }
    const auto& plugin = GetExpandPlugin();
    if (plugin == nullptr) {
        // The plugin is optional: without it nothing is processed and the pipeline continues.
        APASS_LOG_WARN_F(Elements::Function, "PGOVF skips: the pypto_pass_pgo_vf plugin is unavailable.");
        return SUCCESS;
    }
    if (function.rootFunc_ == nullptr) {
        APASS_LOG_ERROR_F(Elements::Function, "PGOVF failed for root function is null.");
        return FAILED;
    }
    const char* dumpDir = std::getenv("PYPTO_PGOVF_DUMP");
    std::vector<LeafView> views; // 1. split the leaves into group views
    CollectLeafViews(function, views);
    int64_t dumpSeq = 0;
    size_t backfilled = 0;
    for (auto& view : views) { // 2. chain + 3. restore, group by group
        backfilled += RestoreLeafView(view, plugin, dumpSeq, dumpDir);
    }
    APASS_LOG_INFO_F(Elements::Function,
                     "PGOVF backfilled %zu VF fusion group(s) across the leaf functions of "
                     "root function[%s].",
                     backfilled, function.GetMagicName().c_str());
    return SUCCESS;
}
} // namespace npu::tile_fwk
