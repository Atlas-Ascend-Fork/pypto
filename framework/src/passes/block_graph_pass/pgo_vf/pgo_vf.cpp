/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// PGOVF pass implementation. The leaf lifecycle lives in this module: split each live leaf into the
// VF fusion groups VFFusionClusterIdentify stamped, adapt each group into its own tensor-form ir
// view, feed the view through the plugin's full pass chain (PGOVFRun - the chain's own selection
// decides the output), and restore the output into the live leaf as one OP_CALL_SIMD_VF op per group.
// One group in, one VF op out; an unselected or unfitting output reverts the group.

#include "pgo_vf.h"

#include <algorithm>
#include <any>
#include <cctype>
#include <map>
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
#include "interface/operation/call_simd_vf_op_attribute.h"
#include "interface/plugin/plugin.h"
#include "interface/program/tilefwk_program.h"
#include "interface/tensor/logical_tensor.h"
#include "interface/tensor/raw_symbolic_scalar.h"

#include "ir/expr.h"
#include "ir/function.h"
#include "ir/memref.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/stmt.h"
#include "ir/transforms/base/visitor.h"
#include "ir/type.h"

#include "passes/block_graph_pass/dyn_attr_to_static.h"
#include "passes/block_graph_pass/pgo_vf/pgo_vf_api.h"
#include "passes/pass_log/pass_log.h"
#include "passes/pass_utils/pass_common_defs.h"

#undef MODULE_NAME
#define MODULE_NAME "PGOVF"

namespace npu::tile_fwk {
namespace {

constexpr char kBoundaryReadTilesAttr[] = "pgo_boundary_read_tiles";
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
    // the first restore.
    LogicalTensors iOperands;
    LogicalTensors oOperands;
    std::vector<CallSimdVfOpAttribute::ParamBinding> bindings;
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

using CallOpArguments = std::vector<std::vector<SymbolicScalar>>;
using ShapeValues = std::vector<RawSymbolicScalarPtr>;

// Resolves valid-shape symbols for one leaf from its declaration and all of its call sites.
class DynamicShapeResolver {
public:
    explicit DynamicShapeResolver(const Function& leaf, const CallOpArguments& callers);

    static std::unordered_map<std::string, CallOpArguments> CollectCallOpArguments(const Function& root);

    void BeginGroup() { vars_.clear(); }

    void AppendShapeParams(std::vector<pypto::ir::VarPtr>& params) const
    {
        const auto first = params.size();
        for (const auto& entry : vars_) {
            params.push_back(entry.second);
        }
        std::sort(params.begin() + first, params.end(),
                  [](const auto& a, const auto& b) { return a->name_ < b->name_; });
    }

    pypto::ir::ExprPtr ResolveSymbol(const std::string& name, const pypto::ir::Span& span);
    pypto::ir::ExprPtr Convert(const RawSymbolicScalarPtr& raw, const pypto::ir::Span& span);
    pypto::ir::ExprPtr ValidExtent(const SymbolicScalar& scalar, const pypto::ir::Span& span);

private:
    static std::optional<size_t> ValidShapeSlot(const DynParamInfo& info);
    static ShapeValues CallerValues(const DynParamInfo& info, const CallOpArguments& callers);
    void Analyze(const Function& leaf, const CallOpArguments& callers);

    std::unordered_map<std::string, int64_t> constants_;
    std::unordered_map<std::string, std::string> representatives_;
    std::unordered_map<std::string, pypto::ir::VarPtr> vars_;
};

std::optional<int64_t> IntegerLiteral(const std::string& text)
{
    const auto begin = text.find_first_not_of(" \t");
    if (begin == std::string::npos) {
        return std::nullopt;
    }
    const auto end = text.find_last_not_of(" \t");
    const std::string body = text.substr(begin, end - begin + 1);
    int64_t value = 0;
    size_t used = 0;
    try {
        value = std::stoll(body, &used);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return used == body.size() ? std::optional<int64_t>(value) : std::nullopt;
}

// Only direct valid-shape reads can be replaced with their caller arguments.
std::optional<size_t> DynamicShapeResolver::ValidShapeSlot(const DynParamInfo& info)
{
    if (info.dim.IsImmediate() || info.type != DynParamInfoType::VALID_SHAPE || info.tensorBaseAddrCoaIndex < 0 ||
        info.dimIndex < 0 || info.dimIndex >= info.dimSize) {
        return std::nullopt;
    }
    const size_t slot = static_cast<size_t>(info.tensorBaseAddrCoaIndex) + 1 +
                        VALID_SHAPE_INDEX_ORDER * static_cast<size_t>(info.dimSize) + info.dimIndex;
    // A derived expression can depend on a caller slot without having its value.
    if (info.dim.IsValid()) {
        auto raw = info.dim.Raw();
        if (raw->IsExpressionCall("RUNTIME_COA_GET_PARAM")) {
            const auto& args = raw->GetExpressionOperandList();
            if (args.size() != 2 || !args[1]->IsImmediate() ||
                args[1]->GetImmediateValue() != static_cast<int64_t>(slot)) {
                return std::nullopt;
            }
        } else if (raw->IsExpressionCall("RUNTIME_COA_GET_PARAM_VALID_SHAPE")) {
            const auto& args = raw->GetExpressionOperandList();
            if (args.size() != 4 || !args[1]->IsImmediate() || !args[2]->IsImmediate() || !args[3]->IsImmediate() ||
                args[1]->GetImmediateValue() != info.dimSize ||
                args[2]->GetImmediateValue() != info.tensorBaseAddrCoaIndex ||
                args[3]->GetImmediateValue() != info.dimIndex) {
                return std::nullopt;
            }
        } else {
            return std::nullopt;
        }
    }
    return slot;
}

bool ShapeValuesLess(const ShapeValues& lhs, const ShapeValues& rhs)
{
    return std::lexicographical_compare(
        lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
        [](const auto& a, const auto& b) { return SymbolicExpressionTable::CompareRaw(a, b) < 0; });
}

// Keep caller order: two slots may vary between calls but agree at every call site.
ShapeValues DynamicShapeResolver::CallerValues(const DynParamInfo& info, const CallOpArguments& callers)
{
    ShapeValues values;
    auto slot = ValidShapeSlot(info);
    if (!slot) {
        return values;
    }
    for (const auto& args : callers) {
        if (*slot >= args.size() || !args[*slot].IsValid()) {
            return {};
        }
        values.push_back(args[*slot].Raw());
    }
    return values;
}

DynamicShapeResolver::DynamicShapeResolver(const Function& leaf, const CallOpArguments& callers)
{
    Analyze(leaf, callers);
}

std::unordered_map<std::string, CallOpArguments> DynamicShapeResolver::CollectCallOpArguments(const Function& root)
{
    std::unordered_map<std::string, CallOpArguments> callerArguments;
    const Function& callerRoot = root.GetGraphType() == GraphType::EXECUTE_GRAPH ? root : *root.GetRootFunction();
    for (auto* callop : callerRoot.GetCallopList()) {
        auto attr = std::dynamic_pointer_cast<CallOpAttribute>(callop->GetOpAttribute());
        if (attr != nullptr) {
            callerArguments[attr->GetCalleeMagicName()].push_back(attr->GetLinearArgList());
        }
    }
    return callerArguments;
}

void DynamicShapeResolver::Analyze(const Function& leaf, const CallOpArguments& callers)
{
    // A caller expression and a leaf expression belong to different scopes.
    std::map<ShapeValues, std::string, decltype(&ShapeValuesLess)> byCaller(ShapeValuesLess);
    std::map<ShapeValues, std::string, decltype(&ShapeValuesLess)> byLeaf(ShapeValuesLess);
    const auto& table = leaf.GetDynParamTable();
    for (const auto& [name, info] : table) {
        if (!info.replacedSymbol.empty()) {
            continue;
        }
        auto values = CallerValues(info, callers);
        auto& classes = values.empty() ? byLeaf : byCaller;
        if (values.empty()) {
            if (!info.dim.IsValid()) {
                continue;
            }
            values.push_back(info.dim.Raw());
        }
        const auto& first = values.front();
        if (first->IsImmediate() && first->GetImmediateValue() >= 0 &&
            std::all_of(values.begin(), values.end(), [&](const auto& value) {
                return value->IsImmediate() && value->GetImmediateValue() == first->GetImmediateValue();
            })) {
            constants_.emplace(name, first->GetImmediateValue());
            continue;
        }
        auto repr = classes.try_emplace(std::move(values), name).first;
        representatives_.emplace(name, repr->second);
    }
    for (const auto& [name, info] : table) {
        if (info.replacedSymbol.empty()) {
            continue;
        }
        auto base = table.find(info.replacedSymbol);
        for (size_t depth = 0; base != table.end() && depth < table.size(); ++depth) {
            if (base->second.replacedSymbol.empty()) {
                auto value = constants_.find(base->first);
                if (value != constants_.end()) {
                    constants_.emplace(name, value->second);
                } else {
                    auto repr = representatives_.find(base->first);
                    representatives_.emplace(name, repr == representatives_.end() ? base->first : repr->second);
                }
                break;
            }
            base = table.find(base->second.replacedSymbol);
        }
    }
}

// Resolves one symbol name: symbols bound in the symbol dict fold to their value, "name(value)"
// forms fold to the literal, a symbol the host resolved to a constant folds to that constant, and
// anything else becomes the shared Var of this leaf (structural mask comparison relies on the
// symbol identity).
pypto::ir::ExprPtr DynamicShapeResolver::ResolveSymbol(const std::string& name, const pypto::ir::Span& span)
{
    const auto& dict = SymbolicScalarTracker::GetSymbolDict();
    auto bound = dict.find(name);
    if (bound != dict.end()) {
        return ConstInt64(bound->second, span);
    }
    auto resolved = constants_.find(name);
    if (resolved != constants_.end()) {
        return ConstInt64(resolved->second, span);
    }
    auto open = name.rfind('(');
    auto close = name.rfind(')');
    if (open != std::string::npos && close == name.size() - 1 && close > open) {
        auto literal = IntegerLiteral(name.substr(open + 1, close - open - 1));
        if (literal) {
            return ConstInt64(*literal, span);
        }
    }
    // Use the first name actually referenced in this group for the shared Var.
    auto repr = representatives_.find(name);
    const auto& key = repr == representatives_.end() ? name : repr->second;
    auto [symbol, inserted] = vars_.try_emplace(key);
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
pypto::ir::ExprPtr DynamicShapeResolver::Convert(const RawSymbolicScalarPtr& raw, const pypto::ir::Span& span)
{
    if (raw == nullptr) {
        return nullptr;
    }
    if (raw->IsImmediate()) {
        return ConstInt64(std::static_pointer_cast<RawSymbolicImmediate>(raw)->Immediate(), span);
    }
    if (raw->IsSymbol()) {
        return ResolveSymbol(std::static_pointer_cast<RawSymbolicSymbol>(raw)->Name(), span);
    }
    if (!raw->IsExpression()) {
        return nullptr;
    }
    auto expr = std::static_pointer_cast<RawSymbolicExpression>(raw);
    std::vector<pypto::ir::ExprPtr> operands;
    operands.reserve(expr->OperandList().size());
    for (const auto& operand : expr->OperandList()) {
        auto converted = Convert(operand, span);
        if (converted == nullptr) {
            return nullptr;
        }
        operands.push_back(converted);
    }
    return FoldSymbolicExpr(*expr, std::move(operands), span);
}

// Builds the valid-extent IR expr in post-INFER forms (concrete, symbolic, or min/max tree).
pypto::ir::ExprPtr DynamicShapeResolver::ValidExtent(const SymbolicScalar& scalar, const pypto::ir::Span& span)
{
    if (!scalar.IsValid()) {
        return ConstInt64(-1, span);
    }
    if (scalar.ConcreteValid()) {
        return ConstInt64(scalar.Concrete(), span);
    }
    auto converted = Convert(scalar.Raw(), span);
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

// The memref of a UB tile. PGOVF runs before address assignment, but SrcDstBufferMerge has
// assigned buffer IDs: each ID maps to a synthetic 4 GiB slot for alias analysis (equal IDs share
// a base, buffers smaller than the slot cannot overlap across different IDs).
// A full UB tile is addressed from its allocation base by the VF loads and stores. A view of a
// buffer (sub-shape or offset) keeps the alias slot of its buffer, sized to the view: dependence
// analysis must tell views of one buffer from tiles of another, and a tile reusing that buffer
// from an unrelated one.
std::optional<pypto::ir::MemRefPtr> BuildTileMemRef(const LogicalTensorPtr& tensor, const pypto::ir::Span& span)
{
    constexpr int64_t kAllocationStride = int64_t{1} << 32;
    const auto& range = tensor->memoryrange;
    const auto& bytes = tensor->GetRawTensor()->GetRawDataSize();
    if (tensor->GetMemoryTypeOriginal() != MEM_UB || range.memId < 0 || bytes <= 0 || bytes >= kAllocationStride) {
        return std::nullopt;
    }
    const bool full = range.IsEmpty() && tensor->GetShape() == tensor->GetRawTensor()->GetRawShape() &&
                      tensor->IsOffsetAllZero();
    const int64_t size = full ? bytes : tensor->GetDataSize();
    if (size <= 0 || size >= kAllocationStride) {
        return std::nullopt;
    }
    auto offset = std::make_shared<pypto::ir::ConstInt>(range.memId * kAllocationStride, pypto::ir::DataType::INT64,
                                                        span);
    return std::make_optional<pypto::ir::MemRefPtr>(
        std::make_shared<pypto::ir::MemRef>(pypto::ir::MemorySpace::Vec, offset, size, span));
}

// Adapts one tile into its view Var: N-D stays N-D (one loop per dim, innermost = vector lanes),
// the valid extents keep their dynamic symbolic form and the dynamic axes are recorded.
pypto::ir::VarPtr MakeTileVar(const LogicalTensorPtr& tensor, const pypto::ir::Span& span,
                              DynamicShapeResolver& shapeResolver, std::vector<int>& dynamicAxes)
{
    const auto& rawShape = tensor->GetShape();
    const auto& dynValid = tensor->GetDynValidShape();
    std::vector<int64_t> shape;
    shape.assign(rawShape.begin(), rawShape.end());
    std::vector<pypto::ir::ExprPtr> viewDims;
    for (size_t axis = 0; axis < rawShape.size(); axis++) {
        pypto::ir::ExprPtr dim = ConstInt64(-1, span);
        if (axis < dynValid.size()) {
            dim = shapeResolver.ValidExtent(dynValid[axis], span);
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
    return std::make_shared<pypto::ir::Var>("tile_" + std::to_string(tensor->GetMagic()), tileType, span);
}

using TileVarCache = std::unordered_map<const LogicalTensor*, std::pair<pypto::ir::VarPtr, std::vector<int>>>;

// First pass over the compute group: build the tile Vars in first-appearance order. Returns false
// (with a debug log naming the op) when an operand cannot be adapted.
bool AdaptGroupTileVars(const LeafOpGroups& groups, const pypto::ir::Span& span, TileVarCache& tileVars,
                        DynamicShapeResolver& shapeResolver, std::vector<LogicalTensorPtr>& appearanceOrder)
{
    for (auto* op : groups.computeOps) {
        for (const auto& operandList : {op->GetOOperands(), op->GetIOperands()}) {
            for (const auto& tensor : operandList) {
                auto cached = tileVars.find(tensor.get());
                if (cached != tileVars.end()) {
                    continue;
                }
                std::vector<int> dynamicAxes;
                auto var = MakeTileVar(tensor, span, shapeResolver, dynamicAxes);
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

// Classify external reads independently of the temporary UB parameters used for profiling.
struct TileBoundaryClassifier {
    std::set<const Operation*> compute;
    std::set<const Operation*> nonCompute;
    std::unordered_set<const LogicalTensor*> outCasts;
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
        if (auto* axisValue = std::any_cast<int64_t>(&axis->second)) {
            irAttrs.emplace_back("AXIS", *axisValue);
        }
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

// Classifies one tensor against a single group: external producer -> INPUT, observable product ->
// OUTPUT. Internal tiles are bound later if referenced by the selected VF body.
std::optional<CallSimdVfOpAttribute::ParamKind> ClassifyTensor(const LogicalTensorPtr& tensor,
                                                               const std::set<const Operation*>& group,
                                                               const std::set<const Operation*>& externalOps,
                                                               const std::unordered_set<const LogicalTensor*>& outCasts)
{
    if (!IntersectsOps(tensor->GetProducers(), group)) {
        return CallSimdVfOpAttribute::ParamKind::INPUT;
    }
    if (outCasts.count(tensor.get()) > 0 || IntersectsOps(tensor->GetConsumers(), externalOps)) {
        return CallSimdVfOpAttribute::ParamKind::OUTPUT;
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

// All candidates share the complete group signature, including scratch UB and dynamic extents.
pypto::ir::FunctionPtr MakeTensorFormView(LeafView& view, std::set<std::string>& usedCallees,
                                          DynamicShapeResolver& shapeResolver)
{
    auto& leaf = *view.leaf;
    const auto& groups = view.groups;
    const auto& span = leaf.span_;
    auto& tiles = view.tiles;
    TileVarCache tileVars;
    std::vector<LogicalTensorPtr> appearanceOrder;
    if (!AdaptGroupTileVars(groups, span, tileVars, shapeResolver, appearanceOrder)) {
        return nullptr;
    }
    auto classifier = MakeBoundaryClassifier(leaf, groups);
    std::vector<pypto::ir::VarPtr> internal;
    std::vector<pypto::ir::ExprPtr> boundaryReadTiles;
    for (const auto& tensor : appearanceOrder) {
        const auto& [var, axes] = tileVars.at(tensor.get());
        tiles.push_back({tensor, var, axes});
        auto kind = ClassifyTensor(tensor, classifier.compute, classifier.nonCompute, classifier.outCasts);
        if (!kind) {
            internal.push_back(var);
            continue;
        }
        CallSimdVfOpAttribute::ParamBinding binding;
        binding.kind = *kind;
        binding.dynamicValidAxes = axes;
        if (*kind == CallSimdVfOpAttribute::ParamKind::INPUT) {
            binding.operandIndex = static_cast<int>(view.iOperands.size());
            view.iOperands.push_back(tensor);
        } else {
            binding.operandIndex = static_cast<int>(view.oOperands.size());
            view.oOperands.push_back(tensor);
            boundaryReadTiles.push_back(var);
        }
        view.bindings.push_back(std::move(binding));
        view.paramVars.push_back(var);
    }
    auto paramVars = view.paramVars;
    if (paramVars.empty()) {
        return nullptr;
    }
    paramVars.insert(paramVars.end(), internal.begin(), internal.end());
    shapeResolver.AppendShapeParams(paramVars);
    auto body = std::make_shared<pypto::ir::SeqStmts>(EmitGroupStatements(groups, tileVars, span), span);
    std::vector<std::pair<std::string, std::any>> attrs;
    attrs.emplace_back(kBoundaryReadTilesAttr, std::move(boundaryReadTiles));
    return std::make_shared<const pypto::ir::Function>(UniqueCalleeName(leaf, usedCallees), std::move(paramVars),
                                                       leaf.returnTypes_, body, span,
                                                       pypto::ir::FunctionType::SIMD_TILE_VF, false, std::move(attrs));
}

// Part 1: collect the root's leaves, read the VF fusion groups of each leaf and adapt each group
// into its own tensor-form ir view.
void CollectLeafViews(Function& root, std::vector<LeafView>& views)
{
    std::set<std::string> usedCallees;
    const auto callerArgs = DynamicShapeResolver::CollectCallOpArguments(root);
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
        auto callers = callerArgs.find(leaf->GetMagicName());
        static const CallOpArguments kNoCallers;
        DynamicShapeResolver shapeResolver(*leaf, callers == callerArgs.end() ? kNoCallers : callers->second);
        for (auto& groupOps : vfGroups) {
            shapeResolver.BeginGroup();
            LeafView view;
            view.leaf = leaf;
            view.groups = groups;
            // The view covers only this group: tiles crossing the group boundary become view params.
            view.groups.computeOps = groupOps;
            view.clusterId = groupOps.front()->GetAtomicScopeId();
            view.groupOps = std::move(groupOps);
            view.view = MakeTensorFormView(view, usedCallees, shapeResolver);
            if (view.view == nullptr) {
                APASS_LOG_WARN_F(Elements::Function,
                                 "PGOVF skips VF fusion group %d of leaf function[%s]: the "
                                 "tensor-form view cannot be built (%zu ops).",
                                 view.clusterId, leaf->GetMagicName().c_str(), view.groupOps.size());
                continue;
            }
            APASS_LOG_DEBUG_F(Elements::Function,
                              "PGOVF feeds VF fusion group %d of leaf function[%s] with %zu "
                              "vector ops.",
                              view.clusterId, leaf->GetMagicName().c_str(), view.groupOps.size());
            views.push_back(std::move(view));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Restore: one group in, one OP_CALL_SIMD_VF out.
// ---------------------------------------------------------------------------------------------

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

// Reuse an operand only when it denotes the same UB slice. The operand also supplies
// runtime valid extents, so a different dynamic view needs its own descriptor.
std::optional<int> FindTileOperand(const LogicalTensors& operands, const TileParam& tile)
{
    const auto& range = tile.tensor->memoryrange;
    for (size_t i = 0; i < operands.size(); ++i) {
        const auto& other = operands[i]->memoryrange;
        if (range.memId < 0 || range.memId != other.memId || range.start != other.start || range.end != other.end) {
            continue;
        }
        const auto& lhs = operands[i]->GetDynValidShape();
        const auto& rhs = tile.tensor->GetDynValidShape();
        if (std::all_of(tile.dynamicValidAxes.begin(), tile.dynamicValidAxes.end(), [&](size_t axis) {
                return axis < lhs.size() && axis < rhs.size() && lhs[axis].Dump() == rhs[axis].Dump();
            })) {
            return static_cast<int>(i);
        }
    }
    return std::nullopt;
}

// Scratch tiles still used by the selected body need UB storage for the lifetime of the call.
void BindInternalTile(LeafView& view, const TileParam& tile)
{
    using Kind = CallSimdVfOpAttribute::ParamKind;
    CallSimdVfOpAttribute::ParamBinding binding;
    binding.dynamicValidAxes = tile.dynamicValidAxes;
    if (auto input = FindTileOperand(view.iOperands, tile)) {
        binding.kind = Kind::INPUT;
        binding.operandIndex = *input;
    } else if (auto output = FindTileOperand(view.oOperands, tile)) {
        binding.kind = Kind::OUTPUT;
        binding.operandIndex = *output;
    } else {
        binding.kind = Kind::OUTPUT;
        binding.operandIndex = static_cast<int>(view.oOperands.size());
        view.oOperands.push_back(tile.tensor);
    }
    view.bindings.push_back(std::move(binding));
    view.paramVars.push_back(tile.var);
}

void BindSelectedTiles(LeafView& view, const ReferencedVars& referenced, const DefinedVars& defs)
{
    // Unifying dynamic dimensions can rebuild a tile Var while retaining its unique name.
    std::unordered_map<std::string, pypto::ir::VarPtr> tiles;
    for (const auto& [var, handle] : referenced.handles) {
        if (!defs.defined.count(var) && std::dynamic_pointer_cast<const pypto::ir::TileType>(var->GetType())) {
            tiles.emplace(var->name_, handle);
        }
    }
    for (auto& param : view.paramVars) {
        auto it = tiles.find(param->name_);
        if (it != tiles.end()) {
            param = it->second;
            tiles.erase(it);
        }
    }
    for (auto& tile : view.tiles) {
        auto it = tiles.find(tile.var->name_);
        if (it != tiles.end()) {
            tile.var = it->second;
            BindInternalTile(view, tile);
        }
    }
}

// Keep the selected body intact and bind the free tiles before the scalar arguments.
pypto::ir::FunctionPtr BuildSimdVf(LeafView& view, const pypto::ir::FunctionPtr& output)
{
    DefinedVars defs;
    defs.VisitStmt(output->body_);
    ReferencedVars referenced;
    referenced.VisitStmt(output->body_);
    BindSelectedTiles(view, referenced, defs);
    auto params = view.paramVars;
    for (const auto& param : output->params_) {
        if (referenced.handles.count(param.get()) &&
            std::dynamic_pointer_cast<const pypto::ir::ScalarType>(param->GetType())) {
            params.push_back(param);
            defs.defined.insert(param.get());
        }
    }

    const auto scalarStart = params.size();
    for (const auto& [var, handle] : referenced.handles) {
        if (defs.defined.count(var) > 0) {
            continue;
        }
        auto scalar = std::dynamic_pointer_cast<const pypto::ir::ScalarType>(var->GetType());
        if (scalar && scalar->dtype_ == pypto::ir::DataType::INT64) {
            params.push_back(handle);
        }
    }
    std::sort(params.begin() + scalarStart, params.end(),
              [](const auto& a, const auto& b) { return a->name_ < b->name_; });
    return std::make_shared<const pypto::ir::Function>(output->name_, std::move(params), output->returnTypes_,
                                                       output->body_, output->span_, pypto::ir::FunctionType::SIMD_VF,
                                                       output->entry_, output->attrs_);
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

// Replace the original group only after its SIMD VF call has been built successfully.
size_t ApplyVFRestore(const LeafView& view, const pypto::ir::FunctionPtr& vfFunc)
{
    Function& leaf = *view.leaf;
    const auto& groupOps = view.groupOps;
    // Live op list captured before the destructive phase: the re-anchor below walks it to place the
    // VF op at the group's position (earlier restored groups may already have swapped their VF ops
    // in).
    std::vector<Operation*> liveOps = leaf.Operations(false).DuplicatedOpList();

    std::vector<int> originalOpMagics;
    std::vector<std::string> originalOpCodes;
    int64_t latencySum = 0;
    for (auto* op : groupOps) {
        originalOpMagics.push_back(op->GetOpMagic());
        originalOpCodes.push_back(OpcodeManager::Inst().GetOpcodeStr(op->GetOpcode()));
        latencySum += op->GetLatency();
    }
    Operation& firstOp = *groupOps.front();
    Operation* vfOp = nullptr;
    // The VF op is the cluster: it keeps the cluster's atomic scope so the scheduler gates it like
    // the cluster it replaces (inputs resident before launch, one scope active per core).
    const int clusterId = firstOp.GetAtomicScopeId();
    try {
        Operation& op = leaf.AddOperation(Opcode::OP_CALL_SIMD_VF, view.iOperands, view.oOperands);
        vfOp = &op;
        op.SetOpAttribute(
            std::make_shared<CallSimdVfOpAttribute>(vfFunc, view.bindings, originalOpMagics, originalOpCodes, 0));
        op.UpdateLatency(static_cast<int>(latencySum));
        op.UpdateSubgraphID(firstOp.GetSubgraphID());
        op.SetScopeInfo(firstOp.GetScopeInfo());
        op.SetAtomicScopeId(clusterId);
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
    for (auto* op : groupOps) {
        op->SetAsDeleted();
    }
    leaf.EraseOperations();
    ReAnchorVFOp(leaf, liveOps, groupOps, vfOp);

    APASS_LOG_INFO_F(Elements::Function, "PGOVF backfilled leaf function[%s]: %zu ops absorbed into 1 SIMD_VF op.",
                     leaf.GetMagicName().c_str(), groupOps.size());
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

// Each successful plugin invocation supplies the complete body for one SIMD VF call.
size_t RestoreLeafView(LeafView& view, const std::shared_ptr<PluginPassPGOVF>& plugin)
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
    if (status != SUCCESS || outFunction == nullptr) {
        APASS_LOG_WARN_F(Elements::Function, "PGOVF returned no usable result for group %d of leaf[%s].",
                         view.clusterId, leaf.GetMagicName().c_str());
        return 0;
    }
    return ApplyVFRestore(view, BuildSimdVf(view, outFunction));
}

} // namespace

bool IsPgoVfEnabled()
{
    const std::string ngKey = "global.pass." + KEY_ENABLE_PGO_VF;
    if (ConfigManagerNg::CurrentScope()->HasConfig(ngKey)) {
        return ConfigManagerNg::CurrentScope()->GetConfigAllType<bool>(ngKey);
    }
    return config::GetPassGlobalConfig(KEY_ENABLE_PGO_VF, false);
}

Status PGOVF::RunOnFunction(Function& function)
{
    if (!IsPgoVfEnabled()) {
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
    std::vector<LeafView> views; // 1. split the leaves into group views
    CollectLeafViews(function, views);
    size_t backfilled = 0;
    for (auto& view : views) { // 2. chain + 3. restore, group by group
        backfilled += RestoreLeafView(view, plugin);
    }
    APASS_LOG_INFO_F(Elements::Function,
                     "PGOVF backfilled %zu VF fusion group(s) across the leaf functions of "
                     "root function[%s].",
                     backfilled, function.GetMagicName().c_str());
    return SUCCESS;
}
} // namespace npu::tile_fwk
