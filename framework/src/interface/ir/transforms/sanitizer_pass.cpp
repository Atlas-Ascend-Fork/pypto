/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "backend/common/backend_utils.h"
#include "core/common.h"
#include "ir/kind_traits.h"
#include "ir/memory_space.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"
#include "ir/transforms/base/mutator.h"
#include "ir/transforms/base/visitor.h"
#include "ir/transforms/passes.h"
#include "ir/transforms/sanitizer_layout.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {

namespace {

// detId values live in ir/transforms/sanitizer_layout.h together with the
// record layouts -- the single wire-contract source shared with the pybind
// export and the Python replay.

// Phase record op kinds. Write side = matmul family (dst Acc tile), read side
// = L0C consumers (src Acc tile): store/store_tile/move/move_fp/insert.
// Values travel in the record; the replay classifies (write/read,
// overwrite/accumulate, bias) from the kind alone. Kind numbering is frozen
// (the wire discipline): 7/9 never travel today -- the DSL lowers store_tile
// to block.store and the frontend no longer emits move_fp -- but stay
// reserved instead of being renumbered.
enum class PhaseOpKind : uint32_t {
    Matmul = 1,
    MatmulAcc = 2,
    MatmulBias = 3,
    MatmulMx = 4,
    MatmulMxAcc = 5,
    Store = 6,
    StoreTile = 7, // reserved (never emitted; store_tile lowers to block.store)
    Move = 8,
    MoveFp = 9,  // reserved (never emitted; the frontend dropped move_fp)
    Insert = 10, // Acc->Mat insert: reads the Acc tile (src) with STPhase
};

/// Max logical tensor rank supported by the GM bounds check.
constexpr uint32_t kSanitizerMaxTensorDims = 5;
constexpr size_t kTileSliceMetadataFieldCount = 7;   // Layout, inner shape, and address metadata.
constexpr size_t kTileAddressMetadataFieldCount = 4; // Address, physical shape, and dtype bits.
constexpr char kTileAddrOp[] = "block.tile_addr";

bool IsConvTile(const ExprPtr& tile)
{
    auto type = As<TileType>(tile->GetType());
    return type != nullptr && type->hardwareInfo_.has_value() && type->hardwareInfo_->convLayout >= 0;
}

// Runtime-evaluated GetValidRow()/GetValidCol() of the tile.
ExprPtr TileDim(const ExprPtr& tile, int axis)
{
    return OpRegistry::GetInstance().Create("block.tile_valid_shape", {tile}, {{"axis", static_cast<int64_t>(axis)}},
                                            tile->span_);
}

ExprPtr Int64Const(int64_t v) { return std::make_shared<ConstInt>(v, DataType::INT64, Span::Unknown()); }

// TensorLayout code (ir/op_attr_types.h) and fractal inner block of a tile type.
struct TileLayoutDesc {
    Layout layout = Layout::ND;
    int64_t innerRows = 0;
    int64_t innerCols = 0;
};

// Mirrors the frontend slice contract: fractal 1024 uses (16, 16); otherwise NZ/ZN use 256/bits.
TileLayoutDesc TileLayoutInfo(const TypePtr& type)
{
    constexpr uint64_t kAccFractalBytes = 1024;
    TileLayoutDesc desc;
    auto tileType = As<TileType>(type);
    if (tileType == nullptr || !tileType->hardwareInfo_.has_value()) {
        return desc;
    }
    const auto& hw = *tileType->hardwareInfo_;
    desc.layout = backend::cce::GetTileTensorLayout(hw).value_or(Layout::ND);
    if (desc.layout != Layout::NZ && desc.layout != Layout::ZN) {
        return desc;
    }
    desc.innerRows = NUM_VALUE_16;
    desc.innerCols = NUM_VALUE_16;
    const int64_t bits = static_cast<int64_t>(tileType->dtype_.GetBit());
    if (hw.fractal != kAccFractalBytes && bits > 0) {
        const int64_t innerSpan = 256 / bits;
        if (desc.layout == Layout::NZ) {
            desc.innerCols = innerSpan;
        } else {
            desc.innerRows = innerSpan;
        }
    }
    return desc;
}

// ---------------------------------------------------------------------------
// SanitizerInstrumenter injects the log records (an IRMutator).
//
// Two record handlers: RecordBounds (every memory-access op -- GM
// loads/stores, tile transfers at an offset, scalar access, set_validshape
// windows) and RecordMutex (lock/unlock pairing); the op name picks the
// operand layout inside the handler. Records carry values only -- the pass
// never decides, the replay computes the detections. Declarations (make_tile,
// ptr.make_tensor) get their own declaration records at the AssignStmt hook.
// ---------------------------------------------------------------------------

class SanitizerInstrumenter : public IRMutator {
public:
    using IRMutator::VisitExpr_;
    using IRMutator::VisitStmt_;

    SanitizerInstrumenter()
    {
        // Table entries name the check the record serves, not the op spell.
        // Same-entry ops differ only in how they collect the operands (that
        // part lives inside each builder).
        auto tensorBounds = [this](const CallPtr& c) { return RecordGmAccess(c); };
        auto tileTransferBounds = [this](const CallPtr& c) {
            // move (TEXTRACT): the offset is the SOURCE extraction
            // start, the window the DESTINATION's valid shape.
            ExprPtr srcOffRow = Int64Const(0);
            ExprPtr srcOffCol = Int64Const(0);
            for (size_t i = 2; i < c->args_.size(); ++i) {
                if (auto offTuple = As<MakeTuple>(c->args_[i])) {
                    if (!offTuple->elements_.empty())
                        srcOffRow = offTuple->elements_[0];
                    if (offTuple->elements_.size() > 1)
                        srcOffCol = offTuple->elements_[1];
                    break;
                }
            }
            ExprPtr winRow = TileDim(c->args_[0], 0);
            ExprPtr winCol = TileDim(c->args_[0], 1);
            auto dst = RecordTileAccess(c, 0, Int64Const(0), Int64Const(0), winRow, winCol);
            if (IsConvTile(c->args_[1])) {
                // TEXTRACT offsets address the folded weight matrix in (K, N) coordinates.
                return dst;
            }
            auto src = RecordTileAccess(c, 1, srcOffRow, srcOffCol, winRow, winCol);
            return SeqStmts::Flatten({src, dst}, c->span_);
        };
        auto tileInsertBounds = [this](const CallPtr& c) {
            // insert (TINSERT): the offset is the DESTINATION write start,
            // the window the SOURCE's valid shape.
            ExprPtr winRow = TileDim(c->args_[1], 0);
            ExprPtr winCol = TileDim(c->args_[1], 1);
            auto src = RecordTileAccess(c, 1, Int64Const(0), Int64Const(0), winRow, winCol);
            auto dst = RecordTileAccess(c, 0, c->args_[2], c->args_[3], winRow, winCol);
            return SeqStmts::Flatten({src, dst}, c->span_);
        };
        // move_many: the tuple form has no per-pair offset, and every pair
        // copies the destination element's runtime window (the batch
        // instruction repeats one m_step x k0 transfer per element).
        auto tileManyBounds = [this](const CallPtr& c) {
            auto dstTuple = As<MakeTuple>(c->args_[0]);
            auto srcTuple = As<MakeTuple>(c->args_[1]);
            PRO_PASS_INTERNAL_CHECK(
                npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                dstTuple != nullptr && srcTuple != nullptr && dstTuple->elements_.size() == srcTuple->elements_.size())
                << "sanitizer: block.move_many expects two equal-length tuples";
            std::vector<StmtPtr> records;
            for (size_t i = 0; i < dstTuple->elements_.size(); ++i) {
                const auto& dst = dstTuple->elements_[i];
                const auto& src = srcTuple->elements_[i];
                ExprPtr winRow = TileDim(dst, 0);
                ExprPtr winCol = TileDim(dst, 1);
                records.push_back(RecordTileAccessFor(src, Int64Const(0), Int64Const(0), winRow, winCol, c->span_));
                records.push_back(RecordTileAccessFor(dst, Int64Const(0), Int64Const(0), winRow, winCol, c->span_));
            }
            return SeqStmts::Flatten(std::move(records), c->span_);
        };
        auto scalarBounds = [this](const CallPtr& c) { return RecordScalarAccess(c); };
        auto tileSlice = [this](const CallPtr& c) { return RecordSubview(c); };
        auto validshapeBounds = [this](const CallPtr& c) { return RecordValidShape(c); };
        auto mutexPairing = [this](const CallPtr& c) { return RecordMutex(c); };
        auto tileOverlapDecl = [this](const CallPtr& c) { return CollectMakeTile(c); };
        auto viewSourceDecl = [this](const CallPtr& c) { return CollectMakeTensor(c); };
        // unit_flag phase records. The matmul family carries no other record
        // (bounds live on the load/move side); the read side composes with
        // the existing GM/tile-transfer records so one op emits both.
        auto phaseMatmul = [this](const CallPtr& c) {
            return RecordPhase(c, c->args_.size() == 4 ? PhaseOpKind::MatmulBias : PhaseOpKind::Matmul, 0);
        };
        auto phaseMatmulAcc = [this](const CallPtr& c) { return RecordPhase(c, PhaseOpKind::MatmulAcc, 0, 1); };
        auto phaseMatmulMx = [this](const CallPtr& c) { return RecordPhase(c, PhaseOpKind::MatmulMx, 0); };
        auto phaseMatmulMxAcc = [this](const CallPtr& c) { return RecordPhase(c, PhaseOpKind::MatmulMxAcc, 0, 1); };
        // sync_src/sync_dst pairing: one record per call (the flag event is a
        // one-way signal, not a resource), grouped by (region, pipes, event).
        auto syncRecord = [this](const CallPtr& c) { return RecordSync(c); };
        auto gmAndPhaseStore = [this, tensorBounds](const CallPtr& c) {
            auto gm = tensorBounds(c);
            auto phase = RecordPhase(c, PhaseOpKind::Store, 1);
            if (gm == nullptr)
                return phase;
            if (phase == nullptr)
                return gm;
            return SeqStmts::Flatten({gm, phase}, c->span_);
        };
        auto tileAndPhaseMove = [this, tileTransferBounds](const CallPtr& c) {
            auto bounds = tileTransferBounds(c);
            auto phase = RecordPhase(c, PhaseOpKind::Move, 1);
            if (phase == nullptr)
                return bounds;
            return SeqStmts::Flatten({bounds, phase}, c->span_);
        };
        // insert reads the Acc tile (src, Acc->Mat) with STPhase: compose the
        // tile-bounds record with the phase record, like store/move.
        auto tileAndPhaseInsert = [this, tileInsertBounds](const CallPtr& c) {
            auto bounds = tileInsertBounds(c);
            auto phase = RecordPhase(c, PhaseOpKind::Insert, 1);
            if (phase == nullptr)
                return bounds;
            return SeqStmts::Flatten({bounds, phase}, c->span_);
        };

        opRecords_ = {
            {"block.make_mutex_tile", tileOverlapDecl},
            {"ptr.make_tensor", viewSourceDecl},
            {"block.load", tensorBounds},
            {"block.store", gmAndPhaseStore},
            {"block.move", tileAndPhaseMove},
            {"block.move_many", tileManyBounds},
            {"block.insert", tileAndPhaseInsert},
            {"block.subview", tileSlice},
            {"block.getval", scalarBounds},
            {"block.setval", scalarBounds},
            {"block.atomic_rmw", scalarBounds},
            {"block.atomic_cas", scalarBounds},
            {"block.atomic_load", scalarBounds},
            {"block.atomic_store", scalarBounds},
            {"simt.atomic_add", scalarBounds},
            {"simt.atomic_sub", scalarBounds},
            {"simt.atomic_exch", scalarBounds},
            {"simt.atomic_max", scalarBounds},
            {"simt.atomic_min", scalarBounds},
            {"simt.atomic_inc", scalarBounds},
            {"simt.atomic_dec", scalarBounds},
            {"simt.atomic_cas", scalarBounds},
            {"simt.atomic_and", scalarBounds},
            {"simt.atomic_or", scalarBounds},
            {"simt.atomic_xor", scalarBounds},
            {"block.set_validshape", validshapeBounds},
            {"system.mutex_lock_dyn", mutexPairing},
            {"system.mutex_unlock_dyn", mutexPairing},
            {"system.sync_src_dyn", syncRecord},
            {"system.sync_dst_dyn", syncRecord},
            {"block.matmul", phaseMatmul},
            {"block.matmul_acc", phaseMatmulAcc},
            {"block.matmul_mx", phaseMatmulMx},
            {"block.matmul_mx_acc", phaseMatmulMxAcc},
        };
    }

    ProgramPtr Instrument(ProgramPtr program);

private:
    // -- Layer 1: traversal hooks -------------------------------------------
    ExprPtr VisitExpr_(const CallPtr& op) override;
    StmtPtr VisitStmt_(const AssignStmtPtr& op) override;
    // ------------------------------------------------------------------------

    // Record builders shared by the table entries: every entry produces its
    // records through these, varying only how it collects the operands.
    // RecordGmAccess: GM loads/stores (per-dim record). RecordTileAccess:
    // one tile record (dims from the access-site type, caller supplies the
    // offset and window expressions). RecordMutex: one record per mutex id.
    StmtPtr RecordGmAccess(const CallPtr& call);
    StmtPtr RecordTileAccess(const CallPtr& call, uint32_t tileArgIdx, const ExprPtr& offRow, const ExprPtr& offCol,
                             const ExprPtr& winRow, const ExprPtr& winCol);
    // Same record for a tile expression that is not a direct call argument (the
    // block.move_many tuple elements).
    StmtPtr RecordTileAccessFor(const ExprPtr& tile, const ExprPtr& offRow, const ExprPtr& offCol,
                                const ExprPtr& winRow, const ExprPtr& winCol, const Span& span);
    // Tile slice records: one per block.subview call, judged by the replay.
    StmtPtr RecordSubview(const CallPtr& call);
    StmtPtr RecordMutex(const CallPtr& call);
    // sync_src/sync_dst record: event_id (runtime expr from args[0]) +
    // set_pipe/wait_pipe kwargs + is_src flag. Frontend already validates
    // pipe combos and the [0,7] event range at compile time; the runtime
    // pairing/alternation is what this record feeds.
    StmtPtr RecordSync(const CallPtr& call);
    // unit_flag phase record: op_kind + phase kwarg (Unspecified when absent)
    // + the Acc tile's memref addr expressions as the runtime acc_addr /
    // acc_src_addr identity. acc_tile_idx picks the tile whose address lands
    // in acc_addr (0 = matmul dst, 1 = store/move src); acc_src_idx names
    // matmul_acc's accumulator source arg, or -1 when the op has no separate
    // accumulator source. Accumulating ops also carry both tiles' current
    // valid_shape for the in-place contract.
    StmtPtr RecordPhase(const CallPtr& call, PhaseOpKind kind, uint32_t accTileIdx, int32_t accSrcIdx = -1);
    StmtPtr RecordScalarAccess(const CallPtr& call);
    StmtPtr RecordValidShape(const CallPtr& call);
    // Op name -> record functions. Same-handler ops (load/store) share one
    // entry; per-op differences live in the collected operands only.
    using RecordFunc = std::function<StmtPtr(const CallPtr&)>;
    std::unordered_map<std::string, RecordFunc> opRecords_;
    // Declaration records (table entries like every other op). The
    // make_tile builder reads the assigned variable's type from
    // targetType_ (set by the AssignStmt hook: the call's own args[0]
    // types as the TileType *constructor* expression, not a Tile).
    StmtPtr CollectMakeTile(const CallPtr& call);
    StmtPtr CollectMakeTensor(const CallPtr& call);
    // Table lookup for the op call hooks.
    StmtPtr RecordForCall(const CallPtr& call);
    // Keep the original Tile expression so the backend can read the runtime
    // Tile object data() address after normal TileGroup lowering.
    ExprPtr RuntimeTileAddr(const ExprPtr& tile) const;
    // Collection helpers shared by the record builders.
    // Declared tile dims (static by frontend contract); nullptr when the
    // expression is not a Tile.
    std::pair<int64_t, int64_t> TileDims(const ExprPtr& tile);
    // Whole-shape element count as an expression product (static and
    // dynamic dims alike travel in the record).
    ExprPtr ShapeProduct(const ShapedTypePtr& type, const Span& span);

    StmtPtr MakeLogStmt(uint32_t detId, std::vector<ExprPtr> fields, const Span& span);

    // Selected log region and capacity for the function currently being visited.
    ExprPtr logRegion_;
    ExprPtr capacityParam_;
    std::unordered_set<std::string> simtVfCalleeNames_;
    // Type of the current AssignStmt target (set by the hook, read by the
    // make_tile builder; empty for result-discarding assignments).
    TypePtr targetType_;
    // Frontend let/SSA bindings needed to resolve TileGroup tuple fields while
    // building sanitizer-only address expressions.
    // Per-program make_tile call-site discriminator for the overlap dedup.
    uint32_t tileDeclCounter_ = 0;
};

ExprPtr SanitizerInstrumenter::VisitExpr_(const CallPtr& op)
{
    auto call = As<Call>(IRMutator::VisitExpr_(op));
    const bool is_launch = call->name_ == "simt.launch";
    if (!is_launch && simtVfCalleeNames_.count(call->name_) == 0) {
        return call;
    }

    auto args = call->args_;
    args.push_back(logRegion_);
    args.push_back(capacityParam_);
    if (is_launch) {
        return OpRegistry::GetInstance().Create(call->name_, args, call->kwargs_, call->span_);
    }
    // User SIMT callees are functions, not registered operators.
    return std::make_shared<Call>(call->name_, std::move(args), call->kwargs_, call->GetType(), call->span_);
}

StmtPtr SanitizerInstrumenter::RecordForCall(const CallPtr& call)
{
    auto it = opRecords_.find(call->name_);
    return (it == opRecords_.end()) ? nullptr : it->second(call);
}

// AssignStmt dispatches both result-discarding and value-producing ops:
// (getval...) and the declaration builders (make_tile / make_tensor) are
// all table entries; the hook knows nothing about names.
StmtPtr SanitizerInstrumenter::VisitStmt_(const AssignStmtPtr& op)
{
    auto newStmt = IRMutator::VisitStmt_(op);
    targetType_ = op->targets_.size() == 1 ? op->targets_.front()->GetType() : nullptr;
    auto call = As<Call>(op->value_);
    if (call != nullptr) {
        auto record = RecordForCall(call);
        if (record != nullptr)
            newStmt = SeqStmts::Flatten({record, newStmt}, op->span_);
    }
    targetType_ = nullptr;
    return newStmt;
}

ExprPtr SanitizerInstrumenter::RuntimeTileAddr(const ExprPtr& tile) const
{
    auto tileType = As<TileType>(tile->GetType());
    if (tileType == nullptr || !tileType->memref_.has_value() || *tileType->memref_ == nullptr) {
        return nullptr;
    }
    // Keep the tile expression intact. The CCE backend evaluates it after the
    // existing TileGroup/MakeTuple lowering and calls data() on that runtime
    // Tile object, so dynamic indices and control-flow-selected groups follow
    // the same path as the original operation.
    // Use the registry so block.tile_addr type deduction validates the Tile operand.
    return OpRegistry::GetInstance().Create(kTileAddrOp, {tile}, tile->span_);
}

// ---------------------------------------------------------------------------
// Record functions: collect the operands, hand fields to MakeLogStmt
// ---------------------------------------------------------------------------

// Collection helpers shared by the record builders.

std::pair<int64_t, int64_t> SanitizerInstrumenter::TileDims(const ExprPtr& tile)
{
    auto tileType = As<TileType>(tile->GetType());
    if (tileType == nullptr)
        return {-1, -1};
    auto dim0 = As<ConstInt>(tileType->shape_[0]);
    auto dim1 = As<ConstInt>(tileType->shape_[1]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, dim0 != nullptr && dim1 != nullptr)
        << "sanitizer: tile shape dims must be static in TileDims";
    return {dim0->value_, dim1->value_};
}

ExprPtr SanitizerInstrumenter::ShapeProduct(const ShapedTypePtr& type, const Span& span)
{
    ExprPtr numel = Int64Const(1);
    for (const auto& d : type->shape_)
        numel = MakeMul(numel, d, span);
    return numel;
}

// Unified exit of every record function: assembles the block.sanitizer_log
// call (detId + fields + hidden log params + source line). The field
// count is checked against the shared wire layout (sanitizer_layout.h) so
// an encoder/replay drift fails the build here, not as a decode error.
StmtPtr SanitizerInstrumenter::MakeLogStmt(uint32_t detId, std::vector<ExprPtr> fields, const Span& span)
{
    const SanitizerRecordLayout* desc = FindSanitizerRecordLayout(detId);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            desc != nullptr && fields.size() + 1 == desc->wire_count)
        << "sanitizer: det " << detId << " record fields (" << fields.size() << ") do not match the wire layout ("
        << (desc != nullptr ? desc->wire_count - 1 : 0) << " expected)";
    std::vector<ExprPtr> args;
    // Record head: magic in the high 16 bits, detId in the low 16 -- the
    // decoder dispatches on the detId half and self-verifies the magic.
    args.push_back(Int64Const(SanitizerRecordHead(detId)));
    args.insert(args.end(), std::make_move_iterator(fields.begin()), std::make_move_iterator(fields.end()));
    args.push_back(logRegion_);
    args.push_back(capacityParam_);
    // Source line for the replay report; the file comes from the Python
    // side, which knows the kernel's source path.
    args.push_back(Int64Const(static_cast<int64_t>(span.BeginLine())));
    auto call = OpRegistry::GetInstance().Create("block.sanitizer_log", args, span);
    return std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, Span::Unknown());
}

// All function modes record coordinate bounds per axis; explicit scalar offsets retain linear records.
StmtPtr SanitizerInstrumenter::RecordScalarAccess(const CallPtr& call)
{
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, call->args_.size() >= 0x2)
        << "sanitizer: " << call->name_ << " requires (container, offset)";
    const auto& container = call->args_[0];
    if (const auto& coordinates = As<MakeTuple>(call->args_[1])) {
        const bool is_tile = As<TileType>(container->GetType()) != nullptr;
        auto tensor_type = As<TensorType>(container->GetType());
        std::vector<StmtPtr> records;
        for (size_t axis = 0; axis < coordinates->elements_.size(); ++axis) {
            const auto& index = coordinates->elements_[axis];
            ExprPtr bound = is_tile ? TileDim(container, static_cast<int>(axis)) : tensor_type->shape_[axis];
            auto index_scalar = As<ScalarType>(index->GetType());
            PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, index_scalar != nullptr)
                << "sanitizer: scalar coordinate must be an integer scalar";
            std::vector<ExprPtr> fields = {
                Int64Const(is_tile),
                Int64Const(axis),
                Int64Const(index_scalar->dtype_.IsUnsignedInt()),
            };
            for (const auto& value : {index, bound}) {
                auto bits = MakeCast(value, DataType::UINT64, call->span_);
                auto mask = std::make_shared<ConstInt>(0xFFFFFFFFLL, DataType::UINT64, call->span_);
                auto shift = std::make_shared<ConstInt>(32, DataType::UINT64, call->span_);
                fields.push_back(MakeBitAnd(bits, mask, call->span_));
                fields.push_back(MakeBitShiftRight(bits, shift, call->span_));
            }
            records.push_back(
                MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::ScalarAxis), std::move(fields), call->span_));
        }
        return SeqStmts::Flatten(std::move(records), call->span_);
    }
    auto [tileDim0, tileDim1] = TileDims(container);
    if (tileDim0 >= 0) {
        std::vector<ExprPtr> fields;
        fields.push_back(Int64Const(tileDim0));
        fields.push_back(Int64Const(tileDim1));
        fields.push_back(call->args_[1]);
        return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::TileScalar), std::move(fields), call->span_);
    }
    auto tensorType = As<TensorType>(container->GetType());
    if (tensorType == nullptr)
        return nullptr;
    // Linear bound: the whole-tensor element count as an expression product
    // (static and dynamic dims alike travel in the record). Same length as
    // the per-dim GM record (one det owns one format): shape slots zero,
    // acc_row carries the count, no window axes (the scalar branch of the
    // replay never reads them).
    ExprPtr numel = ShapeProduct(tensorType, call->span_);
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(0)); // ndim = 0: linear-offset access
    fields.push_back(call->args_[1]);
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims - 1; ++i)
        fields.push_back(Int64Const(0));
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i)
        fields.push_back(Int64Const(0)); // shape slots (length only)
    fields.push_back(numel);
    fields.push_back(Int64Const(1));
    fields.push_back(Int64Const(-1)); // win_ax0: unused by the linear branch
    fields.push_back(Int64Const(-1)); // win_ax1
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::GmAccess), std::move(fields), call->span_);
}

// set_validshape: window being set vs the declared dims (constant windows
// included -- everything is judged by the replay).
StmtPtr SanitizerInstrumenter::RecordValidShape(const CallPtr& call)
{
    if (call->args_.size() != 0x3)
        return nullptr;
    auto [dim0, dim1] = TileDims(call->args_[0]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, dim0 >= 0)
        << "sanitizer: set_validshape target must be a Tile";
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(dim0));
    fields.push_back(Int64Const(dim1));
    fields.push_back(Int64Const(0));
    fields.push_back(Int64Const(0));
    fields.push_back(call->args_[1]);
    fields.push_back(call->args_[2]);
    fields.insert(fields.end(), kTileSliceMetadataFieldCount, Int64Const(-1));
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::TileAccess), std::move(fields), call->span_);
}

StmtPtr SanitizerInstrumenter::RecordGmAccess(const CallPtr& call)
{
    // Operand positions follow the shared access-op contract; the offsets are
    // always a MakeTuple (frontend normalizes, CCE codegen CHECKs the same).
    auto indices = backend::cce::ResolveAccessArgIndices(call->name_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            indices.tensorArgIdx >= 0 && indices.tileArgIdx >= 0 && indices.offsetsArgIdx >= 0)
        << "sanitizer: no access-arg contract for op " << call->name_;
    ExprPtr tensor = call->args_[indices.tensorArgIdx];
    ExprPtr tile = call->args_[indices.tileArgIdx];
    auto tensorType = As<TensorType>(tensor->GetType());
    if (IsConvTile(tile) || (call->name_ == "block.store" && backend::cce::IsConvTensorType(tensorType))) {
        // The GM window of a convolution transfer depends on its layout.
        return nullptr;
    }
    auto offTuple = As<MakeTuple>(call->args_[indices.offsetsArgIdx]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, offTuple != nullptr)
        << "sanitizer: " << call->name_ << " offsets must be a MakeTuple";

    // Fields: ndim, off[5] (padded), shape[5] (padded), acc_row/acc_col.
    // The tensor shape comes from the access-site TensorType -- static dims
    // are ConstInt, dynamic dims are Var expressions the codegen resolves to
    // the ABI scalars, so the record carries the runtime truth with no host
    // id<->shape mapping (aliases and dynamic dims included).
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, tensorType != nullptr)
        << "sanitizer: " << call->name_ << " tensor operand must be a Tensor";
    uint32_t ndim = std::min<uint32_t>(static_cast<uint32_t>(offTuple->elements_.size()), kSanitizerMaxTensorDims);
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(ndim));
    // Offsets (up to 5, pad with 0).
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i) {
        if (i < offTuple->elements_.size()) {
            fields.push_back(offTuple->elements_[i]);
        } else {
            fields.push_back(Int64Const(0));
        }
    }
    // Shape dims aligned with the offsets (same alignment as the replay's
    // trailing-dim windowing; dynamic dims travel as expressions).
    uint32_t rank = std::min<uint32_t>(static_cast<uint32_t>(tensorType->shape_.size()), kSanitizerMaxTensorDims);
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i) {
        uint32_t dim = (rank <= ndim) ? i : (ndim - rank) + i; // leading dims dropped
        fields.push_back(dim < rank ? tensorType->shape_[dim] : Int64Const(0));
    }
    // The tile's two valid-shape windows land on the tensor axes named by
    // win_ax0/win_ax1 (-1: that tile dim maps to no axis). Axis resolution
    // follows the frontend's order decomposition (ascending tile_dims +
    // is_transpose, reconstructed here) and the generic trailing-axes default.
    ExprPtr accRow = TileDim(tile, 0);
    ExprPtr accCol = TileDim(tile, 1);
    int32_t winAx0 = -1;
    int32_t winAx1 = -1;
    if (ndim == 1) {
        // Rank-1: the whole tile projects onto the single axis -- one tile
        // dim is statically 1, so the valid-shape product is the access
        // length whichever side is degenerate. acc_col carries no window of
        // its own (win_ax1 stays -1); write 1 so the report reads naturally.
        winAx0 = 0;
        accRow = MakeMul(accRow, accCol, call->span_);
        accCol = Int64Const(1);
    } else {
        std::vector<int> tileDims;
        if (call->HasKwarg("tile_dims")) {
            tileDims = call->GetKwarg<std::vector<int>>("tile_dims");
        } else {
            tileDims = {static_cast<int>(ndim) - 2, static_cast<int>(ndim) - 1};
        }
        if (tileDims.size() != 0x2) {
            return nullptr;
        }
        // Rebuild the original order: tile_dims is ascending, is_transpose
        // swapped it, so the first tile dim owned the second axis.
        if (call->GetKwarg<bool>("is_transpose", false)) {
            winAx0 = tileDims[1];
            winAx1 = tileDims[0];
        } else {
            winAx0 = tileDims[0];
            winAx1 = tileDims[1];
        }
        // MX scale tiles store one physical phase pair per logical matrix
        // element. The backend lowering expands A's second dimension or B's
        // first dimension by two; replay must compare logical group counts
        // against the GM tensor and keep the phase pair out of that window.
        const auto layout = backend::cce::MXLoadLayoutName(call);
        if (layout.find("MX_A_") != std::string::npos) {
            accCol = MakeFloorDiv(accCol, Int64Const(NUM_VALUE_2), call->span_);
        } else if (layout.find("MX_B_") != std::string::npos) {
            accRow = MakeFloorDiv(accRow, Int64Const(NUM_VALUE_2), call->span_);
        }
    }
    fields.push_back(std::move(accRow));
    fields.push_back(std::move(accCol));
    fields.push_back(Int64Const(winAx0));
    fields.push_back(Int64Const(winAx1));
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::GmAccess), std::move(fields), call->span_);
}

StmtPtr SanitizerInstrumenter::RecordTileAccess(const CallPtr& call, uint32_t tileArgIdx, const ExprPtr& offRow,
                                                const ExprPtr& offCol, const ExprPtr& winRow, const ExprPtr& winCol)
{
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, tileArgIdx < call->args_.size())
        << "sanitizer: missing tile operand at " << tileArgIdx;
    return RecordTileAccessFor(call->args_[tileArgIdx], offRow, offCol, winRow, winCol, call->span_);
}

StmtPtr SanitizerInstrumenter::RecordTileAccessFor(const ExprPtr& tile, const ExprPtr& offRow, const ExprPtr& offCol,
                                                   const ExprPtr& winRow, const ExprPtr& winCol, const Span& span)
{
    // Dims come from the access-site tile type -- what the codegen
    // instantiates the transfer with, i.e. the runtime truth of the access.
    // This keeps the bound check independent of the tile table (overlap-scan
    // only) and lets group cursors record: unresolvable name, known type.
    auto [dim0, dim1] = TileDims(tile);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, dim0 >= 0)
        << "sanitizer: tile operand must be a Tile";
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(dim0));
    fields.push_back(Int64Const(dim1));
    fields.push_back(offRow);
    fields.push_back(offCol);
    fields.push_back(winRow);
    fields.push_back(winCol);
    fields.insert(fields.end(), kTileSliceMetadataFieldCount, Int64Const(-1));
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::TileAccess), std::move(fields), span);
}

// block.subview slice record: UB/L1/L0C; the scalar-offset VF form has no window and is skipped.
StmtPtr SanitizerInstrumenter::RecordSubview(const CallPtr& call)
{
    auto tileType = As<TileType>(call->args_[0]->GetType());
    if (tileType == nullptr || !tileType->memref_.has_value() || *tileType->memref_ == nullptr)
        return nullptr;
    const auto space = (*tileType->memref_)->GetMemorySpace();
    if (space != MemorySpace::Vec && space != MemorySpace::Mat && space != MemorySpace::Acc)
        return nullptr;
    auto offTuple = As<MakeTuple>(call->args_[1]);
    auto winTuple = As<MakeTuple>(call->args_[2]);
    if (offTuple == nullptr || winTuple == nullptr)
        return nullptr;
    // Record the parent's runtime valid_shape as the window bound for replay.
    const auto layoutDesc = TileLayoutInfo(call->args_[0]->GetType());
    std::vector<ExprPtr> fields;
    fields.push_back(TileDim(call->args_[0], 0));
    fields.push_back(TileDim(call->args_[0], 1));
    fields.push_back(offTuple->elements_[0]);
    fields.push_back(offTuple->elements_[1]);
    fields.push_back(winTuple->elements_[0]);
    fields.push_back(winTuple->elements_[1]);
    fields.push_back(Int64Const(static_cast<int64_t>(layoutDesc.layout)));
    fields.push_back(Int64Const(layoutDesc.innerRows));
    fields.push_back(Int64Const(layoutDesc.innerCols));
    if (layoutDesc.layout == Layout::ND || layoutDesc.layout == Layout::DN) {
        fields.push_back(RuntimeTileAddr(call->args_[0]));
        fields.push_back(tileType->shape_[0]);
        fields.push_back(tileType->shape_[1]);
        fields.push_back(Int64Const(tileType->dtype_.GetBit()));
    } else {
        fields.insert(fields.end(), kTileAddressMetadataFieldCount, Int64Const(-1));
    }
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::TileAccess), std::move(fields), call->span_);
}

StmtPtr SanitizerInstrumenter::RecordMutex(const CallPtr& call)
{
    bool isLock = (call->name_ == "system.mutex_lock_dyn");
    int pipe = call->GetKwarg<int>("pipe", 0);
    std::vector<StmtPtr> logs;
    auto recordMutexId = [&](const ExprPtr& mutexId) {
        std::vector<ExprPtr> fields;
        fields.push_back(mutexId);
        fields.push_back(Int64Const(pipe));
        fields.push_back(Int64Const(isLock ? 1 : 0));
        logs.push_back(
            MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::MutexAccess), std::move(fields), call->span_));
    };

    recordMutexId(call->args_[0]);
    return SeqStmts::Flatten(std::move(logs), call->span_);
}

StmtPtr SanitizerInstrumenter::RecordPhase(const CallPtr& call, PhaseOpKind kind, uint32_t accTileIdx,
                                           int32_t accSrcIdx)
{
    // Phase records serve the unit_flag (AccPhase/STPhase) pairing check.
    // Read side (store/move/insert) records are emitted for EVERY call whose
    // source tile lives in Acc -- including phase-less ones, whose
    // Unspecified marker is what lets the replay separate "read without
    // phase" (mixed-sync A-1) from "no read at all" (dangling C-T1). Ops
    // whose operand is not an Acc tile are unrelated to unit_flag: no record.
    // The acc_addr field is the runtime Tile object data() expression, so
    // pairing groups use the true block identity for plain tiles and TileGroups.
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accTileIdx < call->args_.size())
        << "sanitizer: " << call->name_ << " phase record tile index " << accTileIdx << " out of range [0, "
        << call->args_.size() << ")";
    auto tileType = As<TileType>(call->args_[accTileIdx]->GetType());
    if (tileType == nullptr)
        return nullptr;
    auto memref = tileType->memref_.has_value() ? *tileType->memref_ : nullptr;
    if (memref == nullptr)
        return nullptr;
    if (memref->GetMemorySpace() != MemorySpace::Acc)
        return nullptr;
    int phase = 0; // AccPhase/STPhase: Unspecified = 0, Partial = 1, Final = 2
    if (call->HasKwarg("phase")) {
        phase = call->GetKwarg<int>("phase");
    }
    auto accAddr = RuntimeTileAddr(call->args_[accTileIdx]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accAddr != nullptr)
        << "sanitizer: Acc tile has no resolvable phase address";
    ExprPtr accSrcAddr = Int64Const(-1);
    // Non-accumulating operations have no pair of tile views to compare.
    std::vector<ExprPtr> accValidShapes(NUM_VALUE_4, Int64Const(-1));
    if (accSrcIdx >= 0) {
        const auto srcIdx = static_cast<uint32_t>(accSrcIdx);
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, srcIdx < call->args_.size())
            << "sanitizer: " << call->name_ << " accumulator source index " << srcIdx << " out of range [0, "
            << call->args_.size() << ")";
        auto accType = As<TileType>(call->args_[srcIdx]->GetType());
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accType != nullptr)
            << "sanitizer: " << call->name_ << " accumulator source is not a Tile";
        auto accMemref = accType->memref_.has_value() ? *accType->memref_ : nullptr;
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accMemref != nullptr)
            << "sanitizer: " << call->name_ << " accumulator source has no memref";
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                                accMemref->GetMemorySpace() == MemorySpace::Acc)
            << "sanitizer: " << call->name_ << " accumulator source is not in Acc memory";
        accSrcAddr = RuntimeTileAddr(call->args_[srcIdx]);
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, accSrcAddr != nullptr)
            << "sanitizer: accumulator source has no resolvable phase address";
        const auto& dst = call->args_[accTileIdx];
        const auto& src = call->args_[srcIdx];
        // valid_shape can change after declaration or through a TileGroup slot.
        accValidShapes = {TileDim(dst, 0), TileDim(dst, 1), TileDim(src, 0), TileDim(src, 1)};
    }
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(static_cast<int64_t>(kind)));
    fields.push_back(Int64Const(phase));
    fields.push_back(std::move(accAddr));
    fields.push_back(accSrcAddr);
    fields.insert(fields.end(), accValidShapes.begin(), accValidShapes.end());
    auto log = MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::PhaseAccess), std::move(fields), call->span_);
    return log;
}

StmtPtr SanitizerInstrumenter::RecordSync(const CallPtr& call)
{
    // sync is a one-way signal dependency (src sets the flag once, dst waits
    // for it and clears it): the replay pairs records per
    // (region, set_pipe, wait_pipe, event_id) key with strict alternation.
    // All three key fields travel in the record -- the event id as the args[0]
    // runtime expression (the frontend allows an integer Scalar), the pipes as
    // compile-time enum values. Parameter-mismatched src/dst fall into
    // different groups and surface as unpaired endpoints, so no separate
    // cross-comparison is needed.
    bool isSrc = (call->name_ == "system.sync_src_dyn");
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, !call->args_.empty())
        << "sanitizer: " << call->name_ << " requires the event_id argument";
    int setPipe = call->GetKwarg<int>("set_pipe");
    int waitPipe = call->GetKwarg<int>("wait_pipe");
    std::vector<ExprPtr> fields;
    fields.push_back(call->args_[0]); // event_id (runtime expression)
    fields.push_back(Int64Const(setPipe));
    fields.push_back(Int64Const(waitPipe));
    fields.push_back(Int64Const(isSrc ? 1 : 0));
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::SyncAccess), std::move(fields), call->span_);
}

StmtPtr SanitizerInstrumenter::CollectMakeTile(const CallPtr& call)
{
    // make_tile: the assigned variable's type (targetType_, set by the
    // AssignStmt hook) carries the TileType; addr
    // comes from the resolved MemRef, whose size preserves explicit physical
    // spans and layout padding. Emits a
    // declaration record for the overlap scan; the replay dedups identical
    // re-registrations (the top-level statements are copied into both
    // programs of one kernel) by (addr, size, space, decl_idx, line) --
    // same-statement copies share the decl_idx, distinct same-range tiles
    // keep both records and are exactly what the scan must report.
    auto tileType = As<TileType>(targetType_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            tileType != nullptr && tileType->shape_.size() >= 0x2)
        << "sanitizer: make_tile value must be a 2-D TileType";
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR,
                            tileType->memref_.has_value() && *tileType->memref_ != nullptr)
        << "sanitizer: make_tile requires a resolved MemRef (frontend enforces addr)";
    int64_t sz = 1;
    for (const auto& d : tileType->shape_) {
        auto c = As<ConstInt>(d);
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, c != nullptr)
            << "sanitizer: make_tile tile shape dims must be static";
        sz *= c->value_;
    }
    auto memref = *tileType->memref_;
    auto addrConst = As<ConstInt>(memref->addr_);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, addrConst != nullptr)
        << "sanitizer: make_tile memref address must be a constant integer";
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, memref->size_ > 0)
        << "sanitizer: make_tile memref size must be positive, got " << memref->size_;
    // Use the resolved MemRef footprint rather than shape*dtype.  The MemRef
    // preserves explicit spans and physical NZ/fractal padding.
    std::vector<ExprPtr> fields;
    fields.push_back(Int64Const(addrConst->value_));
    fields.push_back(Int64Const(static_cast<int64_t>(memref->size_)));
    fields.push_back(Int64Const(static_cast<int64_t>(memref->GetMemorySpace())));
    fields.push_back(Int64Const(sz));                 // element count (report display)
    fields.push_back(Int64Const(++tileDeclCounter_)); // call-site discriminator
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::TileDecl), std::move(fields), call->span_);
}

StmtPtr SanitizerInstrumenter::CollectMakeTensor(const CallPtr& call)
{
    // ptr.make_tensor: args = [ptr_or_tensor, shape_tuple, stride_tuple].
    // The view shares its source's storage, so the op contract ("all accesses
    // must stay inside the source") is checked at declaration time with one
    // ViewShape record carrying expressions only (design principle: every
    // check value travels in the record): the declared dims, the byte
    // footprint sum((dim-1)*stride) + 1 scaled by the view dtype width, and
    // the source's byte capacity (a raw-pointer source records -1: no known
    // bound). Nothing is registered -- the replay needs no host-side view
    // table.
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, call->args_.size() >= 0x2)
        << "sanitizer: ptr.make_tensor requires (ptr, shape)";
    auto shapeTuple = As<MakeTuple>(call->args_[1]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, shapeTuple != nullptr)
        << "sanitizer: ptr.make_tensor shape must be a MakeTuple";
    auto strideTuple = As<MakeTuple>(call->args_[2]);
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, strideTuple != nullptr)
        << "sanitizer: ptr.make_tensor stride must be a MakeTuple";
    PRO_PASS_INTERNAL_CHECK(
        npu::tile_fwk::InternalError::PASS_INNER_ERROR,
        strideTuple->elements_.empty() || strideTuple->elements_.size() == shapeTuple->elements_.size())
        << "sanitizer: ptr.make_tensor stride rank (" << strideTuple->elements_.size() << ") must match shape rank ("
        << shapeTuple->elements_.size() << ")";

    // Byte footprint expression: (sum((dim-1)*stride) + 1) * elem_bytes, with
    // an omitted stride read as the compact row-major product of inner dims.
    DataType viewDtype;
    if (call->HasKwarg("dtype")) {
        viewDtype = call->GetKwarg<DataType>("dtype");
    } else if (auto srcShaped = As<ShapedType>(call->args_[0]->GetType())) {
        viewDtype = srcShaped->dtype_;
    } else {
        auto srcPtr = As<PtrType>(call->args_[0]->GetType());
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, srcPtr != nullptr)
            << "sanitizer: ptr.make_tensor source must be a Ptr or Tensor";
        viewDtype = ExtractPtrElemDataType(srcPtr);
    }
    int64_t elemBytes = std::max<int64_t>(1, static_cast<int64_t>(viewDtype.GetBit()) / 8);
    auto strideOf = [&](size_t i) -> ExprPtr {
        if (i < strideTuple->elements_.size())
            return strideTuple->elements_[i];
        ExprPtr product = Int64Const(1);
        for (size_t j = i + 1; j < shapeTuple->elements_.size(); ++j)
            product = MakeMul(product, shapeTuple->elements_[j], call->span_);
        return product;
    };
    ExprPtr fpElems = Int64Const(1);
    for (size_t i = 0; i < shapeTuple->elements_.size(); ++i) {
        ExprPtr term = MakeMul(MakeSub(shapeTuple->elements_[i], Int64Const(1), call->span_), strideOf(i), call->span_);
        fpElems = MakeAdd(fpElems, term, call->span_);
    }
    ExprPtr fpBytes = MakeMul(fpElems, Int64Const(elemBytes), call->span_);

    // Prefer the resolved physical MemRef span or an existing view stride.
    // Fall back to the logical tensor extent when no storage metadata exists.
    ExprPtr srcBytes = Int64Const(-1);
    auto srcTensor = As<TensorType>(call->args_[0]->GetType());
    if (srcTensor != nullptr) {
        int64_t srcElem = std::max<int64_t>(1, static_cast<int64_t>(srcTensor->dtype_.GetBit()) / 8);
        if (srcTensor->memref_.has_value() && *srcTensor->memref_ != nullptr) {
            srcBytes = Int64Const(static_cast<int64_t>((*srcTensor->memref_)->size_));
        } else if (srcTensor->tensor_view_.has_value() &&
                   srcTensor->tensor_view_->stride.size() == srcTensor->shape_.size() &&
                   !srcTensor->tensor_view_->stride.empty()) {
            ExprPtr srcFpElems = Int64Const(1);
            const auto& strides = srcTensor->tensor_view_->stride;
            for (size_t i = 0; i < srcTensor->shape_.size() && i < strides.size(); ++i) {
                ExprPtr term = MakeMul(MakeSub(srcTensor->shape_[i], Int64Const(1), call->span_), strides[i],
                                       call->span_);
                srcFpElems = MakeAdd(srcFpElems, term, call->span_);
            }
            srcBytes = MakeMul(srcFpElems, Int64Const(srcElem), call->span_);
        } else {
            srcBytes = MakeMul(ShapeProduct(srcTensor, call->span_), Int64Const(srcElem), call->span_);
        }
    }

    std::vector<ExprPtr> fields;
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i) {
        fields.push_back(i < shapeTuple->elements_.size() ? shapeTuple->elements_[i] : Int64Const(0));
    }
    // Source dims for the report display; a raw-pointer source pads zeros
    // (its records skip the check via src_bytes = -1 anyway).
    for (uint32_t i = 0; i < kSanitizerMaxTensorDims; ++i) {
        fields.push_back((srcTensor != nullptr && i < srcTensor->shape_.size()) ? srcTensor->shape_[i] : Int64Const(0));
    }
    fields.push_back(std::move(fpBytes));
    fields.push_back(std::move(srcBytes));
    return MakeLogStmt(static_cast<uint32_t>(SanitizerDetection::ViewShape), std::move(fields), call->span_);
}

// ---------------------------------------------------------------------------
// Instrument
// ---------------------------------------------------------------------------

ProgramPtr SanitizerInstrumenter::Instrument(ProgramPtr program)
{
    // Reuse the statement hooks inside SIMT to preserve branches and evaluation order.
    for (const auto& [name, func] : program->functions_) {
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, func)
            << "sanitizer: null function \"" << name << "\"";
        if (func->funcType_ == FunctionType::SIMT_VF || func->funcType_ == FunctionType::SIMT_CALLEE) {
            simtVfCalleeNames_.insert(func->name_);
        }
    }
    // Instrument the structural Opaque entry plus the SIMT callees, appending hidden log params; never match the entry
    // by name.
    std::map<std::string, FunctionPtr> newFunctions;
    uint32_t entryCount = 0;
    for (const auto& [name, func] : program->functions_) {
        if (func->funcType_ != FunctionType::OPAQUE && func->funcType_ != FunctionType::SIMT_VF &&
            func->funcType_ != FunctionType::SIMT_CALLEE) {
            newFunctions[name] = func;
            continue;
        }
        auto logVar = std::make_shared<Var>("sanitizer_log", std::make_shared<PtrType>(DataType(DataType::INT8)),
                                            Span::Unknown());
        auto capacityVar = std::make_shared<Var>("sanitizer_log_capacity",
                                                 std::make_shared<ScalarType>(DataType::INT64), Span::Unknown());
        const bool isEntry = func->funcType_ == FunctionType::OPAQUE;
        logRegion_ = logVar;
        capacityParam_ = capacityVar;
        StmtPtr selectRegion;
        if (isEntry) {
            // Entry receives the whole buffer; both writers use this core's region.
            auto region = OpRegistry::GetInstance().Create("block.sanitizer_log_region", {logVar, capacityVar},
                                                           Span::Unknown());
            auto regionVar = std::make_shared<Var>("sanitizer_log_region", region->GetType(), Span::Unknown());
            selectRegion = std::make_shared<AssignStmt>(std::vector<VarPtr>{regionVar}, region, Span::Unknown());
            logRegion_ = regionVar;
        }

        auto body = VisitStmt(func->body_);
        if (isEntry) {
            body = SeqStmts::Flatten({selectRegion, body}, func->span_);
            ++entryCount;
        }

        auto params = func->params_;
        params.push_back(logVar);
        params.push_back(capacityVar);
        newFunctions[name] = std::make_shared<Function>(func->name_, std::move(params), func->returnTypes_, body,
                                                        func->span_, func->funcType_, func->entry_, func->attrs_);
    }
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, entryCount == 1)
        << "sanitizer: expected exactly one Opaque entry function, found " << entryCount;
    return std::make_shared<Program>(std::move(newFunctions), program->name_, program->span_, program->debugInfo_);
}

} // namespace

Pass pass::Sanitizer()
{
    return CreateProgramPass(
        [](const ProgramPtr& program) -> ProgramPtr {
            PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, program)
                << "Sanitizer pass cannot run on a null program";
            SanitizerInstrumenter instrumenter;
            return instrumenter.Instrument(program);
        },
        "Sanitizer");
}

} // namespace ir
} // namespace pypto
