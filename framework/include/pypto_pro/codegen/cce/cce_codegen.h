/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_CODEGEN_CCE_CCE_CODEGEN_H_
#define PYPTO_CODEGEN_CCE_CCE_CODEGEN_H_

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/common/backend.h"
#include "codegen/cce/code_context.h"
#include "codegen/cce/code_emitter.h"
#include "codegen/cce/type_converter.h"
#include "codegen/codegen_base.h"
#include "core/dtype.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/pipe.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/stmt.h"
#include "ir/type.h"
#include "ir/transforms/passes.h"
#include "tilefwk/platform.h"

namespace pypto {

namespace codegen {

/// Build a side-effect-free FP32 fmod expression for CCE device code.
[[nodiscard]] std::string BuildFP32FmodExpression(const std::string& lhs, const std::string& rhs);

/// Legalize scalar arithmetic and conditions before Pro CCE emission; preserve SIMT arithmetic.
[[nodiscard]] ir::Pass LowerScalarExpressionsForCCE();

/// Definition of one user-visible C++ class materialized from a TupleType.
struct StructDefinition {
    std::string name;
    std::vector<std::string> fields;
    std::vector<ir::TypePtr> types;
    bool isTiling = false;
    bool requiresVolatile = false;
};

/**
 * \brief CCE code generator for converting PyPTO IR to pto-isa C++ code
 *
 * CCECodegen traverses the IR using the visitor pattern and generates
 * compilable C++ code using pto-isa instructions. It handles:
 * - Function prologue (signature, argument unpacking, type definitions)
 * - Function body (block operations, sync operations, control flow)
 * - Type conversions and memory management
 */
class CCECodegen : public CodegenBase {
protected:
    using CodegenBase::VisitExpr_;
    using CodegenBase::VisitStmt_;

public:
    std::string TensorStride(const ir::ExprPtr& tensor, size_t axis);
    std::string TensorExtent(const ir::ExprPtr& tensor, size_t axis);
    std::vector<std::string> BuildTensorStrideExpressions(const ir::ExprPtr& tensor);
    std::string TensorValue(const ir::TensorTypePtr& type, const ir::ExprPtr& source,
                            const std::vector<ir::ExprPtr>& shape, const std::vector<ir::ExprPtr>& strides);

    /** \brief Construct a CCE code generator for one fixed Cube/Vector target. */
    explicit CCECodegen(ir::SectionKind target, bool debugLineInfo = false, bool enableDebugPrint = true,
                        bool directTilingRead = false);

    bool IsDebugPrintEnabled() const { return enableDebugPrint_; }
    uint32_t NextDebugDumpId() { return nextDebugDumpId_++; }

    /// Returns conservative tensor access in function parameter order.
    [[nodiscard]] static std::vector<std::string> AnalyzeDeviceTensorAccess(const ir::FunctionPtr& func);

    /**
     * \brief Generate a standalone TilingData header from an ordered field definition.
     *
     * This is the same header format emitted during full kernel codegen, but does not
     * require a Program or run any IR passes.
     */
    [[nodiscard]] static std::string GenerateTilingHeader(const std::string& typeName,
                                                          const std::vector<std::string>& fields,
                                                          const std::vector<ir::TypePtr>& types,
                                                          bool requiresVolatile = false);

    /**
     * \brief Generate a single C++ file from a PyPTO IR Program
     *
     * Generates an ordinary kernel device implementation from SSA IR with:
     * - PTO-style function signature
     * - Target-specific function naming and DAV macro guards
     * - constexpr for compile-time constants
     * - Cross-core sync lowering
     *
     * SIMT kernels emit a __global__ entry directly.
     *
     * \param program The IR Program to generate code for
     * \return Generated C++ code as a single string. An AICPU_KERNEL program is emitted
     *         bare (no __gm__/__aicore__/__aicpu__ qualifiers, no CCE TU scaffolding) for
     *         the glue paths; every other funcType keeps the qualifiers and scaffolding.
     */
    [[nodiscard]] std::string GenerateSingle(const ir::ProgramPtr& program, npu::tile_fwk::NPUArch arch);

    /**
     * \brief Generate only one VF function (SIMT_VF/SIMT_CALLEE/SIMD_VF/SIMD_CALLEE)
     *
     * Emits the target guard, the shared SyncedTile preamble, required headers and the
     * requested function body. Used by PGO profiling, where only the VF function varies
     * between candidates and no kernel entry is needed.
     */
    [[nodiscard]] std::string GenerateSimdVFFunction(const ir::FunctionPtr& func, npu::tile_fwk::NPUArch arch,
                                                     ir::FunctionType emitType);

    /**
     * \brief Generate one SIMD tile function with a VF-style signature
     *
     * The signature takes raw `__ubuf__` pointers (+ dynamic valid dims) and scalars exactly like
     * GenerateSimdVFFunction, but the body is generated through the tile-op backend codegen. Each
     * tile parameter is turned into its PTO Tile descriptor at function entry (TASSIGN from the
     * pointer, SetValidShape for dynamic valid dims), so tile ops operate on PTO Tiles.
     */
    [[nodiscard]] std::string GenerateSimdTileFunction(const ir::FunctionPtr& func, npu::tile_fwk::NPUArch arch);

    /**
     * \brief Tiling struct headers generated by the last GenerateSingle call.
     *
     * Maps header filename (e.g. "OpTiling_tiling.h") to its content (a `#pragma once`
     * guarded `struct <ClassName> { ... };`). The kernel.cpp `#include`s these by name;
     * the caller (jit.py) writes them next to kernel.cpp in the build dir.
     */
    [[nodiscard]] const std::map<std::string, std::string>& GetTilingHeaders() const { return tilingHeaders_; }

    // CodegenBase interface (unified API for operator codegen callbacks)
    [[nodiscard]] std::string GetCurrentResultTarget() const override { return currentTargetVar_; }
    void Emit(const std::string& line) override;
    void RequireMatmulConfigValueHelper() { needsMatmulConfigValueHelper_ = true; }
    bool needsSimtAtomicHeader_ = false;
    bool needsSimtGroupHeader_ = false;
    bool needsSimtDistributeHeader_ = false;
    bool needsSanitizerHeader_ = false;
    std::string GetExprAsCode(const ir::ExprPtr& expr) override;
    std::string ScalarCast(const std::string& value, const ir::DataType& source, const ir::DataType& target);
    /// Half-precision ceil/floor: an exact round-trip through FP32 because the device runtime has no
    /// half/bfloat16_t scalar overloads; ScalarCast keeps non-SIMT BF16 on the pypto_scalar helpers.
    std::string BuildHalfCeilExpression(const std::string& operand, const ir::DataType& dtype);
    std::string BuildHalfFloorExpression(const std::string& operand, const ir::DataType& dtype);
    std::string GetGeneratedType(const ir::TypePtr& type) const;

    /// Resolve a tuple-typed expression to the MakeTuple backing it (the tuple counterpart of
    /// GetExprAsCode, which yields a C++ string). Returns null when the expression is not a tuple.
    ir::MakeTuplePtr GetExprAsMakeTuple(const ir::ExprPtr& expr);
    [[nodiscard]] std::string GetTypeString(const ir::DataType& dtype) const override;
    /// True when currently generating code inside a VF section (CCE __VEC_SCOPE__).
    [[nodiscard]] bool IsInVFSection() const { return inVfSection_; }
    /// True when emitting a 3510 SIMT VF, callee, or SIMT kernel body.
    [[nodiscard]] bool IsInSimtContext() const { return ir::IsSimtFuncType(currentFunctionType_); }
    // The sanitizer log writer lives in pypto_sanitizer.h; include it only when a record is emitted
    void MarkNeedsSanitizerHeader() { needsSanitizerHeader_ = true; }
    [[nodiscard]] ir::FunctionType GetCurrentKernelType() const { return currentKernelType_; }
    /// GM address-space qualifier for backend emission ("" for AICPU and standalone SIMT kernels).
    [[nodiscard]] std::string GlobalMemoryQualifier() const
    {
        return (currentKernelType_ == ir::FunctionType::AICPU_KERNEL ||
                currentKernelType_ == ir::FunctionType::SIMT_KERNEL) ?
                   "" :
                   "__gm__ ";
    }
    /// True when emitting a `__simd_vf__` or `__simd_callee__` body.
    [[nodiscard]] bool IsInSimdContext() const { return ir::IsSimdFuncType(currentFunctionType_); }
    int GetTileOffsetCounter() { return tileOffsetCounter_++; }
    /// Resolve a VF tile expr to its `__ubuf__` pointer code. In the standalone
    /// function model a plain tile Var is a `__ubuf__` pointer parameter and a
    /// tile-typed binding is a real `__ubuf__` pointer variable — both returned
    /// by name (modifiable lvalues). An offset expression (`tile + off`) is an
    /// rvalue and valid for non-advancing operands only; `is_post_update`
    /// requires a named tile variable, whose pointer the intrinsic advances
    /// in place.
    std::string GetOrCreateVFTilePtr(const ir::ExprPtr& expr, bool isPostUpdate = false);
    // Only dynamic tile dimensions travel beside the pointer; static dimensions are constants.
    static std::optional<int64_t> GetStaticTileValidDim(const ir::TileTypePtr& type, int axis);
    std::string GetVFTileValidShape(const ir::ExprPtr& expr, int axis);
    void AppendSimtTensorMetadata(std::ostream& out, const ir::ExprPtr& tensor, bool declare = false);
    int64_t GetConstIntValue(const ir::ExprPtr& expr) override;
    std::string GetVarName(const ir::VarPtr& var) override;

    const TypeConverter& GetTypeConverter() const { return typeConverter_; }

    /** \brief Get the target architecture */
    npu::tile_fwk::NPUArch GetArch() const { return arch_; }

    bool IsRegisterBasedArch() const
    {
        return arch_ == npu::tile_fwk::NPUArch::DAV_3510 || arch_ == npu::tile_fwk::NPUArch::DAV_9201 ||
               arch_ == npu::tile_fwk::NPUArch::DAV_5101;
    }

    bool IsUnifiedCore() const { return npu::tile_fwk::GetNpuArchSpecOr(arch_, "unified_core", false); }

    /** 3510 has two Vector cores per Cube. Other supported targets have one. */
    int GetVectorCoresPerCube() const { return arch_ == npu::tile_fwk::NPUArch::DAV_3510 ? 2 : 1; }

    /** \brief Get the fixed Cube/Vector target selected for this generation. */
    ir::SectionKind GetTarget() const { return target_; }

    /** \brief Bind an IR variable to its generated C++ name. */
    void RegisterVar(const ir::VarPtr& var, const std::string& cppName) { context_.RegisterVar(var, cppName); }

    /** \brief Bind a tuple Var name to the MakeTuple holding its elements. */
    void RegisterTuple(const std::string& name, const ir::MakeTuplePtr& tuple) { tupleVarToMakeTuple_[name] = tuple; }

    /** \brief Map logical tensor coordinates to a physical offset for scalar accesses and transfers. */
    std::string ComputeTensorOffset(const ir::ExprPtr& tensor, const ir::MakeTuplePtr& offsets);
    std::string ComputeLinearTensorOffset(const ir::ExprPtr& tensor, const ir::MakeTuplePtr& offsets);
    static std::string ComputeAlignedShapeDimension(const std::string& dimension, int64_t alignment);

    /// SIMT takes a raw pointer. Other kernels hold the current address in the tensor.
    std::string GetPointer(const std::string& varName) const;

    /**
     * \brief Register a struct TupleType definition for deferred class emission.
     */
    void RegisterStructDefinition(const ir::TupleTypePtr& tupleType, const std::string& typeName,
                                  const std::vector<std::string>& fields, bool isTiling);

    /// Render *expr* as the C++ lvalue of the object its pointer points at.
    [[nodiscard]] std::string RenderPointee(const ir::ExprPtr& expr);

    /// Allocate a unique C++ temporary name with *prefix*.
    std::string AllocTempName(const std::string& prefix);

    /** \brief Get the emitted C++ member type for a struct field. */
    [[nodiscard]] std::string GetStructFieldTypeString(const ir::TypePtr& type) const;

    /**
     * \brief Mark a struct as requiring volatile member declarations.
     *
     * Accepts a `ptr<Struct>` storage handle or a struct TupleType; returns the
     * C++ struct name used by the ssbuf transfer.
     */
    std::string MarkStructVolatile(const ir::TypePtr& type);

    /// Reuse one function-local transfer descriptor per concrete PTO type.
    std::string TransferTensor(const std::string& dtype, const std::string& shapeType, const std::string& strideType,
                               const std::string& layout);

    /// Bind the current tensor address, transfer shape and strides for a load or store.
    [[nodiscard]] std::string BindGlobalTensor(const ir::ExprPtr& tensor, const ir::CallPtr& op,
                                               const std::string& pointerExpr, const std::string& validRows,
                                               const std::string& validCols, const std::string& matrixCount = "");

    /// Resolve direct calls inside a SIMT or SIMD function.
    [[nodiscard]] ir::FunctionPtr FindCallableCallee(const std::string& name) const;
    /// Look up a kernel-side simd.call target when its definition is in this program.
    [[nodiscard]] ir::FunctionPtr FindSimdVf(const std::string& name) const;
    std::string GetUnalignRegName(const ir::ExprPtr& expr, const std::string& opName);
    /// Emit the CCE call text for one VF-family call, marshalling tile
    /// arguments per calling convention (SIMT valid_row/col; SIMD __ubuf__
    /// pointer conversion at the kernel boundary).
    std::string GenerateVfCalleeCall(const ir::CallPtr& op, const ir::FunctionPtr& callee);

protected:
    // Override visitor methods for code generation - Statements
    void VisitStmt_(const ir::AssignStmtPtr& op) override;
    void VisitStmt_(const ir::ReturnStmtPtr& op) override;
    void VisitStmt_(const ir::ForStmtPtr& op) override;
    void VisitStmt_(const ir::WhileStmtPtr& op) override;
    void VisitStmt_(const ir::IfStmtPtr& op) override;
    void VisitStmt_(const ir::YieldStmtPtr& op) override;
    void VisitStmt_(const ir::SectionStmtPtr& op) override;
    void VisitStmt_(const ir::SeqStmtsPtr& op) override;
    void VisitStmt_(const ir::BreakStmtPtr& op) override;
    void VisitStmt_(const ir::ContinueStmtPtr& op) override;

    void VisitStmt(const ir::StmtPtr& stmt) override;
    void VisitExpr(const ir::ExprPtr& expr) override;

    // Override visitor methods for code generation - Expressions
    // Leaf nodes
    void VisitExpr_(const ir::VarPtr& op) override;

    void VisitExpr_(const ir::ConstIntPtr& op) override;
    void VisitExpr_(const ir::ConstFloatPtr& op) override;
    void VisitExpr_(const ir::ConstBoolPtr& op) override;
    void VisitExpr_(const ir::ConstStringLiteralPtr& op) override;
    void VisitExpr_(const ir::CallPtr& op) override;
    void VisitExpr_(const ir::GetItemExprPtr& op) override;
    void VisitExpr_(const ir::MakeTuplePtr& op) override;

    // Binary operations
    void VisitExpr_(const ir::AddPtr& op) override;
    void VisitExpr_(const ir::SubPtr& op) override;
    void VisitExpr_(const ir::MulPtr& op) override;
    void VisitExpr_(const ir::FloorDivPtr& op) override;
    void VisitExpr_(const ir::CeilDivPtr& op) override;
    void VisitExpr_(const ir::FloorModPtr& op) override;
    void VisitExpr_(const ir::FloatDivPtr& op) override;
    void VisitExpr_(const ir::MinPtr& op) override;
    void VisitExpr_(const ir::MaxPtr& op) override;
    void VisitExpr_(const ir::PowPtr& op) override;
    void VisitExpr_(const ir::EqPtr& op) override;
    void VisitExpr_(const ir::NePtr& op) override;
    void VisitExpr_(const ir::LtPtr& op) override;
    void VisitExpr_(const ir::LePtr& op) override;
    void VisitExpr_(const ir::GtPtr& op) override;
    void VisitExpr_(const ir::GePtr& op) override;
    void VisitExpr_(const ir::AndPtr& op) override;
    void VisitExpr_(const ir::OrPtr& op) override;
    void VisitExpr_(const ir::XorPtr& op) override;
    void VisitExpr_(const ir::BitAndPtr& op) override;
    void VisitExpr_(const ir::BitOrPtr& op) override;
    void VisitExpr_(const ir::BitXorPtr& op) override;
    void VisitExpr_(const ir::BitShiftLeftPtr& op) override;
    void VisitExpr_(const ir::BitShiftRightPtr& op) override;

    // Unary operations
    void VisitExpr_(const ir::AbsPtr& op) override;
    void VisitExpr_(const ir::NegPtr& op) override;
    void VisitExpr_(const ir::NotPtr& op) override;
    void VisitExpr_(const ir::BitNotPtr& op) override;
    void VisitExpr_(const ir::CastPtr& op) override;
    void VisitExpr_(const ir::CeilPtr& op) override;
    void VisitExpr_(const ir::FloorPtr& op) override;

private:
    /**
     * \brief Emit yield-assignment code for if-stmt return variables.
     *
     * For each return variable, writes the buffered YieldStmt expression to the
     * corresponding return variable and clears yieldBuffer_ when done.
     */
    void EmitYieldAssignments(const std::vector<ir::VarPtr>& returnVars);

    /**
     * \brief Emit full phi-style IfStmt codegen.
     *
     * Declares return variables before the if, emits then and else bodies, and
     * writes yield-assignment code in each branch.
     */
    void EmitFullPhiIf(const ir::IfStmtPtr& op);

    /**
     * \brief Generate function body
     *
     * Visits the function body statement to generate the main code.
     *
     * \param func The function to generate body for
     */
    void GenerateBody(const ir::FunctionPtr& func);

    /**
     * \brief Extract constant integer value from expression
     *
     * \param expr The expression (must be ConstInt)
     * \return The integer value
     */
    int64_t ExtractConstInt(const ir::ExprPtr& expr) const;

    /**
     * \brief Extract shape dimensions from shape expressions
     *
     * Converts a vector of shape expressions (assumed to be ConstInt)
     * into a vector of integer dimensions.
     *
     * \param shapeExprs Vector of shape expressions (ConstInt)
     * \return Vector of integer dimensions
     */
    std::vector<int64_t> ExtractShapeDimensions(const std::vector<ir::ExprPtr>& shapeExprs) const;

    /**
     * \brief Register each tiling TupleType parameter for deferred header emission.
     */
    void RegisterTilingStructTypes(const ir::FunctionPtr& func);

    /**
     * \brief Emit all registered class definitions and materialize tiling headers.
     */
    void EmitStructTypes();
    /// Emit the file-scope __tf__ helpers used by block.move_many.
    void EmitDatamoveHelpers();

    /// Emit the first-class StructType definitions collected for this C++ source unit.
    void EmitNewStructTypes();

    /**
     * \brief Emit static tiling checks and bind a local struct or a read-only pointer for this target.
     */
    void EmitTilingInitialization(const ir::FunctionPtr& func);

    /// Emit the kernel signature, tiling initialization and tensor declarations in dependency order.
    void EmitSingleFunctionSignature(const ir::FunctionPtr& func);

    /// Build the CCE signature (prefix, params, tile marshalling) for a standalone
    /// SIMT or SIMD VF function.
    std::string BuildVfFunctionSignature(const ir::FunctionPtr& func);
    /// Emit one standalone SIMT (__simt_vf__/__simt_callee__) or SIMD
    /// (__simd_vf__/__simd_callee__) function. RegTensor/MaskReg declarations
    /// are emitted inline before their first use; tile bindings materialize
    /// real `__ubuf__` pointer variables, and POST_UPDATE advances the named
    /// pointer in place (no framework-supplied cursors).
    void GenerateVfFunction(const ir::FunctionPtr& func);
    void ResetFunctionGenerationState();

    // --- Phase 5: ForStmt helpers ---

    /**
     * \brief Register loop iteration arguments.
     *
     * Registration only: EmitLoop emits each iter-arg declaration inline right
     * before the loop header. Returns the sanitized names of each iter-arg for
     * later yield assignment. Shared by ForStmt and WhileStmt.
     */
    std::vector<std::string> RegisterLoopIterArgs(const std::vector<ir::IterArgPtr>& iterArgs);

    /// Write source expressions to typed loop-carried slots, skipping self-assignments.
    /// TupleType is dispatched here by its CCE representation: tuples with a
    /// backing array are copied element-wise, while aggregates recurse into leaf slots.
    /// Shared by If/loop yields and native jumps.
    void EmitCarriedAssignments(const std::vector<ir::VarPtr>& targets, const std::vector<ir::ExprPtr>& sources);

    /// Generate `type name`, `type name = value`, or `name = value`. A null value
    /// omits assignment; initialize controls whether the generated statement includes the type.
    /// Shared entry validation for EmitVariable: skips UnknownType/NoneType targets, treats
    /// UnknownType/NoneType sources as valueless, and drops self-assignment back edges.
    bool CheckEmitVariable(const ir::VarPtr& target, ir::ExprPtr& value, bool initialize);
    void EmitVariable(const ir::VarPtr& target, ir::ExprPtr value, bool initialize);
    void EmitVFTileValidShape(const ir::VarPtr& target, const ir::ExprPtr& value, bool initialize);
    void EmitVFTileArrayValidShape(const std::string& name, const ir::TupleTypePtr& type,
                                   const ir::MakeTuplePtr& source, bool initialize);
    void EmitTupleVariable(const std::string& name, const ir::TupleTypePtr& type, const ir::ExprPtr& value,
                           bool initialize);
    void RegisterLoopReturnVars(const std::vector<ir::VarPtr>& returnVars,
                                const std::vector<std::string>& iterArgNames);

    /**
     * \brief Emit a C++ loop shared by both loop kinds.
     *
     * The caller supplies the fully-formed loop header line ("for (...) {" or "while (...) {");
     * For loops write both break and continue values to the iter-arg slots. While loops keep
     * continue values in iter-arg slots and break values in independent return-var slots.
     */
    void EmitLoop(const std::string& header, const ir::StmtPtr& body, const std::vector<ir::IterArgPtr>& iterArgs,
                  const std::vector<ir::VarPtr>& returnVars, const std::vector<std::string>& iterArgNames,
                  bool separateWhileResults);

    // --- Native break/continue support ---

    /// Write a native jump's self-described values to the innermost loop's matching slots.
    void EmitJumpCarriedWriteback(const std::vector<ir::ExprPtr>& values, bool isBreak);

    std::string ComputeNZStrideOffset(const ir::ExprPtr& tensor, const ir::MakeTuplePtr& offsets);

    // Dual-mode context for expression visitor pattern
    std::string currentTargetVar_;               ///< INPUT: Assignment target variable name (for Call expressions)
    std::string currentExprValue_;               ///< OUTPUT: Inline C++ value for scalar / tile expressions
    ir::MakeTuplePtr currentTuple_;              ///< OUTPUT: underlying MakeTuple for tuple-typed expressions
    ir::VarPtr directTilingParam_;               ///< Tiling parameter whose fields are read through a pointer
    std::vector<ir::ExprPtr> yieldBuffer_;       ///< If-branch Yield expressions awaiting phi assignment
    const ir::IRDebugInfo* debugInfo_ = nullptr; ///< Program tuple metadata, required at codegen entry
    std::map<std::string, std::string> tilingHeaders_;          ///< Tiling struct headers (filename -> content)
    std::map<std::string, StructDefinition> structDefinitions_; ///< Struct type name ->definition
    /// Program struct schemas; valid during one generation entry.
    const std::map<std::string, ir::StructTypePtr>* structTypes_ = nullptr;
    std::set<std::string> volatileStructNames_; ///< Structs marked volatile for SSBUF exchange
    int64_t tempCounter_ = 0;                   ///< Unique C++ temporaries emitted per generation
    uint32_t nextDebugDumpId_ = 0;              ///< Tensor and tile dump IDs span all functions in this generator

    CodeEmitter emitter_;                                               ///< Code emitter for structured output
    CodeContext context_;                                               ///< Context for variable tracking
    TypeConverter typeConverter_;                                       ///< Type converter
    const backend::Backend* backend_;                                   ///< CCE backend for op info and core type
    npu::tile_fwk::NPUArch arch_ = npu::tile_fwk::NPUArch::DAV_UNKNOWN; ///< Target architecture
    const bool enableDebugPrint_;
    const bool directTilingRead_;
    const ir::SectionKind target_; ///< Fixed Cube/Vector target for this generator
    bool inVfSection_ = false;     ///< True inside a nested VF section
    bool needsScalarHelpers_ = false;
    bool needsMatmulConfigValueHelper_ = false;
    bool needsPmuTail_ = false; ///< Set by successfully emitted stamps; reset for each function.
    /// True when this GenerateSingle call emits the AICPU bare body.
    /// Impl head qualifier: empty for the bare body (impl is a plain helper under the entry wrapper).
    [[nodiscard]] std::string ImplHeadQualifier(const ir::FunctionPtr& func) const
    {
        return func->funcType_ == ir::FunctionType::AICPU_KERNEL ? "" : "__aicore__ ";
    }
    /// Actual IR type of the SIMT function being emitted.
    ir::FunctionType currentFunctionType_ = ir::FunctionType::OPAQUE;
    /// Kernel entry type for GenerateSingle; preserved across per-function resets.
    ir::FunctionType currentKernelType_ = ir::FunctionType::OPAQUE;
    std::map<std::string, ir::FunctionPtr> simtCallees_;
    std::map<std::string, ir::FunctionPtr> simdCallees_;
    std::map<std::string, ir::FunctionPtr> simdVfs_;
    std::map<std::string, std::string> transferTensors_;

    struct LoopWritebackTargets {
        std::vector<ir::VarPtr> continueVars;
        std::vector<ir::VarPtr> breakVars;
    };

    /// Per active loop, keep separate continue and break write-back slots.
    std::vector<LoopWritebackTargets> loopTargetStack_;

    int tileOffsetCounter_ = 0; ///< Counter for unique tile-offset GetItemExpr temp names

    // Tuple Var C++ name -> the MakeTuple that was assigned to it.
    // Populated during body codegen by VisitStmt_(AssignStmtPtr) on tuple-typed lhs:
    // VisitExpr(rhs) drives currentTuple_ through MakeTuple literals, tuple-var aliases,
    // and chained static GetItem, all via the visitExpr chain. ForStmt iterArg/returnVar
    // are propagated in VisitStmt_(ForStmtPtr).
    std::map<std::string, ir::MakeTuplePtr> tupleVarToMakeTuple_;

    // Array-valued MakeTuple object -> its unique C++ backing array. Parser constant
    // propagation can replace tuple Vars with their MakeTuple, so array identity
    // follows the IR object rather than a particular Var name.
    std::map<const ir::MakeTuple*, std::string> tupleBackingArr_;

    /**
     * \brief Whether all element types of a tuple are structurally identical.
     *
     * Gate for emitting the dynamic-index array at the MakeTuple assignment: an array
     * is only valid when every element maps to the same C++ type. Empty tuple -> false.
     */
    bool IsHomogeneousTuple(const ir::TupleTypePtr& tt) const;

    /// Semantic metadata registered for one exact tuple type, or null for a plain tuple.
    const ir::TupleTypeInfo* GetTupleTypeInfo(const ir::TupleTypePtr& tupleType) const;

    /// The C++ struct type name registered for a tuple type, or null if it is not a struct.
    /// Reads the parser's side table, so the answer does not depend on how far codegen has
    /// walked the body.
    const std::string* GetStructName(const ir::TupleTypePtr& tupleType) const;

    /**
     * \brief Whether a tuple is represented as a C++ array (vs. flattened leaf slots).
     *
     * Pure function of the type: it reads only the TupleType and debugInfo_, which is
     * captured once at GenerateSingle entry, so it does not depend on how far codegen has
     * walked the body.
     *
     * A tuple gets an array only when it is homogeneous and has no TupleTypeInfo
     * registration. Named tuples and structs are emitted as aggregate leaf slots.
     */
    bool IsArrayTuple(const ir::TupleTypePtr& tt) const;

    /**
     * \brief Collect element C++ names from a tuple value expression.
     *
     * Body-codegen use. visitExpr-driven: VisitExpr(tuple_value) resolves the
     * underlying MakeTuple into currentTuple_, then each element is VisitExpr'd
     * to produce its C++ name in currentExprValue_. Dynamic-GetItem callers
     * guarantee all elements are tile/scalar Var or const literals, so each
     * element visit yields a non-empty currentExprValue_.
     * Returns empty vector on failure.
     */
    std::vector<std::string> CollectTupleElemNames(const ir::ExprPtr& tupleValue);

    std::string BuildDynamicTupleArrayDecl(const ir::TypePtr& elemType, const std::vector<std::string>& elemNames,
                                           const std::string& arrName) const;
};

} // namespace codegen
} // namespace pypto

#endif // PYPTO_CODEGEN_CCE_CCE_CODEGEN_H_
