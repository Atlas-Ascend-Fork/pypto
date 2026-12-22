/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_IR_TYPE_H_
#define PYPTO_IR_TYPE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "ir/core.h"
#include "ir/memory_space.h"
#include "ir/op_attr_types.h"
#include "ir/reflection/field_traits.h"

namespace pypto {
namespace ir {

// Forward declarations
class Expr;
using ExprPtr = std::shared_ptr<const Expr>;

class MemRef;
using MemRefPtr = std::shared_ptr<const MemRef>;

/**
 * \brief Base class for type representations in the IR
 *
 * Types represent the structure and properties of values in the IR.
 * All types are immutable.
 */
class Type {
public:
    virtual ~Type() = default;

    /**
     * \brief Get the Kind of this type
     *
     * \return The ObjectKind enum value identifying the concrete type
     */
    [[nodiscard]] virtual ObjectKind GetKind() const = 0;

    /**
     * \brief Get the type name of this type
     *
     * \return Human-readable type name (e.g., "ScalarType", "TensorType")
     */
    [[nodiscard]] virtual std::string TypeName() const { return "Type"; }

    static constexpr auto GetFieldDescriptors() { return std::make_tuple(); }
};

using TypePtr = std::shared_ptr<const Type>;

/**
 * \brief Unknown type representation
 *
 * Represents an unknown or unspecified type.
 * Used as the default type for expressions when type information is not available.
 */
class UnknownType : public Type {
public:
    /**
     * \brief Create an unknown type
     */
    UnknownType() = default;

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::UnknownType; }
    [[nodiscard]] std::string TypeName() const override { return "UnknownType"; }

    static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using UnknownTypePtr = std::shared_ptr<const UnknownType>;

/**
 * \brief Get a shared pointer to the singleton UnknownType instance
 *
 * \return Shared pointer to UnknownType
 */
inline UnknownTypePtr GetUnknownType()
{
    static const auto unknownType = std::make_shared<UnknownType>();
    return unknownType;
}

/**
 * \brief Scalar type representation
 *
 * Represents a scalar value type with a data type.
 */
class ScalarType : public Type {
public:
    DataType dtype_;

    /**
     * \brief Create a scalar type
     *
     * \param dtype Data type
     */
    explicit ScalarType(DataType dtype) : dtype_(dtype) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ScalarType; }
    [[nodiscard]] std::string TypeName() const override { return "ScalarType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&ScalarType::dtype_, "dtype")));
    }
};

using ScalarTypePtr = std::shared_ptr<const ScalarType>;

// Logical group kinds are independent of the target's runtime representation.
enum class SimtGroupKind : uint8_t { ThreadBlock, ThreadBlockTile, CoalescedGroup, GridGroup };

class SimtGroupType : public Type {
public:
    SimtGroupKind kind_;

    explicit SimtGroupType(SimtGroupKind kind);

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SimtGroupType; }
    [[nodiscard]] std::string TypeName() const override { return "SimtGroupType"; }
    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&SimtGroupType::kind_, "kind")));
    }
};

using SimtGroupTypePtr = std::shared_ptr<const SimtGroupType>;

/**
 * \brief VF register kind carried by RegType
 *
 * One IR class covers every VF register category; the kind distinguishes
 * plain vector registers, mask registers, address (offset) registers and
 * unaligned load/store registers.
 */
enum class RegKind : uint8_t {
    VecReg,
    PredReg,
    AddrReg,
    UnalignReg,
};

/**
 * \brief Reg type representation
 *
 * Represents a VF (Vector Function) register type with a register category
 * and a data type. Distinct from ScalarType to provide type-level
 * identification of VF registers in the IR, enabling true SSA def-use chains
 * for VF operations.
 */
class RegType : public Type {
public:
    RegKind regtype_;
    DataType dtype_;

    explicit RegType(RegKind regtype, DataType dtype) : regtype_(regtype), dtype_(dtype) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::RegType; }
    [[nodiscard]] std::string TypeName() const override { return "RegType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&RegType::regtype_, "regtype"),
                                              reflection::UsualField(&RegType::dtype_, "dtype")));
    }
};

using RegTypePtr = std::shared_ptr<const RegType>;

/** \brief True when *type* is a plain vector RegTensor register. */
[[nodiscard]] inline bool IsRegTensor(const TypePtr& type)
{
    auto reg = std::dynamic_pointer_cast<const RegType>(type);
    return reg != nullptr && reg->regtype_ == RegKind::VecReg;
}

/** \brief True when *type* is a VF mask register. */
[[nodiscard]] inline bool IsMaskReg(const TypePtr& type)
{
    auto reg = std::dynamic_pointer_cast<const RegType>(type);
    return reg != nullptr && reg->regtype_ == RegKind::PredReg;
}

/** \brief True when *type* is a VF address (offset) register. */
[[nodiscard]] inline bool IsAddrReg(const TypePtr& type)
{
    auto reg = std::dynamic_pointer_cast<const RegType>(type);
    return reg != nullptr && reg->regtype_ == RegKind::AddrReg;
}

/** \brief True when *type* is a VF unaligned load/store register. */
[[nodiscard]] inline bool IsUnalignReg(const TypePtr& type)
{
    auto reg = std::dynamic_pointer_cast<const RegType>(type);
    return reg != nullptr && reg->regtype_ == RegKind::UnalignReg;
}

/**
 * \brief Tensor layout enumeration
 *
 * Used by both Tensor (global memory) and Tile (on-chip buffer) layers.
 *
 * Tensor layer (ND/DN/NZ only; ZN/NN/ZZ have no Tensor-layer meaning):
 * - ND: Row-major, contiguous in the last dimension
 * - DN: Column-major, contiguous in the first dimension
 * - NZ: Fractal — N-dimension outer block, Z-order inner block
 *
 * Tile layer — maps to (blayout, slayout) of HardwareInfo:
 *   blayout/slayout values: row_major, col_major, none_box
 * - ND: (row_major,  none_box)   — no fractal
 * - DN: (col_major,  none_box)   — no fractal
 * - NZ: (col_major,  row_major)  — standard fractal
 * - ZN: (row_major,  col_major)  — transposed fractal
 * - NN: (col_major,  col_major)  — both levels col_major
 * - ZZ: (row_major,  row_major)  — both levels row_major
 *
 * \see Defined via PYPTO_DECLARE_ENUM in ir/op_attr_types.h
 */

/**
 * \brief Tensor view representation
 *
 * Represents the view information for a tensor, including stride and layout.
 * The shape is stored in TensorType itself, so TensorView only needs
 * stride and layout information.
 */
struct TensorView {
    std::vector<ExprPtr> stride; ///< Stride for each dimension
    Layout layout;               ///< Tensor layout type
    std::optional<ExprPtr> ptr;  ///< Source pointer (set for ptr.make_tensor-created views)

    TensorView() : layout(Layout::ND) {}

    TensorView(std::vector<ExprPtr> strideIn, Layout layoutIn) : stride(std::move(strideIn)), layout(layoutIn) {}

    TensorView(std::vector<ExprPtr> strideIn, Layout layoutIn, ExprPtr ptrExpr)
        : stride(std::move(strideIn)), layout(layoutIn), ptr(std::move(ptrExpr))
    {}

    static constexpr auto GetFieldDescriptors()
    {
        return std::make_tuple(reflection::UsualField(&TensorView::stride, "stride"),
                               reflection::UsualField(&TensorView::layout, "layout"));
    }
};

/**
 * \brief Tile layout enumeration
 *
 * Shared by blayout and slayout fields in HardwareInfo:
 * - none_box: No layout constraint
 * - row_major: Row-major layout
 * - col_major: Column-major layout
 */
enum class TileLayout {
    none_box,  ///< No layout constraint
    row_major, ///< Row-major layout
    col_major  ///< Column-major layout
};

/**
 * \brief Tile pad enumeration
 *
 * Defines the padding mode for out-of-bound tile accesses:
 * - null: No padding
 * - zero: Pad with zero
 * - max: Pad with maximum value of the element type
 * - min: Pad with minimum value of the element type
 */
enum class TilePad {
    null, ///< No padding
    zero, ///< Zero padding
    max,  ///< Max value padding
    min   ///< Min value padding
};

/**
 * \brief Compact mode enumeration for tile buffer
 *
 * Defines the compact mode for tile buffers, used to handle
 * tail-block scenarios
 * where L0A/L0B split layouts are non-contiguous:
 * - null: No compact mode
 * - normal: Normal compact mode (default)
 * - row_plus_one: Row plus one compact mode
 */
enum class CompactMode {
    null,        ///< No compact mode
    normal,      ///< Normal compact mode (default)
    row_plus_one ///< Row plus one compact mode
};

/**
 * \brief Hardware-specific tile information
 *
 * Contains layout, fractal, padding, and compact mode parameters
 * that describe how a tile is physically stored in hardware memory.
 */
struct HardwareInfo {
    static constexpr uint64_t kDefaultFractal = 512;
    TileLayout blayout = TileLayout::row_major; ///< Block layout
    TileLayout slayout = TileLayout::none_box;  ///< Scatter layout
    uint64_t fractal = kDefaultFractal;         ///< Fractal size
    TilePad pad = TilePad::null;                ///< Pad mode
    CompactMode compact = CompactMode::normal;  ///< Compact mode
    /// Conv data layout for a multi-dim pto::ConvTile (Layout ordinal; -1 = not a
    /// conv tile). blayout/slayout do not describe a conv tile, so the conv layout is
    /// carried here instead; see Layout and pto/common/type.hpp Layout.
    int convLayout = -1;
    uint32_t strideH = 1;
    uint32_t strideW = 1;

    HardwareInfo() = default;

    HardwareInfo(TileLayout blayoutIn, TileLayout slayoutIn = TileLayout::none_box,
                 uint64_t fractalIn = kDefaultFractal, TilePad padIn = TilePad::null,
                 CompactMode compactIn = CompactMode::normal, int convLayoutIn = -1, uint32_t strideHIn = 1,
                 uint32_t strideWIn = 1)
        : blayout(blayoutIn),
          slayout(slayoutIn),
          fractal(fractalIn),
          pad(padIn),
          compact(compactIn),
          convLayout(convLayoutIn),
          strideH(strideHIn),
          strideW(strideWIn)
    {}

    ~HardwareInfo();

    static constexpr auto GetFieldDescriptors()
    {
        return std::make_tuple(reflection::UsualField(&HardwareInfo::blayout, "blayout"),
                               reflection::UsualField(&HardwareInfo::slayout, "slayout"),
                               reflection::UsualField(&HardwareInfo::fractal, "fractal"),
                               reflection::UsualField(&HardwareInfo::pad, "pad"),
                               reflection::UsualField(&HardwareInfo::compact, "compact"),
                               reflection::UsualField(&HardwareInfo::convLayout, "conv_layout"),
                               reflection::UsualField(&HardwareInfo::strideH, "stride_h"),
                               reflection::UsualField(&HardwareInfo::strideW, "stride_w"));
    }
};

inline HardwareInfo::~HardwareInfo() {}

/**
 * \brief Tile view representation
 *
 * Represents the valid shape of a tile. TileType fills omitted dimensions
 * with the dynamic dimension marker.
 */
struct TileView {
    std::vector<ExprPtr> validShape; ///< Valid shape dimensions

    TileView() = default;

    explicit TileView(std::vector<ExprPtr> validShapeIn) : validShape(std::move(validShapeIn)) {}

    static constexpr auto GetFieldDescriptors()
    {
        return std::make_tuple(reflection::UsualField(&TileView::validShape, "valid_shape"));
    }
};

/**
 * \brief Base class for shaped types (tensors and tiles)
 *
 * Represents types that have shape dimensions and optional memory references.
 * Both TensorType and TileType inherit from this class.
 */
class ShapedType : public Type {
public:
    DataType dtype_;                  ///< Element data type
    std::vector<ExprPtr> shape_;      ///< Shape dimensions (symbolic or constant)
    std::optional<MemRefPtr> memref_; ///< Optional memory reference (shared pointer)

    /**
     * \brief Create a shaped type without memory reference
     *
     * \param dtype Element data type
     * \param shape Shape dimensions
     */
    ShapedType(DataType dtype, std::vector<ExprPtr> shape)
        : dtype_(dtype), shape_(std::move(shape)), memref_(std::nullopt)
    {}

    /**
     * \brief Create a shaped type with constant shape
     *
     * \param dtype Element data type
     * \param shape Shape dimensions
     */
    ShapedType(DataType dtype, const std::vector<int64_t>& shape, std::optional<MemRefPtr> memref);

    /**
     * \brief Create a shaped type with memory reference (shared_ptr)
     *
     * \param dtype Element data type
     * \param shape Shape dimensions
     * \param memref Memory reference (shared pointer)
     */
    ShapedType(DataType dtype, std::vector<ExprPtr> shape, MemRefPtr memref)
        : dtype_(dtype), shape_(std::move(shape)), memref_(std::move(memref))
    {}

    /**
     * \brief Create a shaped type with optional memory reference (shared_ptr)
     *
     * \param dtype Element data type
     * \param shape Shape dimensions
     * \param memref Optional memory reference (shared pointer)
     */
    ShapedType(DataType dtype, std::vector<ExprPtr> shape, std::optional<MemRefPtr> memref)
        : dtype_(dtype), shape_(std::move(shape)), memref_(std::move(memref))
    {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ShapedType; }
    [[nodiscard]] std::string TypeName() const override { return "ShapedType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&ShapedType::dtype_, "dtype"),
                                              reflection::UsualField(&ShapedType::shape_, "shape"),
                                              reflection::UsualField(&ShapedType::memref_, "memref")));
    }
};

using ShapedTypePtr = std::shared_ptr<const ShapedType>;

/**
 * \brief Tensor type representation
 *
 * Represents a tensor type with a data type and shape dimensions.
 */
class TensorType : public ShapedType {
public:
    std::optional<TensorView> tensor_view_; ///< Optional tensor view information

    TensorType(std::vector<ExprPtr> shape, DataType dtype)
        : ShapedType(dtype, std::move(shape)), tensor_view_(std::nullopt)
    {}

    TensorType(std::vector<ExprPtr> shape, DataType dtype, MemRefPtr memref)
        : ShapedType(dtype, std::move(shape), std::move(memref)), tensor_view_(std::nullopt)
    {}

    /**
     * \brief Create a tensor type with optional memory reference (shared_ptr)
     *
     * \param shape Shape dimensions
     * \param dtype Element data type
     * \param memref Optional memory reference (shared pointer)
     */
    TensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref)
        : ShapedType(dtype, std::move(shape), std::move(memref)), tensor_view_(std::nullopt)
    {}

    TensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref)
        : ShapedType(dtype, shape, std::move(memref)), tensor_view_(std::nullopt)
    {}

    TensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
               std::optional<TensorView> tensorView)
        : ShapedType(dtype, std::move(shape), std::move(memref)), tensor_view_(std::move(tensorView))
    {}

    TensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref,
               std::optional<TensorView> tensorView)
        : ShapedType(dtype, shape, std::move(memref)), tensor_view_(std::move(tensorView))
    {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TensorType; }
    [[nodiscard]] std::string TypeName() const override { return "TensorType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(ShapedType::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&TensorType::tensor_view_, "tensor_view")));
    }
};

using TensorTypePtr = std::shared_ptr<const TensorType>;

/**
 * \brief Tile type representation
 *
 * Represents a tile type (multi-dimensional tensor).
 * Tiles are used for hardware-optimized operations on multi-dimensional data structures.
 * Note: Code generation currently only supports up to 2D tiles.
 */
class TileType : public ShapedType {
public:
    std::optional<TileView> tileView_;         ///< Tile view; omitted valid shape defaults to dynamic dimensions
    std::optional<HardwareInfo> hardwareInfo_; ///< Optional hardware-specific tile information

    TileType(std::vector<ExprPtr> shape, DataType dtype) : TileType(std::move(shape), dtype, std::nullopt, std::nullopt)
    {}

    TileType(std::vector<ExprPtr> shape, DataType dtype, MemRefPtr memref)
        : TileType(std::move(shape), dtype, std::optional<MemRefPtr>(std::move(memref)), std::nullopt)
    {}

    TileType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref)
        : TileType(std::move(shape), dtype, std::move(memref), std::nullopt)
    {}

    TileType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref,
             std::optional<TileView> tileView, std::optional<HardwareInfo> hardwareInfo = std::nullopt);

    TileType(std::vector<ExprPtr> shape, DataType dtype, MemRefPtr memref, std::optional<TileView> tileView,
             std::optional<HardwareInfo> hardwareInfo = std::nullopt)
        : TileType(std::move(shape), dtype, std::optional<MemRefPtr>(std::move(memref)), std::move(tileView),
                   std::move(hardwareInfo))
    {}

    TileType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
             std::optional<TileView> tileView, std::optional<HardwareInfo> hardwareInfo = std::nullopt);

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TileType; }
    [[nodiscard]] std::string TypeName() const override { return "TileType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(ShapedType::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&TileType::tileView_, "tile_view"),
                                              reflection::UsualField(&TileType::hardwareInfo_, "hardware_info")));
    }
};

using TileTypePtr = std::shared_ptr<const TileType>;

/** Tile value whose runtime descriptor carries a fixed number of mutex IDs. */
class MutexTileType : public TileType {
public:
    uint32_t mutexCount_;

    MutexTileType(const TileType& tileType, uint32_t mutexCount) : TileType(tileType), mutexCount_(mutexCount) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::MutexTileType; }
    [[nodiscard]] std::string TypeName() const override { return "MutexTileType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(TileType::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&MutexTileType::mutexCount_, "mutex_count")));
    }
};

using MutexTileTypePtr = std::shared_ptr<const MutexTileType>;

/**
 * \brief Tuple type representation
 *
 * Represents a tuple type containing multiple types.
 * Tuples are used for multiple return values and structured data.
 */
class TupleType : public Type {
public:
    std::vector<TypePtr> types_; // Types in the tuple

    /**
     * \brief Create a (positional) tuple type
     *
     * Semantic tuple classification is not part of the core type. The parser records
     * tuple kind/name/fields in IRDebugInfo; an absent entry denotes a plain positional
     * tuple. This metadata does not affect structural identity.
     *
     * \param types List of types in the tuple
     */
    explicit TupleType(std::vector<TypePtr> types);

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TupleType; }
    [[nodiscard]] std::string TypeName() const override { return "TupleType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&TupleType::types_, "types")));
    }
};

using TupleTypePtr = std::shared_ptr<const TupleType>;

/**
 * \brief Fixed-length array type representation
 *
 * Represents a mutable, kernel-local array with a compile-time element type
 * and length. The element type and length are part of the type.
 */
class ArrayType : public Type {
public:
    TypePtr type_;   ///< Element type, not limited to a scalar dtype
    int64_t length_; ///< Number of elements; must be positive

    /**
     * \brief Create a fixed-length array type
     *
     * \param type Element type
     * \param length Number of elements
     */
    ArrayType(TypePtr type, int64_t length) : type_(std::move(type)), length_(length) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ArrayType; }
    [[nodiscard]] std::string TypeName() const override { return "ArrayType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&ArrayType::type_, "type"),
                                              reflection::UsualField(&ArrayType::length_, "length")));
    }
};

using ArrayTypePtr = std::shared_ptr<const ArrayType>;

struct StructField {
    std::string name;
    TypePtr type;

    static constexpr auto GetFieldDescriptors()
    {
        return std::make_tuple(reflection::UsualField(&StructField::name, "name"),
                               reflection::UsualField(&StructField::type, "type"));
    }
};

/**
 * \brief Nominal struct type representation
 *
 * Represents a struct declaration with a name and an ordered list of fields.
 * Field order and names are part of the schema. Declarations with the same
 * name are canonicalized per compilation unit.
 */
class StructType : public Type {
public:
    std::string name_;
    std::vector<StructField> fields_;
    Span span_;
    bool is_external_;

    StructType(std::string name, std::vector<StructField> fields, Span span = Span::Unknown(),
               bool is_external = false);

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::StructType; }
    [[nodiscard]] std::string TypeName() const override { return "StructType"; }

    [[nodiscard]] std::optional<TypePtr> GetFieldType(const std::string& name) const;
    [[nodiscard]] bool HasField(const std::string& name) const;

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&StructType::name_, "name"),
                                              reflection::UsualField(&StructType::fields_, "fields"),
                                              reflection::UsualField(&StructType::is_external_, "is_external"),
                                              reflection::IgnoreField(&StructType::span_, "span")));
    }
};

using StructTypePtr = std::shared_ptr<const StructType>;

/**
 * \brief Distributed window type representation
 */
class WindowType : public Type {
public:
    /**
     * \brief Create a window type
     */
    WindowType() = default;

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::WindowType; }
    [[nodiscard]] std::string TypeName() const override { return "WindowType"; }

    static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using WindowTypePtr = std::shared_ptr<const WindowType>;

/**
 * \brief Get a shared pointer to the singleton WindowType instance
 *
 * \return Shared pointer to WindowType
 */
inline WindowTypePtr GetWindowType()
{
    static const auto windowType = std::make_shared<WindowType>();
    return windowType;
}

/**
 * \brief Pointer type representation
 *
 * Represents a raw pointer to global memory of a specific element type.
 * Corresponds to `!pto.ptr<dtype>` in PTO MLIR.
 * Used as the base-pointer argument for `pl.make_tensor` body ops.
 */
class PtrType : public Type {
public:
    TypePtr type_;            ///< Element type pointed to
    MemorySpace memorySpace_; ///< Memory space the pointer addresses

    /**
     * \brief Create a pointer type
     *
     * \param type Element type
     * \param memorySpace Memory space (defaults to DDR, a global-memory pointer)
     */
    explicit PtrType(TypePtr type, MemorySpace memorySpace = MemorySpace::DDR)
        : type_(std::move(type)), memorySpace_(memorySpace)
    {}

    /**
     * \brief Create a pointer type from an element data type
     *
     * \param dtype Element data type
     * \param memorySpace Memory space (defaults to DDR, a global-memory pointer)
     */
    explicit PtrType(DataType dtype, MemorySpace memorySpace = MemorySpace::DDR)
        : PtrType(std::make_shared<ScalarType>(dtype), memorySpace)
    {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::PtrType; }
    [[nodiscard]] std::string TypeName() const override { return "PtrType"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&PtrType::type_, "type"),
                                              reflection::UsualField(&PtrType::memorySpace_, "memory_space")));
    }
};

using PtrTypePtr = std::shared_ptr<const PtrType>;

enum class TokenKind : uint8_t {
    NORMAL,
    READ,
    WRITE,
};

/**
 * \brief Token type representation
 *
 * Represents an opaque token value used for side-effect ordering.
 * Tokens carry no data and are only used to establish dependencies
 * between operations.READ and WRITE tokens are semantic tokens used
 * by the tensor graph; NORMAL tokens are used by tile graph.
 */
class TokenType : public Type {
public:
    TokenKind kind_;

    explicit TokenType(TokenKind kind = TokenKind::NORMAL) : kind_(kind) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TokenType; }
    [[nodiscard]] std::string TypeName() const override { return "Token"; }

    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(Type::GetFieldDescriptors(),
                              std::make_tuple(reflection::UsualField(&TokenType::kind_, "kind")));
    }
};

using TokenTypePtr = std::shared_ptr<const TokenType>;

/**
 * \brief Get a shared pointer to the singleton TokenType instance
 *
 * \return Shared pointer to TokenType
 */
inline TokenTypePtr GetTokenType(TokenKind kind = TokenKind::NORMAL)
{
    static const auto normalTokenType = std::make_shared<TokenType>(TokenKind::NORMAL);
    static const auto readTokenType = std::make_shared<TokenType>(TokenKind::READ);
    static const auto writeTokenType = std::make_shared<TokenType>(TokenKind::WRITE);
    switch (kind) {
        case TokenKind::READ:
            return readTokenType;
        case TokenKind::WRITE:
            return writeTokenType;
        case TokenKind::NORMAL:
        default:
            return normalTokenType;
    }
}

inline TokenTypePtr GetReadTokenType() { return GetTokenType(TokenKind::READ); }

inline TokenTypePtr GetWriteTokenType() { return GetTokenType(TokenKind::WRITE); }

/**
 * \brief None type representation
 *
 * Represents the absence of a value (void-like). Carries no data.
 */
class NoneType : public Type {
public:
    NoneType() = default;

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::NoneType; }
    [[nodiscard]] std::string TypeName() const override { return "None"; }

    static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using NoneTypePtr = std::shared_ptr<const NoneType>;

/**
 * \brief Get a shared pointer to the singleton NoneType instance
 *
 * \return Shared pointer to NoneType
 */
inline NoneTypePtr GetNoneType()
{
    static const auto noneType = std::make_shared<NoneType>();
    return noneType;
}

/**
 * \brief Logical tensor type representation
 *
 * Represents a logical tensor with dtype and shape, without memory allocation info.
 * Used for tensor values in the PIL/IR layer before memory planning.
 */
class LogicalTensorType : public Type {
public:
    LogicalTensorType() = default;

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::LogicalTensorType; }
    [[nodiscard]] std::string TypeName() const override { return "LogicalTensorType"; }

    static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using LogicalTensorTypePtr = std::shared_ptr<const LogicalTensorType>;

inline LogicalTensorTypePtr GetLogicalTensorType()
{
    static const auto type = std::make_shared<LogicalTensorType>();
    return type;
}

struct TypeLayout {
    size_t size;
    size_t align;
};

/**
 * \brief Get the layout of a type
 */
TypeLayout GetTypeLayout(const TypePtr& type);

/**
 * \brief Get the size of a type
 */
size_t SizeOf(const TypePtr& type);

/**
 * \brief Get the alignment of a type
 */
size_t AlignOf(const TypePtr& type);

} // namespace ir
} // namespace pypto

#endif // PYPTO_IR_TYPE_H_
