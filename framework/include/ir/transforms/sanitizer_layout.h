/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_IR_TRANSFORMS_SANITIZER_LAYOUT_H_
#define PYPTO_IR_TRANSFORMS_SANITIZER_LAYOUT_H_

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "tilefwk/sanitizer_constants.h"

#include "ir/op_attr_types.h"

namespace pypto {
namespace ir {

/// PhaseOpKind values travel in the op_kind word of PhaseAccessRecord
enum class PhaseOpKind : uint32_t {
    Matmul = 1,
    MatmulAcc = 2,
    MatmulBias = 3,
    MatmulMx = 4,
    MatmulMxAcc = 5,
    Store = 6,
    StoreTile = 7, // reserved: store_tile lowers to block.store
    Move = 8,
    MoveFp = 9,  // reserved: the frontend no longer emits move_fp
    Insert = 10, // Acc->Mat insert reads the Acc tile (src) with STPhase
};

/// Max logical tensor rank the GM bounds check records
constexpr uint32_t kSanitizerMaxTensorDims = 5;

// The field list determines both the object layout and the order and signedness on the wire
#define PYPTO_SANITIZER_DECLARE_FIELD(Type, Name) Type Name;
#define PYPTO_SANITIZER_FIELD_NAME(Type, Name) #Name,
#define PYPTO_SANITIZER_FIELD_MEMBER(Type, Name) &Record::Name,
#define PYPTO_SANITIZER_FIELD_SIGNED(Type, Name) std::is_signed_v<Type>,
#define PYPTO_SANITIZER_CHECK_FIELD(Type, Name) \
    static_assert(std::is_same_v<Type, int32_t> || std::is_same_v<Type, uint32_t>, "expected int32_t or uint32_t");

#define PYPTO_SANITIZER_RECORD(Name, Id, Fields)                                                        \
    struct Name##Record {                                                                               \
        Fields(PYPTO_SANITIZER_DECLARE_FIELD) struct Schema {                                           \
            using Record = Name##Record;                                                                \
            static_assert((Id) > 0 && (Id) <= 0xffffU, "sanitizer record id must fit the low 16 bits"); \
            static constexpr uint32_t kDet = Id;                                                        \
            static constexpr const char* kName = #Name;                                                 \
            static constexpr const char* const kFieldNames[] = {Fields(PYPTO_SANITIZER_FIELD_NAME)};    \
            static constexpr bool kFieldSigned[] = {Fields(PYPTO_SANITIZER_FIELD_SIGNED)};              \
            static constexpr auto kFields = std::tuple{Fields(PYPTO_SANITIZER_FIELD_MEMBER)};           \
            Fields(PYPTO_SANITIZER_CHECK_FIELD)                                                         \
        };                                                                                              \
    }

template <typename Record>
using SanitizerRecordTraits = typename Record::Schema;

// Extensions reuse these field lists verbatim before adding their own words
#define PYPTO_GM_ACCESS_FIELDS(FIELD) \
    FIELD(uint32_t, ndim)             \
    FIELD(int32_t, off0)              \
    FIELD(int32_t, off1)              \
    FIELD(int32_t, off2)              \
    FIELD(int32_t, off3)              \
    FIELD(int32_t, off4)              \
    FIELD(int32_t, dim0)              \
    FIELD(int32_t, dim1)              \
    FIELD(int32_t, dim2)              \
    FIELD(int32_t, dim3)              \
    FIELD(int32_t, dim4)              \
    FIELD(uint32_t, acc_row)          \
    FIELD(uint32_t, acc_col)          \
    FIELD(int32_t, win_ax0)           \
    FIELD(int32_t, win_ax1)
PYPTO_SANITIZER_RECORD(GmAccess, 1, PYPTO_GM_ACCESS_FIELDS);

#define PYPTO_TILE_ACCESS_FIELDS(FIELD) \
    FIELD(int32_t, dim_row)             \
    FIELD(int32_t, dim_col)             \
    FIELD(int32_t, off_row)             \
    FIELD(int32_t, off_col)             \
    FIELD(int32_t, acc_row)             \
    FIELD(int32_t, acc_col)             \
    FIELD(int32_t, layout_kind)         \
    FIELD(int32_t, inner_rows)          \
    FIELD(int32_t, inner_cols)          \
    FIELD(int32_t, base_addr)           \
    FIELD(int32_t, shape_row)           \
    FIELD(int32_t, shape_col)           \
    FIELD(int32_t, dtype_bits)
PYPTO_SANITIZER_RECORD(TileAccess, 2, PYPTO_TILE_ACCESS_FIELDS);

#define PYPTO_MUTEX_ACCESS_FIELDS(FIELD) \
    FIELD(uint32_t, mutex_id)            \
    FIELD(uint32_t, pipe)                \
    FIELD(uint32_t, is_lock)
PYPTO_SANITIZER_RECORD(MutexAccess, 3, PYPTO_MUTEX_ACCESS_FIELDS);

#define PYPTO_VIEW_SHAPE_FIELDS(FIELD) \
    FIELD(int32_t, dim0)               \
    FIELD(int32_t, dim1)               \
    FIELD(int32_t, dim2)               \
    FIELD(int32_t, dim3)               \
    FIELD(int32_t, dim4)               \
    FIELD(int32_t, src_dim0)           \
    FIELD(int32_t, src_dim1)           \
    FIELD(int32_t, src_dim2)           \
    FIELD(int32_t, src_dim3)           \
    FIELD(int32_t, src_dim4)           \
    FIELD(int32_t, fp_bytes)           \
    FIELD(int32_t, src_bytes)
PYPTO_SANITIZER_RECORD(ViewShape, 4, PYPTO_VIEW_SHAPE_FIELDS);

#define PYPTO_TILE_SCALAR_FIELDS(FIELD) \
    FIELD(uint32_t, dim_row)            \
    FIELD(uint32_t, dim_col)            \
    FIELD(int32_t, offset)
PYPTO_SANITIZER_RECORD(TileScalar, 5, PYPTO_TILE_SCALAR_FIELDS);

#define PYPTO_TILE_DECL_FIELDS(FIELD) \
    FIELD(int32_t, addr)              \
    FIELD(int32_t, size)              \
    FIELD(uint32_t, space)            \
    FIELD(uint32_t, numel)            \
    FIELD(uint32_t, decl_idx)
PYPTO_SANITIZER_RECORD(TileDecl, 6, PYPTO_TILE_DECL_FIELDS);

#define PYPTO_PHASE_ACCESS_FIELDS(FIELD) \
    FIELD(uint32_t, op_kind)             \
    FIELD(uint32_t, phase)               \
    FIELD(int32_t, acc_addr)             \
    FIELD(int32_t, acc_src_addr)         \
    FIELD(int32_t, acc_valid_rows)       \
    FIELD(int32_t, acc_valid_cols)       \
    FIELD(int32_t, acc_src_valid_rows)   \
    FIELD(int32_t, acc_src_valid_cols)
PYPTO_SANITIZER_RECORD(PhaseAccess, 7, PYPTO_PHASE_ACCESS_FIELDS);

#define PYPTO_SYNC_ACCESS_FIELDS(FIELD) \
    FIELD(int32_t, event_id)            \
    FIELD(uint32_t, set_pipe)           \
    FIELD(uint32_t, wait_pipe)          \
    FIELD(uint32_t, is_src)
PYPTO_SANITIZER_RECORD(SyncAccess, 8, PYPTO_SYNC_ACCESS_FIELDS);

#define PYPTO_SCALAR_AXIS_FIELDS(FIELD) \
    FIELD(uint32_t, is_tile)            \
    FIELD(uint32_t, axis)               \
    FIELD(uint32_t, is_unsigned)        \
    FIELD(uint32_t, index_lo)           \
    FIELD(uint32_t, index_hi)           \
    FIELD(uint32_t, bound_lo)           \
    FIELD(uint32_t, bound_hi)
PYPTO_SANITIZER_RECORD(ScalarAxis, 9, PYPTO_SCALAR_AXIS_FIELDS);

using BuiltinSanitizerRecords = std::tuple<GmAccessRecord, TileAccessRecord, MutexAccessRecord, ViewShapeRecord,
                                           TileScalarRecord, TileDeclRecord, PhaseAccessRecord, SyncAccessRecord,
                                           ScalarAxisRecord>;

// Framework-provided words that follow the struct fields of every record on the wire: the source line
inline constexpr uint32_t kSanitizerTrailingWords = 1;
inline constexpr const char* const kSanitizerTrailingFieldNames[] = {"line"};
static_assert(sizeof(kSanitizerTrailingFieldNames) / sizeof(kSanitizerTrailingFieldNames[0]) == kSanitizerTrailingWords,
              "trailing word names must cover every trailing word");

template <typename Record>
constexpr uint32_t SanitizerRecordWordCount()
{
    static_assert(alignof(Record) == sizeof(uint32_t) && sizeof(Record) % sizeof(uint32_t) == 0,
                  "sanitizer records must be packed 32-bit words");
    static_assert(
        sizeof(Record) / sizeof(uint32_t) == std::tuple_size_v<decltype(SanitizerRecordTraits<Record>::kFields)>,
        "sanitizer record members and declared fields differ");
    return sizeof(Record) / sizeof(uint32_t) + kSanitizerTrailingWords;
}

// The compiled check list stays private to the interface library
uint32_t SanitizerRecordWordCount(uint32_t detId);

using SanitizerFields = std::vector<std::pair<std::string, std::string>>;
using SanitizerLayouts = std::map<uint32_t, std::pair<std::string, SanitizerFields>>;
SanitizerLayouts SanitizerRecordLayouts();

} // namespace ir
} // namespace pypto

#endif // PYPTO_IR_TRANSFORMS_SANITIZER_LAYOUT_H_
