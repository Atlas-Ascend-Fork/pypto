/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_PRO_SANITIZER_COLLECTORS_H_
#define PYPTO_PRO_SANITIZER_COLLECTORS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ir/stmt.h"
#include "ir/transforms/sanitizer_layout.h"

namespace pypto {
namespace ir {

class CollectorContext {
public:
    CollectorContext(const ExprPtr& region, const ExprPtr& capacity, TypePtr target, uint32_t& tileDeclCounter)
        : region_(region), capacity_(capacity), target_(std::move(target)), tileDeclCounter_(tileDeclCounter)
    {}

    const TypePtr& TargetType() const { return target_; }
    uint32_t NextTileDeclaration() { return ++tileDeclCounter_; }

    template <typename Record, typename... Fields>
    StmtPtr Log(const CallPtr& call, Fields&&... fields) const
    {
        static_assert(sizeof...(Fields) + kSanitizerTrailingWords == SanitizerRecordWordCount<Record>(),
                      "sanitizer collector field count does not match the record");
        return LogFields<Record>(call, {std::forward<Fields>(fields)...});
    }

    template <typename Record>
    StmtPtr LogFields(const CallPtr& call, std::vector<ExprPtr> fields) const
    {
        return MakeLogStmt(SanitizerRecordTraits<Record>::kDet, std::move(fields), call);
    }

private:
    StmtPtr MakeLogStmt(uint32_t detId, std::vector<ExprPtr> fields, const CallPtr& call) const;

    const ExprPtr& region_;
    const ExprPtr& capacity_;
    TypePtr target_;
    uint32_t& tileDeclCounter_;
};

struct Collector {
    const char* op;
    StmtPtr (*collect)(CollectorContext&, const CallPtr&);
    uint32_t order = 3;
};

const std::vector<Collector>& CollectorsFor(const std::string& op);

namespace collectors {

ExprPtr ReadArgument(const CallPtr& call, size_t index, const char* requiredName);
bool IsConvTile(const ExprPtr& tile);
ExprPtr TileDim(const ExprPtr& tile, int axis);
ExprPtr TensorAxis(const ExprPtr& tensor, size_t axis, bool stride = false);
ExprPtr Int64Const(int64_t v);
ExprPtr RuntimeTileAddr(const ExprPtr& tile);
std::pair<int64_t, int64_t> TileDims(const ExprPtr& tile);
ExprPtr ShapeProduct(const ExprPtr& tensor, const Span& span);
void AppendPaddedDims(std::vector<ExprPtr>& fields, const std::vector<ExprPtr>& dims);

} // namespace collectors
} // namespace ir
} // namespace pypto

#endif // PYPTO_PRO_SANITIZER_COLLECTORS_H_
