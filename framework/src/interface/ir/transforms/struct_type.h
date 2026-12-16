/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef PYPTO_IR_TRANSFORMS_STRUCT_TYPE_H_
#define PYPTO_IR_TRANSFORMS_STRUCT_TYPE_H_

#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "ir/type.h"

namespace pypto {
namespace ir {

struct StructLayout {
    TypeLayout layout;
    std::vector<size_t> fieldOffsets;
};

/**
 * \brief Get the layout of a struct type
 */
StructLayout GetStructLayout(const StructTypePtr& type);

/**
 * \brief Get the offset of a field in a struct layout
 */
size_t OffsetOf(const StructTypePtr& type, std::string_view field);

/**
 * \brief Order struct declarations so every field dependency precedes its user
 *
 */
[[nodiscard]] std::vector<std::string> StructDeclarationOrder(const std::map<std::string, StructTypePtr>& types);

} // namespace ir
} // namespace pypto

#endif // PYPTO_IR_TRANSFORMS_STRUCT_TYPE_H_
