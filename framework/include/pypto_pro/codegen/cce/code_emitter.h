/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PYPTO_CODEGEN_CCE_CODE_EMITTER_H_
#define PYPTO_CODEGEN_CCE_CODE_EMITTER_H_

#include <sstream>
#include <string>

namespace pypto {
namespace codegen {

/**
 * \brief Utility class for emitting structured C++ code with indentation
 *
 * CodeEmitter manages code generation with proper indentation and line buffering.
 * It provides methods to emit lines, blocks, and manage indentation levels.
 */
class CodeEmitter {
public:
    explicit CodeEmitter(bool debugLineInfo = false) : debugLineInfo_(debugLineInfo) {}

    /**
     * \brief Emit code with current indentation on each nonempty line
     *
     * \param line Code with any relative indentation and no trailing newline
     */
    void EmitLine(const std::string& line);

    /**
     * \brief Increase indentation level by one
     */
    void IncreaseIndent();

    /**
     * \brief Decrease indentation level by one
     */
    void DecreaseIndent();

    /**
     * \brief Emit raw text without indentation (already formatted)
     */
    void EmitRaw(const std::string& text);

    /**
     * \brief Get current indentation level
     */
    int GetIndentLevel() const { return indentLevel_; }

    /**
     * \brief Set indentation level (used for save/restore around buffer manipulation)
     */
    void SetIndentLevel(int level) { indentLevel_ = level; }

    /**
     * \brief Get the currently accumulated code
     *
     * \return The generated code as a string
     */
    std::string GetCode() const;

    /**
     * \brief Clear all accumulated code
     */
    void Clear();

private:
    /**
     * \brief Get the indentation string for the current level
     *
     * \return String containing spaces for current indentation
     */
    std::string GetIndent() const;

    std::stringstream buffer_; ///< Buffer for accumulated code
    int indentLevel_{0};       ///< Current indentation level (0-based)
    const bool debugLineInfo_;

    static constexpr int kIndentSpaces = 4; ///< Number of spaces per indent level
};

} // namespace codegen
} // namespace pypto

#endif // PYPTO_CODEGEN_CCE_CODE_EMITTER_H_
