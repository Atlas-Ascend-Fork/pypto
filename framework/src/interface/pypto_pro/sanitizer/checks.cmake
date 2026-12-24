# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

function(PTO_Fwk_AddSanitizerChecks target)
    set(_dir "${PTO_FWK_SRC_ROOT}/framework/src/interface/pypto_pro/sanitizer/checks")
    file(GLOB_RECURSE _checks RELATIVE "${_dir}" "${_dir}/*_check.h")
    list(SORT _checks)
    set(_includes "")
    set(_types "")
    foreach(_check IN LISTS _checks)
        get_filename_component(_file "${_check}" NAME)
        if (NOT _file MATCHES "^([a-z][a-z0-9_]*)_check[.]h$")
            message(FATAL_ERROR "Invalid sanitizer check filename: ${_check}")
        endif()
        set(_type "checks::${CMAKE_MATCH_1}::Detection")
        if (_type IN_LIST _types)
            message(FATAL_ERROR "Duplicate sanitizer check basename: ${_file}")
        endif()
        list(APPEND _types "${_type}")
        list(APPEND _includes -include "${_dir}/${_check}")
    endforeach()
    if (NOT _types)
        message(FATAL_ERROR "No sanitizer checks found")
    endif()

    # Only sanitizer sources need the check headers and their matching type list.
    get_target_property(_sources ${target} SOURCES)
    list(FILTER _sources INCLUDE REGEX "/pypto_pro/sanitizer/.*[.]cpp$")
    list(JOIN _types "," _entries)
    set_property(SOURCE ${_sources} APPEND PROPERTY COMPILE_OPTIONS ${_includes})
    set_property(SOURCE ${_sources} APPEND PROPERTY COMPILE_DEFINITIONS "PYPTO_SANITIZER_DETECTIONS=${_entries}")
endfunction()
