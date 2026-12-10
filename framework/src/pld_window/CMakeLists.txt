# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# pypto's public comm capability: one shared library, one process-wide manager.
#
# Mechanism (window build/connect) + manager (per-operator registry) live in this one
# artifact, so every consumer of libpypto_comm shares one registry and one
# channel quota. Windows live until process exit. The pypto JIT runtime uses its
# own WindowContext and does not link this library.
#
# Export control (no checked-in .map):
#   1) -fvisibility=hidden + PYPTO_COMM_API / PYPTO_COMM_HIDDEN on declarations
#   2) a linker version-script generated here at configure time so only the public
#      PyptoComm* C ABI appears in the dynamic table (hides libstdc++ weak leaks)
#
# Platform deps: acl / hccl / hcomm headers (+ dlog via cmake package slog /
# libascendalog; header is dlog_pub.h). acl/hccl/hcomm symbols resolve from the
# loading process; dlog is linked.

if (BUILD_WITH_CANN)
    if (NOT TARGET slog)
        find_cann_package(slog REQUIRED)
    endif ()

    set(_pypto_comm_version_script "${CMAKE_CURRENT_BINARY_DIR}/pypto_comm.version")
    file(WRITE "${_pypto_comm_version_script}"
"{
  global:
    PyptoCommAbiVersion;
    PyptoCommLastError;
    PyptoCommWindowEnsure;
    PyptoCommWindowQueryByOp;
  local:
    *;
};
")

    add_library(pypto_comm SHARED
            pld_window.cpp
            pld_window_manager.cpp)
    set_target_properties(pypto_comm PROPERTIES
            OUTPUT_NAME pypto_comm
            VERSION 1.0.0
            SOVERSION 1
            POSITION_INDEPENDENT_CODE ON
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON)
    target_include_directories(pypto_comm PUBLIC
            ${PTO_FWK_SRC_ROOT}/framework/include)
    target_include_directories(pypto_comm PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(pypto_comm PRIVATE BUILD_WITH_CANN)
    target_compile_options(pypto_comm PRIVATE
            -fvisibility=hidden
            -fvisibility-inlines-hidden)
    target_link_options(pypto_comm PRIVATE
            "-Wl,--version-script=${_pypto_comm_version_script}")
    set_property(TARGET pypto_comm APPEND PROPERTY LINK_DEPENDS "${_pypto_comm_version_script}")

    # hcomm_res_defs.h includes "securec.h". hcomm_headers does not export that
    # directory. tile_fwk_adapter compiles the same header by linking c_sec, whose
    # interface include directory is the securec package. Follow that instead of
    # searching the filesystem: yellow-zone builds keep the header on the c_sec
    # target, and c_sec_headers is often absent.
    target_link_libraries(pypto_comm PRIVATE
            hcomm_headers
            acl_rt_headers
            c_sec
            slog
            dl)

    install(TARGETS pypto_comm
            LIBRARY DESTINATION lib)
    # Public ABI: pld_window.h only. Ensure/Lookup helpers live in the operator repo.
    install(FILES ${PTO_FWK_SRC_ROOT}/framework/include/pypto/comm/pld_window.h
            DESTINATION include/pypto/comm)
endif ()
