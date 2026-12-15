# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# pypto's public comm capability: one shared library + one process-wide manager, so
# every consumer shares one registry and one channel quota. Windows live until process
# exit; the pypto JIT runtime keeps its own WindowContext and does not link this library.
#
# Export control: -fvisibility=hidden plus the version script generated below, so only
# the PyptoComm* C ABI is reachable.
#
# CANN is optional: compile macro, header paths and libraries are all generator-expression
# gated, so a build without the SDK still produces a stub library. UT builds compile the
# stub on purpose (ENABLE_UTEST) and stay device-free.

if (BUILD_WITH_CANN)
    if (NOT TARGET slog)
        find_cann_package(slog REQUIRED)
    endif ()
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
        pld_window_manager.cpp
        pld_backend.cpp)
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

# hcomm_res_defs.h pulls "securec.h", which hcomm_headers does not export; c_sec carries
# that include dir. Same as tile_fwk_adapter.
target_compile_definitions(pypto_comm PRIVATE
        $<BUILD_INTERFACE:$<$<AND:$<BOOL:${BUILD_WITH_CANN}>,$<NOT:$<BOOL:${ENABLE_UTEST}>>>:BUILD_WITH_CANN>>)
target_compile_options(pypto_comm PRIVATE
        -fvisibility=hidden
        -fvisibility-inlines-hidden)
target_link_options(pypto_comm PRIVATE
        "-Wl,--version-script=${_pypto_comm_version_script}")
set_property(TARGET pypto_comm APPEND PROPERTY LINK_DEPENDS "${_pypto_comm_version_script}")

target_link_libraries(pypto_comm PRIVATE
        c_sec
        dl
        $<BUILD_INTERFACE:$<$<BOOL:${BUILD_WITH_CANN}>:hcomm_headers>>
        $<BUILD_INTERFACE:$<$<BOOL:${BUILD_WITH_CANN}>:acl_rt_headers>>
        $<BUILD_INTERFACE:$<$<BOOL:${BUILD_WITH_CANN}>:slog>>)

install(TARGETS pypto_comm
        LIBRARY DESTINATION lib)
# Public ABI: pld_window.h only. Ensure/Lookup helpers live in the operator repo.
install(FILES ${PTO_FWK_SRC_ROOT}/framework/include/pypto/comm/pld_window.h
        DESTINATION include/pypto/comm)
