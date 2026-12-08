# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(_Target ${PTO_Fwk_UTestNamePrefix}_passes)

file(GLOB_RECURSE _Sources src/*.cpp)

set(_PgoVfLdLibraries pypto_pass_pgo_vf)
if(TARGET pypto_pass_pgo_vf_test)
    list(APPEND _PgoVfLdLibraries pypto_pass_pgo_vf_test)
endif()

# Test double of the pypto_pass_pgo_vf plugin: the PGOVF host-pass UTs register it through the
# public PluginManager API, so every restore path runs against a controlled chain output without
# the real implementation. tile_fwk_intf_pub carries the build-wide ABI/include interface the
# framework binaries share - the mock must compile with the same std::string ABI to read the
# plugin-bound pypto::ir objects.
add_library(pypto_pass_pgo_vf_mock SHARED mock/pgo_vf_mock_plugin.cpp)
target_include_directories(pypto_pass_pgo_vf_mock PRIVATE
        ${PTO_FWK_SRC_ROOT}/framework/include
        ${PTO_FWK_SRC_ROOT}/framework/include/pypto_pro
        ${PTO_FWK_SRC_ROOT}/framework/src
        ${PTO_FWK_SRC_ROOT}/framework/src/interface
        ${PTO_FWK_SRC_ROOT}/framework/src/interface/machine/device)
target_link_libraries(pypto_pass_pgo_vf_mock PRIVATE tile_fwk_interface tile_fwk_intf_pub)

PTO_Fwk_UTest_AddCaseLib(
        TARGET ${_Target}
        SOURCES ${_Sources}
        LINK_LIBRARIES pypto_pass_pgo_vf_mock
        LD_LIBRARIES_EXT ${_PgoVfLdLibraries} pypto_pass_pgo_vf_mock
)
if(TARGET pypto_pass_pgo_vf_test)
    add_dependencies(${_Target} pypto_pass_pgo_vf_test)
endif()
get_target_property(_pgo_vf_compile_definitions pypto_pass_pgo_vf COMPILE_DEFINITIONS)
if("PGO_VF_SKIP" IN_LIST _pgo_vf_compile_definitions)
    set_source_files_properties(src/test_pgo_vf.cpp src/test_pgo_vf_pass.cpp
                                PROPERTIES COMPILE_DEFINITIONS PGO_VF_SKIP)
endif()
add_custom_command(
        TARGET ${_Target} PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/config/pass/json
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/src/ut_json/*.json ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/config/pass/json
        COMMENT "Copy ${_Target} dependence config file to ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/config/pass/json"
)
