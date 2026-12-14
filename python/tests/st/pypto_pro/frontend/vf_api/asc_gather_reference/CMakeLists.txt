# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(asc_gather_reference LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
add_executable(asc_gather_reference gather.asc)
target_compile_options(asc_gather_reference PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-9201>)
target_link_libraries(asc_gather_reference PRIVATE ascendcl)

if(NOT IS_DIRECTORY "${PTO_INCLUDE_DIR}/pto")
    message(FATAL_ERROR "Set PTO_INCLUDE_DIR to the current A6 PTO checkout's include directory")
endif()
target_include_directories(asc_gather_reference PRIVATE "${PTO_INCLUDE_DIR}")
