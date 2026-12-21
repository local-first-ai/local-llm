# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# Qwen4-35B-A3B 4-Bit Lossless Runtime & Device Tools (HarmonyOS ARMv8.6 + NNRT)
#
# Standalone build:
#   cmake -S models/qwen4_35b_a3b -B build_q4 \
#     -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
#     -DOHOS_ARCH=arm64-v8a -DCMAKE_BUILD_TYPE=Release
#   cmake --build build_q4 -j8
#
# Or automatically built via root `bash build.sh -b nnrt -j8`.

cmake_minimum_required(VERSION 3.16)
project(qwen4_35b_a3b_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "OHOS")
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        include(CTest)
        if(BUILD_TESTING)
            add_subdirectory(tests)
        endif()
    endif()
    message(STATUS "Device targets require the HarmonyOS toolchain")
    return()
endif()

add_subdirectory(runtime)
install(TARGETS q4_runtime EXPORT LocalLLMQwen4)
install(EXPORT LocalLLMQwen4 NAMESPACE local_llm:: FILE LocalLLMQwen4Config.cmake
        DESTINATION lib/cmake/LocalLLMQwen4)
install(DIRECTORY runtime/ DESTINATION include/local_llm/qwen4 FILES_MATCHING PATTERN "*.h")

add_executable(q4-chat runtime/q4_main.cc)
target_link_libraries(q4-chat PRIVATE local_llm::qwen4)
target_compile_options(q4-chat PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function)
target_link_options(q4-chat PRIVATE -static-libstdc++)
install(TARGETS q4-chat RUNTIME DESTINATION bin)

add_executable(q4-example EXCLUDE_FROM_ALL examples/generate.cc)
target_link_libraries(q4-example PRIVATE local_llm::qwen4)
target_link_options(q4-example PRIVATE -static-libstdc++)

option(Q4_BUILD_TOOLS "Build the device asset receiver" ON)
if(Q4_BUILD_TOOLS)
    add_executable(q4-recv tools/q4_recv.c)
    target_compile_options(q4-recv PRIVATE -O2 -Wall)
    install(TARGETS q4-recv RUNTIME DESTINATION bin)
endif()
