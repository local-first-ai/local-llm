# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(qwen4_napi LANGUAGES CXX)


if(NOT TARGET local_llm::qwen4)
  if(LocalLLMQwen4_DIR)
    find_package(LocalLLMQwen4 CONFIG REQUIRED)
  else()
    add_subdirectory("../../models/qwen4_35b_a3b/runtime" q4_runtime)
  endif()
endif()

add_library(qwen4_napi SHARED q4_napi.cc)
target_compile_options(qwen4_napi PRIVATE -O3 -Wno-unused-parameter)
target_link_libraries(qwen4_napi PRIVATE local_llm::qwen4 ace_napi.z hilog_ndk.z)

option(Q4_TEMPORAL_CACHE "Use predicted expert reuse for accelerator cache replacement" OFF)
option(Q4_TEMPORAL_PREFETCH "Combine cross-token and within-token expert prefetch" OFF)
target_compile_definitions(qwen4_napi PRIVATE
  Q4_TEMPORAL_CACHE=$<BOOL:${Q4_TEMPORAL_CACHE}>
  Q4_TEMPORAL_PREFETCH=$<BOOL:${Q4_TEMPORAL_PREFETCH}>)

set(Q4_DRAFT_POLICY "confidence" CACHE STRING "DFlash2 verification width policy")
set_property(CACHE Q4_DRAFT_POLICY PROPERTY STRINGS confidence learned cutoff)
if(Q4_DRAFT_POLICY STREQUAL "learned")
  target_compile_definitions(qwen4_napi PRIVATE Q4_LEARNED_WIDTH=1)
elseif(Q4_DRAFT_POLICY STREQUAL "cutoff")
  target_compile_definitions(qwen4_napi PRIVATE Q4_PREFIX_CUTOFF=1)
elseif(NOT Q4_DRAFT_POLICY STREQUAL "confidence")
  message(FATAL_ERROR "Choose confidence, learned or cutoff for Q4_DRAFT_POLICY")
endif()

option(Q4_DECODE_GRAPH "Use one NNRT graph for each decode step" OFF)
if(Q4_DECODE_GRAPH)
  target_compile_definitions(qwen4_napi PRIVATE Q4_DECODE_GRAPH=1)
endif()

# Recognition is independent of the chat runtime. Calls run on ArkTS workers.
add_subdirectory("../../models/recognition" recognition)
add_library(recognition_napi SHARED recognition_napi.cc)
target_link_libraries(recognition_napi PRIVATE local_llm_recognition ace_napi.z)

# Install a self-contained client SDK. Only these files cross the app boundary.
if(NOT OHOS_ARCH STREQUAL "arm64-v8a" OR NOT OHOS_STL STREQUAL "c++_shared")
  message(FATAL_ERROR "The HarmonyOS SDK requires OHOS_ARCH=arm64-v8a and OHOS_STL=c++_shared")
endif()
install(TARGETS qwen4_napi recognition_napi LIBRARY DESTINATION libs/arm64-v8a)
install(FILES "${OHOS_SDK_NATIVE}/llvm/lib/aarch64-linux-ohos/libc++_shared.so"
        DESTINATION libs/arm64-v8a)
foreach(module IN ITEMS libqwen4_napi librecognition_napi)
  install(FILES "types/${module}/index.d.ts" "types/${module}/oh-package.json5"
          DESTINATION "types/${module}")
endforeach()
install(FILES arkts/Recognition.ets DESTINATION arkts)
