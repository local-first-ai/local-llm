# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(local_llm_recognition LANGUAGES CXX)
add_library(local_llm_recognition STATIC speech.cc ocr.cc)
target_compile_features(local_llm_recognition PUBLIC cxx_std_17)
set_target_properties(local_llm_recognition PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(local_llm_recognition PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "OHOS")
  set(core "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
  target_sources(local_llm_recognition PRIVATE
    "${core}/backend/nnrt/nnrt_graph.cc"
    "${core}/backend/nnrt/nnrt_wrapper.cc"
    "${core}/manifest/msl_package_reader.cc")
  target_include_directories(local_llm_recognition PRIVATE "${core}")
  target_link_libraries(local_llm_recognition PUBLIC mindspore_lite_ndk dl)
else()
  find_path(MSLITE_INCLUDE include/c_api/model_c.h HINTS "${MSLITE_ROOT}/runtime" REQUIRED)
  find_library(MSLITE_LIB mindspore-lite HINTS "${MSLITE_ROOT}/runtime/lib" REQUIRED)
  target_include_directories(local_llm_recognition PRIVATE "${MSLITE_INCLUDE}")
  target_link_libraries(local_llm_recognition PUBLIC "${MSLITE_LIB}")
endif()

option(LOCAL_LLM_RECOGNITION_TESTS "Build host recognition checks" OFF)
if(LOCAL_LLM_RECOGNITION_TESTS AND NOT CMAKE_SYSTEM_NAME STREQUAL "OHOS")
  enable_testing()
  add_executable(recognition_test test.cc)
  target_link_libraries(recognition_test PRIVATE local_llm_recognition)
  add_test(NAME recognition_inputs COMMAND recognition_test)
endif()
