# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(local_llm_chat_tests LANGUAGES CXX)
enable_testing()
add_executable(test_context chat_context.cc)
target_include_directories(test_context PRIVATE .. ../../../models/qwen4_35b_a3b/runtime)
target_compile_features(test_context PRIVATE cxx_std_17)
target_compile_options(test_context PRIVATE -UNDEBUG -Wall -Wextra)
add_test(NAME chat.context COMMAND test_context)
