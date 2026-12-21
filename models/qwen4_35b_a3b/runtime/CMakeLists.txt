# SPDX-License-Identifier: Apache-2.0
# Shared by the command-line tools, the N-API demo and external OHOS clients.
add_library(q4_runtime INTERFACE)
add_library(local_llm::qwen4 ALIAS q4_runtime)
set_target_properties(q4_runtime PROPERTIES EXPORT_NAME qwen4)
target_compile_features(q4_runtime INTERFACE cxx_std_20)
target_compile_options(q4_runtime INTERFACE -march=armv8.6-a+fp16+i8mm+dotprod)
target_include_directories(q4_runtime INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    "$<INSTALL_INTERFACE:include/local_llm/qwen4>")
target_link_libraries(q4_runtime INTERFACE neural_network_core pthread dl)
