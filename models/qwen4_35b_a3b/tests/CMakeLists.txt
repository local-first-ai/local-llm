# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
foreach(test acceptance cache_plan context cross_token decode_stage demand_transfer hot_slots io_profile next2 generate_hooks weight_layout)
    add_executable(test_${test} ${test}.cc)
    # The tests use assert(), including in Release builds.
    target_compile_options(test_${test} PRIVATE -UNDEBUG -Wall -Wextra)
    target_link_libraries(test_${test} PRIVATE Threads::Threads)
    if(test STREQUAL "next2")
        add_test(NAME q4.${test} COMMAND test_${test} "${CMAKE_CURRENT_BINARY_DIR}/next2.bin")
    else()
        add_test(NAME q4.${test} COMMAND test_${test})
    endif()
endforeach()
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
add_test(NAME q4.python COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s tests -v
         WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
set_tests_properties(q4.python PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
