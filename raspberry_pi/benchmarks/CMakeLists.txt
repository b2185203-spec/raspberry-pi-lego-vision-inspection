cmake_minimum_required(VERSION 3.19)
project(vision_microbenchmarks LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "bench_preprocess_neon requires AArch64 and GCC or Clang")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

# Compile the same scalar source twice so the vectorization flag is the only difference.
foreach(variant preprocess_scalar preprocess_auto)
    add_library(${variant} OBJECT preprocess_scalar.cpp)
    target_compile_definitions(${variant} PRIVATE PREPROCESS_SYMBOL=${variant})
    target_compile_options(${variant} PRIVATE -O3 -Wall -Wextra)
endforeach()
target_compile_options(preprocess_scalar PRIVATE -fno-tree-vectorize)

add_executable(bench_preprocess_neon
    bench_preprocess_neon.cpp
    preprocess_neon.cpp
    $<TARGET_OBJECTS:preprocess_scalar>
    $<TARGET_OBJECTS:preprocess_auto>)
target_include_directories(bench_preprocess_neon PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(bench_preprocess_neon PRIVATE ${OpenCV_LIBS})
target_compile_options(bench_preprocess_neon PRIVATE -O3 -Wall -Wextra)
