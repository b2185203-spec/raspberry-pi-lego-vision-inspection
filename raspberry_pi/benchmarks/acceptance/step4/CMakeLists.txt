add_executable(step4_benchmark pipeline_benchmark.cpp)
add_executable(step4_verify ../verify.cpp)
target_compile_definitions(step4_verify PRIVATE ACCEPTANCE_INSTRUMENTED STEP4_PIPELINE_VERIFY)
foreach(target step4_benchmark step4_verify)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/../step1/generated"
        "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_SOURCE_DIR}/../step1"
        "${SOURCE_ROOT}" ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_ROOT}/include")
    target_link_directories(${target} PRIVATE "${ONNXRUNTIME_ROOT}/lib")
    target_link_libraries(${target} PRIVATE Threads::Threads onnxruntime ${OpenCV_LIBS})
    target_compile_options(${target} PRIVATE -Wall -Wextra)
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
endforeach()
