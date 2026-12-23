set(step1_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    instrument.py
    "${SOURCE_ROOT}/image_preprocessor.hpp"
    "${SOURCE_ROOT}/position_rules.hpp"
    "${SOURCE_ROOT}/yolo_detector.hpp")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/instrument.py"
            "${SOURCE_ROOT}" "${step1_generated}"
    COMMAND_ERROR_IS_FATAL ANY)

add_executable(step1_benchmark benchmark.cpp)
add_executable(step1_verify ../verify.cpp)
target_compile_definitions(step1_verify PRIVATE ACCEPTANCE_INSTRUMENTED)
foreach(target step1_benchmark step1_verify)
    target_include_directories(${target} PRIVATE "${step1_generated}" "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/.." "${SOURCE_ROOT}" ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_ROOT}/include")
    target_link_directories(${target} PRIVATE "${ONNXRUNTIME_ROOT}/lib")
    target_link_libraries(${target} PRIVATE onnxruntime ${OpenCV_LIBS})
    target_compile_options(${target} PRIVATE -Wall -Wextra)
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
endforeach()
