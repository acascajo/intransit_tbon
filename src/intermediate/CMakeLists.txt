add_executable(tbon_intermediate
    src/IntermediateNode.cpp
    src/Aggregator.cpp
    src/InferencePipeline.cpp
    src/main.cpp
)

target_include_directories(tbon_intermediate PRIVATE include)

target_link_libraries(tbon_intermediate PRIVATE tbon_common)

# Enable full ONNX inference pipeline when ONNX Runtime is available.
# Without it the node compiles in passive mode: aggregate + forward, no scoring.
if(ONNXRuntime_FOUND)
    target_link_libraries(tbon_intermediate PRIVATE ONNXRuntime::ONNXRuntime)
    target_compile_definitions(tbon_intermediate PRIVATE TBON_WITH_ONNX)
endif()

target_compile_options(tbon_intermediate PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

set_target_properties(tbon_intermediate PROPERTIES
    OUTPUT_NAME              "tbon-intermediate"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
