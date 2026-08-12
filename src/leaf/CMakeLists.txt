add_executable(tbon_leaf
    src/LeafNode.cpp
    src/main.cpp
)

target_include_directories(tbon_leaf PRIVATE include)

target_link_libraries(tbon_leaf PRIVATE tbon_common)

target_compile_options(tbon_leaf PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

set_target_properties(tbon_leaf PROPERTIES
    OUTPUT_NAME              "tbon-leaf"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
