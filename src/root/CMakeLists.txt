add_executable(tbon_root
    src/RootNode.cpp
    src/AlertStore.cpp
    src/ModelDistributor.cpp
    src/main.cpp
)

target_include_directories(tbon_root PRIVATE include)

target_link_libraries(tbon_root PRIVATE tbon_common)

target_compile_options(tbon_root PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

set_target_properties(tbon_root PROPERTIES
    OUTPUT_NAME              "tbon-root"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
