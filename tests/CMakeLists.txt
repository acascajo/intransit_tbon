# ── Google Test ────────────────────────────────────────────────────────────────
find_package(GTest QUIET)
if(NOT GTest_FOUND)
    message(STATUS "GTest not installed — fetching via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.14.0
        GIT_SHALLOW    TRUE
    )
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

# ── Unit tests ─────────────────────────────────────────────────────────────────
add_executable(tbon_unit_tests
    unit/test_metrics.cpp
    unit/test_aggregator.cpp
    unit/test_config.cpp
    unit/test_framing.cpp
    unit/test_logger.cpp
    unit/test_packet.cpp
    unit/test_leaf.cpp
    unit/test_root.cpp
    unit/test_intermediate.cpp
    ${CMAKE_SOURCE_DIR}/src/leaf/src/LeafNode.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/RootNode.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/AlertStore.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/IntermediateNode.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/Aggregator.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/InferencePipeline.cpp
)

target_include_directories(tbon_unit_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src/leaf/include
    ${CMAKE_SOURCE_DIR}/src/root/include
    ${CMAKE_SOURCE_DIR}/src/intermediate/include
)

target_link_libraries(tbon_unit_tests
    PRIVATE
        tbon_common
        GTest::gtest_main
)


target_compile_definitions(tbon_unit_tests PRIVATE
    TBON_CONFIG_DIR="${CMAKE_SOURCE_DIR}/config"
)

target_compile_options(tbon_unit_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
)

# ── Integration tests ──────────────────────────────────────────────────────────
add_executable(tbon_integration_tests
    integration/test_pipeline.cpp
    integration/test_tcp_roundtrip.cpp
    integration/test_root_cascade.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/RootNode.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/AlertStore.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/IntermediateNode.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/Aggregator.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/InferencePipeline.cpp
    ${CMAKE_SOURCE_DIR}/src/leaf/src/LeafNode.cpp
)

target_include_directories(tbon_integration_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src/root/include
    ${CMAKE_SOURCE_DIR}/src/intermediate/include
    ${CMAKE_SOURCE_DIR}/src/leaf/include
)

target_link_libraries(tbon_integration_tests
    PRIVATE
        tbon_common
        GTest::gtest_main
)

target_compile_options(tbon_integration_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
)

# ── Test discovery ─────────────────────────────────────────────────────────────
include(GoogleTest)
gtest_discover_tests(tbon_unit_tests
    PROPERTIES LABELS "unit"
)
gtest_discover_tests(tbon_integration_tests
    PROPERTIES LABELS "integration"
    DISCOVERY_TIMEOUT 30
)
