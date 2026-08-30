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
    unit/test_vocabulary.cpp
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
    ${CMAKE_CURRENT_SOURCE_DIR}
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
    TBON_SYSTEM_METRICS="${CMAKE_SOURCE_DIR}/config/metrics.json"
)

target_compile_options(tbon_unit_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
)

# ── Integration tests ──────────────────────────────────────────────────────────
add_executable(tbon_integration_tests
    integration/test_pipeline.cpp
    integration/test_tcp_roundtrip.cpp
    integration/test_root_cascade.cpp
    integration/test_model_roundtrip.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/RootNode.cpp
    ${CMAKE_SOURCE_DIR}/src/root/src/AlertStore.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/IntermediateNode.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/Aggregator.cpp
    ${CMAKE_SOURCE_DIR}/src/intermediate/src/InferencePipeline.cpp
    ${CMAKE_SOURCE_DIR}/src/leaf/src/LeafNode.cpp
)

target_include_directories(tbon_integration_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/root/include
    ${CMAKE_SOURCE_DIR}/src/intermediate/include
    ${CMAKE_SOURCE_DIR}/src/leaf/include
)

target_link_libraries(tbon_integration_tests
    PRIVATE
        tbon_common
        GTest::gtest_main
)

# ── Round-trip fixtures ────────────────────────────────────────────────────────
set(TBON_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/model_fixtures")
set(TBON_FIXTURE_SCRIPT "${CMAKE_SOURCE_DIR}/tests/fixtures/make_model_fixtures.py")

add_custom_command(
    OUTPUT  "${TBON_FIXTURE_DIR}/.stamp"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${TBON_FIXTURE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${TBON_FIXTURE_DIR}/expected.json"
    COMMAND sh -c "python3 '${TBON_FIXTURE_SCRIPT}' '${CMAKE_SOURCE_DIR}/python' '${TBON_FIXTURE_DIR}' '${CMAKE_SOURCE_DIR}' > '${TBON_FIXTURE_DIR}/generate.log' 2>&1 || true"
    COMMAND ${CMAKE_COMMAND} -E touch "${TBON_FIXTURE_DIR}/.stamp"
    DEPENDS "${TBON_FIXTURE_SCRIPT}"
            "${CMAKE_SOURCE_DIR}/python/eif_trainer.py"
            "${CMAKE_SOURCE_DIR}/python/onnx_exporter.py"
            "${CMAKE_SOURCE_DIR}/python/vocabulary.py"
            "${CMAKE_SOURCE_DIR}/config/metrics.json"
            "${CMAKE_SOURCE_DIR}/examples/plant/metrics-plant.json"
    COMMENT "Training and exporting the round-trip model fixtures"
    VERBATIM
)
add_custom_target(tbon_model_fixtures DEPENDS "${TBON_FIXTURE_DIR}/.stamp")
add_dependencies(tbon_integration_tests tbon_model_fixtures)

target_compile_definitions(tbon_integration_tests PRIVATE
    TBON_FIXTURE_DIR="${TBON_FIXTURE_DIR}"
    TBON_PLANT_METRICS="${CMAKE_SOURCE_DIR}/examples/plant/metrics-plant.json"
    TBON_SYSTEM_METRICS="${CMAKE_SOURCE_DIR}/config/metrics.json"
)

target_compile_options(tbon_integration_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
)


if(ONNXRuntime_FOUND)
    foreach(target tbon_unit_tests tbon_integration_tests)
        target_link_libraries(${target} PRIVATE ONNXRuntime::ONNXRuntime)
        target_compile_definitions(${target} PRIVATE TBON_WITH_ONNX)
    endforeach()
endif()

# ── Test discovery ─────────────────────────────────────────────────────────────
include(GoogleTest)

set(TBON_LSAN_OPTIONS "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp")

gtest_discover_tests(tbon_unit_tests
    PROPERTIES LABELS "unit"
               ENVIRONMENT "${TBON_LSAN_OPTIONS}"
)
gtest_discover_tests(tbon_integration_tests
    PROPERTIES LABELS "integration"
               ENVIRONMENT "${TBON_LSAN_OPTIONS}"
    DISCOVERY_TIMEOUT 30
)
