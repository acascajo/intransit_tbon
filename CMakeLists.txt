cmake_minimum_required(VERSION 3.20)
project(intransit_tbon
    VERSION 0.1.0
    DESCRIPTION "Distributed monitoring system based on Tree-Based Overlay Network (TBON)"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug|Release|RelWithDebInfo)" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# ── Build options ──────────────────────────────────────────────────────────────
option(TBON_BUILD_LEAF         "Build the leaf node executable"         ON)
option(TBON_BUILD_INTERMEDIATE "Build the intermediate node executable" ON)
option(TBON_BUILD_ROOT         "Build the root node executable"         ON)
option(TBON_BUILD_TESTS        "Build the test suite"                   ON)
option(TBON_BUILD_EXAMPLES     "Build the example nodes"                ON)
option(TBON_BUILD_BENCH        "Build the measurement harness"           ON)

# ── Dependencies ───────────────────────────────────────────────────────────────
find_package(Threads REQUIRED)
find_package(Boost 1.74 REQUIRED COMPONENTS system)

# nlohmann/json: prefer system package, fall back to FetchContent
find_package(nlohmann_json 3.10 QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann/json not installed — fetching via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.11.3
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# ONNX Runtime: optional, required only for inference in intermediate node.
# Set ONNXRUNTIME_ROOT to your install prefix if not in a standard location.
find_package(ONNXRuntime QUIET)
if(ONNXRuntime_FOUND)
    message(STATUS "ONNX Runtime ${ONNXRuntime_VERSION} found")
else()
    message(STATUS "ONNX Runtime not found — intermediate node compiled in passive (no-inference) mode")
    message(STATUS "  Hint: cmake -DONNXRUNTIME_ROOT=/path/to/onnxruntime ...")
endif()

# ── Subdirectories ─────────────────────────────────────────────────────────────
add_subdirectory(src/common)

if(TBON_BUILD_LEAF)
    add_subdirectory(src/leaf)
endif()

if(TBON_BUILD_INTERMEDIATE)
    add_subdirectory(src/intermediate)
endif()

if(TBON_BUILD_ROOT)
    add_subdirectory(src/root)
endif()

if(TBON_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(TBON_BUILD_BENCH)
    add_subdirectory(bench)
endif()

if(TBON_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
