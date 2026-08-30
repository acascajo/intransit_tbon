add_library(tbon_common STATIC
    src/metrics/ProcMetricsSource.cpp
    src/metrics/Vocabulary.cpp
    src/net/Framing.cpp
    src/net/TcpServer.cpp
    src/net/TcpClient.cpp
    src/data/Packet.cpp
    src/util/Config.cpp
    src/util/Logger.cpp
)

target_include_directories(tbon_common
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(tbon_common
    PUBLIC
        Boost::system
        nlohmann_json::nlohmann_json
        Threads::Threads
)

target_compile_features(tbon_common PUBLIC cxx_std_17)

target_compile_options(tbon_common PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)
