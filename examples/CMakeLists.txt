#  Plant example 
#  Usado para comprobar si la generalización del sistema funciona.

add_executable(tbon_plant_leaf
    plant/main.cpp
    plant/PlantMetricsSource.cpp
    ${CMAKE_SOURCE_DIR}/src/leaf/src/LeafNode.cpp
)

target_include_directories(tbon_plant_leaf PRIVATE
    plant
    ${CMAKE_SOURCE_DIR}/src/leaf/include
)

target_link_libraries(tbon_plant_leaf PRIVATE tbon_common)

target_compile_options(tbon_plant_leaf PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

set_target_properties(tbon_plant_leaf PROPERTIES
    OUTPUT_NAME              "tbon-plant-leaf"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
