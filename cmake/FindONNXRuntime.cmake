find_path(ONNXRuntime_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS
        $ENV{ONNXRUNTIME_ROOT}
        ${ONNXRUNTIME_ROOT}
    PATH_SUFFIXES include
)

find_library(ONNXRuntime_LIBRARY
    NAMES onnxruntime
    HINTS
        $ENV{ONNXRUNTIME_ROOT}
        ${ONNXRUNTIME_ROOT}
    PATH_SUFFIXES lib lib64
)

if(ONNXRuntime_INCLUDE_DIR AND EXISTS "${ONNXRuntime_INCLUDE_DIR}/onnxruntime_c_api.h")
    file(STRINGS "${ONNXRuntime_INCLUDE_DIR}/onnxruntime_c_api.h" _ort_ver_line
         REGEX "#define ORT_API_VERSION")
    string(REGEX MATCH "[0-9]+" ONNXRuntime_VERSION "${_ort_ver_line}")
    unset(_ort_ver_line)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime
    REQUIRED_VARS ONNXRuntime_LIBRARY ONNXRuntime_INCLUDE_DIR
    VERSION_VAR   ONNXRuntime_VERSION
)

if(ONNXRuntime_FOUND AND NOT TARGET ONNXRuntime::ONNXRuntime)
    add_library(ONNXRuntime::ONNXRuntime SHARED IMPORTED)
    set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
        IMPORTED_LOCATION             "${ONNXRuntime_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRuntime_INCLUDE_DIR}"
    )
endif()

mark_as_advanced(ONNXRuntime_INCLUDE_DIR ONNXRuntime_LIBRARY)
