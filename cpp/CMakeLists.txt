cmake_minimum_required(VERSION 3.16)
project(ppocr_onnx_mnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_ONNXRUNTIME "Enable ONNX Runtime backend" OFF)
option(USE_ONNX "Alias of USE_ONNXRUNTIME" OFF)
option(USE_MNN "Enable MNN backend" OFF)

if(USE_ONNX)
    set(USE_ONNXRUNTIME ON CACHE BOOL "Enable ONNX Runtime backend" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs freetype)

add_library(ppocr_core
    src/ctc_decoder.cpp
    src/db_postprocess.cpp
    src/image_utils.cpp
    src/ppocr_pipeline.cpp
    src/backend_factory.cpp
)

target_include_directories(ppocr_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(ppocr_core PUBLIC ${OpenCV_LIBS})

if(USE_ONNXRUNTIME)
    if(NOT DEFINED ORT_ROOT)
        set(ORT_ROOT "/home/panguofeng/tools/onnxruntime/onnxruntime-linux-x64-1.16.3")
    endif()
    if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
        message(FATAL_ERROR "ONNX Runtime headers not found. Please set -DORT_ROOT=/path/to/onnxruntime, current: ${ORT_ROOT}")
    endif()
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS ${ORT_ROOT}/lib
        NO_DEFAULT_PATH
    )
    if(NOT ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR "Could not find libonnxruntime under ${ORT_ROOT}/lib")
    endif()
    target_compile_definitions(ppocr_core PUBLIC USE_ONNXRUNTIME)
    target_sources(ppocr_core PRIVATE src/onnxruntime_backend.cpp)
    target_include_directories(ppocr_core PUBLIC ${ORT_ROOT}/include)
    target_link_libraries(ppocr_core PUBLIC ${ONNXRUNTIME_LIBRARY})
    get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    set_target_properties(ppocr_core PROPERTIES
        BUILD_RPATH "${ONNXRUNTIME_LIBRARY_DIR}"
    )
endif()

if(USE_MNN)
    if(NOT DEFINED MNN_ROOT)
        set(MNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN")
    endif()
    if(NOT EXISTS "${MNN_ROOT}/include/MNN/Interpreter.hpp")
        message(FATAL_ERROR "MNN headers not found. Please set -DMNN_ROOT=/path/to/MNN, current: ${MNN_ROOT}")
    endif()
    target_compile_definitions(ppocr_core PUBLIC USE_MNN)
    target_sources(ppocr_core PRIVATE src/mnn_backend.cpp)
    target_include_directories(ppocr_core PUBLIC ${MNN_ROOT}/include)
    find_library(MNN_LIBRARY
        NAMES MNN
        PATHS
            ${MNN_ROOT}/lib
            ${MNN_ROOT}/build
            ${MNN_ROOT}/build/lib
        NO_DEFAULT_PATH
    )
    if(NOT MNN_LIBRARY)
        message(FATAL_ERROR "Could not find libMNN under ${MNN_ROOT}/lib or ${MNN_ROOT}/build")
    endif()
    target_link_libraries(ppocr_core PUBLIC ${MNN_LIBRARY})
    get_filename_component(MNN_LIBRARY_DIR "${MNN_LIBRARY}" DIRECTORY)
    set_target_properties(ppocr_core PROPERTIES
        BUILD_RPATH "${MNN_LIBRARY_DIR}"
    )
endif()

add_executable(ppocr_demo src/main.cpp)
target_link_libraries(ppocr_demo PRIVATE ppocr_core)
