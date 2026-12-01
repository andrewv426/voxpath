cmake_minimum_required(VERSION 3.14)
project(VoxPath VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Include directories
include_directories(include)
include_directories(src)

# DSP sources shared by the native engine and the Wasm build
set(VOXPATH_DSP_SOURCES
    src/Autocorrelator.cpp
    src/VoiceAnalyzer.cpp
    src/FeatureExtractor.cpp
)

if(EMSCRIPTEN)
    # ---------------------------------------------------------------------
    # WebAssembly build:  emcmake cmake -S . -B build_wasm && cmake --build build_wasm
    # ---------------------------------------------------------------------
    add_executable(voxpath ${VOXPATH_DSP_SOURCES} src/WasmBindings.cpp)

    # Emscripten specific flags
    # -lembind: Link Embind library
    # -s MODULARIZE=1: Create a module loader that returns a Promise
    # -s EXPORT_NAME='Module': The name of the global/variable
    # -s ALLOW_MEMORY_GROWTH=1: Allow heap to grow
    # -s EXPORTED_RUNTIME_METHODS=['HEAPF32']: Allow JS to write audio into the Wasm heap
    target_compile_options(voxpath PRIVATE -O3)
    target_link_options(voxpath PRIVATE
        "-O3"
        "-lembind"
        "-sWASM=1"
        "-sMODULARIZE=1"
        "-sEXPORT_NAME='Module'"
        "-sALLOW_MEMORY_GROWTH=1"
        "-sEXPORTED_RUNTIME_METHODS=['HEAPF32']"
    )

    # Set output directory to 'web/public' (Vite static assets)
    set_target_properties(voxpath PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/web/public"
        OUTPUT_NAME "voxpath"
        SUFFIX ".js"
    )
    return()
endif()

# -------------------------------------------------------------------------
# Native build:  cmake -S . -B build && cmake --build build
# -------------------------------------------------------------------------
include_directories(/opt/homebrew/include) # Common path for Homebrew on Mac
include_directories(/usr/local/include)
link_directories(/opt/homebrew/lib)
link_directories(/usr/local/lib)

find_package(PkgConfig REQUIRED)
pkg_check_modules(PORTAUDIO portaudio-2.0)
pkg_check_modules(FFTW3 REQUIRED fftw3f)
pkg_check_modules(ONNXRUNTIME REQUIRED libonnxruntime)

# Single model file shared with the web app
set(VOXPATH_MODEL_PATH "${CMAKE_SOURCE_DIR}/web/public/voxpath_model.onnx")

if(MSVC)
    set(VOXPATH_WARNINGS /W4)
else()
    set(VOXPATH_WARNINGS -Wall -Wextra -Wpedantic)
endif()

add_library(voxpath_dsp STATIC ${VOXPATH_DSP_SOURCES})
target_include_directories(voxpath_dsp PUBLIC src include ${FFTW3_INCLUDE_DIRS})
target_link_directories(voxpath_dsp PUBLIC ${FFTW3_LIBRARY_DIRS})
target_link_libraries(voxpath_dsp PUBLIC ${FFTW3_LIBRARIES})
target_compile_options(voxpath_dsp PRIVATE ${VOXPATH_WARNINGS})

add_library(voxpath_inference STATIC src/InferenceEngine.cpp)
target_include_directories(voxpath_inference PUBLIC src ${ONNXRUNTIME_INCLUDE_DIRS})
target_link_directories(voxpath_inference PUBLIC ${ONNXRUNTIME_LIBRARY_DIRS})
target_link_libraries(voxpath_inference PUBLIC ${ONNXRUNTIME_LIBRARIES})
target_compile_options(voxpath_inference PRIVATE ${VOXPATH_WARNINGS})

# Live microphone engine
add_executable(VoxPath src/main.cpp src/AudioCapture.cpp)
target_include_directories(VoxPath PRIVATE ${PORTAUDIO_INCLUDE_DIRS})
if(PORTAUDIO_FOUND)
    target_link_directories(VoxPath PRIVATE ${PORTAUDIO_LIBRARY_DIRS})
    target_link_libraries(VoxPath PRIVATE ${PORTAUDIO_LIBRARIES})
else()
    message(STATUS "PkgConfig for PortAudio not found. Attempting direct link -lportaudio")
    target_link_libraries(VoxPath PRIVATE portaudio)
endif()
target_link_libraries(VoxPath PRIVATE voxpath_dsp voxpath_inference)
target_compile_definitions(VoxPath PRIVATE VOXPATH_MODEL_PATH="${VOXPATH_MODEL_PATH}")
target_compile_options(VoxPath PRIVATE ${VOXPATH_WARNINGS})

# Offline driver: WAV analysis, vowel synthesis, extractor self-test
add_executable(VoxPathOffline tools/voxpath_offline.cpp)
target_include_directories(VoxPathOffline PRIVATE tools)
target_link_libraries(VoxPathOffline PRIVATE voxpath_dsp voxpath_inference)
target_compile_definitions(VoxPathOffline PRIVATE VOXPATH_MODEL_PATH="${VOXPATH_MODEL_PATH}")
target_compile_options(VoxPathOffline PRIVATE ${VOXPATH_WARNINGS})

enable_testing()
add_test(NAME extractor_selftest COMMAND VoxPathOffline selftest --model ${VOXPATH_MODEL_PATH})
