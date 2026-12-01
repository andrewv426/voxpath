cmake_minimum_required(VERSION 3.10)
project(VoxPathWasm CXX)

set(CMAKE_CXX_STANDARD 17)

# Include directories
include_directories(include)
include_directories(src)

# Source files
set(SOURCES
    src/FeatureExtractor.cpp
    src/WasmBindings.cpp
)

add_executable(voxpath ${SOURCES})

# Emscripten specific flags
# -lembind: Link Embind library
# -s MODULARIZE=1: Create a module loader that returns a Promise
# -s EXPORT_NAME='Module': The name of the global/variable
# -s ALLOW_MEMORY_GROWTH=1: Allow heap to grow
# -s EXPORTED_RUNTIME_METHODS=['_malloc','_free']: Allow JS to manage memory
target_link_options(voxpath PRIVATE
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
