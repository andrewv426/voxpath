cmake_minimum_required(VERSION 3.14)
project(VoxPath VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Add include directories
include_directories(include)
include_directories(/opt/homebrew/include) # Common path for Homebrew on Mac
include_directories(/usr/local/include)

# Link directories
link_directories(/opt/homebrew/lib)
link_directories(/usr/local/lib)

# Find PortAudio
# We can try strict Mode first, or use a manual search.
# For many systems, FindPortaudio.cmake is not standard.
# We will use PkgConfig if available, or manual library linking.
find_package(PkgConfig)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(PORTAUDIO portaudio-2.0)
endif()

add_executable(VoxPath
    src/main.cpp
    src/AudioCapture.cpp
    src/FeatureExtractor.cpp
    src/InferenceEngine.cpp
)

target_include_directories(VoxPath PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PORTAUDIO_INCLUDE_DIRS}
)

# Link PortAudio
if(PORTAUDIO_FOUND)
    target_link_libraries(VoxPath PRIVATE ${PORTAUDIO_LIBRARIES})
else()
    # Fallback: try to link directly assuming it is in path
    message(STATUS "PkgConfig for PortAudio not found. Attempting direct link -lportaudio")
    target_link_libraries(VoxPath PRIVATE portaudio)
endif()

# Find and Link FFTW3
pkg_check_modules(FFTW3 REQUIRED fftw3f)
target_include_directories(VoxPath PRIVATE ${FFTW3_INCLUDE_DIRS})
target_link_libraries(VoxPath PRIVATE ${FFTW3_LIBRARIES})

# Find and Link ONNX Runtime
# Note: macOS homebrew often puts it in a path that requires standard find_package or pkg_check
pkg_check_modules(ONNXRUNTIME REQUIRED libonnxruntime)
target_include_directories(VoxPath PRIVATE ${ONNXRUNTIME_INCLUDE_DIRS})
target_link_libraries(VoxPath PRIVATE ${ONNXRUNTIME_LIBRARIES})

# Compiler warnings
if(MSVC)
    target_compile_options(VoxPath PRIVATE /W4)
else()
    target_compile_options(VoxPath PRIVATE -Wall -Wextra -Wpedantic)
endif()
