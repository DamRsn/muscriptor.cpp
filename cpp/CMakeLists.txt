cmake_minimum_required(VERSION 3.24)
project(muscriptor_ggml LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

include(FetchContent)

# --- ggml ---------------------------------------------------------------
#
# ggml-static brings ggml, its build settings and the device selection. A parent
# project that adds its own first shares it with every library that uses it, as
# a binary can hold only one ggml. To use a local checkout instead, configure with
#   -DFETCHCONTENT_SOURCE_DIR_GGML_STATIC=/path/to/ggml-static
set(MUSCRIPTOR_GGML_STATIC_COMMIT bfe846bf4f2ab9bc70e3d1d3e8ebb3bd7797a890)

if(NOT TARGET ggml_static)
    FetchContent_Declare(ggml_static
        GIT_REPOSITORY https://github.com/DamRsn/ggml-static.git
        GIT_TAG        ${MUSCRIPTOR_GGML_STATIC_COMMIT}
        GIT_SHALLOW    FALSE
    )
    FetchContent_MakeAvailable(ggml_static)
endif()

ggs_require_api(1)

# --- pffft --------------------------------------------------------------
#
# The STFT's real-to-complex transform, since ggml has no FFT op. Its own target
# because the vendored C does not build clean under the library's warning flags.
add_library(pffft STATIC third_party/pffft/pffft.c)
target_include_directories(pffft PUBLIC third_party/pffft)
target_compile_options(pffft PRIVATE -w)
# PIC, so the archive can be linked into a shared object on ELF targets.
set_target_properties(pffft PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- library ------------------------------------------------------------
#
# STATIC explicitly, so a consumer's BUILD_SHARED_LIBS does not make it shared.

add_library(muscriptor_ggml STATIC
    src/error.cpp
    src/gguf_file.cpp
    src/instrument_groups.cpp
    src/note_assembler.cpp
    src/open_note_tracker.cpp
    src/resume_point.cpp
    src/silence_gate.cpp
    src/trace.cpp
    src/transcriber.cpp
    src/model.cpp
    src/stft.cpp
    src/vocabulary.cpp
)
target_include_directories(muscriptor_ggml
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(muscriptor_ggml PUBLIC ggml_static PRIVATE pffft)
# clang-cl reads the MSVC spellings first, and there /Wall means -Weverything.
if(MSVC)
    target_compile_options(muscriptor_ggml PRIVATE /W4)
else()
    target_compile_options(muscriptor_ggml PRIVATE -Wall -Wextra -Wpedantic)
endif()

set_target_properties(muscriptor_ggml PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The public headers need C++23 (std::expected); CMAKE_CXX_STANDARD alone does
# not reach a consumer's targets.
target_compile_features(muscriptor_ggml PUBLIC cxx_std_23)

ggs_check_cpu_baseline(muscriptor_ggml pffft)

# --- tests --------------------------------------------------------------
#
# Off for a nested build, and when BUILD_TESTING is OFF.

if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
    set(MUSCRIPTOR_BUILD_TESTS_DEFAULT OFF)
else()
    set(MUSCRIPTOR_BUILD_TESTS_DEFAULT ${PROJECT_IS_TOP_LEVEL})
endif()

option(MUSCRIPTOR_BUILD_TESTS "Build the muscriptor.cpp test suite" ${MUSCRIPTOR_BUILD_TESTS_DEFAULT})
option(MUSCRIPTOR_BUILD_BENCH "Build the muscriptor.cpp benchmark" ${PROJECT_IS_TOP_LEVEL})

# Defaults for the --size, --device and --weight-dtype options of the tests and
# the bench (docs/TESTING.md). Size and device may be `all` for the tests.
if(MUSCRIPTOR_BUILD_TESTS OR MUSCRIPTOR_BUILD_BENCH)
    set(MUSCRIPTOR_TEST_SIZE         medium CACHE STRING "Default --size for the tests and bench: all|small|medium|large")
    set(MUSCRIPTOR_TEST_DEVICE       gpu    CACHE STRING "Default --device for the tests and bench: all|cpu|gpu")
    set(MUSCRIPTOR_TEST_WEIGHT_DTYPE f16    CACHE STRING "Default --weight-dtype for the tests and bench: f16|f32")
    set_property(CACHE MUSCRIPTOR_TEST_SIZE         PROPERTY STRINGS all small medium large)
    set_property(CACHE MUSCRIPTOR_TEST_DEVICE       PROPERTY STRINGS all cpu gpu)
    set_property(CACHE MUSCRIPTOR_TEST_WEIGHT_DTYPE PROPERTY STRINGS f16 f32)

    foreach(MUSCRIPTOR_TEST_VAR MUSCRIPTOR_TEST_SIZE MUSCRIPTOR_TEST_DEVICE MUSCRIPTOR_TEST_WEIGHT_DTYPE)
        get_property(MUSCRIPTOR_TEST_ALLOWED CACHE ${MUSCRIPTOR_TEST_VAR} PROPERTY STRINGS)

        if(NOT ${MUSCRIPTOR_TEST_VAR} IN_LIST MUSCRIPTOR_TEST_ALLOWED)
            message(FATAL_ERROR "${MUSCRIPTOR_TEST_VAR}=${${MUSCRIPTOR_TEST_VAR}}; must be one of: ${MUSCRIPTOR_TEST_ALLOWED}")
        endif()
    endforeach()
endif()

if(MUSCRIPTOR_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# --- bench --------------------------------------------------------------
#
# Needs only the weights and the audio fixture, no reference dump.

if(MUSCRIPTOR_BUILD_BENCH)
    add_subdirectory(bench)
endif()
