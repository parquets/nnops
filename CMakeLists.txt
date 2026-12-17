cmake_minimum_required(VERSION 3.21)
project(nnops
    VERSION 0.1.0
    DESCRIPTION "Multi-backend operator library for neural networks"
    LANGUAGES C CXX
)

# ---- Options ----
option(NNOPS_BUILD_TESTS      "Build unit tests"           ON)
option(NNOPS_BUILD_BENCHMARKS "Build benchmarks"           ON)
option(NNOPS_BUILD_MODELS     "Build the end-to-end model tests" ON)
option(NNOPS_BUILD_CUDA       "Build CUDA backend"         OFF)
option(NNOPS_BUILD_VULKAN     "Build Vulkan backend"       OFF)
option(NNOPS_BUILD_METAL      "Build Metal backend (Apple only)" OFF)
option(NNOPS_BUILD_HEXAGON    "Build Hexagon DSP backend (Android aarch64 + Hexagon SDK)" OFF)
option(NNOPS_OPENMP           "Build the OpenMP CpuBackend adapter" OFF)
# AArch64 SME kernels (matmul's outer-product route). Header-only like the NEON
# kernels: each function carries its own target("+sme2") attribute, so no
# translation unit is built wide. The runtime checks FEAT_SME and a 64-byte SVL
# before anything calls in, so a build that carries them still runs on a CPU
# without SME.
option(NNOPS_ENABLE_SME       "Build the AArch64 SME GEMM kernels" ON)

if(NNOPS_ENABLE_SME AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64)|(arm64)|(ARM64)")
    message(STATUS "NNOPS_ENABLE_SME: SME is AArch64-only; disabling")
    set(NNOPS_ENABLE_SME OFF)
endif()
if(NNOPS_ENABLE_SME AND NOT MSVC)
    include(CheckCXXSourceCompiles)
    # Both the streaming/ZA attributes and the per-function target must work,
    # since the library itself is compiled baseline.
    check_cxx_source_compiles([=[
        #include <arm_sme.h>
        #include <cstddef>
        __arm_locally_streaming __attribute__((target("+sme2")))
        static std::size_t sme_probe() { return static_cast<std::size_t>(svcntsb()); }
        int main() { return static_cast<int>(sme_probe() == 0); }
    ]=]
        NNOPS_HAS_SME_KERNELS)
    if(NOT NNOPS_HAS_SME_KERNELS)
        message(STATUS "NNOPS_ENABLE_SME: the compiler cannot build SME function targets; disabling")
        set(NNOPS_ENABLE_SME OFF)
    endif()
elseif(NNOPS_ENABLE_SME)
    message(STATUS "NNOPS_ENABLE_SME: no SME support on MSVC; disabling")
    set(NNOPS_ENABLE_SME OFF)
endif()

# AArch64 FEAT_I8MM int8 kernels (SMMLA). Header-only in the same way: each
# body carries its own target("i8mm"), so the library stays baseline AArch64,
# and a build that has them still checks FEAT_I8MM at runtime. Turning the
# option off leaves a pure SDOT build — the route a core without FEAT_I8MM runs
# anyway — which is what makes that fallback a build one can test and measure
# on a machine that does have i8mm.
option(NNOPS_ENABLE_I8MM     "Build the AArch64 FEAT_I8MM (SMMLA) int8 kernels" ON)

if(NNOPS_ENABLE_I8MM AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64)|(arm64)|(ARM64)")
    message(STATUS "NNOPS_ENABLE_I8MM: i8mm is AArch64-only; disabling")
    set(NNOPS_ENABLE_I8MM OFF)
endif()
if(NNOPS_ENABLE_I8MM AND NOT MSVC)
    include(CheckCXXSourceCompiles)
    # The host may be AArch64 while the compile target is not (a macOS
    # CMAKE_OSX_ARCHITECTURES=x86_64 tree is the one here), so probe the
    # compiler rather than the processor: arm_neon.h plus the per-function
    # target is what the kernels need.
    check_cxx_source_compiles([=[
        #include <arm_neon.h>
        #include <cstdint>
        __attribute__((target("i8mm")))
        static int32_t i8mm_probe(int8x16_t a, int8x16_t b)
        { return vgetq_lane_s32(vmmlaq_s32(vdupq_n_s32(0), a, b), 0); }
        int main() { return static_cast<int>(i8mm_probe(vdupq_n_s8(0), vdupq_n_s8(0))); }
    ]=]
        NNOPS_HAS_I8MM_KERNELS)
    if(NOT NNOPS_HAS_I8MM_KERNELS)
        message(STATUS "NNOPS_ENABLE_I8MM: the compiler cannot build i8mm function targets; disabling")
        set(NNOPS_ENABLE_I8MM OFF)
    endif()
elseif(NNOPS_ENABLE_I8MM)
    message(STATUS "NNOPS_ENABLE_I8MM: no i8mm support on MSVC; disabling")
    set(NNOPS_ENABLE_I8MM OFF)
endif()

if(NNOPS_BUILD_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "NNOPS_BUILD_METAL is only supported on Apple platforms")
    endif()
    enable_language(OBJCXX)
endif()

if(NNOPS_BUILD_HEXAGON)
    if(NOT ANDROID)
        message(FATAL_ERROR "NNOPS_BUILD_HEXAGON requires an Android aarch64 cross build "
                            "(configure with the Android NDK toolchain and ANDROID_ABI=arm64-v8a)")
    endif()
    if(NOT DEFINED HEXAGON_SDK_ROOT OR HEXAGON_SDK_ROOT STREQUAL "")
        if(DEFINED ENV{HEXAGON_SDK_ROOT})
            set(HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}")
        endif()
    endif()
    file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}" HEXAGON_SDK_ROOT)
    if(NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
        message(FATAL_ERROR "NNOPS_BUILD_HEXAGON requires HEXAGON_SDK_ROOT "
                            "(pass -DHEXAGON_SDK_ROOT=... or export it)")
    endif()
endif()

# ---- C++ Standard ----
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# MSVC: use UTF-8 source encoding, no deprecation warnings for std::span use.
# int8 VNNI: MSVC has no /arch:AVXVNNI switch — the AVX-VNNI intrinsics are
# declared unconditionally in immintrin.h, so we keep /arch:AVX2 (for the AVX2
# SIMD layer) and manually define __AVXVNNI__ to select our VNNI micro-kernels.
# The target always has VNNI, so no runtime check is needed.
# NOTE: scoped to CXX only — CUDA/nvcc does not understand MSVC flags
if(MSVC)
    # /Zc:inline drops COMDATs a TU never references — a static lib carries every
    # one of them, so this alone is ~3x smaller objects.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2> $<$<COMPILE_LANGUAGE:CXX>:/D__AVXVNNI__> $<$<COMPILE_LANGUAGE:CXX>:/Zc:inline>)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64)|(AMD64)|(amd64)|(i686)")
    add_compile_options(-mavx2 -mfma -mf16c -mavxvnni)
endif()

# Release archives carry no debug info. The NDK toolchain puts -g into
# CMAKE_CXX_FLAGS for every configuration, and on arm64-v8a that is 90% of a
# Release libnnops_cpu.a (27 MB of .debug_* plus 21 MB of their relocations at
# 54 MB) — -g0 here, after the toolchain's flags, brings it to 5 MB.
if(NOT MSVC)
    add_compile_options($<$<CONFIG:Release>:-g0>)
endif()

# ---- Export compile commands (for IDE support) ----
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- Main library target (header-only interface) ----
add_library(nnops INTERFACE)
target_include_directories(nnops INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(nnops INTERFACE cxx_std_23)

# ---- OpenMP (optional) ----
# The library owns no thread pool (CpuBackend is three hooks); this option only
# decides whether nnops/core/openmp_backend.hpp has an OpenMP runtime to bind
# its parallel_for to. Linking it INTERFACE is what gives consumers the
# -fopenmp / /openmp flag that defines _OPENMP in their translation units, so an
# installed build without the option still compiles the header as a sequential
# no-op.
if(NNOPS_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(nnops INTERFACE OpenMP::OpenMP_CXX)
endif()

# ---- Source subdirectories ----
# Enabled before the subdirectories so a model runner that registers its own
# check (tests/models/llm) can add_test() in its directory.
if(NNOPS_BUILD_TESTS)
    enable_testing()
endif()
add_subdirectory(src)

# ---- Installation ----
include(GNUInstallDirs)
set(NNOPS_INSTALL_TARGETS nnops nnops_cpu)
if(NNOPS_BUILD_CUDA)
    list(APPEND NNOPS_INSTALL_TARGETS nnops_cuda)
endif()
if(NNOPS_BUILD_VULKAN)
    list(APPEND NNOPS_INSTALL_TARGETS nnops_vulkan)
endif()
if(NNOPS_BUILD_METAL)
    list(APPEND NNOPS_INSTALL_TARGETS nnops_metal)
endif()
if(NNOPS_BUILD_HEXAGON)
    list(APPEND NNOPS_INSTALL_TARGETS nnops_hexagon)
endif()
install(TARGETS ${NNOPS_INSTALL_TARGETS} EXPORT nnopsTargets)
install(EXPORT nnopsTargets
    NAMESPACE nnops::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nnops
)
install(DIRECTORY include/nnops DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# ---- Examples (Metal demo) ----
if(NNOPS_BUILD_METAL)
    add_subdirectory(examples)
endif()

# ---- Tests ----
if(NNOPS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ---- End-to-end model tests (need exported artifacts, see tests/models/README.md) ----
if(NNOPS_BUILD_MODELS)
    enable_testing()
    add_subdirectory(tests/models)
endif()
