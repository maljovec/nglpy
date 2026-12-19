cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

# SKBUILD_SABI_COMPONENT asks for Development.SABIModule when building an abi3
# wheel; without it nanobind silently ignores STABLE_ABI
find_package(Python 3.11 REQUIRED
             COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

# STABLE_ABI builds against the Stable ABI on Python 3.12+ (a regular module on
# 3.11); NOMINSIZE keeps the usual -O3 release flags instead of optimizing for
# size
nanobind_add_module(_ngl STABLE_ABI NOMINSIZE ngl_bindings.cpp)

# Fusing multiply-adds changes rounding, which decides whether points exactly
# on an empty region's boundary block an edge; keep it off so every platform
# builds the same graph
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(_ngl PRIVATE -ffp-contract=off)
endif()

# Instrument the extension so tox -e cpp-coverage can measure which C++ lines
# the tests run; unoptimized, so every line maps to code
option(NGLPY_COVERAGE "Build the extension with C++ coverage instrumentation"
       OFF)
if(NGLPY_COVERAGE)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "NGLPY_COVERAGE needs GCC or Clang")
  endif()
  target_compile_options(_ngl PRIVATE --coverage -O0)
  target_link_options(_ngl PRIVATE --coverage)
endif()

# Prune points in parallel where OpenMP is available; otherwise (e.g., Apple
# clang without libomp) the pragmas are ignored and pruning runs serially.
# Off by default on Windows, where the wheel would need vcomp140.dll, which
# Python does not ship and the wheels do not bundle.
if(WIN32)
  set(NGLPY_USE_OPENMP_DEFAULT OFF)
else()
  set(NGLPY_USE_OPENMP_DEFAULT ON)
endif()
option(NGLPY_USE_OPENMP "Parallelize graph pruning with OpenMP if found"
       ${NGLPY_USE_OPENMP_DEFAULT})
if(NGLPY_USE_OPENMP)
  # Apple clang ships no OpenMP runtime, so look for Homebrew's libomp unless
  # OpenMP_ROOT already points somewhere; check the usual prefixes rather than
  # running brew, which may be missing or slow
  if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    set(_nglpy_libomp_prefixes /opt/homebrew/opt/libomp /usr/local/opt/libomp)
    if(DEFINED ENV{HOMEBREW_PREFIX})
      list(PREPEND _nglpy_libomp_prefixes "$ENV{HOMEBREW_PREFIX}/opt/libomp")
    endif()
    foreach(_nglpy_libomp IN LISTS _nglpy_libomp_prefixes)
      if(EXISTS "${_nglpy_libomp}/include/omp.h")
        set(OpenMP_ROOT "${_nglpy_libomp}")
        message(STATUS "Using Homebrew's libomp from ${OpenMP_ROOT}")
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_ngl PRIVATE OpenMP::OpenMP_CXX)
  else()
    message(STATUS "OpenMP not found; graph pruning will run serially")
  endif()
endif()

install(TARGETS _ngl LIBRARY DESTINATION nglpy)
