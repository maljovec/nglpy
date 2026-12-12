cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE keeps the usual -O3 release flags instead of optimizing for size
nanobind_add_module(_ngl NOMINSIZE ngl_bindings.cpp GraphStructure.cpp UnionFind.cpp)

# Fusing multiply-adds changes rounding, which decides whether points exactly
# on an empty region's boundary block an edge; keep it off so every platform
# builds the same graph
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(_ngl PRIVATE -ffp-contract=off)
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
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_ngl PRIVATE OpenMP::OpenMP_CXX)
  else()
    message(STATUS "OpenMP not found; graph pruning will run serially")
  endif()
endif()

install(TARGETS _ngl LIBRARY DESTINATION nglpy)
