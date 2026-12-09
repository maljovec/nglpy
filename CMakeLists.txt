cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE keeps the usual -O3 release flags instead of optimizing for size
nanobind_add_module(_ngl NOMINSIZE ngl_bindings.cpp GraphStructure.cpp UnionFind.cpp)

install(TARGETS _ngl LIBRARY DESTINATION nglpy)
