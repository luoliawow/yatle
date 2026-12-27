cmake_minimum_required(VERSION 4.0)

project(yatle LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Public library target. Sources will be added as core modules land (I0 step 4+).
add_library(yatle INTERFACE)
add_library(yatle::yatle ALIAS yatle)

target_include_directories(yatle INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_features(yatle INTERFACE cxx_std_26)
