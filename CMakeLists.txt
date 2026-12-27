cmake_minimum_required(VERSION 4.0)

project(yatle VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(YatleProbeFeatures)

option(YATLE_ENABLE_REFLECTION "Enable experimental C++26 reflection support" OFF)
option(YATLE_ENABLE_CONTRACTS "Enable experimental C++26 contracts support" OFF)
option(YATLE_ENABLE_SIMD "Enable experimental std::simd support" OFF)
option(YATLE_ENABLE_EXPANSION_STATEMENTS
  "Enable experimental expansion statements support" OFF)

if(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
  set(_yatle_default_debug_log OFF)
else()
  set(_yatle_default_debug_log ON)
endif()
option(YATLE_ENABLE_DEBUG_LOG "Enable debug-level logging" ${_yatle_default_debug_log})

option(YATLE_BUILD_TESTS "Build unit tests" ON)
option(YATLE_BUILD_BENCHMARKS "Build benchmarks" ON)
option(YATLE_BUILD_EXAMPLES "Build examples (placeholder in I0)" OFF)
option(YATLE_BUILD_PROBE "Build yatle_probe" ON)

add_library(yatle STATIC
  src/core/error.cpp
  src/core/log.cpp
  src/core/rng.cpp
  src/core/storage.cpp
)
add_library(yatle::yatle ALIAS yatle)

target_include_directories(yatle PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_features(yatle PUBLIC cxx_std_26)
target_compile_definitions(yatle PUBLIC
  YATLE_ENABLE_DEBUG_LOG=$<BOOL:${YATLE_ENABLE_DEBUG_LOG}>
  YATLE_ENABLE_REFLECTION=$<BOOL:${YATLE_ENABLE_REFLECTION}>
  YATLE_ENABLE_CONTRACTS=$<BOOL:${YATLE_ENABLE_CONTRACTS}>
  YATLE_ENABLE_SIMD=$<BOOL:${YATLE_ENABLE_SIMD}>
  YATLE_ENABLE_EXPANSION_STATEMENTS=$<BOOL:${YATLE_ENABLE_EXPANSION_STATEMENTS}>
)

function(yatle_enable_warnings target)
  target_compile_options(${target} PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
endfunction()

yatle_enable_warnings(yatle)

if(YATLE_BUILD_PROBE)
  add_executable(yatle_probe tools/probe/yatle_probe.cpp)
  target_compile_definitions(yatle_probe PRIVATE
    YATLE_ENABLE_DEBUG_LOG=$<BOOL:${YATLE_ENABLE_DEBUG_LOG}>
    YATLE_ENABLE_REFLECTION=$<BOOL:${YATLE_ENABLE_REFLECTION}>
    YATLE_ENABLE_CONTRACTS=$<BOOL:${YATLE_ENABLE_CONTRACTS}>
    YATLE_ENABLE_SIMD=$<BOOL:${YATLE_ENABLE_SIMD}>
    YATLE_ENABLE_EXPANSION_STATEMENTS=$<BOOL:${YATLE_ENABLE_EXPANSION_STATEMENTS}>
    YATLE_PROBE_HAVE_EXPECTED=$<BOOL:${YATLE_PROBE_HAVE_EXPECTED}>
    YATLE_PROBE_HAVE_PRINT_FORMAT=$<BOOL:${YATLE_PROBE_HAVE_PRINT_FORMAT}>
    YATLE_PROBE_HAVE_SPAN=$<BOOL:${YATLE_PROBE_HAVE_SPAN}>
    YATLE_PROBE_HAVE_MDSPAN=$<BOOL:${YATLE_PROBE_HAVE_MDSPAN}>
    YATLE_PROBE_HAVE_SUBMDSPAN=$<BOOL:${YATLE_PROBE_HAVE_SUBMDSPAN}>
    YATLE_PROBE_HAVE_INPLACE_VECTOR=$<BOOL:${YATLE_PROBE_HAVE_INPLACE_VECTOR}>
    YATLE_PROBE_HAVE_FUNCTION_REF=$<BOOL:${YATLE_PROBE_HAVE_FUNCTION_REF}>
    YATLE_PROBE_HAVE_COPYABLE_FUNCTION=$<BOOL:${YATLE_PROBE_HAVE_COPYABLE_FUNCTION}>
    YATLE_PROBE_HAVE_SIMD=$<BOOL:${YATLE_PROBE_HAVE_SIMD}>
    YATLE_PROBE_HAVE_PHILOX_ENGINE=$<BOOL:${YATLE_PROBE_HAVE_PHILOX_ENGINE}>
    YATLE_PROBE_HAVE_EXECUTION_HEADER=$<BOOL:${YATLE_PROBE_HAVE_EXECUTION_HEADER}>
    YATLE_PROBE_HAVE_EXECUTION_JUST=$<BOOL:${YATLE_PROBE_HAVE_EXECUTION_JUST}>
    YATLE_PROBE_HAVE_REFLECTION=$<BOOL:${YATLE_PROBE_HAVE_REFLECTION}>
    YATLE_PROBE_HAVE_CONTRACTS=$<BOOL:${YATLE_PROBE_HAVE_CONTRACTS}>
    YATLE_PROBE_HAVE_EXPANSION_STATEMENTS=$<BOOL:${YATLE_PROBE_HAVE_EXPANSION_STATEMENTS}>
  )
  if(YATLE_ENABLE_REFLECTION)
    if(YATLE_PROBE_HAVE_REFLECTION)
      target_compile_options(yatle_probe PRIVATE -freflection)
    else()
      message(WARNING
        "YATLE_ENABLE_REFLECTION=ON but toolchain reflection probe failed; "
        "reflection remains unavailable in this build")
    endif()
  endif()
  if(YATLE_ENABLE_CONTRACTS)
    if(YATLE_PROBE_HAVE_CONTRACTS)
      target_compile_options(yatle_probe PRIVATE -fcontracts)
    else()
      message(WARNING
        "YATLE_ENABLE_CONTRACTS=ON but toolchain contracts probe failed; "
        "contracts remain unavailable in this build")
    endif()
  endif()
  yatle_enable_warnings(yatle_probe)
endif()

if(YATLE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(yatle_core_tests
    tests/core/test_smoke.cpp
    tests/core/test_error.cpp
    tests/core/test_log.cpp
    tests/core/test_rng.cpp
    tests/core/test_dtype.cpp
    tests/core/test_storage.cpp
  )
  target_link_libraries(yatle_core_tests PRIVATE
    yatle::yatle
    GTest::gtest
    GTest::gtest_main
  )
  yatle_enable_warnings(yatle_core_tests)
  gtest_discover_tests(yatle_core_tests)
endif()

if(YATLE_BUILD_BENCHMARKS)
  find_package(benchmark REQUIRED)
  add_executable(yatle_bench_smoke bench/smoke_bench.cpp)
  target_link_libraries(yatle_bench_smoke PRIVATE
    yatle::yatle
    benchmark::benchmark
  )
  yatle_enable_warnings(yatle_bench_smoke)
endif()
