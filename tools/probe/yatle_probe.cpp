#include <cstdio>
#include <string>
#include <string_view>

#if YATLE_PROBE_HAVE_EXPECTED
#include <expected>
#endif
#if YATLE_PROBE_HAVE_PRINT_FORMAT
#include <cstdio>
#include <format>
#include <print>
#endif
#if YATLE_PROBE_HAVE_SPAN
#include <span>
#endif
#if YATLE_PROBE_HAVE_MDSPAN || YATLE_PROBE_HAVE_SUBMDSPAN
#include <mdspan>
#endif
#if YATLE_PROBE_HAVE_INPLACE_VECTOR
#include <inplace_vector>
#endif
#if YATLE_PROBE_HAVE_FUNCTION_REF || YATLE_PROBE_HAVE_COPYABLE_FUNCTION
#include <functional>
#endif
#if YATLE_PROBE_HAVE_SIMD
#include <simd>
#endif
#if YATLE_PROBE_HAVE_PHILOX_ENGINE
#include <random>
#endif
#if YATLE_PROBE_HAVE_EXECUTION_HEADER
#include <execution>
#endif

#ifndef YATLE_ENABLE_REFLECTION
#define YATLE_ENABLE_REFLECTION 0
#endif
#ifndef YATLE_ENABLE_CONTRACTS
#define YATLE_ENABLE_CONTRACTS 0
#endif
#ifndef YATLE_ENABLE_SIMD
#define YATLE_ENABLE_SIMD 0
#endif
#ifndef YATLE_ENABLE_EXPANSION_STATEMENTS
#define YATLE_ENABLE_EXPANSION_STATEMENTS 0
#endif
#ifndef YATLE_ENABLE_DEBUG_LOG
#define YATLE_ENABLE_DEBUG_LOG 0
#endif

#ifndef YATLE_PROBE_HAVE_EXPECTED
#define YATLE_PROBE_HAVE_EXPECTED 0
#endif
#ifndef YATLE_PROBE_HAVE_PRINT_FORMAT
#define YATLE_PROBE_HAVE_PRINT_FORMAT 0
#endif
#ifndef YATLE_PROBE_HAVE_SPAN
#define YATLE_PROBE_HAVE_SPAN 0
#endif
#ifndef YATLE_PROBE_HAVE_MDSPAN
#define YATLE_PROBE_HAVE_MDSPAN 0
#endif
#ifndef YATLE_PROBE_HAVE_SUBMDSPAN
#define YATLE_PROBE_HAVE_SUBMDSPAN 0
#endif
#ifndef YATLE_PROBE_HAVE_INPLACE_VECTOR
#define YATLE_PROBE_HAVE_INPLACE_VECTOR 0
#endif
#ifndef YATLE_PROBE_HAVE_FUNCTION_REF
#define YATLE_PROBE_HAVE_FUNCTION_REF 0
#endif
#ifndef YATLE_PROBE_HAVE_COPYABLE_FUNCTION
#define YATLE_PROBE_HAVE_COPYABLE_FUNCTION 0
#endif
#ifndef YATLE_PROBE_HAVE_SIMD
#define YATLE_PROBE_HAVE_SIMD 0
#endif
#ifndef YATLE_PROBE_HAVE_PHILOX_ENGINE
#define YATLE_PROBE_HAVE_PHILOX_ENGINE 0
#endif
#ifndef YATLE_PROBE_HAVE_EXECUTION_HEADER
#define YATLE_PROBE_HAVE_EXECUTION_HEADER 0
#endif
#ifndef YATLE_PROBE_HAVE_EXECUTION_JUST
#define YATLE_PROBE_HAVE_EXECUTION_JUST 0
#endif
#ifndef YATLE_PROBE_HAVE_REFLECTION
#define YATLE_PROBE_HAVE_REFLECTION 0
#endif
#ifndef YATLE_PROBE_HAVE_CONTRACTS
#define YATLE_PROBE_HAVE_CONTRACTS 0
#endif
#ifndef YATLE_PROBE_HAVE_EXPANSION_STATEMENTS
#define YATLE_PROBE_HAVE_EXPANSION_STATEMENTS 0
#endif

namespace {

void report(std::string_view feature, bool available,
            std::string_view detail) {
  std::printf("feature: %-28s available=%-3s detail=%s\n",
              std::string(feature).c_str(), available ? "yes" : "no",
              std::string(detail).c_str());
}

} // namespace

int main() {
  std::printf("yatle_probe\n");
  std::printf("compiler: %s\n", __VERSION__);
  std::printf("cplusplus: %ld\n", static_cast<long>(__cplusplus));
  std::printf("switch: YATLE_ENABLE_REFLECTION=%d\n",
              YATLE_ENABLE_REFLECTION);
  std::printf("switch: YATLE_ENABLE_CONTRACTS=%d\n",
              YATLE_ENABLE_CONTRACTS);
  std::printf("switch: YATLE_ENABLE_SIMD=%d\n", YATLE_ENABLE_SIMD);
  std::printf("switch: YATLE_ENABLE_EXPANSION_STATEMENTS=%d\n",
              YATLE_ENABLE_EXPANSION_STATEMENTS);
  std::printf("switch: YATLE_ENABLE_DEBUG_LOG=%d\n",
              YATLE_ENABLE_DEBUG_LOG);

  bool ok = false;

#if YATLE_PROBE_HAVE_EXPECTED
  {
    std::expected<int, int> value = 7;
    ok = value.has_value() && *value == 7;
  }
  report("std::expected", ok, "std::expected<int,int>");
#else
  report("std::expected", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_PRINT_FORMAT
  {
    const std::string formatted = std::format("{}", 42);
    ok = formatted == "42";
    std::print(stderr, "probe print/format: {}\n", formatted);
  }
  report("std::print/std::format", ok, "std::format + std::print");
#else
  report("std::print/std::format", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_SPAN
  {
    int values[3]{1, 2, 3};
    std::span<int> view(values);
    ok = view.size() == 3;
  }
  report("std::span", ok, "std::span<int>");
#else
  report("std::span", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_MDSPAN
  {
    int values[6]{};
    std::mdspan<int, std::extents<int, 2, 3>> matrix(values);
    ok = matrix.rank() == 2;
  }
  report("std::mdspan", ok, "std::mdspan<int, extents<int,2,3>>");
#else
  report("std::mdspan", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_SUBMDSPAN
  {
    int values[6]{};
    std::mdspan<int, std::extents<int, 2, 3>> matrix(values);
    auto row = std::submdspan(matrix, 0, std::full_extent);
    ok = row.rank() == 1;
  }
  report("std::submdspan", ok, "std::submdspan + std::full_extent");
#else
  report("std::submdspan", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_INPLACE_VECTOR
  {
    std::inplace_vector<int, 4> values;
    values.push_back(1);
    ok = values.size() == 1 && values[0] == 1;
  }
  report("std::inplace_vector", ok, "std::inplace_vector<int,4>");
#else
  report("std::inplace_vector", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_FUNCTION_REF
  {
    std::function_ref<int(int)> fn = [](int value) { return value + 1; };
    ok = fn(1) == 2;
  }
  report("std::function_ref", ok, "std::function_ref<int(int)>");
#else
  report("std::function_ref", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_COPYABLE_FUNCTION
  {
    std::copyable_function<int(int)> fn = [](int value) { return value + 1; };
    ok = fn(1) == 2;
  }
  report("std::copyable_function", ok, "std::copyable_function<int(int)>");
#else
  report("std::copyable_function", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_SIMD
  {
    std::simd::vec<int> values(1);
    ok = values[0] == 1;
  }
  report("std::simd", ok, "std::simd::vec<int>");
#else
  report("std::simd", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_PHILOX_ENGINE
  {
    std::philox4x64 engine(1);
    std::philox4x64 copy(1);
    ok = engine() == copy();
  }
  report("std::philox_engine", ok, "std::philox4x64");
#else
  report("std::philox_engine", false, "probe compile check failed");
#endif

#if YATLE_PROBE_HAVE_EXECUTION_HEADER
  report("std::execution (<execution>)", true,
         std::string{"header available; sender/receiver just="} +
             (YATLE_PROBE_HAVE_EXECUTION_JUST ? "yes" : "no"));
#else
  report("std::execution (<execution>)", false, "header not available");
#endif

  report("reflection", YATLE_PROBE_HAVE_REFLECTION != 0,
         "C++26 ^^ / std::meta::info (flag: -freflection)");
  report("contracts", YATLE_PROBE_HAVE_CONTRACTS != 0,
         "pre/post contracts (flag: -fcontracts)");
  report("expansion statements",
         YATLE_PROBE_HAVE_EXPANSION_STATEMENTS != 0,
         "template for expansion statement");

  return 0;
}
