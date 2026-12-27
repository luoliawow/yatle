include_guard(GLOBAL)

include(CheckCXXSourceCompiles)

function(yatle_check_feature result_var flags source)
  set(_yatle_saved_flags "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS "${flags}")
  check_cxx_source_compiles("${source}" ${result_var})
  set(CMAKE_REQUIRED_FLAGS "${_yatle_saved_flags}")
endfunction()

set(_yatle_cxx26 "-std=c++26")

yatle_check_feature(YATLE_PROBE_HAVE_EXPECTED "${_yatle_cxx26}" [=[
#include <expected>
int main() {
  std::expected<int, int> value = 7;
  return value.has_value() && *value == 7 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_PRINT_FORMAT "${_yatle_cxx26}" [=[
#include <format>
#include <print>
int main() {
  std::print("{}", std::format("{}", 42));
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_SPAN "${_yatle_cxx26}" [=[
#include <span>
int main() {
  int values[3]{1, 2, 3};
  std::span<int> view(values);
  return view.size() == 3 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_MDSPAN "${_yatle_cxx26}" [=[
#include <mdspan>
int main() {
  int values[6]{};
  std::mdspan<int, std::extents<int, 2, 3>> matrix(values);
  return matrix.rank() == 2 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_SUBMDSPAN "${_yatle_cxx26}" [=[
#include <mdspan>
int main() {
  int values[6]{};
  std::mdspan<int, std::extents<int, 2, 3>> matrix(values);
  auto row = std::submdspan(matrix, 0, std::full_extent);
  return row.rank() == 1 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_INPLACE_VECTOR "${_yatle_cxx26}" [=[
#include <inplace_vector>
int main() {
  std::inplace_vector<int, 4> values;
  values.push_back(1);
  return values.size() == 1 && values[0] == 1 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_FUNCTION_REF "${_yatle_cxx26}" [=[
#include <functional>
int main() {
  std::function_ref<int(int)> fn = [](int value) { return value + 1; };
  return fn(1) == 2 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_COPYABLE_FUNCTION "${_yatle_cxx26}" [=[
#include <functional>
int main() {
  std::copyable_function<int(int)> fn = [](int value) { return value + 1; };
  return fn(1) == 2 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_SIMD "${_yatle_cxx26}" [=[
#include <simd>
int main() {
  std::simd::vec<int> values(1);
  return values[0] == 1 ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_PHILOX_ENGINE "${_yatle_cxx26}" [=[
#include <random>
int main() {
  std::philox4x64 engine(1);
  std::philox4x64 copy(1);
  return engine() == copy() ? 0 : 1;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_EXECUTION_HEADER "${_yatle_cxx26}" [=[
#include <execution>
int main() { return 0; }
]=])

yatle_check_feature(YATLE_PROBE_HAVE_EXECUTION_JUST "${_yatle_cxx26}" [=[
#include <execution>
int main() {
  auto sender = std::execution::just(1);
  (void)sender;
}
]=])

yatle_check_feature(YATLE_PROBE_HAVE_REFLECTION
  "${_yatle_cxx26} -freflection" [=[
#include <meta>
consteval std::meta::info probe() { return ^^int; }
static_assert(probe() == ^^int);
int main() { return 0; }
]=])

yatle_check_feature(YATLE_PROBE_HAVE_CONTRACTS
  "${_yatle_cxx26} -fcontracts" [=[
int positive(int value) pre (value > 0) { return value; }
int main() { return positive(1) == 1 ? 0 : 1; }
]=])

yatle_check_feature(YATLE_PROBE_HAVE_EXPANSION_STATEMENTS "${_yatle_cxx26}" [=[
int main() {
  int values[2]{1, 2};
  int sum = 0;
  template for (auto value : values) {
    sum += value;
  }
  return sum == 3 ? 0 : 1;
}
]=])

unset(_yatle_cxx26)
