#pragma once

#include <cmath>
#include <limits>

namespace ytl::test {

struct Tolerance {
  double atol;
  double rtol;
};

inline constexpr Tolerance kExact{0.0, 0.0};
inline constexpr Tolerance kF32{1e-5, 1e-4};
inline constexpr Tolerance kF64{1e-12, 1e-12};

[[nodiscard]] inline bool approximately_equal(double actual, double expected,
                                              Tolerance tolerance) {
  if (std::isnan(actual) || std::isnan(expected)) {
    return std::isnan(actual) && std::isnan(expected);
  }
  if (std::isinf(actual) || std::isinf(expected)) {
    return actual == expected;
  }
  const double difference = std::fabs(actual - expected);
  return difference <=
         tolerance.atol + tolerance.rtol * std::fabs(expected);
}

} // namespace ytl::test
