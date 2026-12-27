#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "ytl/core/error.hpp"

namespace ytl {

enum class DType : std::uint8_t { F32, F64, I64, I32, Bool };

[[nodiscard]] constexpr bool is_valid(DType dtype) noexcept {
  switch (dtype) {
  case DType::F32:
  case DType::F64:
  case DType::I64:
  case DType::I32:
  case DType::Bool:
    return true;
  }
  return false;
}

[[nodiscard]] constexpr std::size_t itemsize(DType dtype) noexcept {
  switch (dtype) {
  case DType::F32:
    return 4;
  case DType::F64:
    return 8;
  case DType::I64:
    return 8;
  case DType::I32:
    return 4;
  case DType::Bool:
    return 1;
  }
  return 0;
}

[[nodiscard]] constexpr std::string_view name(DType dtype) noexcept {
  switch (dtype) {
  case DType::F32:
    return "F32";
  case DType::F64:
    return "F64";
  case DType::I64:
    return "I64";
  case DType::I32:
    return "I32";
  case DType::Bool:
    return "Bool";
  }
  return "Unknown";
}

[[nodiscard]] constexpr bool is_floating(DType dtype) noexcept {
  return dtype == DType::F32 || dtype == DType::F64;
}

[[nodiscard]] constexpr bool is_integral(DType dtype) noexcept {
  return dtype == DType::I64 || dtype == DType::I32;
}

[[nodiscard]] constexpr bool is_bool(DType dtype) noexcept {
  return dtype == DType::Bool;
}

// Implicit promotion table (documented in docs/notes/dtype-promotion.md):
//   same type -> same type
//   any + F64 -> F64
//   any + F32 -> F32
//   Bool/I32 + I64 -> I64
//   Bool + I32 -> I32
//   Bool + Bool -> Bool
// Explicit conversions (Tensor::to / copy_ / fill_) use convert_scalar below.
[[nodiscard]] inline DType promote(DType lhs, DType rhs) {
  if (!is_valid(lhs) || !is_valid(rhs)) {
    throw DTypeError(
        "promote", "invalid dtype operand", {},
        "lhs=" + std::to_string(static_cast<unsigned>(lhs)) +
            ", rhs=" + std::to_string(static_cast<unsigned>(rhs)));
  }
  if (lhs == rhs) {
    return lhs;
  }
  if (lhs == DType::F64 || rhs == DType::F64) {
    return DType::F64;
  }
  if (lhs == DType::F32 || rhs == DType::F32) {
    return DType::F32;
  }
  if (lhs == DType::I64 || rhs == DType::I64) {
    return DType::I64;
  }
  if (lhs == DType::I32 || rhs == DType::I32) {
    return DType::I32;
  }
  return DType::Bool;
}

template <typename T> struct DTypeOf;

template <> struct DTypeOf<float> {
  static constexpr DType value = DType::F32;
};
template <> struct DTypeOf<double> {
  static constexpr DType value = DType::F64;
};
template <> struct DTypeOf<std::int64_t> {
  static constexpr DType value = DType::I64;
};
template <> struct DTypeOf<std::int32_t> {
  static constexpr DType value = DType::I32;
};
template <> struct DTypeOf<bool> {
  static constexpr DType value = DType::Bool;
};

template <typename T> inline constexpr DType dtype_of_v = DTypeOf<T>::value;

// Maps a compile-time DType back to the storage C++ type.
template <DType D> struct CppTypeOf;

template <> struct CppTypeOf<DType::F32> {
  using type = float;
};
template <> struct CppTypeOf<DType::F64> {
  using type = double;
};
template <> struct CppTypeOf<DType::I64> {
  using type = std::int64_t;
};
template <> struct CppTypeOf<DType::I32> {
  using type = std::int32_t;
};
template <> struct CppTypeOf<DType::Bool> {
  using type = bool;
};

template <DType D> using cpp_type_t = typename CppTypeOf<D>::type;

// Dispatches to a visitor with a default-constructed value of the C++ storage
// type matching dtype. Invalid dtype values throw DTypeError.
template <typename Visitor>
decltype(auto) visit_dtype(DType dtype, Visitor &&visitor) {
  switch (dtype) {
  case DType::F32:
    return std::forward<Visitor>(visitor)(float{});
  case DType::F64:
    return std::forward<Visitor>(visitor)(double{});
  case DType::I64:
    return std::forward<Visitor>(visitor)(std::int64_t{});
  case DType::I32:
    return std::forward<Visitor>(visitor)(std::int32_t{});
  case DType::Bool:
    return std::forward<Visitor>(visitor)(bool{});
  }
  throw DTypeError("dtype::visit", "invalid dtype value", {},
                   std::to_string(static_cast<unsigned>(dtype)));
}

// Explicit scalar conversion rules shared by Tensor::to, copy_, fill_ and
// factory scalar arguments:
//   - to Bool: value != 0 (NaN compares unequal to 0, hence true);
//   - from Bool: false -> 0, true -> 1;
//   - float -> integer: truncate toward zero, clamp to target range; NaN -> 0;
//   - integer -> integer: deterministic two's-complement modulo 2^width;
//   - float -> narrower float: IEEE overflow maps to +/-inf, NaN/Inf preserved
//     explicitly (avoids undefined behavior of out-of-range static_cast);
//   - all other arithmetic pairs use static_cast semantics.
template <typename To, typename From>
  requires(std::is_arithmetic_v<To> && std::is_arithmetic_v<From>)
[[nodiscard]] inline To convert_scalar(From value) noexcept {
  if constexpr (std::is_same_v<To, bool>) {
    return value != static_cast<From>(0);
  } else if constexpr (std::is_same_v<From, bool>) {
    return static_cast<To>(value ? 1 : 0);
  } else if constexpr (std::is_integral_v<To> &&
                       std::is_floating_point_v<From>) {
    if (std::isnan(value)) {
      return To{0};
    }
    const long double wide = static_cast<long double>(value);
    constexpr long double low =
        static_cast<long double>(std::numeric_limits<To>::lowest());
    constexpr long double high =
        static_cast<long double>(std::numeric_limits<To>::max());
    if (wide <= low) {
      return std::numeric_limits<To>::lowest();
    }
    if (wide >= high) {
      return std::numeric_limits<To>::max();
    }
    return static_cast<To>(std::trunc(wide));
  } else if constexpr (std::is_floating_point_v<To> &&
                       std::is_floating_point_v<From>) {
    if constexpr (std::numeric_limits<To>::max_exponent <
                  std::numeric_limits<From>::max_exponent) {
      if (std::isnan(value)) {
        return std::numeric_limits<To>::quiet_NaN();
      }
      if (std::isinf(value)) {
        return value > 0 ? std::numeric_limits<To>::infinity()
                         : -std::numeric_limits<To>::infinity();
      }
      constexpr From max_target =
          static_cast<From>(std::numeric_limits<To>::max());
      constexpr From low_target =
          static_cast<From>(std::numeric_limits<To>::lowest());
      if (value > max_target) {
        return std::numeric_limits<To>::infinity();
      }
      if (value < low_target) {
        return -std::numeric_limits<To>::infinity();
      }
      return static_cast<To>(value);
    } else {
      return static_cast<To>(value);
    }
  } else {
    return static_cast<To>(value);
  }
}

} // namespace ytl
