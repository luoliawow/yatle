#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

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
// Explicit conversions (to()) are controlled separately by tensor operations.
[[nodiscard]] constexpr DType promote(DType lhs, DType rhs) noexcept {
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

} // namespace ytl
