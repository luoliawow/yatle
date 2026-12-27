#pragma once

#include <type_traits>

#include "ytl/tensor.hpp"

namespace ytl {

[[nodiscard]] Tensor add(const Tensor &lhs, const Tensor &rhs);
[[nodiscard]] Tensor add(const Tensor &lhs, const Scalar &rhs);
[[nodiscard]] Tensor add(const Scalar &lhs, const Tensor &rhs);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor add(const Tensor &lhs, T rhs) {
  return add(lhs, detail::make_scalar(rhs));
}

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor add(T lhs, const Tensor &rhs) {
  return add(detail::make_scalar(lhs), rhs);
}

[[nodiscard]] Tensor sub(const Tensor &lhs, const Tensor &rhs);
[[nodiscard]] Tensor sub(const Tensor &lhs, const Scalar &rhs);
[[nodiscard]] Tensor sub(const Scalar &lhs, const Tensor &rhs);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor sub(const Tensor &lhs, T rhs) {
  return sub(lhs, detail::make_scalar(rhs));
}

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor sub(T lhs, const Tensor &rhs) {
  return sub(detail::make_scalar(lhs), rhs);
}

[[nodiscard]] Tensor mul(const Tensor &lhs, const Tensor &rhs);
[[nodiscard]] Tensor mul(const Tensor &lhs, const Scalar &rhs);
[[nodiscard]] Tensor mul(const Scalar &lhs, const Tensor &rhs);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor mul(const Tensor &lhs, T rhs) {
  return mul(lhs, detail::make_scalar(rhs));
}

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor mul(T lhs, const Tensor &rhs) {
  return mul(detail::make_scalar(lhs), rhs);
}

[[nodiscard]] Tensor div(const Tensor &lhs, const Tensor &rhs);
[[nodiscard]] Tensor div(const Tensor &lhs, const Scalar &rhs);
[[nodiscard]] Tensor div(const Scalar &lhs, const Tensor &rhs);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor div(const Tensor &lhs, T rhs) {
  return div(lhs, detail::make_scalar(rhs));
}

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor div(T lhs, const Tensor &rhs) {
  return div(detail::make_scalar(lhs), rhs);
}

} // namespace ytl

namespace ytl::ops {

using ::ytl::add;
using ::ytl::sub;
using ::ytl::mul;
using ::ytl::div;

} // namespace ytl::ops
