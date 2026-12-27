#pragma once

#include <type_traits>

#include "ytl/tensor.hpp"

namespace ytl::ops {

[[nodiscard]] Tensor neg(const Tensor &tensor);
[[nodiscard]] Tensor abs(const Tensor &tensor);
[[nodiscard]] Tensor exp(const Tensor &tensor);
[[nodiscard]] Tensor log(const Tensor &tensor);
[[nodiscard]] Tensor sqrt(const Tensor &tensor);

[[nodiscard]] Tensor pow(const Tensor &base, const Tensor &exponent);
[[nodiscard]] Tensor pow(const Tensor &base, const Scalar &exponent);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor pow(const Tensor &base, T exponent) {
  return pow(base, detail::make_scalar(exponent));
}

} // namespace ytl::ops
