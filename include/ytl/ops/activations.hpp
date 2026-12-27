#pragma once

#include "ytl/tensor.hpp"

namespace ytl::ops {

[[nodiscard]] Tensor relu(const Tensor &tensor);
[[nodiscard]] Tensor sigmoid(const Tensor &tensor);
[[nodiscard]] Tensor tanh(const Tensor &tensor);

} // namespace ytl::ops
