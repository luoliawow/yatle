#pragma once

#include "ytl/tensor.hpp"

namespace ytl::ops {

[[nodiscard]] Tensor matmul(const Tensor &lhs, const Tensor &rhs);

} // namespace ytl::ops
