#pragma once

#include <cstdint>

#include "ytl/tensor.hpp"

namespace ytl::ops {

[[nodiscard]] Tensor sum(const Tensor &tensor);
[[nodiscard]] Tensor sum(const Tensor &tensor, std::int64_t dim,
                         bool keepdim = false);
[[nodiscard]] Tensor sum(const Tensor &tensor, const Shape &dims,
                         bool keepdim = false);

[[nodiscard]] Tensor mean(const Tensor &tensor);
[[nodiscard]] Tensor mean(const Tensor &tensor, std::int64_t dim,
                          bool keepdim = false);
[[nodiscard]] Tensor mean(const Tensor &tensor, const Shape &dims,
                          bool keepdim = false);

[[nodiscard]] Tensor max(const Tensor &tensor);
[[nodiscard]] Tensor max(const Tensor &tensor, std::int64_t dim,
                         bool keepdim = false);
[[nodiscard]] Tensor max(const Tensor &tensor, const Shape &dims,
                         bool keepdim = false);

[[nodiscard]] Tensor min(const Tensor &tensor);
[[nodiscard]] Tensor min(const Tensor &tensor, std::int64_t dim,
                         bool keepdim = false);
[[nodiscard]] Tensor min(const Tensor &tensor, const Shape &dims,
                         bool keepdim = false);

[[nodiscard]] Tensor argmax(const Tensor &tensor);
[[nodiscard]] Tensor argmax(const Tensor &tensor, std::int64_t dim,
                            bool keepdim = false);

} // namespace ytl::ops
