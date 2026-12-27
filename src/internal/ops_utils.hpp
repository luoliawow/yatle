#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

#include "internal/tensor_impl.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl::internal {

inline void require_cpu(const TensorImpl &impl, const char *op) {
  check_device(impl.device, impl.sizes, impl.dtype, op);
}

inline void require_valid_dtype(const TensorImpl &impl, const char *op) {
  check_dtype(impl.dtype, impl.sizes, impl.device, op);
}

inline Shape broadcast_shapes(const TensorImpl &lhs, const TensorImpl &rhs,
                              DType out_dtype, const char *op) {
  const std::size_t lhs_rank = lhs.sizes.size();
  const std::size_t rhs_rank = rhs.sizes.size();
  const std::size_t out_rank = std::max(lhs_rank, rhs_rank);
  Shape result(out_rank, 1);
  for (std::size_t i = 0; i < out_rank; ++i) {
    const std::size_t from_end = out_rank - 1 - i;
    const auto lhs_dim =
        from_end < lhs_rank ? lhs.sizes[lhs_rank - 1 - from_end] : 1;
    const auto rhs_dim =
        from_end < rhs_rank ? rhs.sizes[rhs_rank - 1 - from_end] : 1;
    std::int64_t dim = 0;
    if (lhs_dim == rhs_dim) {
      dim = lhs_dim;
    } else if (lhs_dim == 1) {
      dim = rhs_dim;
    } else if (rhs_dim == 1) {
      dim = lhs_dim;
    } else {
      raise_shape(op,
                  "shapes " + shape_text(lhs.sizes) + " and " +
                      shape_text(rhs.sizes) + " are not broadcastable",
                  lhs.sizes, out_dtype, lhs.device);
    }
    result[i] = dim;
  }
  return result;
}

inline Shape broadcast_view_strides(const Shape &sizes, const Shape &strides,
                                    const Shape &out_sizes) {
  const std::size_t in_rank = sizes.size();
  const std::size_t out_rank = out_sizes.size();
  const std::size_t offset = out_rank - in_rank;
  Shape result(out_rank, 0);
  for (std::size_t out_dim = 0; out_dim < out_rank; ++out_dim) {
    if (out_dim < offset) {
      result[out_dim] = 0;
      continue;
    }
    const std::size_t in_dim = out_dim - offset;
    if (sizes[in_dim] == 1 && out_sizes[out_dim] != 1) {
      result[out_dim] = 0;
    } else {
      result[out_dim] = strides[in_dim];
    }
  }
  return result;
}

inline TensorImpl broadcast_view(const TensorImpl &impl, const Shape &out_sizes,
                                 const char *op) {
  TensorImpl result = impl;
  result.sizes = out_sizes;
  result.strides =
      broadcast_view_strides(impl.sizes, impl.strides, out_sizes);
  result.numel = compute_numel(out_sizes, op, impl.dtype, impl.device);
  return result;
}

template <typename T> [[nodiscard]] T load_as(const TensorImpl &impl,
                                              std::int64_t element_index) {
  const Scalar value = load_scalar_at(impl, element_index);
  return std::visit(
      [](auto scalar_value) { return convert_scalar<T>(scalar_value); },
      value);
}

template <typename T>
void store_at(const TensorImpl &impl, std::int64_t element_index, T value) {
  store_scalar_at(impl, element_index, detail::make_scalar(value));
}

} // namespace ytl::internal
