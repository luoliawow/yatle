#include "ytl/ops/matmul.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "internal/ops_utils.hpp"
#include "internal/tensor_impl.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl::ops {

namespace {

Shape batch_shape(const Shape &lhs, const Shape &rhs, DType dtype,
                  Device device) {
  const std::size_t lhs_rank = lhs.size() >= 2 ? lhs.size() - 2 : 0;
  const std::size_t rhs_rank = rhs.size() >= 2 ? rhs.size() - 2 : 0;
  const std::size_t out_rank = std::max(lhs_rank, rhs_rank);
  Shape result(out_rank, 1);
  for (std::size_t i = 0; i < out_rank; ++i) {
    const std::size_t from_end = out_rank - 1 - i;
    const std::int64_t lhs_dim =
        from_end < lhs_rank ? lhs[lhs_rank - 1 - from_end] : 1;
    const std::int64_t rhs_dim =
        from_end < rhs_rank ? rhs[rhs_rank - 1 - from_end] : 1;
    if (lhs_dim == rhs_dim) {
      result[i] = lhs_dim;
    } else if (lhs_dim == 1) {
      result[i] = rhs_dim;
    } else if (rhs_dim == 1) {
      result[i] = lhs_dim;
    } else {
      internal::raise_shape(
          "matmul",
          "batch dimensions " + internal::shape_text(lhs) + " and " +
              internal::shape_text(rhs) + " are not broadcastable",
          lhs, dtype, device);
    }
  }
  return result;
}

Shape batch_dims_of(const internal::TensorImpl &impl) {
  if (impl.sizes.size() < 2) {
    return {};
  }
  return Shape(impl.sizes.begin(),
               impl.sizes.begin() +
                   static_cast<std::ptrdiff_t>(impl.sizes.size() - 2));
}

Shape batch_strides_of(const internal::TensorImpl &impl) {
  if (impl.strides.size() < 2) {
    return {};
  }
  return Shape(impl.strides.begin(),
               impl.strides.begin() +
                   static_cast<std::ptrdiff_t>(impl.strides.size() - 2));
}

template <typename T>
T dot_values(const T *lhs_base, std::int64_t lhs_start,
             std::int64_t lhs_row_stride, const T *rhs_base,
             std::int64_t rhs_start, std::int64_t rhs_row_stride,
             std::int64_t k_extent) {
  if constexpr (std::is_same_v<T, bool>) {
    return false;
  } else if constexpr (std::is_integral_v<T>) {
    using U = std::make_unsigned_t<T>;
    U accumulator = 0;
    for (std::int64_t k = 0; k < k_extent; ++k) {
      const U a =
          static_cast<U>(lhs_base[lhs_start + k * lhs_row_stride]);
      const U b =
          static_cast<U>(rhs_base[rhs_start + k * rhs_row_stride]);
      accumulator = static_cast<U>(accumulator + static_cast<U>(a * b));
    }
    return std::bit_cast<T>(accumulator);
  } else {
    T accumulator = T{0};
    for (std::int64_t k = 0; k < k_extent; ++k) {
      const T a = lhs_base[lhs_start + k * lhs_row_stride];
      const T b = rhs_base[rhs_start + k * rhs_row_stride];
      accumulator += a * b;
    }
    return accumulator;
  }
}

template <typename T>
Tensor compute_matmul(const internal::TensorImpl &lhs,
                      const internal::TensorImpl &rhs, const Shape &out_batch,
                      std::int64_t m_dim, std::int64_t n_dim,
                      std::int64_t k_dim, bool lhs_vector, bool rhs_vector,
                      bool both_vectors, internal::TensorImplPtr out) {
  const std::int64_t batch_rank =
      static_cast<std::int64_t>(out_batch.size());
  std::int64_t batch_count = 1;
  for (const std::int64_t dim : out_batch) {
    batch_count *= dim;
  }
  if (k_dim == 0) {
    auto *data = static_cast<T *>(out->storage.data());
    for (std::int64_t i = 0; i < out->numel; ++i) {
      data[i] = T{0};
    }
    return internal::TensorAccess::make(std::move(out));
  }
  const auto *lhs_base = static_cast<const T *>(lhs.storage.data());
  const auto *rhs_base = static_cast<const T *>(rhs.storage.data());
  auto *out_data = static_cast<T *>(out->storage.data());

  const Shape lhs_batch = batch_dims_of(lhs);
  const Shape rhs_batch = batch_dims_of(rhs);
  const Shape lhs_batch_strides = batch_strides_of(lhs);
  const Shape rhs_batch_strides = batch_strides_of(rhs);
  const Shape lhs_bcast =
      internal::broadcast_view_strides(lhs_batch, lhs_batch_strides, out_batch);
  const Shape rhs_bcast =
      internal::broadcast_view_strides(rhs_batch, rhs_batch_strides, out_batch);

  const std::int64_t lhs_last_stride = lhs.strides.back();
  const std::int64_t rhs_last_stride = rhs.strides.back();
  const std::int64_t lhs_row_stride =
      lhs.sizes.size() >= 2 ? lhs.strides[lhs.sizes.size() - 2] : 0;
  const std::int64_t rhs_row_stride =
      rhs.sizes.size() >= 2 ? rhs.strides[rhs.sizes.size() - 2] : 0;

  Shape coords(static_cast<std::size_t>(batch_rank), 0);
  std::int64_t out_index = 0;
  for (std::int64_t batch = 0; batch < batch_count; ++batch) {
    std::int64_t lhs_batch_offset = 0;
    std::int64_t rhs_batch_offset = 0;
    for (std::int64_t dim = 0; dim < batch_rank; ++dim) {
      const auto index = static_cast<std::size_t>(dim);
      lhs_batch_offset += coords[index] * lhs_bcast[index];
      rhs_batch_offset += coords[index] * rhs_bcast[index];
    }
    if (both_vectors) {
      out_data[out_index++] = dot_values<T>(
          lhs_base, lhs.storage_offset, lhs_last_stride, rhs_base,
          rhs.storage_offset, rhs_last_stride, k_dim);
    } else if (lhs_vector) {
      for (std::int64_t n = 0; n < n_dim; ++n) {
        const std::int64_t rhs_col =
            rhs.storage_offset + rhs_batch_offset + n * rhs_last_stride;
        out_data[out_index++] = dot_values<T>(
            lhs_base, lhs.storage_offset, lhs_last_stride, rhs_base, rhs_col,
            rhs_row_stride, k_dim);
      }
    } else if (rhs_vector) {
      for (std::int64_t m = 0; m < m_dim; ++m) {
        const std::int64_t lhs_row =
            lhs.storage_offset + lhs_batch_offset + m * lhs_row_stride;
        out_data[out_index++] = dot_values<T>(
            lhs_base, lhs_row, lhs_last_stride, rhs_base, rhs.storage_offset,
            rhs_last_stride, k_dim);
      }
    } else {
      for (std::int64_t m = 0; m < m_dim; ++m) {
        const std::int64_t lhs_row =
            lhs.storage_offset + lhs_batch_offset + m * lhs_row_stride;
        for (std::int64_t n = 0; n < n_dim; ++n) {
          const std::int64_t rhs_col =
              rhs.storage_offset + rhs_batch_offset + n * rhs_last_stride;
          out_data[out_index++] = dot_values<T>(
              lhs_base, lhs_row, lhs_last_stride, rhs_base, rhs_col,
              rhs_row_stride, k_dim);
        }
      }
    }
    for (std::int64_t dim = batch_rank - 1; dim >= 0; --dim) {
      const auto index = static_cast<std::size_t>(dim);
      ++coords[index];
      if (coords[index] < out_batch[index]) {
        break;
      }
      coords[index] = 0;
    }
  }
  return internal::TensorAccess::make(std::move(out));
}

} // namespace

Tensor matmul(const Tensor &lhs_tensor, const Tensor &rhs_tensor) {
  const auto &lhs = internal::TensorAccess::get(lhs_tensor);
  const auto &rhs = internal::TensorAccess::get(rhs_tensor);
  internal::require_valid_dtype(lhs, "matmul");
  internal::require_valid_dtype(rhs, "matmul");
  internal::require_cpu(lhs, "matmul");
  internal::require_cpu(rhs, "matmul");

  if (lhs.dtype != rhs.dtype) {
    throw DTypeError("matmul", "both arguments must have the same dtype",
                     internal::shape_text(lhs.sizes),
                     internal::dtype_text(lhs.dtype) + " vs " +
                         internal::dtype_text(rhs.dtype),
                     internal::device_text(lhs.device));
  }
  if (lhs.dtype == DType::Bool) {
    internal::raise_dtype("matmul", "Bool matmul is not supported",
                          lhs.sizes, lhs.dtype, lhs.device);
  }
  if (lhs.sizes.empty() || rhs.sizes.empty()) {
    internal::raise_shape(
        "matmul", "both arguments to matmul need to be at least 1D",
        lhs.sizes, lhs.dtype, lhs.device);
  }

  const std::int64_t lhs_rank = static_cast<std::int64_t>(lhs.sizes.size());
  const std::int64_t rhs_rank = static_cast<std::int64_t>(rhs.sizes.size());
  bool lhs_vector = false;
  bool rhs_vector = false;
  bool both_vectors = false;
  std::int64_t m_dim = 1;
  std::int64_t n_dim = 1;
  std::int64_t k_dim = 0;
  Shape out_batch;
  Shape out_sizes;

  if (lhs_rank == 1 && rhs_rank == 1) {
    both_vectors = true;
    k_dim = lhs.sizes[0];
    if (rhs.sizes[0] != k_dim) {
      internal::raise_shape(
          "matmul",
          "size mismatch for dot: lhs " + internal::shape_text(lhs.sizes) +
              ", rhs " + internal::shape_text(rhs.sizes),
          lhs.sizes, lhs.dtype, lhs.device);
    }
  } else if (lhs_rank == 1) {
    lhs_vector = true;
    k_dim = lhs.sizes[0];
    const std::int64_t rhs_k = rhs.sizes[rhs_rank - 2];
    n_dim = rhs.sizes[rhs_rank - 1];
    if (rhs_k != k_dim) {
      internal::raise_shape(
          "matmul",
          "inner dimensions mismatch: lhs " + internal::shape_text(lhs.sizes) +
              ", rhs " + internal::shape_text(rhs.sizes),
          lhs.sizes, lhs.dtype, lhs.device);
    }
    out_batch = Shape(rhs.sizes.begin(),
                      rhs.sizes.begin() + static_cast<std::ptrdiff_t>(rhs_rank - 2));
    out_sizes = out_batch;
    out_sizes.push_back(n_dim);
  } else if (rhs_rank == 1) {
    rhs_vector = true;
    k_dim = rhs.sizes[0];
    m_dim = lhs.sizes[lhs_rank - 2];
    if (lhs.sizes[lhs_rank - 1] != k_dim) {
      internal::raise_shape(
          "matmul",
          "size mismatch: lhs " + internal::shape_text(lhs.sizes) + ", vec " +
              internal::shape_text(rhs.sizes),
          lhs.sizes, lhs.dtype, lhs.device);
    }
    out_batch = Shape(lhs.sizes.begin(),
                      lhs.sizes.begin() + static_cast<std::ptrdiff_t>(lhs_rank - 2));
    out_sizes = out_batch;
    out_sizes.push_back(m_dim);
  } else {
    m_dim = lhs.sizes[lhs_rank - 2];
    k_dim = lhs.sizes[lhs_rank - 1];
    const std::int64_t rhs_k = rhs.sizes[rhs_rank - 2];
    n_dim = rhs.sizes[rhs_rank - 1];
    if (rhs_k != k_dim) {
      internal::raise_shape(
          "matmul",
          "inner dimensions mismatch: lhs " + internal::shape_text(lhs.sizes) +
              ", rhs " + internal::shape_text(rhs.sizes),
          lhs.sizes, lhs.dtype, lhs.device);
    }
    out_batch = batch_shape(lhs.sizes, rhs.sizes, lhs.dtype, lhs.device);
    out_sizes = out_batch;
    out_sizes.push_back(m_dim);
    out_sizes.push_back(n_dim);
  }

  auto out = internal::make_owned_impl(out_sizes, lhs.dtype, lhs.device, "matmul");
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  const Tensor lhs_contiguous = lhs_tensor.contiguous();
  const Tensor rhs_contiguous = rhs_tensor.contiguous();
  const auto &lc = internal::TensorAccess::get(lhs_contiguous);
  const auto &rc = internal::TensorAccess::get(rhs_contiguous);
  return visit_dtype(lhs.dtype, [&](auto zero) -> Tensor {
    using T = decltype(zero);
    return compute_matmul<T>(lc, rc, out_batch, m_dim, n_dim, k_dim,
                             lhs_vector, rhs_vector, both_vectors,
                             std::move(out));
  });
}

} // namespace ytl::ops
