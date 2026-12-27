#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"
#include "ytl/device.hpp"
#include "ytl/tensor.hpp"

namespace ytl::internal {

struct TensorImpl {
  Storage storage;
  DType dtype = DType::F32;
  Device device = Device::CPU;
  Shape sizes;
  Shape strides;
  std::int64_t storage_offset = 0;
  std::int64_t numel = 0;

  // I2 autograd metadata (requires_grad, grad_fn, version counter) will be
  // attached here without changing the I1 public Tensor API.
};

using TensorImplPtr = std::shared_ptr<TensorImpl>;

struct TensorAccess {
  static Tensor make(TensorImplPtr impl) { return Tensor(std::move(impl)); }

  static const TensorImpl &get(const Tensor &tensor) {
    YTL_CHECK(tensor.impl_ != nullptr, "undefined Tensor");
    return *tensor.impl_;
  }

  static TensorImpl &get(Tensor &tensor) {
    YTL_CHECK(tensor.impl_ != nullptr, "undefined Tensor");
    return *tensor.impl_;
  }

  static const TensorImplPtr &ptr(const Tensor &tensor) {
    YTL_CHECK(tensor.impl_ != nullptr, "undefined Tensor");
    return tensor.impl_;
  }
};

// Formatting and error-context helpers.
[[nodiscard]] std::string dtype_text(DType dtype);
[[nodiscard]] std::string device_text(Device device);
[[nodiscard]] std::string shape_text(const Shape &shape);

[[noreturn]] void raise_shape(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device);
[[noreturn]] void raise_dtype(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device);
[[noreturn]] void raise_index(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device);
[[noreturn]] void raise_device(const char *op, std::string message,
                               const Shape &shape, DType dtype, Device device);

void check_dtype(DType dtype, const Shape &shape, Device device,
                 const char *op);
void check_device(Device device, const Shape &shape, DType dtype,
                  const char *op);

// Checked arithmetic and shape helpers.
[[nodiscard]] std::int64_t checked_add(std::int64_t lhs, std::int64_t rhs,
                                       const char *op, const Shape &shape,
                                       DType dtype, Device device);
[[nodiscard]] std::int64_t checked_mul(std::int64_t lhs, std::int64_t rhs,
                                       const char *op, const Shape &shape,
                                       DType dtype, Device device);
[[nodiscard]] std::int64_t saturating_add(std::int64_t lhs,
                                           std::int64_t rhs) noexcept;
[[nodiscard]] std::int64_t saturating_mul(std::int64_t lhs,
                                           std::int64_t rhs) noexcept;

[[nodiscard]] std::int64_t compute_numel(const Shape &sizes, const char *op,
                                         DType dtype, Device device);
[[nodiscard]] Shape compute_contiguous_strides(const Shape &sizes,
                                               const char *op, DType dtype,
                                               Device device);
[[nodiscard]] Shape resolve_shape(const Shape &requested,
                                  std::int64_t numel, const char *op,
                                  DType dtype, Device device);
[[nodiscard]] std::int64_t normalize_dim(const TensorImpl &impl,
                                         std::int64_t dim, const char *op);

void validate_impl(const TensorImpl &impl, const char *op);
[[nodiscard]] TensorImplPtr make_impl(Storage storage, DType dtype,
                                      Device device, Shape sizes,
                                      Shape strides,
                                      std::int64_t storage_offset,
                                      const char *op);
[[nodiscard]] TensorImplPtr make_owned_impl(const Shape &sizes, DType dtype,
                                            Device device, const char *op);
[[nodiscard]] bool compute_is_contiguous(const TensorImpl &impl) noexcept;
[[nodiscard]] bool compute_is_dense(const TensorImpl &impl) noexcept;
[[nodiscard]] std::optional<Shape>
compute_view_strides(const TensorImpl &impl, const Shape &new_sizes,
                     const char *op);

// Element access helpers (element indices are absolute within Storage).
[[nodiscard]] Scalar load_scalar_at(const TensorImpl &impl,
                                    std::int64_t element_index);
void store_scalar_at(const TensorImpl &impl, std::int64_t element_index,
                     const Scalar &value);
[[nodiscard]] Scalar convert_scalar_to_dtype(const Scalar &value,
                                             DType target,
                                             const Shape &shape, Device device,
                                             const char *op);
void convert_element_at(const TensorImpl &src, std::int64_t src_index,
                        const TensorImpl &dst, std::int64_t dst_index);
void fill_scalar_impl(const TensorImpl &impl, const Scalar &value);

[[nodiscard]] bool scalar_is_floating(const Scalar &value) noexcept;
[[nodiscard]] long double scalar_to_long_double(const Scalar &value);
[[nodiscard]] std::int64_t scalar_to_int64(const Scalar &value);

// Copy helpers preserve dtype conversion rules; copy_tensor_like preserves
// dense non-overlapping strides (PyTorch preserve_format behaviour) and
// otherwise falls back to contiguous layout.
[[nodiscard]] bool storages_overlap(const Storage &lhs,
                                    const Storage &rhs) noexcept;
[[nodiscard]] TensorImplPtr copy_tensor_like(const TensorImpl &src,
                                             DType target_dtype,
                                             const char *op);
[[nodiscard]] TensorImplPtr copy_tensor_contiguous(const TensorImpl &src,
                                                   DType target_dtype,
                                                   const char *op);

template <typename Fn>
void for_each_logical_index(const TensorImpl &impl, Fn &&fn) {
  if (impl.numel == 0) {
    return;
  }
  const std::size_t ndim = impl.sizes.size();
  Shape index(ndim, 0);
  if (ndim == 0) {
    fn(index, impl.storage_offset);
    return;
  }
  std::int64_t offset = impl.storage_offset;
  while (true) {
    fn(index, offset);
    std::ptrdiff_t d = static_cast<std::ptrdiff_t>(ndim) - 1;
    bool advanced = false;
    while (d >= 0) {
      const auto ud = static_cast<std::size_t>(d);
      const std::int64_t size = impl.sizes[ud];
      // Size <= 1 dimensions never advance logically and may carry an
      // arbitrary (possibly extreme) stride. Skip them entirely so that
      // stride arithmetic cannot overflow.
      if (size <= 1) {
        --d;
        continue;
      }
      if (index[ud] + 1 < size) {
        ++index[ud];
        offset += impl.strides[ud];
        advanced = true;
        break;
      }
      // Wrap this dimension: subtract only the validated (size - 1) * stride
      // contribution instead of adding/subtracting size * stride.
      offset -= (size - 1) * impl.strides[ud];
      index[ud] = 0;
      --d;
    }
    if (!advanced) {
      break;
    }
  }
}

template <typename Fn>
void for_each_offset_pair(const TensorImpl &lhs, const TensorImpl &rhs,
                          Fn &&fn) {
  if (lhs.numel == 0) {
    return;
  }
  const std::size_t ndim = lhs.sizes.size();
  Shape index(ndim, 0);
  if (ndim == 0) {
    fn(lhs.storage_offset, rhs.storage_offset);
    return;
  }
  std::int64_t lhs_offset = lhs.storage_offset;
  std::int64_t rhs_offset = rhs.storage_offset;
  while (true) {
    fn(lhs_offset, rhs_offset);
    std::ptrdiff_t d = static_cast<std::ptrdiff_t>(ndim) - 1;
    bool advanced = false;
    while (d >= 0) {
      const auto ud = static_cast<std::size_t>(d);
      const std::int64_t size = lhs.sizes[ud];
      if (size <= 1) {
        --d;
        continue;
      }
      if (index[ud] + 1 < size) {
        ++index[ud];
        lhs_offset += lhs.strides[ud];
        rhs_offset += rhs.strides[ud];
        advanced = true;
        break;
      }
      lhs_offset -= (size - 1) * lhs.strides[ud];
      rhs_offset -= (size - 1) * rhs.strides[ud];
      index[ud] = 0;
      --d;
    }
    if (!advanced) {
      break;
    }
  }
}

} // namespace ytl::internal
