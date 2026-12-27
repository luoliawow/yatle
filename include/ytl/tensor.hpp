#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"
#include "ytl/device.hpp"

namespace ytl::internal {
struct TensorImpl;
struct TensorAccess;
} // namespace ytl::internal

namespace ytl {

class Tensor;

using Shape = std::vector<std::int64_t>;
using Scalar =
    std::variant<float, double, std::int64_t, std::int32_t, bool>;

// Tensors with at most this many elements are printed completely by repr();
// larger tensors print a head/tail summary with an ellipsis.
inline constexpr std::size_t kReprFullLimit = 64;

struct TensorOptions {
  DType dtype = DType::F32;
  Device device = Device::CPU;
};

namespace detail {

template <typename T>
[[nodiscard]] constexpr Scalar make_scalar(T value) noexcept {
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<U, bool>) {
    return Scalar{value};
  } else if constexpr (std::is_integral_v<U>) {
    return Scalar{static_cast<std::int64_t>(value)};
  } else if constexpr (std::is_same_v<U, float>) {
    return Scalar{value};
  } else {
    return Scalar{static_cast<double>(value)};
  }
}

template <typename T> [[nodiscard]] constexpr DType default_full_dtype() {
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<U, bool>) {
    return DType::Bool;
  } else if constexpr (std::is_integral_v<U>) {
    return DType::I64;
  } else {
    return DType::F32;
  }
}

template <typename T> [[nodiscard]] constexpr DType default_arange_dtype() {
  return std::is_floating_point_v<std::remove_cv_t<T>> ? DType::F32
                                                        : DType::I64;
}

template <typename T>
inline constexpr bool is_supported_item_type_v =
    std::is_same_v<std::remove_cvref_t<T>, float> ||
    std::is_same_v<std::remove_cvref_t<T>, double> ||
    std::is_same_v<std::remove_cvref_t<T>, std::int64_t> ||
    std::is_same_v<std::remove_cvref_t<T>, std::int32_t> ||
    std::is_same_v<std::remove_cvref_t<T>, bool>;

// Non-template implementation entry points used by inline scalar facades.
Tensor full_scalar(const Shape &shape, const Scalar &value, DType dtype,
                   Device device);
Tensor arange_scalar(const Scalar &start, const Scalar &end,
                     const Scalar &step, DType dtype, Device device);

} // namespace detail

class Tensor {
public:
  Tensor(const Tensor &) = default;
  Tensor(Tensor &&) noexcept = default;
  Tensor &operator=(const Tensor &) = default;
  Tensor &operator=(Tensor &&) noexcept = default;
  ~Tensor() = default;

  // Metadata (value-handle semantics: copies share TensorImpl and Storage).
  [[nodiscard]] DType dtype() const noexcept;
  [[nodiscard]] Device device() const noexcept;
  [[nodiscard]] const Shape &sizes() const noexcept;
  [[nodiscard]] const Shape &shape() const noexcept;
  [[nodiscard]] const Shape &strides() const noexcept;
  [[nodiscard]] std::int64_t storage_offset() const noexcept;
  [[nodiscard]] std::int64_t numel() const noexcept;
  [[nodiscard]] std::int64_t dim() const noexcept;
  [[nodiscard]] std::int64_t ndim() const noexcept;
  [[nodiscard]] bool is_contiguous() const noexcept;
  [[nodiscard]] const Storage &storage() const noexcept;

  // Element base pointer (storage_base + storage_offset). Never dereferenced
  // when numel() == 0.
  [[nodiscard]] void *data_ptr() noexcept;
  [[nodiscard]] const void *data_ptr() const noexcept;
  template <typename T> [[nodiscard]] T *data_ptr() {
    if (dtype() != dtype_of_v<T>) {
      throw_data_ptr_type_error();
    }
    return static_cast<T *>(data_ptr());
  }
  template <typename T> [[nodiscard]] const T *data_ptr() const {
    if (dtype() != dtype_of_v<T>) {
      throw_data_ptr_type_error();
    }
    return static_cast<const T *>(data_ptr());
  }

  // Views (share Storage; never copy data).
  [[nodiscard]] Tensor view(const Shape &shape) const;
  [[nodiscard]] Tensor reshape(const Shape &shape) const;
  [[nodiscard]] Tensor transpose(std::int64_t dim0,
                                 std::int64_t dim1) const;
  [[nodiscard]] Tensor permute(const Shape &dims) const;
  [[nodiscard]] Tensor squeeze() const;
  [[nodiscard]] Tensor squeeze(std::int64_t dim) const;
  [[nodiscard]] Tensor unsqueeze(std::int64_t dim) const;
  [[nodiscard]] Tensor expand(const Shape &shape) const;
  [[nodiscard]] Tensor narrow(std::int64_t dim, std::int64_t start,
                              std::int64_t length) const;
  [[nodiscard]] Tensor slice(std::int64_t dim, std::int64_t start,
                             std::int64_t stop, std::int64_t step = 1) const;
  [[nodiscard]] Tensor contiguous() const;
  [[nodiscard]] Tensor clone() const;

  // Explicit conversion and scalar extraction.
  [[nodiscard]] Tensor to(DType dtype) const;
  [[nodiscard]] Tensor to(Device device) const;
  [[nodiscard]] Tensor to(DType dtype, Device device) const;
  [[nodiscard]] Scalar item() const;
  template <typename T> [[nodiscard]] T item() const {
    const Scalar value = item();
    if constexpr (detail::is_supported_item_type_v<T>) {
      return std::visit(
          [](auto scalar_value) { return convert_scalar<T>(scalar_value); },
          value);
    } else {
      (void)value;
      throw_item_type_error();
    }
  }

  // In-place operations (trailing underscore); return *this.
  Tensor &copy_(const Tensor &src);
  template <typename T>
    requires std::is_arithmetic_v<T>
  Tensor &fill_(T value) {
    return fill_scalar_(detail::make_scalar(value));
  }

  // Repr entry point (also available as free to_string / operator<<).
  [[nodiscard]] std::string repr() const;

private:
  explicit Tensor(std::shared_ptr<internal::TensorImpl> impl);

  [[noreturn]] void throw_data_ptr_type_error() const;
  [[noreturn]] void throw_item_type_error() const;
  Tensor &fill_scalar_(const Scalar &value);

  std::shared_ptr<internal::TensorImpl> impl_;

  friend struct internal::TensorAccess;
};

// Factories. Default dtype is F32 unless documented otherwise in
// docs/notes/i1-tensor-semantics.md.
[[nodiscard]] Tensor zeros(const Shape &shape, DType dtype = DType::F32,
                           Device device = Device::CPU);
[[nodiscard]] Tensor zeros(const Shape &shape, TensorOptions options);
[[nodiscard]] Tensor ones(const Shape &shape, DType dtype = DType::F32,
                          Device device = Device::CPU);
[[nodiscard]] Tensor ones(const Shape &shape, TensorOptions options);
[[nodiscard]] Tensor empty(const Shape &shape, DType dtype = DType::F32,
                           Device device = Device::CPU);
[[nodiscard]] Tensor empty(const Shape &shape, TensorOptions options);
[[nodiscard]] Tensor rand(const Shape &shape, DType dtype = DType::F32,
                          Device device = Device::CPU);
[[nodiscard]] Tensor rand(const Shape &shape, TensorOptions options);
[[nodiscard]] Tensor randn(const Shape &shape, DType dtype = DType::F32,
                           Device device = Device::CPU);
[[nodiscard]] Tensor randn(const Shape &shape, TensorOptions options);

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor full(const Shape &shape, T value,
                          DType dtype = detail::default_full_dtype<T>(),
                          Device device = Device::CPU) {
  return detail::full_scalar(shape, detail::make_scalar(value), dtype, device);
}

template <typename T>
  requires std::is_arithmetic_v<T>
[[nodiscard]] Tensor full(const Shape &shape, T value, TensorOptions options) {
  return detail::full_scalar(shape, detail::make_scalar(value), options.dtype,
                             options.device);
}

[[nodiscard]] Tensor from_blob(void *data, const Shape &sizes, DType dtype,
                               std::function<void(void *)> deleter = {},
                               Device device = Device::CPU);
[[nodiscard]] Tensor from_vector(const std::vector<float> &values,
                                 const Shape &sizes, DType dtype = DType::F32,
                                 Device device = Device::CPU);
[[nodiscard]] Tensor from_vector(const std::vector<double> &values,
                                 const Shape &sizes, DType dtype = DType::F64,
                                 Device device = Device::CPU);
[[nodiscard]] Tensor
from_vector(const std::vector<std::int64_t> &values, const Shape &sizes,
            DType dtype = DType::I64, Device device = Device::CPU);
[[nodiscard]] Tensor
from_vector(const std::vector<std::int32_t> &values, const Shape &sizes,
            DType dtype = DType::I32, Device device = Device::CPU);
[[nodiscard]] Tensor from_vector(const std::vector<bool> &values,
                                 const Shape &sizes, DType dtype = DType::Bool,
                                 Device device = Device::CPU);

[[nodiscard]] Tensor eye(std::int64_t n, DType dtype = DType::F32,
                         Device device = Device::CPU);
[[nodiscard]] Tensor eye(std::int64_t n, std::int64_t m,
                         DType dtype = DType::F32, Device device = Device::CPU);
[[nodiscard]] Tensor eye(std::int64_t n, TensorOptions options);
[[nodiscard]] Tensor eye(std::int64_t n, std::int64_t m,
                         TensorOptions options);

template <typename T0, typename T1, typename T2 = std::int64_t>
  requires(std::is_arithmetic_v<T0> && std::is_arithmetic_v<T1> &&
           std::is_arithmetic_v<T2>)
[[nodiscard]] Tensor arange(
    T0 start, T1 end, T2 step = T2{1},
    DType dtype = detail::default_arange_dtype<
        std::common_type_t<T0, T1, T2>>(),
    Device device = Device::CPU) {
  return detail::arange_scalar(detail::make_scalar(start),
                               detail::make_scalar(end),
                               detail::make_scalar(step), dtype, device);
}

// repr helpers.
[[nodiscard]] std::string repr(const Tensor &tensor);
[[nodiscard]] std::string to_string(const Tensor &tensor);
std::ostream &operator<<(std::ostream &os, const Tensor &tensor);

} // namespace ytl
