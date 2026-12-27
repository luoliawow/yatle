#include "internal/tensor_impl.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/core/rng.hpp"
#include "ytl/tensor.hpp"

namespace ytl {

namespace {

Tensor make_full_tensor(const Shape &shape, const Scalar &value, DType dtype,
                        Device device, const char *op) {
  auto impl = internal::make_owned_impl(shape, dtype, device, op);
  internal::fill_scalar_impl(*impl, value);
  return internal::TensorAccess::make(std::move(impl));
}

Tensor make_zero_initialized(const Shape &shape, DType dtype, Device device,
                             const char *op) {
  return make_full_tensor(shape, Scalar{std::int64_t{0}}, dtype, device, op);
}

template <typename T>
Tensor from_vector_common(const std::vector<T> &values, const Shape &sizes,
                          DType dtype, Device device) {
  internal::check_dtype(dtype, sizes, device, "from_vector");
  internal::check_device(device, sizes, dtype, "from_vector");
  const std::int64_t numel =
      internal::compute_numel(sizes, "from_vector", dtype, device);
  if (static_cast<std::uint64_t>(values.size()) !=
      static_cast<std::uint64_t>(numel)) {
    internal::raise_shape(
        "from_vector",
        "input vector length " + std::to_string(values.size()) +
            " does not match numel " + std::to_string(numel),
        sizes, dtype, device);
  }
  auto impl = internal::make_owned_impl(sizes, dtype, device, "from_vector");
  if (numel == 0) {
    return internal::TensorAccess::make(std::move(impl));
  }
  visit_dtype(dtype, [&](auto dummy) {
    using Dst = decltype(dummy);
    Dst *destination = static_cast<Dst *>(impl->storage.data());
    for (std::int64_t i = 0; i < numel; ++i) {
      const auto index = static_cast<std::size_t>(i);
      if constexpr (std::is_same_v<T, bool>) {
        destination[index] =
            convert_scalar<Dst>(static_cast<bool>(values[index]));
      } else {
        destination[index] =
            convert_scalar<Dst>(static_cast<T>(values[index]));
      }
    }
  });
  return internal::TensorAccess::make(std::move(impl));
}

} // namespace

namespace detail {

Tensor full_scalar(const Shape &shape, const Scalar &value, DType dtype,
                   Device device) {
  return make_full_tensor(shape, value, dtype, device, "full");
}

Tensor arange_scalar(const Scalar &start, const Scalar &end, const Scalar &step,
                     DType dtype, Device device) {
  std::vector<std::int64_t> initial_shape{};
  internal::check_dtype(dtype, initial_shape, device, "arange");
  internal::check_device(device, initial_shape, dtype, "arange");

  const bool floating_input = internal::scalar_is_floating(start) ||
                              internal::scalar_is_floating(end) ||
                              internal::scalar_is_floating(step);

  std::int64_t count = 0;
  if (!floating_input) {
    const std::int64_t begin = internal::scalar_to_int64(start);
    const std::int64_t finish = internal::scalar_to_int64(end);
    const std::int64_t stride = internal::scalar_to_int64(step);
    if (stride == 0) {
      internal::raise_shape("arange", "step must not be zero", initial_shape,
                            dtype, device);
    }
    std::uint64_t difference = 0;
    std::uint64_t magnitude = 0;
    if (stride > 0) {
      if (begin < finish) {
        difference = static_cast<std::uint64_t>(finish) -
                     static_cast<std::uint64_t>(begin);
        magnitude = static_cast<std::uint64_t>(stride);
      }
    } else {
      if (begin > finish) {
        difference = static_cast<std::uint64_t>(begin) -
                     static_cast<std::uint64_t>(finish);
        magnitude = std::uint64_t{0} - static_cast<std::uint64_t>(stride);
      }
    }
    if (difference != 0) {
      const std::uint64_t count64 = (difference - 1U) / magnitude + 1U;
      if (count64 >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        internal::raise_shape("arange", "arange length overflows int64",
                              initial_shape, dtype, device);
      }
      count = static_cast<std::int64_t>(count64);
    }

    const Shape shape{count};
    auto impl = internal::make_owned_impl(shape, dtype, device, "arange");
    if (count > 0) {
      visit_dtype(dtype, [&](auto dummy) {
        using Dst = decltype(dummy);
        Dst *destination = static_cast<Dst *>(impl->storage.data());
        std::int64_t value = begin;
        for (std::int64_t i = 0; i < count; ++i) {
          destination[static_cast<std::size_t>(i)] =
              convert_scalar<Dst>(value);
          if (i + 1 < count) {
            value = internal::checked_add(value, stride, "arange", shape, dtype,
                                          device);
          }
        }
      });
    }
    return internal::TensorAccess::make(std::move(impl));
  }

  const long double begin = internal::scalar_to_long_double(start);
  const long double finish = internal::scalar_to_long_double(end);
  const long double stride = internal::scalar_to_long_double(step);
  if (!std::isfinite(begin) || !std::isfinite(finish) ||
      !std::isfinite(stride)) {
    internal::raise_shape("arange", "arange arguments must be finite",
                          initial_shape, dtype, device);
  }
  if (stride == 0.0L) {
    internal::raise_shape("arange", "step must not be zero", initial_shape,
                          dtype, device);
  }
  long double count_wide = 0.0L;
  if (stride > 0.0L) {
    if (begin < finish) {
      count_wide = std::ceil((finish - begin) / stride);
    }
  } else {
    if (begin > finish) {
      count_wide = std::ceil((begin - finish) / (-stride));
    }
  }
  if (!std::isfinite(count_wide) || count_wide < 0.0L ||
      count_wide >
          static_cast<long double>(std::numeric_limits<std::int64_t>::max())) {
    internal::raise_shape("arange", "arange length overflows int64",
                          initial_shape, dtype, device);
  }
  count = static_cast<std::int64_t>(count_wide);
  const Shape shape{count};
  auto impl = internal::make_owned_impl(shape, dtype, device, "arange");
  if (count > 0) {
    visit_dtype(dtype, [&](auto dummy) {
      using Dst = decltype(dummy);
      Dst *destination = static_cast<Dst *>(impl->storage.data());
      for (std::int64_t i = 0; i < count; ++i) {
        const long double value =
            begin + static_cast<long double>(i) * stride;
        destination[static_cast<std::size_t>(i)] =
            convert_scalar<Dst>(value);
      }
    });
  }
  return internal::TensorAccess::make(std::move(impl));
}

} // namespace detail

Tensor zeros(const Shape &shape, DType dtype, Device device) {
  return make_zero_initialized(shape, dtype, device, "zeros");
}

Tensor zeros(const Shape &shape, TensorOptions options) {
  return zeros(shape, options.dtype, options.device);
}

Tensor ones(const Shape &shape, DType dtype, Device device) {
  return make_full_tensor(shape, Scalar{std::int64_t{1}}, dtype, device,
                          "ones");
}

Tensor ones(const Shape &shape, TensorOptions options) {
  return ones(shape, options.dtype, options.device);
}

Tensor empty(const Shape &shape, DType dtype, Device device) {
  auto impl = internal::make_owned_impl(shape, dtype, device, "empty");
  return internal::TensorAccess::make(std::move(impl));
}

Tensor empty(const Shape &shape, TensorOptions options) {
  return empty(shape, options.dtype, options.device);
}

Tensor rand(const Shape &shape, DType dtype, Device device) {
  internal::check_dtype(dtype, shape, device, "rand");
  internal::check_device(device, shape, dtype, "rand");
  if (!is_floating(dtype)) {
    internal::raise_dtype("rand", "rand only supports floating dtypes", shape,
                          dtype, device);
  }
  auto impl = internal::make_owned_impl(shape, dtype, device, "rand");
  auto &generator = rng::default_generator();
  if (dtype == DType::F32) {
    auto *destination = static_cast<float *>(impl->storage.data());
    for (std::int64_t i = 0; i < impl->numel; ++i) {
      destination[static_cast<std::size_t>(i)] = generator.uniform_float();
    }
  } else {
    auto *destination = static_cast<double *>(impl->storage.data());
    for (std::int64_t i = 0; i < impl->numel; ++i) {
      destination[static_cast<std::size_t>(i)] = generator.uniform_double();
    }
  }
  return internal::TensorAccess::make(std::move(impl));
}

Tensor rand(const Shape &shape, TensorOptions options) {
  return rand(shape, options.dtype, options.device);
}

Tensor randn(const Shape &shape, DType dtype, Device device) {
  internal::check_dtype(dtype, shape, device, "randn");
  internal::check_device(device, shape, dtype, "randn");
  if (!is_floating(dtype)) {
    internal::raise_dtype("randn", "randn only supports floating dtypes", shape,
                          dtype, device);
  }
  auto impl = internal::make_owned_impl(shape, dtype, device, "randn");
  auto &generator = rng::default_generator();
  if (dtype == DType::F32) {
    auto *destination = static_cast<float *>(impl->storage.data());
    for (std::int64_t i = 0; i < impl->numel; ++i) {
      destination[static_cast<std::size_t>(i)] = generator.normal_float();
    }
  } else {
    auto *destination = static_cast<double *>(impl->storage.data());
    for (std::int64_t i = 0; i < impl->numel; ++i) {
      destination[static_cast<std::size_t>(i)] = generator.normal_double();
    }
  }
  return internal::TensorAccess::make(std::move(impl));
}

Tensor randn(const Shape &shape, TensorOptions options) {
  return randn(shape, options.dtype, options.device);
}

Tensor from_blob(void *data, const Shape &sizes, DType dtype,
                 std::function<void(void *)> deleter, Device device) {
  internal::check_dtype(dtype, sizes, device, "from_blob");
  internal::check_device(device, sizes, dtype, "from_blob");
  const std::int64_t numel =
      internal::compute_numel(sizes, "from_blob", dtype, device);
  if (numel > 0 && data == nullptr) {
    internal::raise_shape("from_blob",
                          "null data pointer with non-zero numel", sizes, dtype,
                          device);
  }
  const std::size_t element_size = itemsize(dtype);
  if (static_cast<std::uint64_t>(numel) >
      std::numeric_limits<std::size_t>::max() / element_size) {
    internal::raise_shape("from_blob", "tensor byte size overflows size_t",
                          sizes, dtype, device);
  }
  const std::size_t bytes = static_cast<std::size_t>(numel) * element_size;
  Storage storage =
      Storage::from_blob(data, bytes, dtype, std::move(deleter));
  Shape strides = internal::compute_contiguous_strides(sizes, "from_blob",
                                                       dtype, device);
  auto impl = internal::make_impl(std::move(storage), dtype, device, sizes,
                                  std::move(strides), 0, "from_blob");
  return internal::TensorAccess::make(std::move(impl));
}

Tensor from_vector(const std::vector<float> &values, const Shape &sizes,
                   DType dtype, Device device) {
  return from_vector_common(values, sizes, dtype, device);
}

Tensor from_vector(const std::vector<double> &values, const Shape &sizes,
                   DType dtype, Device device) {
  return from_vector_common(values, sizes, dtype, device);
}

Tensor from_vector(const std::vector<std::int64_t> &values, const Shape &sizes,
                   DType dtype, Device device) {
  return from_vector_common(values, sizes, dtype, device);
}

Tensor from_vector(const std::vector<std::int32_t> &values, const Shape &sizes,
                   DType dtype, Device device) {
  return from_vector_common(values, sizes, dtype, device);
}

Tensor from_vector(const std::vector<bool> &values, const Shape &sizes,
                   DType dtype, Device device) {
  return from_vector_common(values, sizes, dtype, device);
}

Tensor eye(std::int64_t n, DType dtype, Device device) {
  return eye(n, n, dtype, device);
}

Tensor eye(std::int64_t n, std::int64_t m, DType dtype, Device device) {
  const Shape shape{n, m};
  if (n < 0 || m < 0) {
    internal::raise_shape("eye", "eye dimensions must be non-negative", shape,
                          dtype, device);
  }
  internal::check_dtype(dtype, shape, device, "eye");
  internal::check_device(device, shape, dtype, "eye");
  auto impl = internal::make_owned_impl(shape, dtype, device, "eye");
  internal::fill_scalar_impl(*impl, Scalar{std::int64_t{0}});
  const std::int64_t diagonal = std::min(n, m);
  for (std::int64_t i = 0; i < diagonal; ++i) {
    const std::int64_t offset = internal::checked_add(
        internal::checked_mul(i, m, "eye", shape, dtype, device), i, "eye",
        shape, dtype, device);
    internal::store_scalar_at(*impl, offset, Scalar{std::int64_t{1}});
  }
  return internal::TensorAccess::make(std::move(impl));
}

Tensor eye(std::int64_t n, TensorOptions options) {
  return eye(n, options.dtype, options.device);
}

Tensor eye(std::int64_t n, std::int64_t m, TensorOptions options) {
  return eye(n, m, options.dtype, options.device);
}

} // namespace ytl
