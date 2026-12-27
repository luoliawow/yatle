#include "ytl/ops/activations.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

#include "internal/ops_utils.hpp"
#include "internal/tensor_impl.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl::ops {

namespace {

DType float_output_dtype(DType input) {
  return input == DType::F64 ? DType::F64 : DType::F32;
}

template <typename OpFn>
Tensor activation_float(const Tensor &tensor, const char *op,
                        OpFn transform) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, op);
  internal::require_cpu(impl, op);
  const DType out_dtype = float_output_dtype(impl.dtype);
  auto out =
      internal::make_owned_impl(impl.sizes, out_dtype, impl.device, op);
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  visit_dtype(out_dtype, [&](auto zero) {
    using T = decltype(zero);
    std::int64_t out_index = 0;
    internal::for_each_logical_index(
        impl, [&](const Shape &, std::int64_t offset) {
          const T value = internal::load_as<T>(impl, offset);
          internal::store_at<T>(*out, out_index++, transform(value));
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

template <typename T> T sigmoid_value(T value) {
  if (std::isnan(value)) {
    return value;
  }
  if (value >= T{0}) {
    return T{1} / (T{1} + std::exp(-value));
  }
  const T exponential = std::exp(value);
  return exponential / (T{1} + exponential);
}

} // namespace

Tensor relu(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "relu");
  internal::require_cpu(impl, "relu");
  if (impl.dtype == DType::Bool) {
    internal::raise_dtype("relu", "Boolean inputs are not supported for relu",
                          impl.sizes, impl.dtype, impl.device);
  }
  auto out = internal::make_owned_impl(impl.sizes, impl.dtype, impl.device,
                                       "relu");
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  visit_dtype(impl.dtype, [&](auto zero) {
    using T = decltype(zero);
    std::int64_t out_index = 0;
    internal::for_each_logical_index(
        impl, [&](const Shape &, std::int64_t offset) {
          const T value = internal::load_as<T>(impl, offset);
          T result = value;
          if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(value)) {
              result = value;
            } else {
              result = value > T{0} ? value : T{0};
            }
          } else {
            result = value > T{0} ? value : T{0};
          }
          internal::store_at<T>(*out, out_index++, result);
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

Tensor sigmoid(const Tensor &tensor) {
  return activation_float(
      tensor, "sigmoid", [](auto value) { return sigmoid_value(value); });
}

Tensor tanh(const Tensor &tensor) {
  return activation_float(
      tensor, "tanh", [](auto value) { return std::tanh(value); });
}

} // namespace ytl::ops
