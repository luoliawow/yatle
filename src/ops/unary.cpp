#include "ytl/ops/unary.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

#include "internal/ops_utils.hpp"
#include "internal/tensor_impl.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl::ops {

namespace {

enum class ScalarKind { Bool, Int, Float };

ScalarKind scalar_kind(const Scalar &value) {
  return std::visit(
      [](const auto &item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, bool>) {
          return ScalarKind::Bool;
        } else if constexpr (std::is_integral_v<T>) {
          return ScalarKind::Int;
        } else {
          return ScalarKind::Float;
        }
      },
      value);
}

DType scalar_default_dtype(const Scalar &value) {
  switch (scalar_kind(value)) {
  case ScalarKind::Bool:
    return DType::Bool;
  case ScalarKind::Int:
    return DType::I64;
  case ScalarKind::Float:
    return DType::F32;
  }
  return DType::F32;
}

template <typename T> T scalar_as(const Scalar &value) {
  return std::visit(
      [](const auto &item) { return convert_scalar<T>(item); }, value);
}

bool scalar_is_negative_int(const Scalar &value) {
  return std::visit(
      [](const auto &item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, bool>) {
          return false;
        } else if constexpr (std::is_integral_v<T>) {
          return item < 0;
        } else {
          return false;
        }
      },
      value);
}

DType float_output_dtype(DType input) {
  return input == DType::F64 ? DType::F64 : DType::F32;
}

template <typename OpFn>
Tensor unary_same_dtype(const Tensor &tensor, const char *op,
                        OpFn transform) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, op);
  internal::require_cpu(impl, op);
  if (impl.dtype == DType::Bool) {
    internal::raise_dtype(op, "Bool input is not supported", impl.sizes,
                          impl.dtype, impl.device);
  }
  auto out =
      internal::make_owned_impl(impl.sizes, impl.dtype, impl.device, op);
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  visit_dtype(impl.dtype, [&](auto zero) {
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

template <typename OpFn>
Tensor unary_float_transform(const Tensor &tensor, const char *op,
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

template <typename T>
T integer_pow(T base, T exponent) {
  using U = std::make_unsigned_t<T>;
  if (exponent < 0) {
    if (base == static_cast<T>(1)) {
      return static_cast<T>(1);
    }
    if (base == static_cast<T>(-1)) {
      return (exponent % static_cast<T>(2)) == 0
                 ? static_cast<T>(1)
                 : static_cast<T>(-1);
    }
    return static_cast<T>(0);
  }
  U result = U{1};
  U factor = static_cast<U>(base);
  auto power = static_cast<std::uint64_t>(exponent);
  while (power != 0) {
    if ((power & 1U) != 0U) {
      result = static_cast<U>(result * factor);
    }
    factor = static_cast<U>(factor * factor);
    power >>= 1U;
  }
  return std::bit_cast<T>(result);
}

template <typename T>
T pow_value(T base, T exponent) {
  if constexpr (std::is_same_v<T, bool>) {
    return exponent ? base : true;
  } else if constexpr (std::is_integral_v<T>) {
    return integer_pow<T>(base, exponent);
  } else {
    return std::pow(base, exponent);
  }
}

Tensor pow_tensors(const Tensor &base_tensor, const Tensor &exponent_tensor) {
  const auto &base = internal::TensorAccess::get(base_tensor);
  const auto &exponent = internal::TensorAccess::get(exponent_tensor);
  internal::require_valid_dtype(base, "pow");
  internal::require_valid_dtype(exponent, "pow");
  internal::require_cpu(base, "pow");
  internal::require_cpu(exponent, "pow");
  const DType out_dtype = promote(base.dtype, exponent.dtype);
  if (out_dtype == DType::Bool) {
    internal::raise_dtype("pow", "Bool power is not supported", base.sizes,
                          base.dtype, base.device);
  }
  const Shape out_sizes =
      internal::broadcast_shapes(base, exponent, out_dtype, "pow");
  auto out =
      internal::make_owned_impl(out_sizes, out_dtype, base.device, "pow");
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  const internal::TensorImpl base_view =
      internal::broadcast_view(base, out_sizes, "pow");
  const internal::TensorImpl exponent_view =
      internal::broadcast_view(exponent, out_sizes, "pow");
  visit_dtype(out_dtype, [&](auto zero) {
    using T = decltype(zero);
    std::int64_t out_index = 0;
    internal::for_each_offset_pair(
        base_view, exponent_view,
        [&](std::int64_t base_offset, std::int64_t exponent_offset) {
          const T a = internal::load_as<T>(base, base_offset);
          const T b = internal::load_as<T>(exponent, exponent_offset);
          internal::store_at<T>(*out, out_index++, pow_value<T>(a, b));
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

DType pow_scalar_dtype(DType tensor_dtype, const Scalar &exponent) {
  const auto kind = scalar_kind(exponent);
  if (is_integral(tensor_dtype) &&
      (kind == ScalarKind::Int || kind == ScalarKind::Bool)) {
    return tensor_dtype;
  }
  return promote(tensor_dtype, scalar_default_dtype(exponent));
}

Tensor pow_scalar(const Tensor &base_tensor, const Scalar &exponent) {
  const auto &base = internal::TensorAccess::get(base_tensor);
  internal::require_valid_dtype(base, "pow");
  internal::require_cpu(base, "pow");
  const DType out_dtype = pow_scalar_dtype(base.dtype, exponent);
  if (out_dtype == DType::Bool) {
    if (base.dtype != DType::Bool ||
        scalar_kind(exponent) != ScalarKind::Bool) {
      internal::raise_dtype("pow", "Bool power is not supported", base.sizes,
                            base.dtype, base.device);
    }
    auto out =
        internal::make_owned_impl(base.sizes, out_dtype, base.device, "pow");
    if (out->numel == 0) {
      return internal::TensorAccess::make(std::move(out));
    }
    const bool e = scalar_as<bool>(exponent);
    std::int64_t out_index = 0;
    internal::for_each_logical_index(
        base, [&](const Shape &, std::int64_t offset) {
          const bool value = internal::load_as<bool>(base, offset);
          internal::store_at<bool>(*out, out_index++, e ? value : true);
        });
    return internal::TensorAccess::make(std::move(out));
  }
  if (is_integral(out_dtype) && scalar_is_negative_int(exponent)) {
    throw Error("pow", "integers to negative integer powers are not allowed",
                internal::shape_text(base.sizes),
                internal::dtype_text(base.dtype),
                internal::device_text(base.device));
  }
  if (out_dtype == DType::I32) {
    const bool out_of_range = std::visit(
        [](const auto &item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, bool>) {
            return false;
          } else if constexpr (std::is_integral_v<T>) {
            return item < static_cast<T>(std::numeric_limits<std::int32_t>::min()) ||
                   item > static_cast<T>(std::numeric_limits<std::int32_t>::max());
          } else {
            return false;
          }
        },
        exponent);
    if (out_of_range) {
      throw Error("pow",
                  "value cannot be converted to type int without overflow",
                  internal::shape_text(base.sizes),
                  internal::dtype_text(base.dtype),
                  internal::device_text(base.device));
    }
  }
  auto out =
      internal::make_owned_impl(base.sizes, out_dtype, base.device, "pow");
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  visit_dtype(out_dtype, [&](auto zero) {
    using T = decltype(zero);
    const T e = scalar_as<T>(exponent);
    std::int64_t out_index = 0;
    internal::for_each_logical_index(
        base, [&](const Shape &, std::int64_t offset) {
          const T value = internal::load_as<T>(base, offset);
          internal::store_at<T>(*out, out_index++, pow_value<T>(value, e));
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

} // namespace

Tensor neg(const Tensor &tensor) {
  return unary_same_dtype(tensor, "neg", [](auto value) {
    using T = decltype(value);
    if constexpr (std::is_same_v<T, bool>) {
      return value;
    } else if constexpr (std::is_integral_v<T>) {
      using U = std::make_unsigned_t<T>;
      return std::bit_cast<T>(static_cast<U>(U{0} - static_cast<U>(value)));
    } else {
      return -value;
    }
  });
}

Tensor abs(const Tensor &tensor) {
  return unary_same_dtype(tensor, "abs", [](auto value) {
    using T = decltype(value);
    if constexpr (std::is_same_v<T, bool>) {
      return value;
    } else if constexpr (std::is_integral_v<T>) {
      if (value < T{0}) {
        using U = std::make_unsigned_t<T>;
        return std::bit_cast<T>(static_cast<U>(U{0} - static_cast<U>(value)));
      }
      return value;
    } else {
      return std::fabs(value);
    }
  });
}

Tensor exp(const Tensor &tensor) {
  return unary_float_transform(
      tensor, "exp", [](auto value) { return std::exp(value); });
}

Tensor log(const Tensor &tensor) {
  return unary_float_transform(
      tensor, "log", [](auto value) { return std::log(value); });
}

Tensor sqrt(const Tensor &tensor) {
  return unary_float_transform(
      tensor, "sqrt", [](auto value) { return std::sqrt(value); });
}

Tensor pow(const Tensor &base, const Tensor &exponent) {
  return pow_tensors(base, exponent);
}

Tensor pow(const Tensor &base, const Scalar &exponent) {
  return pow_scalar(base, exponent);
}

} // namespace ytl::ops
