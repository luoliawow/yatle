#include "ytl/ops/elementwise.hpp"

#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include "internal/ops_utils.hpp"
#include "internal/tensor_impl.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl {

namespace {

enum class BinaryOp { Add, Sub, Mul, Div };

constexpr const char *op_name(BinaryOp op) {
  switch (op) {
  case BinaryOp::Add:
    return "add";
  case BinaryOp::Sub:
    return "sub";
  case BinaryOp::Mul:
    return "mul";
  case BinaryOp::Div:
    return "div";
  }
  return "elementwise";
}

namespace scalar_detail {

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

} // namespace scalar_detail

DType binary_result_dtype(BinaryOp op, DType lhs, DType rhs, const Shape &shape,
                          Device device) {
  const char *name = op_name(op);
  if (!is_valid(lhs) || !is_valid(rhs)) {
    throw DTypeError(
        name, "invalid dtype operand", internal::shape_text(shape),
        std::to_string(static_cast<unsigned>(lhs)) + "/" +
            std::to_string(static_cast<unsigned>(rhs)),
        internal::device_text(device));
  }
  if (op == BinaryOp::Sub && (lhs == DType::Bool || rhs == DType::Bool)) {
    internal::raise_dtype(name, "subtraction is not supported for Bool",
                          shape, lhs, device);
  }
  const DType promoted = promote(lhs, rhs);
  if (op == BinaryOp::Div && (promoted == DType::Bool ||
                              is_integral(promoted))) {
    return DType::F32;
  }
  return promoted;
}

DType scalar_result_dtype(BinaryOp op, DType tensor_dtype,
                          const Scalar &scalar, const Shape &shape,
                          Device device) {
  const char *name = op_name(op);
  const auto kind = scalar_detail::scalar_kind(scalar);
  if (op == BinaryOp::Sub &&
      (tensor_dtype == DType::Bool || kind == scalar_detail::ScalarKind::Bool)) {
    internal::raise_dtype(name, "subtraction is not supported for Bool", shape,
                          tensor_dtype, device);
  }
  const DType scalar_dtype = scalar_detail::scalar_default_dtype(scalar);
  DType promoted = DType::F32;
  if (is_integral(tensor_dtype) &&
      (kind == scalar_detail::ScalarKind::Int ||
       kind == scalar_detail::ScalarKind::Bool)) {
    // PyTorch wrapped-scalar rule: an integer scalar (or Bool scalar) with an
    // integral tensor keeps the tensor dtype (I32 + 1 -> I32).
    promoted = tensor_dtype;
  } else {
    promoted = promote(tensor_dtype, scalar_dtype);
  }
  if (op == BinaryOp::Div && (promoted == DType::Bool ||
                              is_integral(promoted))) {
    return DType::F32;
  }
  return promoted;
}

template <typename T>
T apply_binary(BinaryOp op, T lhs, T rhs) {
  if constexpr (std::is_same_v<T, bool>) {
    if (op == BinaryOp::Add) {
      return lhs || rhs;
    }
    if (op == BinaryOp::Mul) {
      return lhs && rhs;
    }
  } else if constexpr (std::is_integral_v<T>) {
    using U = std::make_unsigned_t<T>;
    const auto a = static_cast<U>(lhs);
    const auto b = static_cast<U>(rhs);
    if (op == BinaryOp::Add) {
      return std::bit_cast<T>(static_cast<U>(a + b));
    }
    if (op == BinaryOp::Sub) {
      return std::bit_cast<T>(static_cast<U>(a - b));
    }
    if (op == BinaryOp::Mul) {
      return std::bit_cast<T>(static_cast<U>(a * b));
    }
  } else {
    if (op == BinaryOp::Add) {
      return lhs + rhs;
    }
    if (op == BinaryOp::Sub) {
      return lhs - rhs;
    }
    if (op == BinaryOp::Mul) {
      return lhs * rhs;
    }
    return lhs / rhs;
  }
  return lhs;
}

Tensor evaluate_tensor_binary(BinaryOp op, const Tensor &lhs_tensor,
                              const Tensor &rhs_tensor) {
  const char *name = op_name(op);
  const auto &lhs = internal::TensorAccess::get(lhs_tensor);
  const auto &rhs = internal::TensorAccess::get(rhs_tensor);
  internal::require_valid_dtype(lhs, name);
  internal::require_valid_dtype(rhs, name);
  internal::require_cpu(lhs, name);
  internal::require_cpu(rhs, name);

  const DType out_dtype =
      binary_result_dtype(op, lhs.dtype, rhs.dtype, lhs.sizes, lhs.device);
  const Shape out_sizes = internal::broadcast_shapes(lhs, rhs, out_dtype, name);
  auto out = internal::make_owned_impl(out_sizes, out_dtype, lhs.device, name);
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }

  const internal::TensorImpl lhs_view =
      internal::broadcast_view(lhs, out_sizes, name);
  const internal::TensorImpl rhs_view =
      internal::broadcast_view(rhs, out_sizes, name);

  visit_dtype(out_dtype, [&](auto out_value) {
    using T = decltype(out_value);
    std::int64_t out_index = 0;
    internal::for_each_offset_pair(
        lhs_view, rhs_view, [&](std::int64_t lhs_offset,
                                std::int64_t rhs_offset) {
          const T a = internal::load_as<T>(lhs, lhs_offset);
          const T b = internal::load_as<T>(rhs, rhs_offset);
          internal::store_at<T>(*out, out_index++, apply_binary<T>(op, a, b));
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

Tensor evaluate_scalar_binary(BinaryOp op, const Tensor &tensor,
                              const Scalar &scalar, bool scalar_on_left) {
  const char *name = op_name(op);
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, name);
  internal::require_cpu(impl, name);

  const DType out_dtype =
      scalar_result_dtype(op, impl.dtype, scalar, impl.sizes, impl.device);
  auto out =
      internal::make_owned_impl(impl.sizes, out_dtype, impl.device, name);
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }

  visit_dtype(out_dtype, [&](auto out_value) {
    using T = decltype(out_value);
    const T s = scalar_detail::scalar_as<T>(scalar);
    std::int64_t out_index = 0;
    internal::for_each_logical_index(
        impl, [&](const Shape &, std::int64_t offset) {
          const T value = internal::load_as<T>(impl, offset);
          internal::store_at<T>(
              *out, out_index++,
              apply_binary<T>(op, scalar_on_left ? s : value,
                              scalar_on_left ? value : s));
        });
  });
  return internal::TensorAccess::make(std::move(out));
}

Tensor add_tensor(const Tensor &lhs, const Tensor &rhs) {
  return evaluate_tensor_binary(BinaryOp::Add, lhs, rhs);
}
Tensor sub_tensor(const Tensor &lhs, const Tensor &rhs) {
  return evaluate_tensor_binary(BinaryOp::Sub, lhs, rhs);
}
Tensor mul_tensor(const Tensor &lhs, const Tensor &rhs) {
  return evaluate_tensor_binary(BinaryOp::Mul, lhs, rhs);
}
Tensor div_tensor(const Tensor &lhs, const Tensor &rhs) {
  return evaluate_tensor_binary(BinaryOp::Div, lhs, rhs);
}

} // namespace

Tensor add(const Tensor &lhs, const Tensor &rhs) {
  return add_tensor(lhs, rhs);
}
Tensor add(const Tensor &lhs, const Scalar &rhs) {
  return evaluate_scalar_binary(BinaryOp::Add, lhs, rhs, false);
}
Tensor add(const Scalar &lhs, const Tensor &rhs) {
  return evaluate_scalar_binary(BinaryOp::Add, rhs, lhs, true);
}

Tensor sub(const Tensor &lhs, const Tensor &rhs) {
  return sub_tensor(lhs, rhs);
}
Tensor sub(const Tensor &lhs, const Scalar &rhs) {
  return evaluate_scalar_binary(BinaryOp::Sub, lhs, rhs, false);
}
Tensor sub(const Scalar &lhs, const Tensor &rhs) {
  return evaluate_scalar_binary(BinaryOp::Sub, rhs, lhs, true);
}

Tensor mul(const Tensor &lhs, const Tensor &rhs) {
  return mul_tensor(lhs, rhs);
}
Tensor mul(const Tensor &lhs, const Scalar &rhs) {
  return evaluate_scalar_binary(BinaryOp::Mul, lhs, rhs, false);
}
Tensor mul(const Scalar &lhs, const Tensor &rhs) {
  return evaluate_scalar_binary(BinaryOp::Mul, rhs, lhs, true);
}

Tensor div(const Tensor &lhs, const Tensor &rhs) {
  return div_tensor(lhs, rhs);
}
Tensor div(const Tensor &lhs, const Scalar &rhs) {
  return evaluate_scalar_binary(BinaryOp::Div, lhs, rhs, false);
}
Tensor div(const Scalar &lhs, const Tensor &rhs) {
  return evaluate_scalar_binary(BinaryOp::Div, rhs, lhs, true);
}

} // namespace ytl
