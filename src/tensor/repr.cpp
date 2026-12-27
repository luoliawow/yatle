#include "internal/tensor_impl.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ytl/tensor.hpp"

namespace ytl {

namespace {

std::string format_scalar(const Scalar &value) {
  return std::visit(
      [](auto raw) {
        using T = std::remove_cvref_t<decltype(raw)>;
        if constexpr (std::is_same_v<T, bool>) {
          return std::string{raw ? "true" : "false"};
        } else if constexpr (std::is_integral_v<T>) {
          return std::format("{}", raw);
        } else {
          return std::format("{:.6g}", raw);
        }
      },
      value);
}

void emit_nested(std::string &out, const Shape &sizes, std::size_t dim,
                 const std::vector<std::string> &values, std::size_t &position) {
  if (dim == sizes.size()) {
    out += values[position];
    ++position;
    return;
  }
  out += '[';
  const auto count = sizes[dim];
  for (std::int64_t i = 0; i < count; ++i) {
    if (i != 0) {
      out += ", ";
    }
    emit_nested(out, sizes, dim + 1, values, position);
  }
  out += ']';
}

std::string shape_repr(const Shape &sizes) {
  std::string result = "[";
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    if (i != 0) {
      result += ", ";
    }
    result += std::to_string(sizes[i]);
  }
  result += "]";
  return result;
}

} // namespace

std::string Tensor::repr() const {
  const auto &impl = internal::TensorAccess::get(*this);
  std::string out = "tensor(shape=";
  out += shape_repr(impl.sizes);
  out += ", dtype=";
  out += internal::dtype_text(impl.dtype);
  out += ", device=";
  out += internal::device_text(impl.device);
  out += ", data=";

  const std::size_t total =
      static_cast<std::size_t>(impl.numel);
  if (total == 0) {
    out += "[]";
    out += ")";
    return out;
  }

  if (total <= kReprFullLimit) {
    std::vector<std::string> values;
    values.reserve(total);
    internal::for_each_logical_index(
        impl, [&](const Shape &, std::int64_t index) {
          values.push_back(
              format_scalar(internal::load_scalar_at(impl, index)));
        });
    std::size_t position = 0;
    emit_nested(out, impl.sizes, 0, values, position);
  } else {
    constexpr std::size_t kSummaryEachSide = 4;
    std::vector<std::string> head;
    std::vector<std::string> tail;
    head.reserve(kSummaryEachSide);
    tail.reserve(kSummaryEachSide);
    std::size_t seen = 0;
    internal::for_each_logical_index(
        impl, [&](const Shape &, std::int64_t index) {
          std::string text = format_scalar(internal::load_scalar_at(impl, index));
          if (seen < kSummaryEachSide) {
            head.push_back(std::move(text));
          } else {
            if (tail.size() == kSummaryEachSide) {
              tail.erase(tail.begin());
            }
            tail.push_back(std::move(text));
          }
          ++seen;
        });
    out += '[';
    for (std::size_t i = 0; i < head.size(); ++i) {
      if (i != 0) {
        out += ", ";
      }
      out += head[i];
    }
    out += ", ..., ";
    for (std::size_t i = 0; i < tail.size(); ++i) {
      if (i != 0) {
        out += ", ";
      }
      out += tail[i];
    }
    out += ']';
  }

  out += ")";
  return out;
}

std::string repr(const Tensor &tensor) { return tensor.repr(); }

std::string to_string(const Tensor &tensor) { return tensor.repr(); }

std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
  os << tensor.repr();
  return os;
}

} // namespace ytl
