#include "ytl/ops/reduce.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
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

enum class ReduceKind { Sum, Mean, Max, Min, Argmax };

const char *op_name(ReduceKind kind) {
  switch (kind) {
  case ReduceKind::Sum:
    return "sum";
  case ReduceKind::Mean:
    return "mean";
  case ReduceKind::Max:
    return "max";
  case ReduceKind::Min:
    return "min";
  case ReduceKind::Argmax:
    return "argmax";
  }
  return "reduce";
}

DType reduce_output_dtype(ReduceKind kind, DType input, const Shape &shape,
                          Device device) {
  const char *name = op_name(kind);
  if (!is_valid(input)) {
    throw DTypeError(name, "invalid dtype operand", internal::shape_text(shape),
                     std::to_string(static_cast<unsigned>(input)),
                     internal::device_text(device));
  }
  if (kind == ReduceKind::Argmax) {
    if (input == DType::Bool) {
      internal::raise_dtype(name, "argmax does not support Bool input", shape,
                            input, device);
    }
    return DType::I64;
  }
  if (kind == ReduceKind::Mean) {
    if (!is_floating(input)) {
      internal::raise_dtype(
          name,
          "mean requires a floating point input dtype", shape, input, device);
    }
    return input;
  }
  if (kind == ReduceKind::Sum) {
    if (is_integral(input) || is_bool(input)) {
      return DType::I64;
    }
    return input;
  }
  return input;
}

std::vector<bool> resolve_reduce_dims(const internal::TensorImpl &impl,
                                      const Shape &requested,
                                      ReduceKind kind) {
  const char *name = op_name(kind);
  const std::size_t ndim = impl.sizes.size();
  std::vector<bool> reduced(ndim, false);
  if (ndim == 0) {
    bool seen_single_dim = false;
    for (const std::int64_t dim : requested) {
      if (dim != 0 && dim != -1) {
        internal::raise_index(name,
                              "dimension out of range for 0-D tensor",
                              impl.sizes, impl.dtype, impl.device);
      }
      if (seen_single_dim) {
        internal::raise_index(
            name,
            "dimension " + std::to_string(dim == -1 ? 0 : dim) +
                " appears multiple times in the list of dims",
            impl.sizes, impl.dtype, impl.device);
      }
      seen_single_dim = true;
    }
    return reduced;
  }
  for (const std::int64_t raw_dim : requested) {
    const std::int64_t dim = internal::normalize_dim(impl, raw_dim, name);
    const auto index = static_cast<std::size_t>(dim);
    if (reduced[index]) {
      internal::raise_index(
          name,
          "dimension " + std::to_string(dim) +
              " appears multiple times in the list of dims",
          impl.sizes, impl.dtype, impl.device);
    }
    reduced[index] = true;
  }
  return reduced;
}

Shape make_out_shape(const Shape &input, const std::vector<bool> &reduced,
                     bool keepdim) {
  Shape out;
  for (std::size_t dim = 0; dim < input.size(); ++dim) {
    if (reduced[dim]) {
      if (keepdim) {
        out.push_back(1);
      }
    } else {
      out.push_back(input[dim]);
    }
  }
  return out;
}

std::vector<std::int64_t> input_to_output_strides(
    const Shape &input, const std::vector<bool> &reduced,
    const Shape &out_strides) {
  std::vector<std::int64_t> mapping(input.size(), 0);
  std::size_t out_dim = 0;
  for (std::size_t dim = 0; dim < input.size(); ++dim) {
    if (reduced[dim]) {
      mapping[dim] = 0;
    } else {
      mapping[dim] = out_strides[out_dim++];
    }
  }
  return mapping;
}

std::int64_t output_index_for(const Shape &index,
                              const std::vector<std::int64_t> &mapping) {
  std::int64_t result = 0;
  for (std::size_t dim = 0; dim < index.size(); ++dim) {
    result += index[dim] * mapping[dim];
  }
  return result;
}

template <typename T>
void add_wrapped(T &destination, T value) {
  if constexpr (std::is_same_v<T, bool>) {
    destination = destination || value;
  } else if constexpr (std::is_integral_v<T>) {
    using U = std::make_unsigned_t<T>;
    destination = std::bit_cast<T>(
        static_cast<U>(static_cast<U>(destination) + static_cast<U>(value)));
  } else {
    destination += value;
  }
}

Tensor compute_sum_or_mean(const internal::TensorImpl &impl, ReduceKind kind,
                           const Shape &out_sizes,
                           const std::vector<bool> &reduced, DType out_dtype) {
  const char *name = op_name(kind);
  auto out =
      internal::make_owned_impl(out_sizes, out_dtype, impl.device, name);
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  const auto mapping =
      input_to_output_strides(impl.sizes, reduced, out->strides);
  std::int64_t reduced_count = 1;
  for (std::size_t dim = 0; dim < impl.sizes.size(); ++dim) {
    if (reduced[dim]) {
      reduced_count *= impl.sizes[dim];
    }
  }
  return visit_dtype(out_dtype, [&](auto zero) -> Tensor {
    using T = decltype(zero);
    auto *data = static_cast<T *>(out->storage.data());
    const std::int64_t out_numel = out->numel;
    for (std::int64_t i = 0; i < out_numel; ++i) {
      data[i] = T{0};
    }
    if (impl.numel > 0) {
      internal::for_each_logical_index(
          impl, [&](const Shape &index, std::int64_t offset) {
            const std::int64_t out_index = output_index_for(index, mapping);
            const T value = internal::load_as<T>(impl, offset);
            add_wrapped<T>(data[out_index], value);
          });
    }
    if constexpr (std::is_floating_point_v<T>) {
      if (kind == ReduceKind::Mean) {
        if (reduced_count == 0) {
          for (std::int64_t i = 0; i < out_numel; ++i) {
            data[i] = T{0} / T{0};
          }
        } else {
          const T denominator = static_cast<T>(reduced_count);
          for (std::int64_t i = 0; i < out_numel; ++i) {
            data[i] /= denominator;
          }
        }
      }
    }
    return internal::TensorAccess::make(std::move(out));
  });
}

template <typename T>
bool better_value(T candidate, T best, bool want_max) {
  if constexpr (std::is_floating_point_v<T>) {
    if (std::isnan(candidate)) {
      return !std::isnan(best);
    }
    if (std::isnan(best)) {
      return false;
    }
  }
  return want_max ? candidate > best : candidate < best;
}

Tensor compute_max_min(const internal::TensorImpl &impl, ReduceKind kind,
                       const Shape &out_sizes,
                       const std::vector<bool> &reduced, bool all_dims) {
  const char *name = op_name(kind);
  const bool want_max = kind == ReduceKind::Max;
  auto out =
      internal::make_owned_impl(out_sizes, impl.dtype, impl.device, name);
  bool has_zero_reduced_axis = false;
  for (std::size_t dim = 0; dim < impl.sizes.size(); ++dim) {
    if (reduced[dim] && impl.sizes[dim] == 0) {
      has_zero_reduced_axis = true;
    }
  }
  if (impl.numel == 0 && all_dims) {
    internal::raise_shape(name,
                          "cannot reduce an empty tensor without a "
                          "reduced dimension",
                          impl.sizes, impl.dtype, impl.device);
  }
  if (has_zero_reduced_axis) {
    internal::raise_index(name,
                          "reduced dimension has zero size", impl.sizes,
                          impl.dtype, impl.device);
  }
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  const auto mapping =
      input_to_output_strides(impl.sizes, reduced, out->strides);
  return visit_dtype(impl.dtype, [&](auto zero) -> Tensor {
    using T = decltype(zero);
    auto *data = static_cast<T *>(out->storage.data());
    std::vector<bool> seen(static_cast<std::size_t>(out->numel), false);
    internal::for_each_logical_index(
        impl, [&](const Shape &index, std::int64_t offset) {
          const std::int64_t out_index = output_index_for(index, mapping);
          const T value = internal::load_as<T>(impl, offset);
          const auto slot = static_cast<std::size_t>(out_index);
          if (!seen[slot]) {
            data[out_index] = value;
            seen[slot] = true;
          } else if (better_value<T>(value, data[out_index], want_max)) {
            data[out_index] = value;
          }
        });
    return internal::TensorAccess::make(std::move(out));
  });
}

Tensor compute_argmax(const internal::TensorImpl &impl, const Shape &out_sizes,
                      const std::vector<bool> &reduced, bool all_dims,
                      std::int64_t single_dim) {
  auto out = internal::make_owned_impl(out_sizes, DType::I64, impl.device,
                                       "argmax");
  bool has_zero_reduced_axis = false;
  for (std::size_t dim = 0; dim < impl.sizes.size(); ++dim) {
    if (reduced[dim] && impl.sizes[dim] == 0) {
      has_zero_reduced_axis = true;
    }
  }
  if (impl.numel == 0 && all_dims) {
    internal::raise_shape(
        "argmax",
        "argmax(): Expected reduction dim to be specified for empty input",
        impl.sizes, impl.dtype, impl.device);
  }
  if (has_zero_reduced_axis) {
    internal::raise_index("argmax",
                          "argmax(): Expected reduction dim to have non-zero "
                          "size",
                          impl.sizes, impl.dtype, impl.device);
  }
  if (out->numel == 0) {
    return internal::TensorAccess::make(std::move(out));
  }
  const auto mapping =
      input_to_output_strides(impl.sizes, reduced, out->strides);
  return visit_dtype(impl.dtype, [&](auto zero) -> Tensor {
    using T = decltype(zero);
    auto *data = static_cast<std::int64_t *>(out->storage.data());
    std::vector<T> best_values(static_cast<std::size_t>(out->numel), T{0});
    std::vector<bool> seen(static_cast<std::size_t>(out->numel), false);
    std::int64_t logical_flat = 0;
    internal::for_each_logical_index(
        impl, [&](const Shape &index, std::int64_t offset) {
          const T value = internal::load_as<T>(impl, offset);
          const std::int64_t out_index =
              all_dims ? 0 : output_index_for(index, mapping);
          const std::int64_t candidate_index =
              all_dims ? logical_flat
                       : (impl.sizes.empty()
                              ? 0
                              : index[static_cast<std::size_t>(single_dim)]);
          const auto slot = static_cast<std::size_t>(out_index);
          if (!seen[slot] ||
              better_value<T>(value, best_values[slot], true)) {
            best_values[slot] = value;
            data[out_index] = candidate_index;
            seen[slot] = true;
          }
          ++logical_flat;
        });
    return internal::TensorAccess::make(std::move(out));
  });
}

} // namespace

Tensor sum(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "sum");
  internal::require_cpu(impl, "sum");
  const DType out_dtype =
      reduce_output_dtype(ReduceKind::Sum, impl.dtype, impl.sizes, impl.device);
  std::vector<bool> reduced(impl.sizes.size(), true);
  return compute_sum_or_mean(impl, ReduceKind::Sum, {}, reduced, out_dtype);
}

Tensor sum(const Tensor &tensor, std::int64_t dim, bool keepdim) {
  return sum(tensor, Shape{dim}, keepdim);
}

Tensor sum(const Tensor &tensor, const Shape &dims, bool keepdim) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "sum");
  internal::require_cpu(impl, "sum");
  const DType out_dtype =
      reduce_output_dtype(ReduceKind::Sum, impl.dtype, impl.sizes, impl.device);
  const Shape requested =
      dims.empty() ? [&]() {
        Shape all;
        for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
          all.push_back(static_cast<std::int64_t>(i));
        }
        return all;
      }()
                   : dims;
  const std::vector<bool> reduced =
      resolve_reduce_dims(impl, requested, ReduceKind::Sum);
  const Shape out_sizes =
      impl.sizes.empty()
          ? Shape{}
          : make_out_shape(impl.sizes, reduced, keepdim);
  return compute_sum_or_mean(impl, ReduceKind::Sum, out_sizes, reduced,
                             out_dtype);
}

Tensor mean(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "mean");
  internal::require_cpu(impl, "mean");
  const DType out_dtype = reduce_output_dtype(ReduceKind::Mean, impl.dtype,
                                              impl.sizes, impl.device);
  std::vector<bool> reduced(impl.sizes.size(), true);
  return compute_sum_or_mean(impl, ReduceKind::Mean, {}, reduced, out_dtype);
}

Tensor mean(const Tensor &tensor, std::int64_t dim, bool keepdim) {
  return mean(tensor, Shape{dim}, keepdim);
}

Tensor mean(const Tensor &tensor, const Shape &dims, bool keepdim) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "mean");
  internal::require_cpu(impl, "mean");
  const DType out_dtype = reduce_output_dtype(ReduceKind::Mean, impl.dtype,
                                              impl.sizes, impl.device);
  const Shape requested =
      dims.empty() ? [&]() {
        Shape all;
        for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
          all.push_back(static_cast<std::int64_t>(i));
        }
        return all;
      }()
                   : dims;
  const std::vector<bool> reduced =
      resolve_reduce_dims(impl, requested, ReduceKind::Mean);
  const Shape out_sizes =
      impl.sizes.empty()
          ? Shape{}
          : make_out_shape(impl.sizes, reduced, keepdim);
  return compute_sum_or_mean(impl, ReduceKind::Mean, out_sizes, reduced,
                             out_dtype);
}

Tensor max(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "max");
  internal::require_cpu(impl, "max");
  reduce_output_dtype(ReduceKind::Max, impl.dtype, impl.sizes, impl.device);
  std::vector<bool> reduced(impl.sizes.size(), true);
  return compute_max_min(impl, ReduceKind::Max, {}, reduced, true);
}

Tensor max(const Tensor &tensor, std::int64_t dim, bool keepdim) {
  return max(tensor, Shape{dim}, keepdim);
}

Tensor max(const Tensor &tensor, const Shape &dims, bool keepdim) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "max");
  internal::require_cpu(impl, "max");
  reduce_output_dtype(ReduceKind::Max, impl.dtype, impl.sizes, impl.device);
  const bool all_dims = dims.empty();
  const Shape requested =
      dims.empty() ? [&]() {
        Shape all;
        for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
          all.push_back(static_cast<std::int64_t>(i));
        }
        return all;
      }()
                   : dims;
  const std::vector<bool> reduced =
      resolve_reduce_dims(impl, requested, ReduceKind::Max);
  const Shape out_sizes =
      impl.sizes.empty()
          ? Shape{}
          : make_out_shape(impl.sizes, reduced, keepdim);
  return compute_max_min(impl, ReduceKind::Max, out_sizes, reduced, all_dims);
}

Tensor min(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "min");
  internal::require_cpu(impl, "min");
  reduce_output_dtype(ReduceKind::Min, impl.dtype, impl.sizes, impl.device);
  std::vector<bool> reduced(impl.sizes.size(), true);
  return compute_max_min(impl, ReduceKind::Min, {}, reduced, true);
}

Tensor min(const Tensor &tensor, std::int64_t dim, bool keepdim) {
  return min(tensor, Shape{dim}, keepdim);
}

Tensor min(const Tensor &tensor, const Shape &dims, bool keepdim) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "min");
  internal::require_cpu(impl, "min");
  reduce_output_dtype(ReduceKind::Min, impl.dtype, impl.sizes, impl.device);
  const bool all_dims = dims.empty();
  const Shape requested =
      dims.empty() ? [&]() {
        Shape all;
        for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
          all.push_back(static_cast<std::int64_t>(i));
        }
        return all;
      }()
                   : dims;
  const std::vector<bool> reduced =
      resolve_reduce_dims(impl, requested, ReduceKind::Min);
  const Shape out_sizes =
      impl.sizes.empty()
          ? Shape{}
          : make_out_shape(impl.sizes, reduced, keepdim);
  return compute_max_min(impl, ReduceKind::Min, out_sizes, reduced, all_dims);
}

Tensor argmax(const Tensor &tensor) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "argmax");
  internal::require_cpu(impl, "argmax");
  reduce_output_dtype(ReduceKind::Argmax, impl.dtype, impl.sizes, impl.device);
  std::vector<bool> reduced(impl.sizes.size(), true);
  return compute_argmax(impl, {}, reduced, true, -1);
}

Tensor argmax(const Tensor &tensor, std::int64_t dim, bool keepdim) {
  const auto &impl = internal::TensorAccess::get(tensor);
  internal::require_valid_dtype(impl, "argmax");
  internal::require_cpu(impl, "argmax");
  reduce_output_dtype(ReduceKind::Argmax, impl.dtype, impl.sizes, impl.device);
  std::int64_t normalized = dim;
  if (!impl.sizes.empty()) {
    normalized = internal::normalize_dim(impl, dim, "argmax");
  } else if (dim != 0 && dim != -1) {
    internal::raise_index("argmax", "dimension out of range for 0-D tensor",
                          impl.sizes, impl.dtype, impl.device);
  }
  const Shape requested =
      impl.sizes.empty() ? Shape{} : Shape{normalized};
  const std::vector<bool> reduced =
      resolve_reduce_dims(impl, requested, ReduceKind::Argmax);
  const Shape out_sizes =
      impl.sizes.empty()
          ? Shape{}
          : make_out_shape(impl.sizes, reduced, keepdim);
  return compute_argmax(impl, out_sizes, reduced, false, normalized);
}

} // namespace ytl::ops
