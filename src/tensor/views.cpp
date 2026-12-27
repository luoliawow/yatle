#include "internal/tensor_impl.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl {

namespace {

Tensor make_view(const internal::TensorImpl &impl, Shape sizes, Shape strides,
                 std::int64_t storage_offset, const char *op) {
  auto new_impl = internal::make_impl(impl.storage, impl.dtype, impl.device,
                                      std::move(sizes), std::move(strides),
                                      storage_offset, op);
  return internal::TensorAccess::make(std::move(new_impl));
}

} // namespace

Tensor Tensor::view(const Shape &shape) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const Shape resolved = internal::resolve_shape(
      shape, impl.numel, "Tensor::view", impl.dtype, impl.device);
  auto new_strides =
      internal::compute_view_strides(impl, resolved, "Tensor::view");
  if (!new_strides) {
    internal::raise_shape(
        "Tensor::view",
        "view size is not compatible with input tensor's size and stride",
        shape, impl.dtype, impl.device);
  }
  return make_view(impl, resolved, std::move(*new_strides),
                   impl.storage_offset, "Tensor::view");
}

Tensor Tensor::reshape(const Shape &shape) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const Shape resolved = internal::resolve_shape(
      shape, impl.numel, "Tensor::reshape", impl.dtype, impl.device);
  if (auto new_strides =
          internal::compute_view_strides(impl, resolved, "Tensor::reshape")) {
    return make_view(impl, resolved, std::move(*new_strides),
                     impl.storage_offset, "Tensor::reshape");
  }
  auto contiguous_impl = internal::copy_tensor_contiguous(
      impl, impl.dtype, "Tensor::reshape");
  auto new_strides = internal::compute_view_strides(
      *contiguous_impl, resolved, "Tensor::reshape");
  if (!new_strides) {
    internal::raise_shape("Tensor::reshape", "reshape failed after copy",
                          shape, impl.dtype, impl.device);
  }
  return make_view(*contiguous_impl, resolved, std::move(*new_strides), 0,
                   "Tensor::reshape");
}

Tensor Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::int64_t first =
      internal::normalize_dim(impl, dim0, "Tensor::transpose");
  const std::int64_t second =
      internal::normalize_dim(impl, dim1, "Tensor::transpose");
  Shape new_sizes = impl.sizes;
  Shape new_strides = impl.strides;
  std::swap(new_sizes[static_cast<std::size_t>(first)],
            new_sizes[static_cast<std::size_t>(second)]);
  std::swap(new_strides[static_cast<std::size_t>(first)],
            new_strides[static_cast<std::size_t>(second)]);
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::transpose");
}

Tensor Tensor::permute(const Shape &dims) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::size_t rank = impl.sizes.size();
  if (dims.size() != rank) {
    internal::raise_shape(
        "Tensor::permute",
        "permute dims length must equal tensor rank (got " +
            std::to_string(dims.size()) + ", expected " + std::to_string(rank) +
            ")",
        impl.sizes, impl.dtype, impl.device);
  }
  Shape new_sizes(rank, 0);
  Shape new_strides(rank, 0);
  std::vector<bool> seen(rank, false);
  for (std::size_t i = 0; i < rank; ++i) {
    const std::int64_t normalized =
        internal::normalize_dim(impl, dims[i], "Tensor::permute");
    const auto source = static_cast<std::size_t>(normalized);
    if (seen[source]) {
      internal::raise_index("Tensor::permute",
                            "duplicate dimension in permute", dims, impl.dtype,
                            impl.device);
    }
    seen[source] = true;
    new_sizes[i] = impl.sizes[source];
    new_strides[i] = impl.strides[source];
  }
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::permute");
}

Tensor Tensor::squeeze() const {
  const auto &impl = internal::TensorAccess::get(*this);
  Shape new_sizes;
  Shape new_strides;
  new_sizes.reserve(impl.sizes.size());
  new_strides.reserve(impl.strides.size());
  for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
    if (impl.sizes[i] != 1) {
      new_sizes.push_back(impl.sizes[i]);
      new_strides.push_back(impl.strides[i]);
    }
  }
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::squeeze");
}

Tensor Tensor::squeeze(std::int64_t dim) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::int64_t normalized =
      internal::normalize_dim(impl, dim, "Tensor::squeeze");
  const auto index = static_cast<std::size_t>(normalized);
  if (impl.sizes[index] != 1) {
    return make_view(impl, impl.sizes, impl.strides, impl.storage_offset,
                     "Tensor::squeeze");
  }
  Shape new_sizes = impl.sizes;
  Shape new_strides = impl.strides;
  new_sizes.erase(new_sizes.begin() + static_cast<std::ptrdiff_t>(index));
  new_strides.erase(new_strides.begin() +
                    static_cast<std::ptrdiff_t>(index));
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::squeeze");
}

Tensor Tensor::unsqueeze(std::int64_t dim) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const auto rank = static_cast<std::int64_t>(impl.sizes.size());
  std::int64_t normalized = dim;
  if (normalized < 0) {
    normalized += rank + 1;
  }
  if (normalized < 0 || normalized > rank) {
    internal::raise_index("Tensor::unsqueeze",
                          "unsqueeze dimension out of range", impl.sizes,
                          impl.dtype, impl.device);
  }
  std::int64_t inserted_stride = 1;
  if (normalized < rank) {
    const auto source = static_cast<std::size_t>(normalized);
    inserted_stride =
        impl.numel == 0
            ? internal::saturating_mul(impl.sizes[source],
                                       impl.strides[source])
            : internal::checked_mul(impl.sizes[source],
                                    impl.strides[source], "Tensor::unsqueeze",
                                    impl.sizes, impl.dtype, impl.device);
  }
  Shape new_sizes = impl.sizes;
  Shape new_strides = impl.strides;
  const auto position = static_cast<std::size_t>(normalized);
  new_sizes.insert(new_sizes.begin() + static_cast<std::ptrdiff_t>(position),
                   1);
  new_strides.insert(
      new_strides.begin() + static_cast<std::ptrdiff_t>(position),
      inserted_stride);
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::unsqueeze");
}

Tensor Tensor::expand(const Shape &shape) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::size_t old_rank = impl.sizes.size();
  const std::size_t new_rank = shape.size();
  if (new_rank < old_rank) {
    internal::raise_shape("Tensor::expand",
                          "cannot expand tensor to fewer dimensions", shape,
                          impl.dtype, impl.device);
  }
  Shape new_sizes(new_rank, 0);
  Shape new_strides(new_rank, 0);
  for (std::size_t i = 0; i < new_rank; ++i) {
    const bool has_old = i >= new_rank - old_rank;
    std::int64_t target = shape[i];
    if (has_old) {
      const std::size_t j = i - (new_rank - old_rank);
      const std::int64_t old_size = impl.sizes[j];
      if (target == -1) {
        target = old_size;
      }
      if (target < 0) {
        internal::raise_shape("Tensor::expand", "invalid negative expand size",
                              shape, impl.dtype, impl.device);
      }
      if (target == old_size) {
        new_sizes[i] = old_size;
        new_strides[i] = impl.strides[j];
      } else if (old_size == 1) {
        new_sizes[i] = target;
        new_strides[i] = 0;
      } else {
        internal::raise_shape(
            "Tensor::expand",
            "expanded size must match existing size or existing size must be 1",
            shape, impl.dtype, impl.device);
      }
    } else {
      if (target < 0) {
        internal::raise_shape(
            "Tensor::expand",
            "invalid size for new leading expanded dimension", shape,
            impl.dtype, impl.device);
      }
      new_sizes[i] = target;
      new_strides[i] = 0;
    }
  }
  return make_view(impl, std::move(new_sizes), std::move(new_strides),
                   impl.storage_offset, "Tensor::expand");
}

Tensor Tensor::narrow(std::int64_t dim, std::int64_t start,
                      std::int64_t length) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::int64_t normalized =
      internal::normalize_dim(impl, dim, "Tensor::narrow");
  if (length < 0) {
    internal::raise_shape("Tensor::narrow", "length must be non-negative",
                          impl.sizes, impl.dtype, impl.device);
  }
  const auto axis = static_cast<std::size_t>(normalized);
  const std::int64_t dim_size = impl.sizes[axis];
  std::int64_t start_normalized = start;
  if (start_normalized < 0) {
    if (start_normalized < -dim_size) {
      internal::raise_index("Tensor::narrow", "start out of range", impl.sizes,
                            impl.dtype, impl.device);
    }
    start_normalized += dim_size;
  }
  if (start_normalized < 0 || start_normalized > dim_size) {
    internal::raise_index("Tensor::narrow", "start out of range", impl.sizes,
                          impl.dtype, impl.device);
  }
  if (length > dim_size - start_normalized) {
    internal::raise_index("Tensor::narrow",
                          "start + length exceeds dimension size", impl.sizes,
                          impl.dtype, impl.device);
  }
  Shape new_sizes = impl.sizes;
  new_sizes[axis] = length;
  const bool result_empty = impl.numel == 0 || length == 0;
  const std::int64_t delta =
      result_empty
          ? internal::saturating_mul(start_normalized, impl.strides[axis])
          : internal::checked_mul(start_normalized, impl.strides[axis],
                                  "Tensor::narrow", impl.sizes, impl.dtype,
                                  impl.device);
  const std::int64_t offset =
      result_empty
          ? internal::saturating_add(impl.storage_offset, delta)
          : internal::checked_add(impl.storage_offset, delta,
                                  "Tensor::narrow", impl.sizes, impl.dtype,
                                  impl.device);
  return make_view(impl, std::move(new_sizes), impl.strides, offset,
                   "Tensor::narrow");
}

Tensor Tensor::slice(std::int64_t dim, std::int64_t start, std::int64_t stop,
                     std::int64_t step) const {
  const auto &impl = internal::TensorAccess::get(*this);
  const std::int64_t normalized =
      internal::normalize_dim(impl, dim, "Tensor::slice");
  if (step <= 0) {
    internal::raise_shape(
        "Tensor::slice",
        "step must be positive (negative and zero steps are not supported)",
        impl.sizes, impl.dtype, impl.device);
  }
  const auto axis = static_cast<std::size_t>(normalized);
  const std::int64_t dim_size = impl.sizes[axis];

  const auto normalize_bound = [dim_size](std::int64_t value) {
    std::int64_t result = value;
    if (result < 0) {
      if (result < -dim_size) {
        return std::int64_t{0};
      }
      result += dim_size;
    }
    if (result < 0) {
      return std::int64_t{0};
    }
    if (result > dim_size) {
      return dim_size;
    }
    return result;
  };

  const std::int64_t begin = normalize_bound(start);
  const std::int64_t end = normalize_bound(stop);
  std::int64_t count = 0;
  if (end > begin) {
    const std::int64_t difference = end - begin;
    count = (difference - 1) / step + 1;
  }

  Shape new_sizes = impl.sizes;
  new_sizes[axis] = count;
  Shape new_strides = impl.strides;
  new_strides[axis] =
      count <= 1
          ? internal::saturating_mul(impl.strides[axis], step)
          : internal::checked_mul(impl.strides[axis], step, "Tensor::slice",
                                  impl.sizes, impl.dtype, impl.device);
  const bool result_empty = impl.numel == 0 || count == 0;
  const std::int64_t delta =
      result_empty ? internal::saturating_mul(begin, impl.strides[axis])
                   : internal::checked_mul(begin, impl.strides[axis],
                                           "Tensor::slice", impl.sizes,
                                           impl.dtype, impl.device);
  const std::int64_t offset =
      result_empty
          ? internal::saturating_add(impl.storage_offset, delta)
          : internal::checked_add(impl.storage_offset, delta, "Tensor::slice",
                                  impl.sizes, impl.dtype, impl.device);
  return make_view(impl, std::move(new_sizes), std::move(new_strides), offset,
                   "Tensor::slice");
}

Tensor Tensor::contiguous() const {
  const auto &impl = internal::TensorAccess::get(*this);
  if (internal::compute_is_contiguous(impl)) {
    return *this;
  }
  auto new_impl = internal::copy_tensor_contiguous(
      impl, impl.dtype, "Tensor::contiguous");
  return internal::TensorAccess::make(std::move(new_impl));
}

} // namespace ytl
