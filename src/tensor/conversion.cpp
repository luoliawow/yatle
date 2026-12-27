#include "internal/tensor_impl.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

namespace ytl {

Tensor Tensor::to(DType target_dtype) const {
  const auto &impl = internal::TensorAccess::get(*this);
  internal::check_dtype(target_dtype, impl.sizes, impl.device, "Tensor::to");
  internal::check_device(impl.device, impl.sizes, target_dtype, "Tensor::to");
  if (target_dtype == impl.dtype) {
    return *this;
  }
  auto new_impl =
      internal::copy_tensor_like(impl, target_dtype, "Tensor::to");
  return internal::TensorAccess::make(std::move(new_impl));
}

Tensor Tensor::to(Device target_device) const {
  const auto &impl = internal::TensorAccess::get(*this);
  internal::check_device(target_device, impl.sizes, impl.dtype, "Tensor::to");
  (void)impl;
  return *this;
}

Tensor Tensor::to(DType target_dtype, Device target_device) const {
  const auto &impl = internal::TensorAccess::get(*this);
  internal::check_dtype(target_dtype, impl.sizes, target_device, "Tensor::to");
  internal::check_device(target_device, impl.sizes, target_dtype, "Tensor::to");
  return to(target_dtype);
}

Scalar Tensor::item() const {
  const auto &impl = internal::TensorAccess::get(*this);
  if (impl.numel != 1) {
    internal::raise_shape(
        "Tensor::item",
        "item() requires a tensor with exactly one element (numel=" +
            std::to_string(impl.numel) + ")",
        impl.sizes, impl.dtype, impl.device);
  }
  return internal::load_scalar_at(impl, impl.storage_offset);
}

Tensor Tensor::clone() const {
  const auto &impl = internal::TensorAccess::get(*this);
  auto new_impl = internal::copy_tensor_like(impl, impl.dtype, "Tensor::clone");
  return internal::TensorAccess::make(std::move(new_impl));
}

Tensor &Tensor::copy_(const Tensor &src) {
  auto &dst = internal::TensorAccess::get(*this);
  const auto &source = internal::TensorAccess::get(src);

  if (&src == this ||
      internal::TensorAccess::ptr(src).get() ==
          internal::TensorAccess::ptr(*this).get()) {
    return *this;
  }

  const std::size_t dst_rank = dst.sizes.size();
  const std::size_t src_rank = source.sizes.size();
  if (src_rank > dst_rank) {
    internal::raise_shape(
        "Tensor::copy_",
        "source rank is larger than destination rank and cannot be broadcast",
        dst.sizes, dst.dtype, dst.device);
  }
  const std::size_t offset_dims = dst_rank - src_rank;
  for (std::size_t d = 0; d < dst_rank; ++d) {
    if (d < offset_dims) {
      continue;
    }
    const auto sd = d - offset_dims;
    const std::int64_t src_size = source.sizes[sd];
    const std::int64_t dst_size = dst.sizes[d];
    if (src_size != dst_size && src_size != 1) {
      internal::raise_shape(
          "Tensor::copy_",
          "source shape is not broadcastable to destination shape", dst.sizes,
          dst.dtype, dst.device);
    }
  }
  if (dst.numel == 0) {
    return *this;
  }
  if (source.numel == 0) {
    internal::raise_shape(
        "Tensor::copy_",
        "cannot broadcast an empty source to a non-empty destination",
        dst.sizes, dst.dtype, dst.device);
  }

  const internal::TensorImpl *source_ptr = &source;
  std::shared_ptr<internal::TensorImpl> temporary;
  if (dst.storage.data() != nullptr &&
      source.storage.data() == dst.storage.data()) {
    // Safe temporary strategy for overlapping views of the same storage
    // (including transposed/negatively-offset slices).
    temporary = internal::copy_tensor_contiguous(source, source.dtype,
                                                 "Tensor::copy_");
    source_ptr = temporary.get();
  }

  const internal::TensorImpl &src_impl = *source_ptr;
  const std::size_t aligned_offset = dst_rank - src_impl.sizes.size();
  internal::for_each_logical_index(
      dst, [&](const Shape &index, std::int64_t dst_index) {
        std::int64_t src_index = src_impl.storage_offset;
        for (std::size_t d = aligned_offset; d < dst_rank; ++d) {
          const auto sd = d - aligned_offset;
          if (src_impl.sizes[sd] != 1) {
            src_index += index[d] * src_impl.strides[sd];
          }
        }
        internal::convert_element_at(src_impl, src_index, dst, dst_index);
      });
  return *this;
}

Tensor &Tensor::fill_scalar_(const Scalar &value) {
  auto &impl = internal::TensorAccess::get(*this);
  internal::fill_scalar_impl(impl, value);
  return *this;
}

} // namespace ytl
