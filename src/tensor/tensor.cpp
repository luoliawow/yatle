#include "internal/tensor_impl.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ytl/device.hpp"
#include "ytl/tensor.hpp"

namespace ytl::internal {

std::string dtype_text(DType dtype) {
  if (is_valid(dtype)) {
    return std::string(name(dtype));
  }
  return "Unknown(" +
         std::to_string(static_cast<unsigned>(
             static_cast<unsigned char>(dtype))) +
         ")";
}

std::string device_text(Device device) {
  if (is_valid(device)) {
    return std::string(name(device));
  }
  return "Unknown(" +
         std::to_string(static_cast<unsigned>(
             static_cast<unsigned char>(device))) +
         ")";
}

std::string shape_text(const Shape &shape) {
  std::string result = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      result += ",";
    }
    result += std::to_string(shape[i]);
  }
  result += ")";
  return result;
}

[[noreturn]] void raise_shape(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device) {
  throw ShapeError(op, std::move(message), shape_text(shape), dtype_text(dtype),
                   device_text(device));
}

[[noreturn]] void raise_dtype(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device) {
  throw DTypeError(op, std::move(message), shape_text(shape),
                   dtype_text(dtype), device_text(device));
}

[[noreturn]] void raise_index(const char *op, std::string message,
                              const Shape &shape, DType dtype, Device device) {
  throw IndexError(op, std::move(message), shape_text(shape),
                   dtype_text(dtype), device_text(device));
}

[[noreturn]] void raise_device(const char *op, std::string message,
                               const Shape &shape, DType dtype,
                               Device device) {
  throw DeviceError(op, std::move(message), shape_text(shape),
                    dtype_text(dtype), device_text(device));
}

void check_dtype(DType dtype, const Shape &shape, Device device,
                 const char *op) {
  if (!is_valid(dtype)) {
    raise_dtype(op, "invalid or unsupported dtype", shape, dtype, device);
  }
}

void check_device(Device device, const Shape &shape, DType dtype,
                  const char *op) {
  if (!is_valid(device)) {
    raise_device(op, "only CPU device is supported in v1.0", shape, dtype,
                 device);
  }
}

std::int64_t checked_add(std::int64_t lhs, std::int64_t rhs, const char *op,
                         const Shape &shape, DType dtype, Device device) {
  if (lhs > 0 && rhs > std::numeric_limits<std::int64_t>::max() - lhs) {
    raise_shape(op, "integer overflow while computing shape/offset", shape,
                dtype, device);
  }
  if (lhs < 0 && rhs < std::numeric_limits<std::int64_t>::min() - lhs) {
    raise_shape(op, "integer underflow while computing shape/offset", shape,
                dtype, device);
  }
  return lhs + rhs;
}

std::int64_t checked_mul(std::int64_t lhs, std::int64_t rhs, const char *op,
                         const Shape &shape, DType dtype, Device device) {
  if (lhs == 0 || rhs == 0) {
    return 0;
  }
  if (lhs > 0) {
    if (rhs > 0 && lhs > std::numeric_limits<std::int64_t>::max() / rhs) {
      raise_shape(op, "shape product overflow", shape, dtype, device);
    }
    if (rhs < 0 && rhs < std::numeric_limits<std::int64_t>::min() / lhs) {
      raise_shape(op, "shape product underflow", shape, dtype, device);
    }
  } else {
    if (rhs > 0 && lhs < std::numeric_limits<std::int64_t>::min() / rhs) {
      raise_shape(op, "shape product underflow", shape, dtype, device);
    }
    if (rhs < 0 && lhs < std::numeric_limits<std::int64_t>::max() / rhs) {
      raise_shape(op, "shape product overflow", shape, dtype, device);
    }
  }
  return lhs * rhs;
}

std::int64_t saturating_add(std::int64_t lhs, std::int64_t rhs) noexcept {
  constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
  if (rhs > 0 && lhs > kMax - rhs) {
    return kMax;
  }
  if (rhs < 0 && lhs < std::numeric_limits<std::int64_t>::min() - rhs) {
    return std::numeric_limits<std::int64_t>::min();
  }
  return lhs + rhs;
}

std::int64_t saturating_mul(std::int64_t lhs, std::int64_t rhs) noexcept {
  if (lhs == 0 || rhs == 0) {
    return 0;
  }
  constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
  constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
  if (lhs > 0) {
    if (rhs > 0) {
      return lhs > kMax / rhs ? kMax : lhs * rhs;
    }
    return lhs > kMin / rhs ? kMin : lhs * rhs;
  }
  if (rhs > 0) {
    return lhs < kMin / rhs ? kMin : lhs * rhs;
  }
  return lhs < kMax / rhs ? kMax : lhs * rhs;
}

std::int64_t compute_numel(const Shape &sizes, const char *op, DType dtype,
                           Device device) {
  bool has_zero = false;
  for (const std::int64_t dim : sizes) {
    if (dim < 0) {
      raise_shape(op, "shape dimensions must be non-negative", sizes, dtype,
                  device);
    }
    if (dim == 0) {
      has_zero = true;
    }
  }
  if (has_zero) {
    // Any zero extent makes the element count zero; do not let unrelated
    // extreme extents (e.g. {INT64_MAX, INT64_MAX, 0}) trip overflow checks.
    return 0;
  }
  std::int64_t result = 1;
  for (const std::int64_t dim : sizes) {
    result = checked_mul(result, dim, op, sizes, dtype, device);
  }
  return result;
}

Shape compute_contiguous_strides(const Shape &sizes, const char *op,
                                 DType dtype, Device device) {
  const bool is_empty =
      std::any_of(sizes.begin(), sizes.end(),
                  [](std::int64_t size) { return size == 0; });
  Shape strides(sizes.size(), 1);
  std::int64_t stride = 1;
  for (std::size_t i = sizes.size(); i > 0; --i) {
    const std::size_t dim = i - 1;
    strides[dim] = stride;
    const std::int64_t extent =
        sizes[dim] == 0 ? std::int64_t{1} : sizes[dim];
    stride = is_empty ? saturating_mul(stride, extent)
                      : checked_mul(stride, extent, op, sizes, dtype, device);
  }
  return strides;
}

Shape resolve_shape(const Shape &requested, std::int64_t numel, const char *op,
                    DType dtype, Device device) {
  std::int64_t negative_one_index = -1;
  std::int64_t known_product = 1;
  bool has_zero_dim = false;
  for (std::size_t i = 0; i < requested.size(); ++i) {
    const std::int64_t dim = requested[i];
    if (dim < -1) {
      raise_shape(op, "invalid shape dimension (less than -1)", requested,
                  dtype, device);
    }
    if (dim == -1) {
      if (negative_one_index != -1) {
        raise_shape(op, "only one dimension can be inferred (-1)", requested,
                    dtype, device);
      }
      negative_one_index = static_cast<std::int64_t>(i);
      continue;
    }
    if (dim == 0) {
      has_zero_dim = true;
    }
  }
  if (!has_zero_dim) {
    // A zero dimension makes the element count zero regardless of other
    // extents, so extreme non-zero extents must not trigger a spurious
    // overflow error (e.g. view({0, INT64_MAX, INT64_MAX}) of an empty
    // tensor).
    for (const std::int64_t dim : requested) {
      if (dim > 0) {
        known_product =
            checked_mul(known_product, dim, op, requested, dtype, device);
      }
    }
  }

  if (negative_one_index == -1) {
    const std::int64_t total_product = has_zero_dim ? 0 : known_product;
    if (total_product != numel) {
      raise_shape(op,
                  "shape is invalid for input of size " +
                      std::to_string(numel),
                  requested, dtype, device);
    }
    return requested;
  }

  if (has_zero_dim) {
    if (numel == 0) {
      raise_shape(op,
                  "cannot infer -1 for a zero-element shape (ambiguous size)",
                  requested, dtype, device);
    }
    raise_shape(op,
                "shape is invalid for input of size " + std::to_string(numel),
                requested, dtype, device);
  }
  if (known_product == 0 || numel % known_product != 0) {
    raise_shape(op,
                "shape is invalid for input of size " + std::to_string(numel),
                requested, dtype, device);
  }
  Shape resolved = requested;
  resolved[static_cast<std::size_t>(negative_one_index)] =
      numel / known_product;
  return resolved;
}

std::int64_t normalize_dim(const TensorImpl &impl, std::int64_t dim,
                           const char *op) {
  const std::int64_t ndim = static_cast<std::int64_t>(impl.sizes.size());
  if (ndim == 0) {
    raise_index(op, "dimension out of range for 0-D tensor", impl.sizes,
                impl.dtype, impl.device);
  }
  std::int64_t normalized = dim;
  if (normalized < 0) {
    normalized += ndim;
  }
  if (normalized < 0 || normalized >= ndim) {
    raise_index(op, "dimension out of range (got " + std::to_string(dim) +
                        " for " + std::to_string(ndim) + "-D tensor)",
                impl.sizes, impl.dtype, impl.device);
  }
  return normalized;
}

void validate_impl(const TensorImpl &impl, const char *op) {
  check_dtype(impl.dtype, impl.sizes, impl.device, op);
  check_device(impl.device, impl.sizes, impl.dtype, op);

  if (impl.sizes.size() != impl.strides.size()) {
    raise_shape(op, "sizes and strides must have the same rank", impl.sizes,
                impl.dtype, impl.device);
  }
  const std::int64_t expected_numel =
      compute_numel(impl.sizes, op, impl.dtype, impl.device);
  if (impl.numel != expected_numel) {
    raise_shape(op, "numel metadata is inconsistent with sizes", impl.sizes,
                impl.dtype, impl.device);
  }
  for (const std::int64_t stride : impl.strides) {
    if (stride < 0) {
      raise_shape(op, "strides must be non-negative", impl.sizes, impl.dtype,
                  impl.device);
    }
  }
  if (impl.storage_offset < 0) {
    raise_shape(op, "storage_offset must be non-negative", impl.sizes,
                impl.dtype, impl.device);
  }

  if (impl.storage.dtype() != impl.dtype) {
    raise_dtype(op, "storage dtype does not match tensor dtype", impl.sizes,
                impl.dtype, impl.device);
  }
  const std::size_t element_size = itemsize(impl.dtype);
  if (element_size == 0 || impl.storage.nbytes() % element_size != 0) {
    raise_shape(op, "storage byte size is not a multiple of dtype itemsize",
                impl.sizes, impl.dtype, impl.device);
  }
  const std::size_t storage_elements_size = impl.storage.numel();
  if (storage_elements_size >
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    raise_shape(op, "storage element count exceeds int64 range", impl.sizes,
                impl.dtype, impl.device);
  }
  const std::int64_t storage_elements =
      static_cast<std::int64_t>(storage_elements_size);

  if (impl.numel == 0) {
    // Empty views never dereference their data pointer; PyTorch permits their
    // storage_offset to exceed the backing storage element count.
    return;
  }

  if (impl.storage_offset >= storage_elements) {
    raise_shape(op, "storage_offset exceeds storage bounds", impl.sizes,
                impl.dtype, impl.device);
  }
  std::int64_t max_relative = 0;
  for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
    const std::int64_t size = impl.sizes[i];
    if (size <= 1 || impl.strides[i] == 0) {
      continue;
    }
    const std::int64_t last_index = size - 1;
    const std::int64_t contribution =
        checked_mul(last_index, impl.strides[i], op, impl.sizes, impl.dtype,
                    impl.device);
    max_relative =
        checked_add(max_relative, contribution, op, impl.sizes, impl.dtype,
                    impl.device);
  }
  const std::int64_t remaining = storage_elements - impl.storage_offset;
  if (max_relative >= remaining) {
    raise_shape(op, "tensor view exceeds storage bounds", impl.sizes,
                impl.dtype, impl.device);
  }
}

TensorImplPtr make_impl(Storage storage, DType dtype, Device device,
                        Shape sizes, Shape strides,
                        std::int64_t storage_offset, const char *op) {
  check_dtype(dtype, sizes, device, op);
  check_device(device, sizes, dtype, op);
  auto impl = std::make_shared<TensorImpl>();
  impl->storage = std::move(storage);
  impl->dtype = dtype;
  impl->device = device;
  impl->sizes = std::move(sizes);
  impl->strides = std::move(strides);
  impl->storage_offset = storage_offset;
  impl->numel = compute_numel(impl->sizes, op, dtype, device);
  validate_impl(*impl, op);
  return impl;
}

TensorImplPtr make_owned_impl(const Shape &sizes, DType dtype, Device device,
                              const char *op) {
  check_dtype(dtype, sizes, device, op);
  check_device(device, sizes, dtype, op);
  const std::int64_t numel = compute_numel(sizes, op, dtype, device);
  const std::size_t element_size = itemsize(dtype);
  if (static_cast<std::uint64_t>(numel) >
      std::numeric_limits<std::size_t>::max() / element_size) {
    raise_shape(op, "tensor byte size overflows size_t", sizes, dtype, device);
  }
  const std::size_t bytes = static_cast<std::size_t>(numel) * element_size;
  Storage storage = Storage::allocate(bytes, dtype);
  Shape strides = compute_contiguous_strides(sizes, op, dtype, device);
  return make_impl(std::move(storage), dtype, device, sizes, std::move(strides),
                   0, op);
}

bool compute_is_contiguous(const TensorImpl &impl) noexcept {
  if (impl.numel == 0) {
    return true;
  }
  std::int64_t expected = 1;
  for (std::size_t i = impl.sizes.size(); i > 0; --i) {
    const std::size_t dim = i - 1;
    const std::int64_t size = impl.sizes[dim];
    if (size == 1) {
      continue;
    }
    if (impl.strides[dim] != expected) {
      return false;
    }
    expected *= size;
  }
  return true;
}

bool compute_is_dense(const TensorImpl &impl) noexcept {
  if (impl.numel == 0) {
    return true;
  }
  std::vector<std::pair<std::int64_t, std::int64_t>> dims;
  dims.reserve(impl.sizes.size());
  for (std::size_t i = 0; i < impl.sizes.size(); ++i) {
    if (impl.sizes[i] > 1) {
      dims.emplace_back(impl.strides[i], impl.sizes[i]);
    }
  }
  std::sort(dims.begin(), dims.end());
  std::int64_t expected = 1;
  for (const auto &[stride, size] : dims) {
    if (stride != expected) {
      return false;
    }
    expected *= size;
  }
  return expected == impl.numel;
}

std::optional<Shape> compute_view_strides(const TensorImpl &impl,
                                          const Shape &new_sizes,
                                          const char *op) {
  if (impl.numel == 0) {
    if (new_sizes == impl.sizes) {
      return impl.strides;
    }
    return compute_contiguous_strides(new_sizes, op, impl.dtype, impl.device);
  }
  if (new_sizes == impl.sizes) {
    return impl.strides;
  }
  if (impl.sizes.empty()) {
    return Shape(new_sizes.size(), 1);
  }
  if (new_sizes.empty()) {
    return Shape{};
  }
  if (impl.numel != compute_numel(new_sizes, op, impl.dtype, impl.device)) {
    return std::nullopt;
  }

  Shape new_stride(new_sizes.size(), 0);
  std::int64_t view_d = static_cast<std::int64_t>(new_sizes.size()) - 1;
  std::int64_t chunk_base_stride = impl.strides.back();
  std::int64_t tensor_numel = 1;
  std::int64_t view_numel = 1;
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();

  for (std::int64_t tensor_d = static_cast<std::int64_t>(impl.sizes.size()) - 1;
       tensor_d >= 0; --tensor_d) {
    const auto td = static_cast<std::size_t>(tensor_d);
    if (impl.sizes[td] != 0 &&
        tensor_numel > kMax / impl.sizes[td]) {
      return std::nullopt;
    }
    tensor_numel *= impl.sizes[td];

    bool chunk_end = tensor_d == 0;
    if (!chunk_end) {
      const auto prev = static_cast<std::size_t>(tensor_d - 1);
      if (impl.sizes[prev] != 1) {
        bool differs = false;
        if (chunk_base_stride == 0) {
          differs = impl.strides[prev] != 0;
        } else if (tensor_numel > kMax / chunk_base_stride) {
          differs = true;
        } else {
          differs =
              impl.strides[prev] != tensor_numel * chunk_base_stride;
        }
        chunk_end = differs;
      }
    }

    if (chunk_end) {
      while (view_d >= 0) {
        const auto vd = static_cast<std::size_t>(view_d);
        if (view_numel < tensor_numel || new_sizes[vd] == 1) {
          if (chunk_base_stride != 0 &&
              view_numel > kMax / chunk_base_stride) {
            return std::nullopt;
          }
          new_stride[vd] = view_numel * chunk_base_stride;
          if (new_sizes[vd] != 0 && view_numel > kMax / new_sizes[vd]) {
            return std::nullopt;
          }
          view_numel *= new_sizes[vd];
          --view_d;
        } else {
          break;
        }
      }
      if (view_numel != tensor_numel) {
        return std::nullopt;
      }
      if (tensor_d > 0) {
        chunk_base_stride = impl.strides[static_cast<std::size_t>(tensor_d - 1)];
        tensor_numel = 1;
        view_numel = 1;
      }
    }
  }
  if (view_d != -1) {
    return std::nullopt;
  }
  return new_stride;
}

Scalar load_scalar_at(const TensorImpl &impl, std::int64_t element_index) {
  const void *base = impl.storage.data();
  return visit_dtype(impl.dtype, [&](auto dummy) {
    using T = decltype(dummy);
    return Scalar{static_cast<const T *>(base)[element_index]};
  });
}

Scalar convert_scalar_to_dtype(const Scalar &value, DType target,
                               const Shape &shape, Device device,
                               const char *op) {
  if (!is_valid(target)) {
    raise_dtype(op, "invalid target dtype", shape, target, device);
  }
  return std::visit(
      [&](auto raw) -> Scalar {
        switch (target) {
        case DType::F32:
          return Scalar{convert_scalar<float>(raw)};
        case DType::F64:
          return Scalar{convert_scalar<double>(raw)};
        case DType::I64:
          return Scalar{convert_scalar<std::int64_t>(raw)};
        case DType::I32:
          return Scalar{convert_scalar<std::int32_t>(raw)};
        case DType::Bool:
          return Scalar{convert_scalar<bool>(raw)};
        }
        raise_dtype(op, "invalid target dtype", shape, target, device);
      },
      value);
}

void store_scalar_at(const TensorImpl &impl, std::int64_t element_index,
                     const Scalar &value) {
  const Scalar converted =
      convert_scalar_to_dtype(value, impl.dtype, impl.sizes, impl.device,
                              "store_scalar_at");
  void *base = const_cast<void *>(impl.storage.data());
  visit_dtype(impl.dtype, [&](auto dummy) {
    using T = decltype(dummy);
    static_cast<T *>(base)[element_index] = std::get<T>(converted);
  });
}

void convert_element_at(const TensorImpl &src, std::int64_t src_index,
                        const TensorImpl &dst, std::int64_t dst_index) {
  const Scalar raw = load_scalar_at(src, src_index);
  const Scalar converted = convert_scalar_to_dtype(
      raw, dst.dtype, dst.sizes, dst.device, "convert_element_at");
  void *base = const_cast<void *>(dst.storage.data());
  visit_dtype(dst.dtype, [&](auto dummy) {
    using T = decltype(dummy);
    static_cast<T *>(base)[dst_index] = std::get<T>(converted);
  });
}

void fill_scalar_impl(const TensorImpl &impl, const Scalar &value) {
  const Scalar converted = convert_scalar_to_dtype(
      value, impl.dtype, impl.sizes, impl.device, "fill_scalar_impl");
  void *base = const_cast<void *>(impl.storage.data());
  visit_dtype(impl.dtype, [&](auto dummy) {
    using T = decltype(dummy);
    T *typed = static_cast<T *>(base);
    const T fill_value = std::get<T>(converted);
    for_each_logical_index(
        impl, [&](const Shape &, std::int64_t index) { typed[index] = fill_value; });
  });
}

bool scalar_is_floating(const Scalar &value) noexcept {
  return std::visit(
      [](auto raw) {
        using T = std::remove_cvref_t<decltype(raw)>;
        return std::is_floating_point_v<T>;
      },
      value);
}

long double scalar_to_long_double(const Scalar &value) {
  return std::visit(
      [](auto raw) { return static_cast<long double>(raw); }, value);
}

std::int64_t scalar_to_int64(const Scalar &value) {
  return std::visit(
      [](auto raw) {
        using T = std::remove_cvref_t<decltype(raw)>;
        if constexpr (std::is_same_v<T, bool>) {
          return raw ? std::int64_t{1} : std::int64_t{0};
        } else if constexpr (std::is_floating_point_v<T>) {
          return convert_scalar<std::int64_t>(raw);
        } else {
          return static_cast<std::int64_t>(raw);
        }
      },
      value);
}

bool storages_overlap(const Storage &lhs, const Storage &rhs) noexcept {
  const void *lhs_data = lhs.data();
  const void *rhs_data = rhs.data();
  if (lhs_data == nullptr || rhs_data == nullptr) {
    return false;
  }
  const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs_data);
  const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs_data);
  const auto saturating_end = [](std::uintptr_t begin, std::size_t bytes) {
    constexpr auto max_address =
        std::numeric_limits<std::uintptr_t>::max();
    if (bytes > max_address - begin) {
      return max_address;
    }
    return begin + bytes;
  };
  const std::uintptr_t lhs_end = saturating_end(lhs_begin, lhs.nbytes());
  const std::uintptr_t rhs_end = saturating_end(rhs_begin, rhs.nbytes());
  return lhs_begin < rhs_end && rhs_begin < lhs_end;
}

TensorImplPtr copy_tensor_contiguous(const TensorImpl &src,
                                     DType target_dtype, const char *op) {
  check_dtype(target_dtype, src.sizes, src.device, op);
  const std::int64_t numel =
      compute_numel(src.sizes, op, target_dtype, src.device);
  const std::size_t element_size = itemsize(target_dtype);
  if (static_cast<std::uint64_t>(numel) >
      std::numeric_limits<std::size_t>::max() / element_size) {
    raise_shape(op, "tensor byte size overflows size_t", src.sizes,
                target_dtype, src.device);
  }
  Storage storage = Storage::allocate(
      static_cast<std::size_t>(numel) * element_size, target_dtype);
  Shape strides = compute_contiguous_strides(src.sizes, op, target_dtype,
                                             src.device);
  auto dst = make_impl(std::move(storage), target_dtype, src.device, src.sizes,
                       std::move(strides), 0, op);
  for_each_offset_pair(
      src, *dst, [&](std::int64_t src_index, std::int64_t dst_index) {
        convert_element_at(src, src_index, *dst, dst_index);
      });
  return dst;
}

TensorImplPtr copy_tensor_like(const TensorImpl &src, DType target_dtype,
                               const char *op) {
  check_dtype(target_dtype, src.sizes, src.device, op);
  const bool preserve = src.numel == 0 || compute_is_dense(src);
  const Shape strides =
      preserve ? src.strides
               : compute_contiguous_strides(src.sizes, op, target_dtype,
                                            src.device);
  const std::int64_t numel =
      compute_numel(src.sizes, op, target_dtype, src.device);
  const std::size_t element_size = itemsize(target_dtype);
  if (static_cast<std::uint64_t>(numel) >
      std::numeric_limits<std::size_t>::max() / element_size) {
    raise_shape(op, "tensor byte size overflows size_t", src.sizes,
                target_dtype, src.device);
  }
  Storage storage = Storage::allocate(
      static_cast<std::size_t>(numel) * element_size, target_dtype);
  auto dst = make_impl(std::move(storage), target_dtype, src.device, src.sizes,
                       strides, 0, op);
  for_each_offset_pair(
      src, *dst, [&](std::int64_t src_index, std::int64_t dst_index) {
        convert_element_at(src, src_index, *dst, dst_index);
      });
  return dst;
}

} // namespace ytl::internal

namespace ytl {

Tensor::Tensor(std::shared_ptr<internal::TensorImpl> impl)
    : impl_(std::move(impl)) {}

DType Tensor::dtype() const noexcept { return internal::TensorAccess::get(*this).dtype; }

Device Tensor::device() const noexcept {
  return internal::TensorAccess::get(*this).device;
}

const Shape &Tensor::sizes() const noexcept {
  return internal::TensorAccess::get(*this).sizes;
}

const Shape &Tensor::shape() const noexcept {
  return internal::TensorAccess::get(*this).sizes;
}

const Shape &Tensor::strides() const noexcept {
  return internal::TensorAccess::get(*this).strides;
}

std::int64_t Tensor::storage_offset() const noexcept {
  return internal::TensorAccess::get(*this).storage_offset;
}

std::int64_t Tensor::numel() const noexcept {
  return internal::TensorAccess::get(*this).numel;
}

std::int64_t Tensor::dim() const noexcept {
  return static_cast<std::int64_t>(
      internal::TensorAccess::get(*this).sizes.size());
}

std::int64_t Tensor::ndim() const noexcept { return dim(); }

bool Tensor::is_contiguous() const noexcept {
  return internal::compute_is_contiguous(internal::TensorAccess::get(*this));
}

const Storage &Tensor::storage() const noexcept {
  return internal::TensorAccess::get(*this).storage;
}

void *Tensor::data_ptr() noexcept {
  auto &impl = internal::TensorAccess::get(*this);
  if (impl.numel == 0 || impl.storage.data() == nullptr) {
    return nullptr;
  }
  auto *bytes = static_cast<unsigned char *>(impl.storage.data());
  return bytes + static_cast<std::size_t>(impl.storage_offset) *
                     itemsize(impl.dtype);
}

const void *Tensor::data_ptr() const noexcept {
  const auto &impl = internal::TensorAccess::get(*this);
  if (impl.numel == 0 || impl.storage.data() == nullptr) {
    return nullptr;
  }
  const auto *bytes = static_cast<const unsigned char *>(impl.storage.data());
  return bytes + static_cast<std::size_t>(impl.storage_offset) *
                     itemsize(impl.dtype);
}

void Tensor::throw_data_ptr_type_error() const {
  const auto &impl = internal::TensorAccess::get(*this);
  throw DTypeError("Tensor::data_ptr", "requested pointer type does not match tensor dtype",
                   internal::shape_text(impl.sizes),
                   internal::dtype_text(impl.dtype),
                   internal::device_text(impl.device));
}

void Tensor::throw_item_type_error() const {
  const auto &impl = internal::TensorAccess::get(*this);
  throw DTypeError("Tensor::item", "unsupported requested item type",
                   internal::shape_text(impl.sizes),
                   internal::dtype_text(impl.dtype),
                   internal::device_text(impl.device));
}


} // namespace ytl
