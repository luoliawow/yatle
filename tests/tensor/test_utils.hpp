#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"
#include "ytl/device.hpp"
#include "ytl/tensor.hpp"

namespace ytl::test {

template <typename T>
std::vector<T> flat_values(const ytl::Tensor &tensor) {
  std::vector<T> result;
  const std::int64_t count = tensor.numel();
  if (count == 0) {
    return result;
  }
  const ytl::Tensor contiguous = tensor.contiguous();
  const T *data = contiguous.data_ptr<T>();
  result.reserve(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    result.push_back(data[static_cast<std::size_t>(i)]);
  }
  return result;
}

inline ytl::Shape shape_of(std::initializer_list<std::int64_t> values) {
  return ytl::Shape(values);
}

inline bool error_contains(const ytl::Error &error, std::string_view needle) {
  return std::string(error.what()).find(needle) != std::string::npos;
}

inline std::string shape_string(const ytl::Shape &shape) {
  std::string result = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      result += ",";
    }
    result += std::to_string(shape[i]);
  }
  result += "]";
  return result;
}

} // namespace ytl::test
