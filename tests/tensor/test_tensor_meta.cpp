#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "test_utils.hpp"
#include "ytl/core/error.hpp"
#include "ytl/core/storage.hpp"
#include "ytl/tensor.hpp"

TEST(TensorMeta, ZeroDimMetadataAndItem) {
  auto scalar = ytl::from_vector(std::vector<double>{3.25}, {});
  EXPECT_EQ(scalar.dim(), 0);
  EXPECT_EQ(scalar.ndim(), 0);
  EXPECT_TRUE(scalar.sizes().empty());
  EXPECT_TRUE(scalar.strides().empty());
  EXPECT_EQ(scalar.numel(), 1);
  EXPECT_EQ(scalar.storage_offset(), 0);
  EXPECT_EQ(scalar.dtype(), ytl::DType::F64);
  EXPECT_EQ(scalar.device(), ytl::Device::CPU);
  EXPECT_TRUE(scalar.is_contiguous());
  ASSERT_TRUE(std::holds_alternative<double>(scalar.item()));
  EXPECT_DOUBLE_EQ(std::get<double>(scalar.item()), 3.25);
}

TEST(TensorMeta, EmptyTensorMetadata) {
  auto empty = ytl::zeros({2, 0, 3}, ytl::DType::F32);
  EXPECT_EQ(empty.dim(), 3);
  EXPECT_EQ(empty.numel(), 0);
  EXPECT_EQ(empty.shape(), (ytl::Shape{2, 0, 3}));
  EXPECT_EQ(empty.strides(), (ytl::Shape{3, 3, 1}));
  EXPECT_EQ(empty.storage_offset(), 0);
  EXPECT_EQ(empty.storage().nbytes(), 0U);
  EXPECT_TRUE(empty.is_contiguous());

  auto scalar_like = ytl::zeros({}, ytl::DType::I32);
  EXPECT_EQ(scalar_like.dim(), 0);
  EXPECT_EQ(scalar_like.numel(), 1);
  EXPECT_TRUE(scalar_like.is_contiguous());
}

TEST(TensorMeta, NegativeShapeRejectedWithContext) {
  try {
    (void)ytl::zeros({2, -1, 3});
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "zeros");
    EXPECT_TRUE(ytl::test::error_contains(error, "op=zeros"));
    EXPECT_TRUE(ytl::test::error_contains(error, "shape=(2,-1,3)"));
    EXPECT_TRUE(ytl::test::error_contains(error, "dtype=F32"));
    EXPECT_TRUE(ytl::test::error_contains(error, "device=CPU"));
  }
  EXPECT_THROW((void)ytl::empty({-5}), ytl::ShapeError);
  EXPECT_THROW((void)ytl::ones({-5}), ytl::ShapeError);
  EXPECT_THROW((void)ytl::eye(-1, 2), ytl::ShapeError);
  EXPECT_THROW((void)ytl::eye(2, -3), ytl::ShapeError);
}

TEST(TensorMeta, NumelOverflowRejected) {
  const auto max = std::numeric_limits<std::int64_t>::max();
  EXPECT_THROW((void)ytl::zeros({max, 2}), ytl::ShapeError);
  EXPECT_THROW((void)ytl::zeros({1LL << 32, 1LL << 32}), ytl::ShapeError);
  EXPECT_THROW((void)ytl::empty({2, 3, max}), ytl::ShapeError);
  EXPECT_THROW((void)ytl::full({max, max}, 1.0), ytl::ShapeError);
  EXPECT_THROW((void)ytl::from_vector(std::vector<int>{1}, {max, 2}),
               ytl::ShapeError);
}

TEST(TensorMeta, ContiguityRules) {
  auto matrix = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {2, 3});
  EXPECT_TRUE(matrix.is_contiguous());
  EXPECT_TRUE(matrix.transpose(0, 1).is_contiguous() == false);
  EXPECT_TRUE(matrix.transpose(0, 0).is_contiguous());
  EXPECT_TRUE(matrix.permute({0, 1}).is_contiguous());
  EXPECT_FALSE(matrix.permute({1, 0}).is_contiguous());
  EXPECT_TRUE(matrix.slice(1, 0, 3, 2).is_contiguous() == false);
  EXPECT_TRUE(matrix.narrow(0, 1, 1).is_contiguous());
  EXPECT_TRUE(matrix.narrow(1, 1, 2).is_contiguous() == false);
  EXPECT_TRUE(matrix.unsqueeze(0).is_contiguous());
  EXPECT_TRUE(matrix.unsqueeze(2).is_contiguous());
  EXPECT_TRUE(matrix.unsqueeze(1).is_contiguous());
  auto expanded = matrix.narrow(1, 0, 1).expand({2, 4});
  EXPECT_FALSE(expanded.is_contiguous());
  auto singleton = ytl::from_vector(std::vector<int>{1, 2, 3}, {3});
  EXPECT_TRUE(singleton.unsqueeze(0).squeeze(0).is_contiguous());
  // Size-1 dimensions ignore arbitrary strides for contiguity.
  auto transposed_singleton = singleton.unsqueeze(0).transpose(0, 1);
  EXPECT_EQ(transposed_singleton.shape(), (ytl::Shape{3, 1}));
  EXPECT_TRUE(transposed_singleton.is_contiguous());
  EXPECT_TRUE(ytl::zeros({2, 0, 3}).transpose(0, 2).is_contiguous());
}

TEST(TensorMeta, NegativeDimensionsNormalizedAndOutOfRangeRejected) {
  auto tensor = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {2, 3});
  EXPECT_EQ(tensor.transpose(-2, -1).shape(), (ytl::Shape{3, 2}));
  EXPECT_THROW((void)tensor.transpose(0, 2), ytl::IndexError);
  EXPECT_THROW((void)tensor.transpose(-3, 0), ytl::IndexError);
  EXPECT_THROW((void)tensor.unsqueeze(3), ytl::IndexError);
  EXPECT_THROW((void)tensor.unsqueeze(-4), ytl::IndexError);
  EXPECT_EQ(tensor.unsqueeze(-1).shape(), (ytl::Shape{2, 3, 1}));
  EXPECT_EQ(tensor.squeeze(-1).shape(), (ytl::Shape{2, 3}));
  EXPECT_THROW((void)tensor.narrow(2, 0, 1), ytl::IndexError);
  EXPECT_THROW((void)tensor.slice(-3, 0, 1), ytl::IndexError);

  auto scalar = ytl::from_vector(std::vector<int>{7}, {});
  EXPECT_THROW((void)scalar.transpose(0, 0), ytl::IndexError);
  EXPECT_THROW((void)scalar.squeeze(0), ytl::IndexError);
  EXPECT_THROW((void)scalar.narrow(0, 0, 1), ytl::IndexError);
  EXPECT_THROW((void)scalar.slice(0, 0, 1), ytl::IndexError);
  EXPECT_THROW((void)scalar.permute({0}), ytl::ShapeError);
}

TEST(TensorMeta, ZeroDimViewsMayCarryNonZeroStorageOffset) {
  auto line = ytl::from_vector(std::vector<int>{10, 20, 30}, {3});
  auto sliced_scalar = line.slice(0, 1, 2).squeeze();
  EXPECT_EQ(sliced_scalar.dim(), 0);
  EXPECT_EQ(sliced_scalar.numel(), 1);
  EXPECT_EQ(sliced_scalar.storage_offset(), 1);
  EXPECT_EQ(sliced_scalar.item<std::int32_t>(), 20);

  auto narrowed_scalar = line.narrow(0, 2, 1).squeeze();
  EXPECT_EQ(narrowed_scalar.dim(), 0);
  EXPECT_EQ(narrowed_scalar.storage_offset(), 2);
  EXPECT_EQ(narrowed_scalar.item<std::int32_t>(), 30);

  auto reshaped_scalar = line.slice(0, 1, 2).reshape({});
  EXPECT_EQ(reshaped_scalar.dim(), 0);
  EXPECT_EQ(reshaped_scalar.storage_offset(), 1);
  EXPECT_EQ(reshaped_scalar.item<std::int32_t>(), 20);
}
