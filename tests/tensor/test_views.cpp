#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "test_utils.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

TEST(Views, ViewAndReshapeContiguous) {
  auto base = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto viewed = base.view({3, 2});
  EXPECT_EQ(viewed.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(viewed.strides(), (ytl::Shape{2, 1}));
  EXPECT_EQ(viewed.storage().data(), base.storage().data());
  EXPECT_EQ(ytl::test::flat_values<float>(viewed),
            (std::vector<float>{0, 1, 2, 3, 4, 5}));

  auto with_singleton = base.view({2, 1, 3});
  EXPECT_EQ(with_singleton.shape(), (ytl::Shape{2, 1, 3}));
  EXPECT_EQ(with_singleton.strides(), (ytl::Shape{3, 3, 1}));
  EXPECT_TRUE(with_singleton.is_contiguous());

  auto same_shape = base.view({2, 3});
  EXPECT_EQ(same_shape.strides(), base.strides());
  EXPECT_EQ(same_shape.storage().data(), base.storage().data());

  auto reshaped = base.reshape({1, 6});
  EXPECT_EQ(reshaped.shape(), (ytl::Shape{1, 6}));
  EXPECT_EQ(reshaped.strides(), (ytl::Shape{6, 1}));
  EXPECT_EQ(reshaped.storage().data(), base.storage().data());

  auto inferred = base.reshape({-1, 2});
  EXPECT_EQ(inferred.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(base.view({2, -1}).shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(base.view({-1}).shape(), (ytl::Shape{6}));
}

TEST(Views, ViewAliasingAndFillVisibility) {
  auto base = ytl::from_vector(std::vector<std::int32_t>{0, 1, 2, 3, 4, 5},
                               {2, 3});
  auto transpose = base.transpose(0, 1);
  transpose.fill_(std::int32_t{8});
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(base),
            (std::vector<std::int32_t>{8, 8, 8, 8, 8, 8}));

  auto base2 = ytl::from_vector(std::vector<std::int32_t>{0, 1, 2, 3, 4, 5},
                                {2, 3});
  auto row = base2.narrow(0, 0, 1);
  row.fill_(7);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(base2),
            (std::vector<std::int32_t>{7, 7, 7, 3, 4, 5}));
}

TEST(Views, ViewIncompatibleAndReshapeFallback) {
  auto base = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto transposed = base.transpose(0, 1);
  EXPECT_FALSE(transposed.is_contiguous());
  EXPECT_EQ(transposed.view({3, 1, 2}).strides(), (ytl::Shape{1, 6, 3}));
  EXPECT_THROW((void)transposed.view({6}), ytl::ShapeError);
  EXPECT_THROW((void)transposed.view({2, 3}), ytl::ShapeError);
  EXPECT_THROW((void)base.view({4}), ytl::ShapeError);
  EXPECT_THROW((void)base.view({2, -1, -1}), ytl::ShapeError);
  EXPECT_THROW((void)base.view({-2, 3}), ytl::ShapeError);

  auto reshaped = transposed.reshape({6});
  EXPECT_EQ(reshaped.shape(), (ytl::Shape{6}));
  EXPECT_TRUE(reshaped.is_contiguous());
  EXPECT_NE(reshaped.storage().data(), base.storage().data());
  EXPECT_EQ(ytl::test::flat_values<float>(reshaped),
            (std::vector<float>{0, 3, 1, 4, 2, 5}));

  reshaped.fill_(99.0F);
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{0, 1, 2, 3, 4, 5}));
}

TEST(Views, ZeroElementAndZeroDimViewRules) {
  auto empty = ytl::zeros({0, 3}, ytl::DType::F32);
  EXPECT_EQ(empty.view({-1}).shape(), (ytl::Shape{0}));
  EXPECT_EQ(empty.view({0, 1, 3}).shape(), (ytl::Shape{0, 1, 3}));
  EXPECT_EQ(empty.view({-1, 2}).shape(), (ytl::Shape{0, 2}));
  EXPECT_THROW((void)empty.view({-1, 0}), ytl::ShapeError);
  EXPECT_THROW((void)empty.view({2, 3}), ytl::ShapeError);
  EXPECT_THROW((void)empty.reshape({6}), ytl::ShapeError);
  EXPECT_EQ(empty.reshape({-1}).shape(), (ytl::Shape{0}));

  auto scalar = ytl::from_vector(std::vector<float>{4.5F}, {});
  EXPECT_EQ(scalar.view({}).shape(), ytl::Shape{});
  EXPECT_EQ(scalar.reshape({}).shape(), ytl::Shape{});
  auto one = scalar.view({1});
  EXPECT_EQ(one.shape(), (ytl::Shape{1}));
  EXPECT_EQ(one.strides(), (ytl::Shape{1}));
  EXPECT_EQ(scalar.view({1, 1}).strides(), (ytl::Shape{1, 1}));
  EXPECT_THROW((void)scalar.view({2}), ytl::ShapeError);
  EXPECT_EQ(ytl::test::flat_values<float>(scalar.expand({2, 3})),
            (std::vector<float>{4.5F, 4.5F, 4.5F, 4.5F, 4.5F, 4.5F}));
  EXPECT_THROW((void)scalar.expand({-1}), ytl::ShapeError);
  EXPECT_EQ(scalar.expand({}).shape(), ytl::Shape{});
}

TEST(Views, TransposePermuteAndErrors) {
  auto base = ytl::from_vector(
      [&] {
        std::vector<std::int32_t> values(24);
        for (std::int32_t i = 0; i < 24; ++i) {
          values[static_cast<std::size_t>(i)] = i;
        }
        return values;
      }(),
      {2, 3, 4});
  auto transposed = base.transpose(0, 2);
  EXPECT_EQ(transposed.shape(), (ytl::Shape{4, 3, 2}));
  EXPECT_EQ(transposed.strides(), (ytl::Shape{1, 4, 12}));
  EXPECT_EQ(transposed.storage_offset(), 0);
  EXPECT_EQ(transposed.storage().data(), base.storage().data());
  EXPECT_EQ(transposed.data_ptr<std::int32_t>()[0], 0);
  EXPECT_EQ(transposed.data_ptr<std::int32_t>()[1],
            base.data_ptr<std::int32_t>()[1]);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(transposed),
            (std::vector<std::int32_t>{0, 12, 4, 16, 8, 20, 1, 13, 5, 17, 9,
                                       21, 2, 14, 6, 18, 10, 22, 3, 15, 7, 19,
                                       11, 23}));
  EXPECT_EQ(base.transpose(1, 1).shape(), base.shape());

  auto permuted = base.permute({2, 0, 1});
  EXPECT_EQ(permuted.shape(), (ytl::Shape{4, 2, 3}));
  EXPECT_EQ(permuted.strides(), (ytl::Shape{1, 12, 4}));
  std::vector<std::int32_t> expected;
  for (std::int64_t a = 0; a < 4; ++a) {
    for (std::int64_t b = 0; b < 2; ++b) {
      for (std::int64_t c = 0; c < 3; ++c) {
        expected.push_back(static_cast<std::int32_t>(b * 12 + c * 4 + a));
      }
    }
  }
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(permuted), expected);

  EXPECT_THROW((void)base.permute({0, 1}), ytl::ShapeError);
  EXPECT_THROW((void)base.permute({0, 0, 1}), ytl::IndexError);
  EXPECT_THROW((void)base.permute({0, 1, 3}), ytl::IndexError);
  EXPECT_THROW((void)base.transpose(0, 3), ytl::IndexError);
  EXPECT_THROW((void)base.transpose(-4, 0), ytl::IndexError);
}

TEST(Views, SqueezeAndUnsqueeze) {
  auto base = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6},
                               {1, 2, 1, 3});
  auto squeezed = base.squeeze();
  EXPECT_EQ(squeezed.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(squeezed.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(ytl::test::flat_values<int>(squeezed),
            (std::vector<int>{1, 2, 3, 4, 5, 6}));

  auto squeezed_dim = base.squeeze(2);
  EXPECT_EQ(squeezed_dim.shape(), (ytl::Shape{1, 2, 3}));
  EXPECT_EQ(base.squeeze(1).shape(), (ytl::Shape{1, 2, 1, 3}));
  EXPECT_EQ(base.squeeze(-2).shape(), (ytl::Shape{1, 2, 3}));
  EXPECT_THROW((void)base.squeeze(4), ytl::IndexError);

  auto scalar = ytl::from_vector(std::vector<int>{5}, {});
  EXPECT_EQ(scalar.squeeze().shape(), ytl::Shape{});
  EXPECT_EQ(scalar.unsqueeze(0).shape(), (ytl::Shape{1}));
  EXPECT_EQ(scalar.unsqueeze(-1).shape(), (ytl::Shape{1}));
  EXPECT_THROW((void)scalar.squeeze(0), ytl::IndexError);
  EXPECT_THROW((void)scalar.unsqueeze(1), ytl::IndexError);

  auto matrix = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {2, 3});
  auto u0 = matrix.unsqueeze(0);
  EXPECT_EQ(u0.shape(), (ytl::Shape{1, 2, 3}));
  EXPECT_EQ(u0.strides(), (ytl::Shape{6, 3, 1}));
  auto u1 = matrix.unsqueeze(1);
  EXPECT_EQ(u1.shape(), (ytl::Shape{2, 1, 3}));
  EXPECT_EQ(u1.strides(), (ytl::Shape{3, 3, 1}));
  auto u2 = matrix.unsqueeze(2);
  EXPECT_EQ(u2.shape(), (ytl::Shape{2, 3, 1}));
  EXPECT_EQ(u2.strides(), (ytl::Shape{3, 1, 1}));
  EXPECT_EQ(matrix.unsqueeze(-1).shape(), (ytl::Shape{2, 3, 1}));
  EXPECT_EQ(matrix.unsqueeze(-3).shape(), (ytl::Shape{1, 2, 3}));
  EXPECT_THROW((void)matrix.unsqueeze(3), ytl::IndexError);
  EXPECT_THROW((void)matrix.unsqueeze(-4), ytl::IndexError);
  EXPECT_THROW((void)matrix.squeeze(2), ytl::IndexError);
}

TEST(Views, ExpandBroadcastViews) {
  auto vector = ytl::from_vector(std::vector<int>{1, 2, 3}, {3});
  auto expanded = vector.expand({2, 3});
  EXPECT_EQ(expanded.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(expanded.strides(), (ytl::Shape{0, 1}));
  EXPECT_EQ(ytl::test::flat_values<int>(expanded),
            (std::vector<int>{1, 2, 3, 1, 2, 3}));
  EXPECT_FALSE(expanded.is_contiguous());
  EXPECT_EQ(expanded.storage().data(), vector.storage().data());

  auto expanded_inferred = vector.expand({2, -1});
  EXPECT_EQ(expanded_inferred.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(expanded_inferred.strides(), (ytl::Shape{0, 1}));

  auto matrix = ytl::from_vector(std::vector<int>{1, 2}, {2, 1});
  auto matrix_expanded = matrix.expand({2, 3});
  EXPECT_EQ(matrix_expanded.strides(), (ytl::Shape{1, 0}));
  EXPECT_EQ(ytl::test::flat_values<int>(matrix_expanded),
            (std::vector<int>{1, 1, 1, 2, 2, 2}));

  auto with_leading = vector.expand({2, 1, 3});
  EXPECT_EQ(with_leading.shape(), (ytl::Shape{2, 1, 3}));
  EXPECT_EQ(with_leading.strides(), (ytl::Shape{0, 0, 1}));

  EXPECT_THROW((void)vector.expand({2, 4}), ytl::ShapeError);
  EXPECT_THROW((void)vector.expand({}), ytl::ShapeError);
  EXPECT_THROW((void)vector.expand({2}), ytl::ShapeError);
  EXPECT_THROW((void)vector.expand({-1, 3}), ytl::ShapeError);
  EXPECT_THROW((void)vector.expand({2, -2}), ytl::ShapeError);
}

TEST(Views, NarrowAndSlice) {
  auto matrix = ytl::from_vector(
      [&] {
        std::vector<int> values(12);
        for (int i = 0; i < 12; ++i) {
          values[static_cast<std::size_t>(i)] = i;
        }
        return values;
      }(),
      {3, 4});

  auto row_block = matrix.narrow(0, 1, 2);
  EXPECT_EQ(row_block.shape(), (ytl::Shape{2, 4}));
  EXPECT_EQ(row_block.strides(), (ytl::Shape{4, 1}));
  EXPECT_EQ(row_block.storage_offset(), 4);
  EXPECT_EQ(ytl::test::flat_values<int>(row_block),
            (std::vector<int>{4, 5, 6, 7, 8, 9, 10, 11}));

  auto columns = matrix.narrow(1, -2, 2);
  EXPECT_EQ(columns.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(columns.strides(), (ytl::Shape{4, 1}));
  EXPECT_EQ(columns.storage_offset(), 2);
  EXPECT_EQ(ytl::test::flat_values<int>(columns),
            (std::vector<int>{2, 3, 6, 7, 10, 11}));

  auto zero_len = matrix.narrow(0, 3, 0);
  EXPECT_EQ(zero_len.shape(), (ytl::Shape{0, 4}));
  EXPECT_EQ(zero_len.numel(), 0);
  EXPECT_THROW((void)matrix.narrow(0, -1, 2), ytl::IndexError);
  EXPECT_THROW((void)matrix.narrow(0, 0, -1), ytl::ShapeError);
  EXPECT_THROW((void)matrix.narrow(0, 2, 2), ytl::IndexError);
  EXPECT_THROW((void)matrix.narrow(0, -5, 1), ytl::IndexError);
  EXPECT_THROW((void)matrix.narrow(2, 0, 1), ytl::IndexError);

  auto line = ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {6});
  auto strided = line.slice(0, 1, 6, 2);
  EXPECT_EQ(strided.shape(), (ytl::Shape{3}));
  EXPECT_EQ(strided.strides(), (ytl::Shape{2}));
  EXPECT_EQ(strided.storage_offset(), 1);
  EXPECT_EQ(ytl::test::flat_values<int>(strided),
            (std::vector<int>{1, 3, 5}));

  auto negative = line.slice(0, -4, -1);
  EXPECT_EQ(negative.shape(), (ytl::Shape{3}));
  EXPECT_EQ(negative.storage_offset(), 2);
  EXPECT_EQ(ytl::test::flat_values<int>(negative),
            (std::vector<int>{2, 3, 4}));

  auto clamped = line.slice(0, -100, 100, 2);
  EXPECT_EQ(clamped.shape(), (ytl::Shape{3}));
  EXPECT_EQ(ytl::test::flat_values<int>(clamped),
            (std::vector<int>{0, 2, 4}));

  auto empty_slice = line.slice(0, 4, 2);
  EXPECT_EQ(empty_slice.shape(), (ytl::Shape{0}));
  EXPECT_EQ(empty_slice.numel(), 0);
  auto end_slice = line.slice(0, 2, 2);
  EXPECT_EQ(end_slice.shape(), (ytl::Shape{0}));
  EXPECT_EQ(line.slice(0, 5, 10).shape(), (ytl::Shape{1}));

  EXPECT_THROW((void)line.slice(0, 0, 2, 0), ytl::ShapeError);
  EXPECT_THROW((void)line.slice(0, 0, 2, -1), ytl::ShapeError);
  EXPECT_THROW((void)line.slice(1, 0, 2), ytl::IndexError);
}

TEST(Views, ContiguousAndClone) {
  auto base = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto same = base.contiguous();
  EXPECT_EQ(same.storage().data(), base.storage().data());
  EXPECT_EQ(same.shape(), base.shape());

  auto transposed = base.transpose(0, 1);
  auto contiguous = transposed.contiguous();
  EXPECT_TRUE(contiguous.is_contiguous());
  EXPECT_EQ(contiguous.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(contiguous.strides(), (ytl::Shape{2, 1}));
  EXPECT_NE(contiguous.storage().data(), base.storage().data());
  EXPECT_EQ(ytl::test::flat_values<float>(contiguous),
            (std::vector<float>{0, 3, 1, 4, 2, 5}));
  contiguous.fill_(12.0F);
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{0, 1, 2, 3, 4, 5}));

  auto clone_transposed = transposed.clone();
  EXPECT_EQ(clone_transposed.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(clone_transposed.strides(), (ytl::Shape{1, 3}));
  EXPECT_NE(clone_transposed.storage().data(), base.storage().data());
  EXPECT_EQ(ytl::test::flat_values<float>(clone_transposed),
            (std::vector<float>{0, 3, 1, 4, 2, 5}));
  clone_transposed.fill_(1.0F);
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{0, 1, 2, 3, 4, 5}));

  auto non_dense = base.narrow(1, 1, 2);
  auto clone_non_dense = non_dense.clone();
  EXPECT_EQ(clone_non_dense.shape(), (ytl::Shape{2, 2}));
  EXPECT_EQ(clone_non_dense.strides(), (ytl::Shape{2, 1}));
  EXPECT_EQ(ytl::test::flat_values<float>(clone_non_dense),
            (std::vector<float>{1, 2, 4, 5}));

  auto expanded = base.narrow(0, 0, 1).expand({2, 3});
  auto clone_expanded = expanded.clone();
  EXPECT_EQ(clone_expanded.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(ytl::test::flat_values<float>(clone_expanded),
            (std::vector<float>{0, 1, 2, 0, 1, 2}));

  auto empty = ytl::zeros({0, 3});
  EXPECT_EQ(empty.contiguous().shape(), (ytl::Shape{0, 3}));
  auto empty_clone = empty.clone();
  EXPECT_EQ(empty_clone.shape(), (ytl::Shape{0, 3}));
  EXPECT_EQ(empty_clone.numel(), 0);
}

TEST(Views, EmptyTensorViewsDoNotAccessData) {
  auto empty = ytl::zeros({2, 0, 3}, ytl::DType::F32);
  auto transposed = empty.transpose(0, 2);
  EXPECT_EQ(transposed.shape(), (ytl::Shape{3, 0, 2}));
  EXPECT_EQ(transposed.numel(), 0);
  auto permuted = empty.permute({2, 0, 1});
  EXPECT_EQ(permuted.shape(), (ytl::Shape{3, 2, 0}));
  EXPECT_EQ(permuted.numel(), 0);
  auto same_expand = empty.expand({2, 0, 3});
  EXPECT_EQ(same_expand.shape(), (ytl::Shape{2, 0, 3}));
  EXPECT_THROW((void)empty.expand({2, 1, 3}), ytl::ShapeError);
  auto narrowed = empty.narrow(1, 0, 0);
  EXPECT_EQ(narrowed.shape(), (ytl::Shape{2, 0, 3}));
  auto sliced = empty.slice(0, 0, 2, 1);
  EXPECT_EQ(sliced.shape(), (ytl::Shape{2, 0, 3}));
  auto squeezed = empty.squeeze();
  EXPECT_EQ(squeezed.shape(), (ytl::Shape{2, 0, 3}));
  auto contiguous = transposed.contiguous();
  EXPECT_EQ(contiguous.shape(), (ytl::Shape{3, 0, 2}));
  EXPECT_EQ(contiguous.numel(), 0);
  EXPECT_EQ(contiguous.data_ptr(), nullptr);
}

TEST(Views, ExtremeStrideSizeOneDimensionsDoNotOverflow) {
  const auto max = std::numeric_limits<std::int64_t>::max();
  auto base = ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto extreme = base.slice(1, 0, 3, max);
  ASSERT_EQ(extreme.shape(), (ytl::Shape{2, 1}));
  ASSERT_EQ(extreme.strides(), (ytl::Shape{3, max}));
  ASSERT_EQ(extreme.storage_offset(), 0);
  EXPECT_EQ(ytl::test::flat_values<int>(extreme), (std::vector<int>{0, 3}));

  auto copied = ytl::zeros({2, 1}, ytl::DType::I32);
  copied.copy_(extreme);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(copied),
            (std::vector<std::int32_t>{0, 3}));

  auto cloned = extreme.clone();
  EXPECT_EQ(cloned.shape(), (ytl::Shape{2, 1}));
  EXPECT_EQ(cloned.strides(), (ytl::Shape{1, 1}));
  EXPECT_EQ(ytl::test::flat_values<int>(cloned), (std::vector<int>{0, 3}));
  EXPECT_EQ(ytl::to_string(extreme),
            "tensor(shape=[2, 1], dtype=I32, device=CPU, data=[[0], [3]])");

  extreme.fill_(9);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{9, 1, 2, 9, 4, 5}));
  EXPECT_EQ(ytl::test::flat_values<int>(extreme.clone()),
            (std::vector<int>{9, 9}));
  EXPECT_EQ(ytl::to_string(extreme),
            "tensor(shape=[2, 1], dtype=I32, device=CPU, data=[[9], [9]])");

  // Extreme stride with a non-zero storage_offset.
  auto base_offset =
      ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto extreme_offset = base_offset.slice(1, 1, 3, max);
  ASSERT_EQ(extreme_offset.shape(), (ytl::Shape{2, 1}));
  ASSERT_EQ(extreme_offset.strides(), (ytl::Shape{3, max}));
  ASSERT_EQ(extreme_offset.storage_offset(), 1);
  EXPECT_EQ(ytl::test::flat_values<int>(extreme_offset),
            (std::vector<int>{1, 4}));
  EXPECT_EQ(ytl::to_string(extreme_offset),
            "tensor(shape=[2, 1], dtype=I32, device=CPU, data=[[1], [4]])");
  extreme_offset.fill_(8);
  EXPECT_EQ(ytl::test::flat_values<int>(base_offset),
            (std::vector<int>{0, 8, 2, 3, 8, 5}));

  // narrow and unsqueeze must not traverse the extreme size-1 stride.
  auto narrowed = extreme.narrow(0, 0, 2);
  EXPECT_EQ(narrowed.strides(), (ytl::Shape{3, max}));
  auto narrowed_copy = ytl::zeros({2, 1}, ytl::DType::I32);
  narrowed_copy.copy_(narrowed);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(narrowed_copy),
            (std::vector<std::int32_t>{9, 9}));
  narrowed.fill_(11);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{11, 1, 2, 11, 4, 5}));

  auto unsqueezed = extreme.unsqueeze(0);
  EXPECT_EQ(unsqueezed.shape(), (ytl::Shape{1, 2, 1}));
  EXPECT_EQ(unsqueezed.strides(), (ytl::Shape{6, 3, max}));
  auto unsqueezed_copy = ytl::zeros({1, 2, 1}, ytl::DType::I32);
  unsqueezed_copy.copy_(unsqueezed);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(unsqueezed_copy),
            (std::vector<std::int32_t>{11, 11}));
  EXPECT_EQ(ytl::test::flat_values<int>(unsqueezed.clone()),
            (std::vector<int>{11, 11}));
  EXPECT_EQ(ytl::to_string(unsqueezed),
            "tensor(shape=[1, 2, 1], dtype=I32, device=CPU, "
            "data=[[[11], [11]]])");
  unsqueezed.fill_(12);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{12, 1, 2, 12, 4, 5}));
  auto middle_singleton = extreme.unsqueeze(1);
  EXPECT_EQ(middle_singleton.shape(), (ytl::Shape{2, 1, 1}));
  EXPECT_EQ(middle_singleton.strides(), (ytl::Shape{3, max, max}));
  EXPECT_EQ(ytl::test::flat_values<int>(middle_singleton),
            (std::vector<int>{12, 12}));
  middle_singleton.fill_(13);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{13, 1, 2, 13, 4, 5}));
}

TEST(Views, EmptyNarrowAndSliceNonZeroStart) {
  auto empty203 = ytl::zeros({2, 0, 3}, ytl::DType::F32);
  auto narrowed_row = empty203.narrow(0, 1, 1);
  EXPECT_EQ(narrowed_row.shape(), (ytl::Shape{1, 0, 3}));
  EXPECT_EQ(narrowed_row.strides(), (ytl::Shape{3, 3, 1}));
  EXPECT_EQ(narrowed_row.storage_offset(), 3);
  EXPECT_EQ(narrowed_row.numel(), 0);
  EXPECT_EQ(narrowed_row.data_ptr(), nullptr);
  EXPECT_NO_THROW(narrowed_row.fill_(2.0F));
  EXPECT_NO_THROW((void)narrowed_row.clone());
  EXPECT_NO_THROW((void)narrowed_row.contiguous());
  EXPECT_NO_THROW((void)narrowed_row.repr());

  auto sliced_row = empty203.slice(0, 1, 2);
  EXPECT_EQ(sliced_row.shape(), (ytl::Shape{1, 0, 3}));
  EXPECT_EQ(sliced_row.strides(), (ytl::Shape{3, 3, 1}));
  EXPECT_EQ(sliced_row.storage_offset(), 3);
  EXPECT_EQ(sliced_row.data_ptr(), nullptr);

  auto empty03 = ytl::zeros({0, 3}, ytl::DType::F32);
  auto sliced_col = empty03.slice(1, 1, 2);
  EXPECT_EQ(sliced_col.shape(), (ytl::Shape{0, 1}));
  EXPECT_EQ(sliced_col.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(sliced_col.storage_offset(), 1);
  EXPECT_EQ(sliced_col.data_ptr(), nullptr);
  auto narrowed_col = empty03.narrow(1, 1, 1);
  EXPECT_EQ(narrowed_col.shape(), (ytl::Shape{0, 1}));
  EXPECT_EQ(narrowed_col.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(narrowed_col.storage_offset(), 1);

  auto empty30 = ytl::zeros({3, 0}, ytl::DType::F32);
  auto narrowed_dim0 = empty30.narrow(0, 2, 1);
  EXPECT_EQ(narrowed_dim0.shape(), (ytl::Shape{1, 0}));
  EXPECT_EQ(narrowed_dim0.strides(), (ytl::Shape{1, 1}));
  EXPECT_EQ(narrowed_dim0.storage_offset(), 2);

  auto base = ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto narrow_empty = base.narrow(1, 2, 0);
  EXPECT_EQ(narrow_empty.shape(), (ytl::Shape{2, 0}));
  EXPECT_EQ(narrow_empty.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(narrow_empty.storage_offset(), 2);
  EXPECT_EQ(narrow_empty.data_ptr(), nullptr);
  auto sliced_empty = narrow_empty.slice(0, 2, 3);
  EXPECT_EQ(sliced_empty.shape(), (ytl::Shape{0, 0}));
  EXPECT_EQ(sliced_empty.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(sliced_empty.storage_offset(), 8);
  EXPECT_EQ(sliced_empty.numel(), 0);
  EXPECT_EQ(sliced_empty.data_ptr(), nullptr);
  sliced_empty.fill_(99);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{0, 1, 2, 3, 4, 5}));

  auto transposed_empty = empty03.transpose(0, 1);
  EXPECT_EQ(transposed_empty.shape(), (ytl::Shape{3, 0}));
  auto transposed_narrow = transposed_empty.narrow(0, 1, 2);
  EXPECT_EQ(transposed_narrow.shape(), (ytl::Shape{2, 0}));
  EXPECT_EQ(transposed_narrow.strides(), (ytl::Shape{1, 3}));
  EXPECT_EQ(transposed_narrow.storage_offset(), 1);
  EXPECT_EQ(transposed_narrow.data_ptr(), nullptr);
}

TEST(Views, EmptyTensorStrideSaturationAndSingletonSliceOverflow) {
  const auto max = std::numeric_limits<std::int64_t>::max();
  auto huge = ytl::zeros({0, max, max}, ytl::DType::F32);
  EXPECT_EQ(huge.shape(), (ytl::Shape{0, max, max}));
  EXPECT_EQ(huge.strides(), (ytl::Shape{max, max, 1}));
  EXPECT_EQ(huge.numel(), 0);
  EXPECT_TRUE(huge.is_contiguous());
  EXPECT_EQ(huge.data_ptr(), nullptr);
  auto huge_clone = huge.clone();
  EXPECT_EQ(huge_clone.shape(), huge.shape());
  EXPECT_EQ(huge_clone.strides(), huge.strides());
  auto huge_unsqueezed = huge.unsqueeze(1);
  EXPECT_EQ(huge_unsqueezed.shape(), (ytl::Shape{0, 1, max, max}));
  EXPECT_EQ(huge_unsqueezed.strides(), (ytl::Shape{max, max, max, 1}));
  auto huge_slice = huge.slice(1, 1, 2, 1);
  EXPECT_EQ(huge_slice.shape(), (ytl::Shape{0, 1, max}));
  EXPECT_EQ(huge_slice.strides(), (ytl::Shape{max, max, 1}));
  EXPECT_EQ(huge_slice.storage_offset(), max);
  EXPECT_EQ(huge_slice.data_ptr(), nullptr);

  auto base = ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto transposed = base.transpose(0, 1); // shape (3,2), strides (1,3)
  auto extreme = transposed.slice(1, 0, 1, max);
  ASSERT_EQ(extreme.shape(), (ytl::Shape{3, 1}));
  EXPECT_EQ(extreme.strides(), (ytl::Shape{1, max}));
  EXPECT_EQ(extreme.storage_offset(), 0);
  EXPECT_EQ(ytl::test::flat_values<int>(extreme),
            (std::vector<int>{0, 1, 2}));
  auto extreme_offset = transposed.slice(1, 1, 2, max);
  ASSERT_EQ(extreme_offset.shape(), (ytl::Shape{3, 1}));
  EXPECT_EQ(extreme_offset.strides(), (ytl::Shape{1, max}));
  EXPECT_EQ(extreme_offset.storage_offset(), 3);
  EXPECT_EQ(ytl::test::flat_values<int>(extreme_offset),
            (std::vector<int>{3, 4, 5}));
}

TEST(Views, ErrorContextIncludesOpShapeDTypeDevice) {
  auto base = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {2, 3});
  try {
    (void)base.slice(0, 0, 2, 0);
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "Tensor::slice");
    EXPECT_EQ(error.shape(), "(2,3)");
    EXPECT_EQ(error.dtype(), "I32");
    EXPECT_EQ(error.device(), "CPU");
    EXPECT_TRUE(ytl::test::error_contains(error, "op=Tensor::slice"));
    EXPECT_TRUE(ytl::test::error_contains(error, "shape=(2,3)"));
    EXPECT_TRUE(ytl::test::error_contains(error, "dtype=I32"));
    EXPECT_TRUE(ytl::test::error_contains(error, "device=CPU"));
  }
  try {
    (void)base.narrow(2, 0, 1);
    FAIL() << "expected IndexError";
  } catch (const ytl::IndexError &error) {
    EXPECT_EQ(error.op(), "Tensor::narrow");
    EXPECT_EQ(error.shape(), "(2,3)");
    EXPECT_EQ(error.dtype(), "I32");
    EXPECT_EQ(error.device(), "CPU");
  }
}
