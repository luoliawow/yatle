#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/ops/matmul.hpp"
#include "ytl/ops/reduce.hpp"
#include "ytl/tensor.hpp"
#include "../tensor/test_utils.hpp"

TEST(Matmul, ShapesAndValues) {
  auto lhs = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
  auto rhs = ytl::from_vector(std::vector<float>{7, 8, 9, 10, 11, 12}, {3, 2});
  auto product = ytl::ops::matmul(lhs, rhs);
  EXPECT_EQ(product.shape(), (ytl::Shape{2, 2}));
  EXPECT_EQ(ytl::test::flat_values<float>(product),
            (std::vector<float>{58, 64, 139, 154}));

  auto vector = ytl::from_vector(std::vector<float>{1, 2, 3}, {3});
  auto dot = ytl::ops::matmul(vector, vector);
  EXPECT_EQ(dot.shape(), ytl::Shape{});
  EXPECT_EQ(dot.item<float>(), 14.0F);
  auto mat_vec = ytl::ops::matmul(lhs, vector);
  EXPECT_EQ(mat_vec.shape(), (ytl::Shape{2}));
  EXPECT_EQ(ytl::test::flat_values<float>(mat_vec), (std::vector<float>{14, 32}));
  auto vec_mat = ytl::ops::matmul(vector, lhs.transpose(0, 1));
  EXPECT_EQ(vec_mat.shape(), (ytl::Shape{2}));
  EXPECT_EQ(ytl::test::flat_values<float>(vec_mat), (std::vector<float>{14, 32}));

  auto batched_lhs =
      ytl::from_vector(std::vector<float>{1, 2, 3, 4}, {2, 1, 2});
  auto batched_rhs = ytl::from_vector(std::vector<float>{1, 0, 0, 1, 2, 0},
                                      {1, 2, 3});
  auto batched = ytl::ops::matmul(batched_lhs, batched_rhs);
  EXPECT_EQ(batched.shape(), (ytl::Shape{2, 1, 3}));
  EXPECT_EQ(ytl::test::flat_values<float>(batched),
            (std::vector<float>{3, 4, 0, 7, 8, 0}));

  auto int_lhs = ytl::from_vector(std::vector<std::int32_t>{1, 2, 3, 4}, {2, 2});
  auto int_rhs = ytl::from_vector(std::vector<std::int32_t>{5, 6, 7, 8}, {2, 2});
  auto int_product = ytl::ops::matmul(int_lhs, int_rhs);
  EXPECT_EQ(int_product.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(int_product),
            (std::vector<std::int32_t>{19, 22, 43, 50}));

  auto empty_product = ytl::ops::matmul(ytl::zeros({2, 0}, ytl::DType::F32),
                                        ytl::zeros({0, 3}, ytl::DType::F32));
  EXPECT_EQ(empty_product.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(ytl::test::flat_values<float>(empty_product),
            (std::vector<float>{0, 0, 0, 0, 0, 0}));
  auto empty_dot = ytl::ops::matmul(ytl::zeros({0}, ytl::DType::F32),
                                    ytl::zeros({0}, ytl::DType::F32));
  EXPECT_EQ(empty_dot.shape(), ytl::Shape{});
  EXPECT_EQ(empty_dot.item<float>(), 0.0F);
}

TEST(Matmul, ErrorsAndDtype) {
  auto f32 = ytl::zeros({2, 2}, ytl::DType::F32);
  auto f64 = ytl::zeros({2, 2}, ytl::DType::F64);
  EXPECT_THROW((void)ytl::ops::matmul(f32, f64), ytl::DTypeError);
  EXPECT_THROW((void)ytl::ops::matmul(ytl::zeros({2, 2}, ytl::DType::Bool),
                                      ytl::zeros({2, 2}, ytl::DType::Bool)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::ops::matmul(ytl::zeros({}, ytl::DType::F32), f32),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::ops::matmul(ytl::zeros({2, 3}, ytl::DType::F32),
                                      ytl::zeros({4, 2}, ytl::DType::F32)),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::ops::matmul(ytl::zeros({2, 2, 3}, ytl::DType::F32),
                                      ytl::zeros({3, 2, 2}, ytl::DType::F32)),
               ytl::ShapeError);
}

TEST(Reduce, DtypesAndShapes) {
  auto i32 = ytl::from_vector(std::vector<std::int32_t>{1, 2, 3, 4, 5, 6},
                              {2, 3});
  auto summed = ytl::ops::sum(i32);
  EXPECT_EQ(summed.dtype(), ytl::DType::I64);
  EXPECT_EQ(summed.shape(), ytl::Shape{});
  EXPECT_EQ(summed.item<std::int64_t>(), 21);
  auto sum_dim0 = ytl::ops::sum(i32, 0);
  EXPECT_EQ(sum_dim0.shape(), (ytl::Shape{3}));
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(sum_dim0),
            (std::vector<std::int64_t>{5, 7, 9}));
  auto sum_dims_keep = ytl::ops::sum(i32, ytl::Shape{0, 1}, true);
  EXPECT_EQ(sum_dims_keep.shape(), (ytl::Shape{1, 1}));
  EXPECT_EQ(sum_dims_keep.item<std::int64_t>(), 21);

  auto f32 = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
  auto mean_dim1 = ytl::ops::mean(f32, 1);
  EXPECT_EQ(mean_dim1.shape(), (ytl::Shape{2}));
  EXPECT_EQ(ytl::test::flat_values<float>(mean_dim1),
            (std::vector<float>{2.0F, 5.0F}));
  EXPECT_THROW((void)ytl::ops::mean(i32), ytl::DTypeError);

  auto max_dim1 = ytl::ops::max(f32, 1);
  EXPECT_EQ(ytl::test::flat_values<float>(max_dim1),
            (std::vector<float>{3.0F, 6.0F}));
  auto min_dims = ytl::ops::min(f32, ytl::Shape{0, 1});
  EXPECT_EQ(min_dims.shape(), ytl::Shape{});
  EXPECT_EQ(min_dims.item<float>(), 1.0F);
  auto argmax_dim1 = ytl::ops::argmax(f32, 1);
  EXPECT_EQ(argmax_dim1.dtype(), ytl::DType::I64);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(argmax_dim1),
            (std::vector<std::int64_t>{2, 2}));
  EXPECT_THROW((void)ytl::ops::argmax(ytl::zeros({2}, ytl::DType::Bool)),
               ytl::DTypeError);

  auto ties = ytl::from_vector(std::vector<std::int32_t>{1, 3, 3}, {3});
  EXPECT_EQ(ytl::ops::argmax(ties).item<std::int64_t>(), 1);
  auto nan_tensor = ytl::from_vector(
      std::vector<double>{1.0, std::numeric_limits<double>::quiet_NaN(), 3.0},
      {3});
  EXPECT_TRUE(std::isnan(ytl::ops::max(nan_tensor).item<double>()));
  EXPECT_EQ(ytl::ops::argmax(nan_tensor).item<std::int64_t>(), 1);
}

TEST(Reduce, ReducedDimsAndEmptyErrors) {
  auto f32 = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
  EXPECT_EQ(ytl::ops::sum(f32, ytl::Shape{}).shape(), ytl::Shape{});
  auto empty_dims_keep = ytl::ops::sum(f32, ytl::Shape{}, true);
  EXPECT_EQ(empty_dims_keep.shape(), (ytl::Shape{1, 1}));
  EXPECT_THROW((void)ytl::ops::sum(f32, 2), ytl::IndexError);
  EXPECT_THROW((void)ytl::ops::sum(f32, ytl::Shape{0, -2}),
               ytl::IndexError);

  auto empty_tensor = ytl::zeros({2, 0}, ytl::DType::F32);
  EXPECT_EQ(ytl::ops::sum(empty_tensor).item<float>(), 0.0F);
  EXPECT_TRUE(std::isnan(ytl::ops::mean(empty_tensor).item<float>()));
  auto sum_empty_dim0 = ytl::ops::sum(empty_tensor, 0);
  EXPECT_EQ(sum_empty_dim0.shape(), (ytl::Shape{0}));
  EXPECT_THROW((void)ytl::ops::max(empty_tensor), ytl::ShapeError);
  EXPECT_THROW((void)ytl::ops::min(empty_tensor), ytl::ShapeError);
  EXPECT_THROW((void)ytl::ops::argmax(empty_tensor), ytl::ShapeError);
  EXPECT_THROW((void)ytl::ops::max(empty_tensor, 1), ytl::IndexError);
  EXPECT_THROW((void)ytl::ops::argmax(empty_tensor, 1), ytl::IndexError);

  auto scalar = ytl::from_vector(std::vector<double>{3.5}, {});
  EXPECT_EQ(ytl::ops::sum(scalar, 0).item<double>(), 3.5);
  EXPECT_EQ(ytl::ops::argmax(scalar, 0).item<std::int64_t>(), 0);
  EXPECT_THROW((void)ytl::ops::sum(scalar, 1), ytl::IndexError);
  EXPECT_EQ(ytl::ops::sum(scalar, ytl::Shape{}).item<double>(), 3.5);
  EXPECT_EQ(ytl::ops::sum(scalar, ytl::Shape{0}).item<double>(), 3.5);
  EXPECT_THROW((void)ytl::ops::sum(scalar, ytl::Shape{0, -1}),
               ytl::IndexError);
  EXPECT_THROW((void)ytl::ops::mean(scalar, ytl::Shape{0, 0}),
               ytl::IndexError);
  EXPECT_THROW((void)ytl::ops::max(scalar, ytl::Shape{0, -1}),
               ytl::IndexError);
  EXPECT_THROW((void)ytl::ops::min(scalar, ytl::Shape{-1, 0}),
               ytl::IndexError);
}
