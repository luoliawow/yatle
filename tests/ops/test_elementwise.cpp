#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/ops/elementwise.hpp"
#include "ytl/tensor.hpp"
#include "../tensor/test_utils.hpp"

TEST(Elementwise, AddBroadcastAndNonContiguous) {
  auto lhs = ytl::from_vector(std::vector<float>{1.0F, 2.0F, 3.0F}, {1, 3});
  auto rhs = ytl::from_vector(std::vector<float>{10.0F, 20.0F, 30.0F, 40.0F},
                              {4, 1});
  auto result = ytl::add(lhs, rhs);
  EXPECT_EQ(result.shape(), (ytl::Shape{4, 3}));
  EXPECT_EQ(result.dtype(), ytl::DType::F32);
  EXPECT_TRUE(result.is_contiguous());
  EXPECT_EQ(ytl::test::flat_values<float>(result),
            (std::vector<float>{11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42,
                                43}));

  auto base = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
  auto transposed = base.transpose(0, 1);
  auto add_result = ytl::add(transposed, 10.0F);
  EXPECT_EQ(add_result.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(ytl::test::flat_values<float>(add_result),
            (std::vector<float>{11, 14, 12, 15, 13, 16}));
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{1, 2, 3, 4, 5, 6}));

  auto scalar = ytl::from_vector(std::vector<float>{4.0F}, {});
  auto zero_dim = ytl::mul(scalar, scalar);
  EXPECT_EQ(zero_dim.shape(), ytl::Shape{});
  EXPECT_EQ(zero_dim.item<float>(), 16.0F);
  auto one_d = ytl::from_vector(std::vector<float>{1.0F, 2.0F, 3.0F}, {3});
  auto zero_dim_broadcast = ytl::add(scalar, one_d);
  EXPECT_EQ(zero_dim_broadcast.shape(), (ytl::Shape{3}));
  EXPECT_EQ(ytl::test::flat_values<float>(zero_dim_broadcast),
            (std::vector<float>{5.0F, 6.0F, 7.0F}));
  auto ops_alias_add = ytl::ops::add(scalar, 2.0F);
  EXPECT_EQ(ops_alias_add.item<float>(), 6.0F);
  auto ops_alias_sub = ytl::ops::sub(scalar, 1.0F);
  EXPECT_EQ(ops_alias_sub.item<float>(), 3.0F);
  auto ops_alias_mul = ytl::ops::mul(scalar, 3.0F);
  EXPECT_EQ(ops_alias_mul.item<float>(), 12.0F);
  auto ops_alias_div = ytl::ops::div(scalar, 2.0F);
  EXPECT_EQ(ops_alias_div.item<float>(), 2.0F);

  auto empty = ytl::zeros({0, 3}, ytl::DType::F64);
  auto empty_results = ytl::div(empty, ytl::ones({1, 3}, ytl::DType::F64));
  EXPECT_EQ(empty_results.shape(), (ytl::Shape{0, 3}));
  EXPECT_EQ(empty_results.dtype(), ytl::DType::F64);
  EXPECT_EQ(empty_results.numel(), 0);
}

TEST(Elementwise, DtypePromotionAndBooleanSemantics) {
  auto i32 = ytl::from_vector(std::vector<std::int32_t>{1, 2}, {2});
  auto f32 = ytl::from_vector(std::vector<float>{0.5F, 4.0F}, {2});
  auto mixed = ytl::add(i32, f32);
  EXPECT_EQ(mixed.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(mixed),
            (std::vector<float>{1.5F, 6.0F}));

  auto bool_a = ytl::from_vector(std::vector<bool>{true, false}, {2});
  auto bool_b = ytl::from_vector(std::vector<bool>{true, true}, {2});
  auto bool_add = ytl::add(bool_a, bool_b);
  EXPECT_EQ(bool_add.dtype(), ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_add),
            (std::vector<bool>{true, true}));
  auto bool_mul = ytl::mul(bool_a, bool_b);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_mul),
            (std::vector<bool>{true, false}));
  EXPECT_THROW((void)ytl::sub(bool_a, bool_b), ytl::DTypeError);

  auto int_div = ytl::div(i32, ytl::from_vector(std::vector<std::int32_t>{2, 0},
                                                {2}));
  EXPECT_EQ(int_div.dtype(), ytl::DType::F32);
  const auto div_values = ytl::test::flat_values<float>(int_div);
  EXPECT_FLOAT_EQ(div_values[0], 0.5F);
  EXPECT_TRUE(std::isinf(div_values[1]));

  auto bool_div = ytl::div(bool_a, bool_b);
  EXPECT_EQ(bool_div.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(bool_div),
            (std::vector<float>{1.0F, 0.0F}));

  auto int_zero = ytl::from_vector(
      std::vector<std::int32_t>{1, 0, -1, 5}, {4});
  auto int_denominator_zero = ytl::zeros({4}, ytl::DType::I32);
  auto int_div_zero = ytl::div(int_zero, int_denominator_zero);
  EXPECT_EQ(int_div_zero.dtype(), ytl::DType::F32);
  const auto int_div_values = ytl::test::flat_values<float>(int_div_zero);
  EXPECT_TRUE(std::isinf(int_div_values[0]));
  EXPECT_GT(int_div_values[0], 0.0F);
  EXPECT_TRUE(std::isnan(int_div_values[1]));
  EXPECT_TRUE(std::isinf(int_div_values[2]));
  EXPECT_LT(int_div_values[2], 0.0F);
  EXPECT_GT(int_div_values[3], 0.0F);
}

TEST(Elementwise, ScalarWrappedRulesAndSides) {
  auto f32 = ytl::from_vector(std::vector<float>{2.0F, 3.0F}, {2});
  auto f32_add = ytl::add(f32, 1.5);
  EXPECT_EQ(f32_add.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(f32_add),
            (std::vector<float>{3.5F, 4.5F}));

  auto i32 = ytl::from_vector(std::vector<std::int32_t>{2, 3}, {2});
  auto i32_add = ytl::add(i32, 1);
  EXPECT_EQ(i32_add.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i32_add),
            (std::vector<std::int32_t>{3, 4}));
  auto i32_wrapped = ytl::add(i32, std::int64_t{1} << 40);
  EXPECT_EQ(i32_wrapped.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i32_wrapped),
            (std::vector<std::int32_t>{2, 3}));
  auto i32_float = ytl::add(i32, 1.0);
  EXPECT_EQ(i32_float.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(i32_float),
            (std::vector<float>{3.0F, 4.0F}));

  auto bool_t = ytl::from_vector(std::vector<bool>{true, false}, {2});
  auto bool_int = ytl::add(bool_t, 1);
  EXPECT_EQ(bool_int.dtype(), ytl::DType::I64);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(bool_int),
            (std::vector<std::int64_t>{2, 1}));
  EXPECT_THROW((void)ytl::sub(f32, true), ytl::DTypeError);

  auto left_sub = ytl::sub(10, i32);
  EXPECT_EQ(left_sub.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(left_sub),
            (std::vector<std::int32_t>{8, 7}));
  auto f64 = ytl::from_vector(std::vector<double>{2.0, 3.0}, {2});
  auto left_div = ytl::div(12.0, f64);
  EXPECT_EQ(left_div.dtype(), ytl::DType::F64);
  EXPECT_EQ(ytl::test::flat_values<double>(left_div),
            (std::vector<double>{6.0, 4.0}));
  auto f32_div = ytl::div(12.0, f32);
  EXPECT_EQ(f32_div.dtype(), ytl::DType::F32);
}

TEST(Elementwise, EmptyTensorAndErrorContext) {
  auto empty = ytl::zeros({0}, ytl::DType::F32);
  auto scalar_result = ytl::add(empty, 1.0F);
  EXPECT_EQ(scalar_result.numel(), 0);

  auto lhs = ytl::zeros({2, 3}, ytl::DType::F32);
  auto rhs = ytl::zeros({4, 3}, ytl::DType::F32);
  try {
    (void)ytl::add(lhs, rhs);
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "add");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
    EXPECT_TRUE(ytl::test::error_contains(error, "broadcastable"));
  }

  try {
    (void)ytl::sub(ytl::zeros({1}, ytl::DType::Bool),
                   ytl::zeros({1}, ytl::DType::Bool));
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "sub");
    EXPECT_FALSE(error.dtype().empty());
  }
}

TEST(Views, ResolveShapeEmptyExtremeExtents) {
  auto empty = ytl::zeros({0, 1}, ytl::DType::F32);
  const std::int64_t extreme = std::numeric_limits<std::int64_t>::max();
  auto viewed = empty.view({0, extreme, extreme});
  EXPECT_EQ(viewed.shape(), (ytl::Shape{0, extreme, extreme}));
  EXPECT_EQ(viewed.numel(), 0);
  auto reshaped = empty.reshape({extreme, extreme, 0});
  EXPECT_EQ(reshaped.shape(), (ytl::Shape{extreme, extreme, 0}));
  EXPECT_EQ(reshaped.numel(), 0);
  EXPECT_THROW((void)empty.view({0, extreme, extreme, -1}), ytl::ShapeError);
}
