#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "ytl/core/error.hpp"
#include "ytl/ops/activations.hpp"
#include "ytl/ops/unary.hpp"
#include "ytl/tensor.hpp"
#include "../tensor/test_utils.hpp"

TEST(Unary, NegAbsBoundsAndBoolErrors) {
  auto i32 = ytl::from_vector(
      std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(), -3,
                                0, 4},
      {4});
  auto negated = ytl::ops::neg(i32);
  EXPECT_EQ(negated.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(negated),
            (std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(),
                                       3, 0, -4}));
  auto absolute = ytl::ops::abs(i32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(absolute),
            (std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(),
                                       3, 0, 4}));

  auto f = ytl::from_vector(std::vector<double>{-2.5, 0.0, 3.5}, {3});
  EXPECT_EQ(ytl::test::flat_values<double>(ytl::ops::abs(f)),
            (std::vector<double>{2.5, 0.0, 3.5}));
  auto bool_t = ytl::from_vector(std::vector<bool>{true, false}, {2});
  try {
    (void)ytl::ops::neg(bool_t);
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "neg");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
  }
  EXPECT_THROW((void)ytl::ops::abs(bool_t), ytl::DTypeError);

  // Integer negation/abs wrap deterministically (no UB) at I64 minimum.
  auto i64_min = ytl::from_vector(
      std::vector<std::int64_t>{std::numeric_limits<std::int64_t>::min()}, {1});
  EXPECT_EQ(ytl::ops::neg(i64_min).item<std::int64_t>(),
            std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(ytl::ops::abs(i64_min).item<std::int64_t>(),
            std::numeric_limits<std::int64_t>::min());
}

TEST(Unary, TranscendentalDtypeAndSpecialValues) {
  auto i32 = ytl::from_vector(std::vector<std::int32_t>{1, 4, 0}, {3});
  auto exp_i32 = ytl::ops::exp(i32);
  EXPECT_EQ(exp_i32.dtype(), ytl::DType::F32);
  auto sqrt_i32 = ytl::ops::sqrt(i32);
  EXPECT_EQ(sqrt_i32.dtype(), ytl::DType::F32);
  EXPECT_FLOAT_EQ(ytl::test::flat_values<float>(sqrt_i32)[0], 1.0F);
  EXPECT_FLOAT_EQ(ytl::test::flat_values<float>(sqrt_i32)[1], 2.0F);
  EXPECT_FLOAT_EQ(ytl::test::flat_values<float>(sqrt_i32)[2], 0.0F);

  auto f64 = ytl::from_vector(std::vector<double>{-1.0, 0.0, 1.0}, {3});
  auto log_f64 = ytl::ops::log(f64);
  EXPECT_EQ(log_f64.dtype(), ytl::DType::F64);
  const auto log_values = ytl::test::flat_values<double>(log_f64);
  EXPECT_TRUE(std::isnan(log_values[0]));
  EXPECT_TRUE(std::isinf(log_values[1]));
  EXPECT_LT(log_values[1], 0.0);
  EXPECT_DOUBLE_EQ(log_values[2], 0.0);
  const auto sqrt_values = ytl::test::flat_values<double>(ytl::ops::sqrt(f64));
  EXPECT_TRUE(std::isnan(sqrt_values[0]));

  auto bool_t = ytl::from_vector(std::vector<bool>{true, false}, {2});
  auto exp_bool = ytl::ops::exp(bool_t);
  EXPECT_EQ(exp_bool.dtype(), ytl::DType::F32);
  EXPECT_FLOAT_EQ(ytl::test::flat_values<float>(exp_bool)[1], 1.0F);
}

TEST(Unary, PowTensorAndScalarRules) {
  auto base = ytl::from_vector(std::vector<std::int32_t>{2, 3, -2}, {3});
  auto exponent = ytl::from_vector(std::vector<std::int32_t>{2, 2, 2}, {3});
  auto squared = ytl::ops::pow(base, exponent);
  EXPECT_EQ(squared.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(squared),
            (std::vector<std::int32_t>{4, 9, 4}));
  auto float_exp = ytl::ops::pow(
      base, ytl::from_vector(std::vector<float>{0.5F, 1.0F, 1.0F}, {3}));
  EXPECT_EQ(float_exp.dtype(), ytl::DType::F32);

  auto scalar_int = ytl::ops::pow(base, 2);
  EXPECT_EQ(scalar_int.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(scalar_int),
            (std::vector<std::int32_t>{4, 9, 4}));
  auto scalar_float = ytl::ops::pow(base, 2.0);
  EXPECT_EQ(scalar_float.dtype(), ytl::DType::F32);
  EXPECT_THROW((void)ytl::ops::pow(base, -1), ytl::Error);
  auto i32_pair = ytl::from_vector(std::vector<std::int32_t>{2, 3}, {2});
  auto i32_boundary = ytl::ops::pow(i32_pair, std::int64_t{2147483647});
  EXPECT_EQ(i32_boundary.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i32_boundary),
            (std::vector<std::int32_t>{0, -1431655765}));
  try {
    (void)ytl::ops::pow(i32_pair, std::int64_t{1} << 40);
    FAIL() << "expected overflow Error";
  } catch (const ytl::Error &error) {
    EXPECT_EQ(error.op(), "pow");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
  }
  EXPECT_THROW((void)ytl::ops::pow(i32_pair, std::int64_t{1} << 31),
               ytl::Error);
  EXPECT_THROW((void)ytl::ops::pow(i32_pair,
                                   std::numeric_limits<std::int32_t>::min()),
               ytl::Error);
  auto i64_pair = ytl::from_vector(std::vector<std::int64_t>{2, 3}, {2});
  EXPECT_EQ(ytl::ops::pow(i64_pair, std::int64_t{1} << 40)
                .dtype(),
            ytl::DType::I64);

  auto bool_t = ytl::from_vector(std::vector<bool>{true, false}, {2});
  auto bool_pow = ytl::ops::pow(bool_t, true);
  EXPECT_EQ(bool_pow.dtype(), ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_pow),
            (std::vector<bool>{true, false}));
  EXPECT_THROW((void)ytl::ops::pow(bool_t, bool_t), ytl::DTypeError);

  auto empty = ytl::zeros({0}, ytl::DType::F64);
  EXPECT_EQ(ytl::ops::pow(empty, 2.0).numel(), 0);
}

TEST(Unary, ActivationSemanticsAndStability) {
  auto i32 = ytl::from_vector(std::vector<std::int32_t>{-2, 0, 3}, {3});
  auto relu_i32 = ytl::ops::relu(i32);
  EXPECT_EQ(relu_i32.dtype(), ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(relu_i32),
            (std::vector<std::int32_t>{0, 0, 3}));
  auto bool_t = ytl::from_vector(std::vector<bool>{true}, {1});
  try {
    (void)ytl::ops::relu(bool_t);
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "relu");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
  }

  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto special = ytl::from_vector(
      std::vector<float>{1e38F, -1e38F, 100.0F, -100.0F, nan}, {5});
  auto relu_special = ytl::ops::relu(special);
  const auto relu_values = ytl::test::flat_values<float>(relu_special);
  EXPECT_FLOAT_EQ(relu_values[0], 1e38F);
  EXPECT_FLOAT_EQ(relu_values[1], 0.0F);
  EXPECT_TRUE(std::isnan(relu_values[4]));

  auto sigmoid_special = ytl::ops::sigmoid(special);
  const auto sigmoid_values = ytl::test::flat_values<float>(sigmoid_special);
  EXPECT_FLOAT_EQ(sigmoid_values[0], 1.0F);
  EXPECT_FLOAT_EQ(sigmoid_values[1], 0.0F);
  EXPECT_NEAR(sigmoid_values[2], 1.0F, 1e-5F);
  EXPECT_NEAR(sigmoid_values[3], 0.0F, 1e-5F);
  EXPECT_TRUE(std::isnan(sigmoid_values[4]));

  auto tanh_special = ytl::ops::tanh(special);
  const auto tanh_values = ytl::test::flat_values<float>(tanh_special);
  EXPECT_FLOAT_EQ(tanh_values[0], 1.0F);
  EXPECT_FLOAT_EQ(tanh_values[1], -1.0F);
  EXPECT_TRUE(std::isnan(tanh_values[4]));

  auto int_sigmoid = ytl::ops::sigmoid(i32);
  EXPECT_EQ(int_sigmoid.dtype(), ytl::DType::F32);
  auto non_contiguous = ytl::from_vector(
                             std::vector<double>{1.0, -2.0, 3.0, -4.0}, {2, 2})
                             .transpose(0, 1);
  auto relu_nc = ytl::ops::relu(non_contiguous);
  EXPECT_EQ(relu_nc.shape(), (ytl::Shape{2, 2}));
  EXPECT_EQ(ytl::test::flat_values<double>(relu_nc),
            (std::vector<double>{1.0, 3.0, 0.0, 0.0}));
  auto zero_dim = ytl::from_vector(std::vector<float>{-1.0F}, {});
  EXPECT_EQ(ytl::ops::relu(zero_dim).item<float>(), 0.0F);
  auto empty = ytl::zeros({0, 2}, ytl::DType::F64);
  EXPECT_EQ(ytl::ops::tanh(empty).shape(), (ytl::Shape{0, 2}));
}

TEST(Unary, ErrorContextAndEmptyShapes) {
  auto tensor = ytl::zeros({2, 3}, ytl::DType::F32);
  try {
    (void)ytl::ops::pow(tensor, ytl::zeros({4, 3}, ytl::DType::F32));
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "pow");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
  }
  try {
    (void)ytl::ops::pow(ytl::zeros({2, 3}, ytl::DType::I32), -1);
    FAIL() << "expected Error for negative exponent";
  } catch (const ytl::Error &error) {
    EXPECT_EQ(error.op(), "pow");
    EXPECT_FALSE(error.shape().empty());
    EXPECT_FALSE(error.dtype().empty());
    EXPECT_FALSE(error.device().empty());
  }
}
