#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "test_utils.hpp"
#include "ytl/core/dtype.hpp"
#include "ytl/core/error.hpp"
#include "ytl/device.hpp"
#include "ytl/tensor.hpp"

TEST(DTypeDispatch, VisitAllSupportedTypes) {
  const ytl::DType types[] = {ytl::DType::F32, ytl::DType::F64,
                              ytl::DType::I64, ytl::DType::I32,
                              ytl::DType::Bool};
  const std::string expected[] = {"float", "double", "int64", "int32", "bool"};
  for (std::size_t i = 0; i < 5; ++i) {
    const std::string name = ytl::visit_dtype(types[i], [](auto value) {
      using T = decltype(value);
      if constexpr (std::is_same_v<T, float>) {
        return std::string{"float"};
      } else if constexpr (std::is_same_v<T, double>) {
        return std::string{"double"};
      } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return std::string{"int64"};
      } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return std::string{"int32"};
      } else {
        return std::string{"bool"};
      }
    });
    EXPECT_EQ(name, expected[i]);
  }
}

TEST(DTypeDispatch, InvalidDTypeThrowsWithContext) {
  const auto invalid = static_cast<ytl::DType>(99);
  try {
    (void)ytl::visit_dtype(invalid, [](auto) { return 0; });
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "dtype::visit");
    EXPECT_TRUE(ytl::test::error_contains(error, "dtype::visit"));
    EXPECT_TRUE(ytl::test::error_contains(error, "99"));
    EXPECT_THROW(throw error, ytl::Error);
  }
}

TEST(DTypeDispatch, CompileTimeTypeMappings) {
  static_assert(std::is_same_v<ytl::cpp_type_t<ytl::DType::F32>, float>);
  static_assert(std::is_same_v<ytl::cpp_type_t<ytl::DType::F64>, double>);
  static_assert(
      std::is_same_v<ytl::cpp_type_t<ytl::DType::I64>, std::int64_t>);
  static_assert(
      std::is_same_v<ytl::cpp_type_t<ytl::DType::I32>, std::int32_t>);
  static_assert(std::is_same_v<ytl::cpp_type_t<ytl::DType::Bool>, bool>);
  EXPECT_EQ(std::string(ytl::name(ytl::Device::CPU)), "CPU");
  EXPECT_TRUE(ytl::is_valid(ytl::Device::CPU));
  EXPECT_FALSE(ytl::is_valid(static_cast<ytl::Device>(7)));
}

TEST(DTypeDispatch, ExplicitScalarConversionRules) {
  // Bool targets: non-zero -> true, zero -> false (including NaN).
  EXPECT_FALSE(ytl::convert_scalar<bool>(0));
  EXPECT_FALSE(ytl::convert_scalar<bool>(0.0));
  EXPECT_TRUE(ytl::convert_scalar<bool>(3.5));
  EXPECT_TRUE(ytl::convert_scalar<bool>(-0.25));
  EXPECT_TRUE(ytl::convert_scalar<bool>(2));
  EXPECT_TRUE(ytl::convert_scalar<bool>(
      std::numeric_limits<double>::quiet_NaN()));
  EXPECT_FALSE(ytl::convert_scalar<bool>(false));
  EXPECT_TRUE(ytl::convert_scalar<bool>(true));

  // Bool sources -> 0/1.
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(false), 0);
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(true), 1);
  EXPECT_EQ(ytl::convert_scalar<double>(true), 1.0);
  EXPECT_EQ(ytl::convert_scalar<float>(false), 0.0F);

  // Floating -> integral truncates toward zero.
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(3.9F), 3);
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(-3.9F), -3);
  EXPECT_EQ(ytl::convert_scalar<std::int64_t>(2.5), 2);
  EXPECT_EQ(ytl::convert_scalar<std::int64_t>(-2.5), -2);

  // NaN and out-of-range floating -> integral are deterministic and safe.
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(
                std::numeric_limits<float>::quiet_NaN()),
            0);
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(
                std::numeric_limits<float>::infinity()),
            std::numeric_limits<std::int32_t>::max());
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(
                -std::numeric_limits<float>::infinity()),
            std::numeric_limits<std::int32_t>::min());
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(1e30F),
            std::numeric_limits<std::int32_t>::max());
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(-1e30F),
            std::numeric_limits<std::int32_t>::min());
  EXPECT_EQ(ytl::convert_scalar<std::int64_t>(
                std::numeric_limits<double>::infinity()),
            std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(ytl::convert_scalar<std::int64_t>(
                -std::numeric_limits<double>::infinity()),
            std::numeric_limits<std::int64_t>::min());

  // Integral -> integral is modulo 2^width (deterministic).
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(std::int64_t{300}), 300);
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(
                std::int64_t{0x1'0000'0000LL}),
            0);
  EXPECT_EQ(ytl::convert_scalar<std::int32_t>(std::int64_t{-1}), -1);

  // Integral / floating widening.
  EXPECT_FLOAT_EQ(ytl::convert_scalar<float>(std::int32_t{-7}), -7.0F);
  EXPECT_DOUBLE_EQ(ytl::convert_scalar<double>(std::int64_t{42}), 42.0);
  EXPECT_FLOAT_EQ(ytl::convert_scalar<float>(2.25), 2.25F);

  // Floating -> narrower floating: deterministic IEEE overflow/NaN handling.
  EXPECT_TRUE(std::isinf(ytl::convert_scalar<float>(1e300)));
  EXPECT_GT(ytl::convert_scalar<float>(1e300), 0.0F);
  EXPECT_TRUE(std::isinf(ytl::convert_scalar<float>(-1e300)));
  EXPECT_LT(ytl::convert_scalar<float>(-1e300), 0.0F);
  EXPECT_FLOAT_EQ(
      ytl::convert_scalar<float>(3.4028234663852886e38),
      std::numeric_limits<float>::max());
  EXPECT_TRUE(std::isnan(ytl::convert_scalar<float>(
      std::numeric_limits<double>::quiet_NaN())));
  EXPECT_EQ(ytl::convert_scalar<float>(
                std::numeric_limits<double>::infinity()),
            std::numeric_limits<float>::infinity());
  EXPECT_EQ(ytl::convert_scalar<float>(
                -std::numeric_limits<double>::infinity()),
            -std::numeric_limits<float>::infinity());
  EXPECT_DOUBLE_EQ(ytl::convert_scalar<double>(0.1F), 0.10000000149011612);
}

TEST(DTypeDispatch, PromotionTableRemainsStable) {
  EXPECT_EQ(ytl::promote(ytl::DType::Bool, ytl::DType::F32), ytl::DType::F32);
  EXPECT_EQ(ytl::promote(ytl::DType::I32, ytl::DType::I64), ytl::DType::I64);
  EXPECT_EQ(ytl::promote(ytl::DType::F32, ytl::DType::I64), ytl::DType::F32);
  EXPECT_EQ(ytl::promote(ytl::DType::Bool, ytl::DType::Bool),
            ytl::DType::Bool);
}

TEST(DTypeDispatch, PromoteRejectsInvalidDTypeWithContext) {
  const auto invalid = static_cast<ytl::DType>(99);
  try {
    (void)ytl::promote(invalid, ytl::DType::F32);
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "promote");
    EXPECT_TRUE(ytl::test::error_contains(error, "op=promote"));
    EXPECT_TRUE(ytl::test::error_contains(error, "lhs=99"));
  }
  try {
    (void)ytl::promote(ytl::DType::F32, invalid);
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "promote");
    EXPECT_TRUE(ytl::test::error_contains(error, "rhs=99"));
  }
  EXPECT_THROW((void)ytl::promote(invalid, invalid), ytl::DTypeError);
}
