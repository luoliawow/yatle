#include <gtest/gtest.h>

#include <cstdint>

#include "ytl/core/dtype.hpp"

TEST(DType, Properties) {
  EXPECT_EQ(ytl::itemsize(ytl::DType::F32), 4U);
  EXPECT_EQ(ytl::itemsize(ytl::DType::F64), 8U);
  EXPECT_EQ(ytl::itemsize(ytl::DType::I64), 8U);
  EXPECT_EQ(ytl::itemsize(ytl::DType::I32), 4U);
  EXPECT_EQ(ytl::itemsize(ytl::DType::Bool), 1U);

  EXPECT_EQ(ytl::name(ytl::DType::F32), "F32");
  EXPECT_EQ(ytl::name(ytl::DType::F64), "F64");
  EXPECT_EQ(ytl::name(ytl::DType::I64), "I64");
  EXPECT_EQ(ytl::name(ytl::DType::I32), "I32");
  EXPECT_EQ(ytl::name(ytl::DType::Bool), "Bool");

  EXPECT_TRUE(ytl::is_floating(ytl::DType::F32));
  EXPECT_TRUE(ytl::is_floating(ytl::DType::F64));
  EXPECT_FALSE(ytl::is_floating(ytl::DType::I32));
  EXPECT_TRUE(ytl::is_integral(ytl::DType::I64));
  EXPECT_TRUE(ytl::is_integral(ytl::DType::I32));
  EXPECT_FALSE(ytl::is_integral(ytl::DType::Bool));
  EXPECT_TRUE(ytl::is_bool(ytl::DType::Bool));
  EXPECT_TRUE(ytl::is_valid(ytl::DType::Bool));
}

TEST(DType, PromotionRules) {
  EXPECT_EQ(ytl::promote(ytl::DType::F32, ytl::DType::F32), ytl::DType::F32);
  EXPECT_EQ(ytl::promote(ytl::DType::F32, ytl::DType::F64), ytl::DType::F64);
  EXPECT_EQ(ytl::promote(ytl::DType::I32, ytl::DType::F32), ytl::DType::F32);
  EXPECT_EQ(ytl::promote(ytl::DType::I32, ytl::DType::I64), ytl::DType::I64);
  EXPECT_EQ(ytl::promote(ytl::DType::Bool, ytl::DType::I32), ytl::DType::I32);
  EXPECT_EQ(ytl::promote(ytl::DType::Bool, ytl::DType::Bool),
            ytl::DType::Bool);
}

TEST(DType, CppTypeTraits) {
  static_assert(ytl::dtype_of_v<float> == ytl::DType::F32);
  static_assert(ytl::dtype_of_v<double> == ytl::DType::F64);
  static_assert(ytl::dtype_of_v<std::int64_t> == ytl::DType::I64);
  static_assert(ytl::dtype_of_v<std::int32_t> == ytl::DType::I32);
  static_assert(ytl::dtype_of_v<bool> == ytl::DType::Bool);
  SUCCEED();
}
