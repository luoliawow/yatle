#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "test_utils.hpp"
#include "ytl/core/error.hpp"
#include "ytl/core/rng.hpp"
#include "ytl/tensor.hpp"

TEST(Factory, ZerosOnesAndDefaults) {
  auto z = ytl::zeros({2, 3});
  EXPECT_EQ(z.dtype(), ytl::DType::F32);
  EXPECT_EQ(z.device(), ytl::Device::CPU);
  EXPECT_EQ(z.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(z.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(ytl::test::flat_values<float>(z),
            (std::vector<float>{0, 0, 0, 0, 0, 0}));

  auto o = ytl::ones({2, 2}, ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(o),
            (std::vector<std::int32_t>{1, 1, 1, 1}));

  auto ob = ytl::ones({3}, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(ob),
            (std::vector<bool>{true, true, true}));

  auto scalar = ytl::zeros({}, ytl::DType::F64);
  EXPECT_EQ(scalar.shape(), ytl::Shape{});
  EXPECT_DOUBLE_EQ(std::get<double>(scalar.item()), 0.0);

  auto empty = ytl::ones({0, 4}, ytl::DType::F32);
  EXPECT_EQ(empty.numel(), 0);
  EXPECT_TRUE(empty.is_contiguous());

  auto options_tensor = ytl::ones({2}, ytl::TensorOptions{ytl::DType::I64,
                                                         ytl::Device::CPU});
  EXPECT_EQ(options_tensor.dtype(), ytl::DType::I64);
}

TEST(Factory, FullScalarAndDtypeInference) {
  auto int_full = ytl::full({2, 2}, 7);
  EXPECT_EQ(int_full.dtype(), ytl::DType::I64);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(int_full),
            (std::vector<std::int64_t>{7, 7, 7, 7}));

  auto float_full = ytl::full({3}, 2.5);
  EXPECT_EQ(float_full.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(float_full),
            (std::vector<float>{2.5F, 2.5F, 2.5F}));

  auto bool_full = ytl::full({2}, true);
  EXPECT_EQ(bool_full.dtype(), ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_full),
            (std::vector<bool>{true, true}));

  auto explicit_dtype = ytl::full({2}, 3.9F, ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(explicit_dtype),
            (std::vector<std::int32_t>{3, 3}));

  auto bool_from_nonzero = ytl::full({2}, -5, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_from_nonzero),
            (std::vector<bool>{true, true}));
  auto bool_from_zero = ytl::full({2}, 0.0, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_from_zero),
            (std::vector<bool>{false, false}));

  auto options_full = ytl::full({2}, 5.0, ytl::TensorOptions{ytl::DType::F64,
                                                           ytl::Device::CPU});
  EXPECT_EQ(options_full.dtype(), ytl::DType::F64);
  EXPECT_EQ(ytl::test::flat_values<double>(options_full),
            (std::vector<double>{5.0, 5.0}));
}

TEST(Factory, EmptyDoesNotInitializeButHasMetadata) {
  auto e = ytl::empty({2, 3}, ytl::DType::F32);
  EXPECT_EQ(e.shape(), (ytl::Shape{2, 3}));
  EXPECT_EQ(e.strides(), (ytl::Shape{3, 1}));
  EXPECT_EQ(e.numel(), 6);
  EXPECT_NE(e.data_ptr(), nullptr);
  EXPECT_EQ(e.storage().nbytes(), 24U);

  auto zero = ytl::empty({0, 3}, ytl::DType::I64);
  EXPECT_EQ(zero.numel(), 0);
  EXPECT_EQ(zero.data_ptr(), nullptr);
}

TEST(Factory, ArangeSemantics) {
  auto ints = ytl::arange(0, 6);
  EXPECT_EQ(ints.dtype(), ytl::DType::I64);
  EXPECT_EQ(ints.shape(), (ytl::Shape{6}));
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(ints),
            (std::vector<std::int64_t>{0, 1, 2, 3, 4, 5}));

  auto stepped = ytl::arange(0, 6, 2);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(stepped),
            (std::vector<std::int64_t>{0, 2, 4}));

  auto descending = ytl::arange(5, -1, -2);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(descending),
            (std::vector<std::int64_t>{5, 3, 1}));

  auto mismatch = ytl::arange(5, 0, 1);
  EXPECT_EQ(mismatch.shape(), (ytl::Shape{0}));
  EXPECT_EQ(mismatch.numel(), 0);

  auto floats = ytl::arange(0.5, 2.5, 0.5);
  EXPECT_EQ(floats.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(floats),
            (std::vector<float>{0.5F, 1.0F, 1.5F, 2.0F}));

  auto f64 = ytl::arange(0.0, 1.0, 0.25, ytl::DType::F64);
  EXPECT_EQ(ytl::test::flat_values<double>(f64),
            (std::vector<double>{0.0, 0.25, 0.5, 0.75}));

  auto truncated = ytl::arange(0.5, 3.5, 1.0, ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(truncated),
            (std::vector<std::int32_t>{0, 1, 2}));

  auto bools = ytl::arange(0, 3, 1, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools),
            (std::vector<bool>{false, true, true}));

  EXPECT_THROW((void)ytl::arange(0, 5, 0), ytl::ShapeError);
  EXPECT_THROW((void)ytl::arange(0.0, 5.0, 0.0), ytl::ShapeError);
  EXPECT_THROW((void)ytl::arange(0.0, 5.0,
                                 std::numeric_limits<double>::quiet_NaN()),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::arange(std::numeric_limits<std::int64_t>::min(),
                                 std::numeric_limits<std::int64_t>::max(), 1),
               ytl::ShapeError);
}

TEST(Factory, EyeSemantics) {
  auto square = ytl::eye(3);
  EXPECT_EQ(square.dtype(), ytl::DType::F32);
  EXPECT_EQ(square.shape(), (ytl::Shape{3, 3}));
  EXPECT_EQ(ytl::test::flat_values<float>(square),
            (std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}));

  auto rect = ytl::eye(2, 4, ytl::DType::I64);
  EXPECT_EQ(rect.shape(), (ytl::Shape{2, 4}));
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(rect),
            (std::vector<std::int64_t>{1, 0, 0, 0, 0, 1, 0, 0}));

  auto tall = ytl::eye(3, 2, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(tall),
            (std::vector<bool>{true, false, false, true, false, false}));

  auto empty = ytl::eye(0, 3);
  EXPECT_EQ(empty.shape(), (ytl::Shape{0, 3}));
  EXPECT_EQ(empty.numel(), 0);
  EXPECT_EQ(empty.data_ptr(), nullptr);

  auto options_eye = ytl::eye(2, ytl::TensorOptions{ytl::DType::F64,
                                                    ytl::Device::CPU});
  EXPECT_EQ(options_eye.dtype(), ytl::DType::F64);
  auto options_rect = ytl::eye(2, 3, ytl::TensorOptions{ytl::DType::I32,
                                                        ytl::Device::CPU});
  EXPECT_EQ(options_rect.shape(), (ytl::Shape{2, 3}));
}

TEST(Factory, FromBlobWrapsWithoutCopying) {
  alignas(64) float data[6] = {1, 2, 3, 4, 5, 6};
  int deleted = 0;
  auto tensor = ytl::from_blob(
      data, {2, 3}, ytl::DType::F32,
      [&deleted](void *) { ++deleted; });
  EXPECT_EQ(tensor.storage().data(), data);
  EXPECT_EQ(tensor.data_ptr(), data);
  data[4] = 42.0F;
  EXPECT_FLOAT_EQ(tensor.data_ptr<float>()[4], 42.0F);
  tensor.fill_(7.0F);
  EXPECT_FLOAT_EQ(data[0], 7.0F);
  EXPECT_FLOAT_EQ(data[5], 7.0F);
  {
    auto copy = tensor;
    EXPECT_EQ(deleted, 0);
  }
  EXPECT_EQ(deleted, 0);
  tensor = ytl::from_blob(data, {3}, ytl::DType::F32,
                          [&deleted](void *) { ++deleted; });
  EXPECT_EQ(deleted, 1);
  EXPECT_EQ(tensor.shape(), (ytl::Shape{3}));
  EXPECT_EQ(deleted, 1);
}

TEST(Factory, FromBlobErrorsAndZeroElement) {
  EXPECT_THROW((void)ytl::from_blob(nullptr, {2, 3}, ytl::DType::F32),
               ytl::ShapeError);
  int calls = 0;
  auto zero = ytl::from_blob(
      nullptr, {0, 3}, ytl::DType::F32, [&calls](void *) { ++calls; });
  EXPECT_EQ(zero.numel(), 0);
  EXPECT_EQ(zero.data_ptr(), nullptr);
  EXPECT_EQ(calls, 0);

  alignas(64) float buffer[2] = {1, 2};
  auto zero_nonnull = ytl::from_blob(buffer, {0}, ytl::DType::F32,
                                     [&calls](void *) { ++calls; });
  EXPECT_EQ(zero_nonnull.numel(), 0);
  zero_nonnull = ytl::zeros({0});
  EXPECT_EQ(calls, 1);
  EXPECT_THROW((void)ytl::from_blob(buffer, {-1}, ytl::DType::F32),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::from_blob(
                   buffer, {std::numeric_limits<std::int64_t>::max(), 2},
                   ytl::DType::F32),
               ytl::ShapeError);
  EXPECT_THROW((void)ytl::from_blob(buffer, {2},
                                    static_cast<ytl::DType>(77)),
               ytl::DTypeError);
}

TEST(Factory, FromVectorCopiesAndConverts) {
  auto f = ytl::from_vector(std::vector<float>{1.5F, -2.25F}, {2});
  EXPECT_EQ(f.dtype(), ytl::DType::F32);
  EXPECT_EQ(ytl::test::flat_values<float>(f),
            (std::vector<float>{1.5F, -2.25F}));

  auto i64 = ytl::from_vector(std::vector<std::int64_t>{1, 2, 3, 4}, {2, 2});
  EXPECT_EQ(i64.dtype(), ytl::DType::I64);
  EXPECT_EQ(ytl::test::flat_values<std::int64_t>(i64),
            (std::vector<std::int64_t>{1, 2, 3, 4}));

  auto converted = ytl::from_vector(std::vector<double>{1.9, -2.9, 3.0},
                                    {3}, ytl::DType::I32);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(converted),
            (std::vector<std::int32_t>{1, -2, 3}));

  auto bools = ytl::from_vector(std::vector<bool>{true, false, true}, {3});
  EXPECT_EQ(bools.dtype(), ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools),
            (std::vector<bool>{true, false, true}));

  auto bools_to_int =
      ytl::from_vector(std::vector<int>{0, 1, 0}, {3}, ytl::DType::Bool);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools_to_int),
            (std::vector<bool>{false, true, false}));

  EXPECT_THROW(
      (void)ytl::from_vector(std::vector<float>{1.0F, 2.0F}, {3}),
      ytl::ShapeError);
  EXPECT_THROW(
      (void)ytl::from_vector(std::vector<float>{1.0F}, {2, 1}),
      ytl::ShapeError);
  EXPECT_THROW(
      (void)ytl::from_vector(std::vector<float>{1.0F}, {1},
                             static_cast<ytl::DType>(88)),
      ytl::DTypeError);
}

TEST(Factory, RandAndRandnUseDefaultGenerator) {
  ytl::rng::manual_seed(12345);
  auto first = ytl::rand({2, 3});
  ytl::rng::manual_seed(12345);
  auto second = ytl::rand({2, 3});
  EXPECT_EQ(ytl::test::flat_values<float>(first),
            ytl::test::flat_values<float>(second));
  for (const float value : ytl::test::flat_values<float>(first)) {
    EXPECT_GE(value, 0.0F);
    EXPECT_LT(value, 1.0F);
  }

  ytl::rng::manual_seed(7);
  auto r64 = ytl::rand({4}, ytl::DType::F64);
  for (const double value : ytl::test::flat_values<double>(r64)) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }

  ytl::rng::manual_seed(99);
  auto n1 = ytl::randn({64});
  ytl::rng::manual_seed(99);
  auto n2 = ytl::randn({64});
  EXPECT_EQ(ytl::test::flat_values<float>(n1),
            ytl::test::flat_values<float>(n2));

  constexpr int kCount = 4000;
  ytl::rng::manual_seed(2026);
  auto normal = ytl::randn({kCount}, ytl::DType::F64);
  const auto values = ytl::test::flat_values<double>(normal);
  double sum = 0.0;
  double sum_squares = 0.0;
  for (const double value : values) {
    sum += value;
    sum_squares += value * value;
  }
  const double mean = sum / kCount;
  const double variance = sum_squares / kCount - mean * mean;
  EXPECT_NEAR(mean, 0.0, 0.1);
  EXPECT_NEAR(std::sqrt(variance), 1.0, 0.1);

  auto scalar = ytl::rand({});
  EXPECT_EQ(scalar.shape(), ytl::Shape{});
  auto empty = ytl::randn({0, 3});
  EXPECT_EQ(empty.numel(), 0);

  EXPECT_THROW((void)ytl::rand({2}, ytl::DType::I64), ytl::DTypeError);
  EXPECT_THROW((void)ytl::randn({2}, ytl::DType::Bool), ytl::DTypeError);
  EXPECT_THROW((void)ytl::rand({2}, ytl::DType::I32), ytl::DTypeError);
  EXPECT_THROW((void)ytl::randn({2}, ytl::DType::F64,
                                static_cast<ytl::Device>(9)),
               ytl::DeviceError);
}

TEST(Factory, InvalidDTypeAndDeviceContext) {
  EXPECT_THROW((void)ytl::zeros({2}, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::ones({2}, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::full({2}, 1, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::arange(0, 2, 1, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::eye(2, static_cast<ytl::DType>(99)),
               ytl::DTypeError);
  EXPECT_THROW((void)ytl::zeros({2}, ytl::DType::F32,
                                static_cast<ytl::Device>(99)),
               ytl::DeviceError);
  EXPECT_THROW((void)ytl::eye(2, 2, ytl::DType::F32,
                              static_cast<ytl::Device>(99)),
               ytl::DeviceError);
  try {
    (void)ytl::zeros({2}, static_cast<ytl::DType>(99));
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_TRUE(ytl::test::error_contains(error, "op=zeros"));
    EXPECT_TRUE(ytl::test::error_contains(error, "shape=(2)"));
    EXPECT_TRUE(ytl::test::error_contains(error, "99"));
  }
}
