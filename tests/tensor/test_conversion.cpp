#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include "test_utils.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

TEST(Conversion, ToDTypeSemanticsAndRuleMatrix) {
  auto f32 = ytl::from_vector(std::vector<float>{1.5F, -2.5F, 0.0F}, {3});
  auto same = f32.to(ytl::DType::F32);
  EXPECT_EQ(same.storage().data(), f32.storage().data());
  same.fill_(9.0F);
  EXPECT_EQ(ytl::test::flat_values<float>(f32),
            (std::vector<float>{9.0F, 9.0F, 9.0F}));

  auto f32b = ytl::from_vector(std::vector<float>{1.5F, -2.5F, 0.0F}, {3});
  auto as_i32 = f32b.to(ytl::DType::I32);
  EXPECT_EQ(as_i32.dtype(), ytl::DType::I32);
  EXPECT_NE(as_i32.storage().data(), f32b.storage().data());
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(as_i32),
            (std::vector<std::int32_t>{1, -2, 0}));
  as_i32.fill_(1);
  EXPECT_EQ(ytl::test::flat_values<float>(f32b),
            (std::vector<float>{1.5F, -2.5F, 0.0F}));

  auto f64 = ytl::from_vector(std::vector<double>{3.9, -3.9, 0.0, -0.0}, {4});
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(f64.to(ytl::DType::I32)),
            (std::vector<std::int32_t>{3, -3, 0, 0}));
  EXPECT_EQ(ytl::test::flat_values<bool>(f64.to(ytl::DType::Bool)),
            (std::vector<bool>{true, true, false, false}));

  auto i64 = ytl::from_vector(std::vector<std::int64_t>{-3, 0, 300}, {3});
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i64.to(ytl::DType::I32)),
            (std::vector<std::int32_t>{-3, 0, 300}));
  EXPECT_EQ(ytl::test::flat_values<bool>(i64.to(ytl::DType::Bool)),
            (std::vector<bool>{true, false, true}));
  EXPECT_EQ(ytl::test::flat_values<double>(i64.to(ytl::DType::F64)),
            (std::vector<double>{-3.0, 0.0, 300.0}));

  auto bools = ytl::from_vector(std::vector<bool>{true, false, true}, {3});
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(bools.to(ytl::DType::I32)),
            (std::vector<std::int32_t>{1, 0, 1}));
  EXPECT_EQ(ytl::test::flat_values<float>(bools.to(ytl::DType::F32)),
            (std::vector<float>{1.0F, 0.0F, 1.0F}));

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto specials =
      ytl::from_vector(std::vector<float>{nan, inf, -inf, 1e30F, -1e30F}, {5});
  auto special_i64 = specials.to(ytl::DType::I64);
  EXPECT_EQ(
      ytl::test::flat_values<std::int64_t>(special_i64),
      (std::vector<std::int64_t>{
          0, std::numeric_limits<std::int64_t>::max(),
          std::numeric_limits<std::int64_t>::min(),
          std::numeric_limits<std::int64_t>::max(),
          std::numeric_limits<std::int64_t>::min()}));
  auto special_i32 = specials.to(ytl::DType::I32);
  EXPECT_EQ(
      ytl::test::flat_values<std::int32_t>(special_i32),
      (std::vector<std::int32_t>{
          0, std::numeric_limits<std::int32_t>::max(),
          std::numeric_limits<std::int32_t>::min(),
          std::numeric_limits<std::int32_t>::max(),
          std::numeric_limits<std::int32_t>::min()}));
  EXPECT_EQ(ytl::test::flat_values<bool>(specials.to(ytl::DType::Bool)),
            (std::vector<bool>{true, true, true, true, true}));

  // F64 -> F32 overflow is explicit and deterministic (no UB).
  auto f64_overflow =
      ytl::from_vector(std::vector<double>{1e300, -1e300, 3.5e38}, {3});
  auto f32_overflow = f64_overflow.to(ytl::DType::F32);
  const auto overflow_values = ytl::test::flat_values<float>(f32_overflow);
  ASSERT_EQ(overflow_values.size(), 3U);
  EXPECT_TRUE(std::isinf(overflow_values[0]));
  EXPECT_GT(overflow_values[0], 0.0F);
  EXPECT_TRUE(std::isinf(overflow_values[1]));
  EXPECT_LT(overflow_values[1], 0.0F);
  EXPECT_TRUE(std::isinf(overflow_values[2]));
  auto f64_scalar = ytl::from_vector(std::vector<double>{1e300}, {});
  EXPECT_TRUE(std::isinf(f64_scalar.item<float>()));

  // Non-contiguous dense inputs preserve strides on dtype conversion.
  auto matrix = ytl::from_vector(std::vector<float>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto transposed = matrix.transpose(0, 1);
  auto converted = transposed.to(ytl::DType::F64);
  EXPECT_EQ(converted.shape(), (ytl::Shape{3, 2}));
  EXPECT_EQ(converted.strides(), (ytl::Shape{1, 3}));
  EXPECT_FALSE(converted.is_contiguous());
  EXPECT_EQ(ytl::test::flat_values<double>(converted),
            (std::vector<double>{0, 3, 1, 4, 2, 5}));

  // Non-dense views fall back to contiguous layout.
  auto columns = matrix.narrow(1, 1, 2).to(ytl::DType::F64);
  EXPECT_EQ(columns.shape(), (ytl::Shape{2, 2}));
  EXPECT_EQ(columns.strides(), (ytl::Shape{2, 1}));
  EXPECT_EQ(ytl::test::flat_values<double>(columns),
            (std::vector<double>{1, 2, 4, 5}));

  EXPECT_THROW((void)matrix.to(static_cast<ytl::DType>(99)), ytl::DTypeError);
  EXPECT_THROW((void)matrix.to(static_cast<ytl::Device>(99)),
               ytl::DeviceError);
  EXPECT_THROW((void)matrix.to(ytl::DType::F32, static_cast<ytl::Device>(99)),
               ytl::DeviceError);
  EXPECT_EQ(matrix.to(ytl::Device::CPU).storage().data(),
            matrix.storage().data());
  EXPECT_EQ(matrix.to(ytl::DType::F64, ytl::Device::CPU).dtype(),
            ytl::DType::F64);
}

TEST(Conversion, ItemAndItemT) {
  auto f32 = ytl::from_vector(std::vector<float>{1.5F}, {});
  auto f64 = ytl::from_vector(std::vector<double>{-2.25}, {1});
  auto i64 = ytl::from_vector(std::vector<std::int64_t>{42}, {});
  auto i32 = ytl::from_vector(std::vector<std::int32_t>{-7}, {});
  auto bools = ytl::from_vector(std::vector<bool>{true}, {});

  const auto f32_item = f32.item();
  ASSERT_TRUE(std::holds_alternative<float>(f32_item));
  EXPECT_FLOAT_EQ(std::get<float>(f32_item), 1.5F);
  const auto f64_item = f64.item();
  ASSERT_TRUE(std::holds_alternative<double>(f64_item));
  EXPECT_DOUBLE_EQ(std::get<double>(f64_item), -2.25);
  const auto i64_item = i64.item();
  ASSERT_TRUE(std::holds_alternative<std::int64_t>(i64_item));
  EXPECT_EQ(std::get<std::int64_t>(i64_item), 42);
  const auto i32_item = i32.item();
  ASSERT_TRUE(std::holds_alternative<std::int32_t>(i32_item));
  EXPECT_EQ(std::get<std::int32_t>(i32_item), -7);
  const auto bool_item = bools.item();
  ASSERT_TRUE(std::holds_alternative<bool>(bool_item));
  EXPECT_TRUE(std::get<bool>(bool_item));

  EXPECT_EQ(f32.item<std::int32_t>(), 1);
  EXPECT_DOUBLE_EQ(f32.item<double>(), 1.5);
  EXPECT_TRUE(f32.item<bool>());
  EXPECT_FALSE(ytl::from_vector(std::vector<float>{0.0F}, {}).item<bool>());
  EXPECT_EQ(bools.item<std::int64_t>(), 1);
  EXPECT_DOUBLE_EQ(i64.item<float>(), 42.0F);
  EXPECT_EQ(ytl::from_vector(std::vector<double>{3.9}, {}).item<std::int32_t>(),
            3);

  auto view_scalar = ytl::from_vector(std::vector<int>{1, 2, 3, 4}, {2, 2})
                         .narrow(0, 1, 1)
                         .narrow(1, 1, 1);
  ASSERT_EQ(view_scalar.numel(), 1);
  EXPECT_EQ(view_scalar.item<std::int32_t>(), 4);

  EXPECT_THROW((void)f32.item<unsigned long long>(), ytl::DTypeError);
  auto multi = ytl::zeros({2, 2});
  EXPECT_THROW((void)multi.item(), ytl::ShapeError);
  EXPECT_THROW((void)multi.item<float>(), ytl::ShapeError);
  auto empty = ytl::zeros({0});
  EXPECT_THROW((void)empty.item(), ytl::ShapeError);
  EXPECT_THROW((void)empty.item<float>(), ytl::ShapeError);
  EXPECT_THROW((void)f32.data_ptr<double>(), ytl::DTypeError);
  EXPECT_THROW((void)multi.data_ptr<double>(), ytl::DTypeError);
}

TEST(Conversion, CopyBroadcastAndDtypeConversion) {
  auto dst = ytl::zeros({2, 3}, ytl::DType::F32);
  auto scalar = ytl::full({}, 2.5);
  auto &scalar_result = dst.copy_(scalar);
  EXPECT_EQ(&scalar_result, &dst);
  EXPECT_EQ(ytl::test::flat_values<float>(dst),
            (std::vector<float>{2.5F, 2.5F, 2.5F, 2.5F, 2.5F, 2.5F}));

  auto row_dst = ytl::zeros({2, 3}, ytl::DType::I32);
  auto row_src = ytl::from_vector(std::vector<double>{1.9, -2.9, 7.1}, {3});
  row_dst.copy_(row_src);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(row_dst),
            (std::vector<std::int32_t>{1, -2, 7, 1, -2, 7}));

  auto col_dst = ytl::zeros({2, 3}, ytl::DType::F32);
  auto col_src = ytl::from_vector(std::vector<float>{10.0F, 20.0F}, {2, 1});
  col_dst.copy_(col_src);
  EXPECT_EQ(ytl::test::flat_values<float>(col_dst),
            (std::vector<float>{10, 10, 10, 20, 20, 20}));

  auto source_matrix =
      ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {2, 3});
  auto noncontig_src = source_matrix.transpose(0, 1); // shape (3,2)
  auto vector_dst = ytl::zeros({3, 2}, ytl::DType::F64);
  vector_dst.copy_(noncontig_src);
  EXPECT_EQ(ytl::test::flat_values<double>(vector_dst),
            (std::vector<double>{0, 3, 1, 4, 2, 5}));

  auto base_for_dst = ytl::zeros({2, 3}, ytl::DType::F32);
  auto noncontig_dst = base_for_dst.transpose(0, 1);
  auto src_order = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {3, 2});
  noncontig_dst.copy_(src_order);
  EXPECT_EQ(ytl::test::flat_values<float>(base_for_dst),
            (std::vector<float>{1, 3, 5, 2, 4, 6}));

  auto bool_dst = ytl::zeros({3}, ytl::DType::Bool);
  auto bool_src = ytl::from_vector(std::vector<float>{0.0F, -1.5F, 2.0F}, {3});
  bool_dst.copy_(bool_src);
  EXPECT_EQ(ytl::test::flat_values<bool>(bool_dst),
            (std::vector<bool>{false, true, true}));

  auto empty_dst = ytl::zeros({0, 3});
  auto empty_src = ytl::from_vector(std::vector<float>{1, 2, 3}, {3});
  empty_dst.copy_(empty_src);
  EXPECT_EQ(empty_dst.numel(), 0);
}

TEST(Conversion, CopySelfAndOverlappingViews) {
  auto dst = ytl::from_vector(std::vector<int>{1, 2, 3}, {3});
  EXPECT_EQ(&dst.copy_(dst), &dst);
  auto handle = dst;
  EXPECT_EQ(&dst.copy_(handle), &dst);
  EXPECT_EQ(ytl::test::flat_values<int>(dst), (std::vector<int>{1, 2, 3}));

  auto base = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {6});
  auto target_right = base.narrow(0, 1, 4); // [2,3,4,5]
  auto source_left = base.narrow(0, 0, 4);  // [1,2,3,4]
  target_right.copy_(source_left);
  EXPECT_EQ(ytl::test::flat_values<int>(base),
            (std::vector<int>{1, 1, 2, 3, 4, 6}));

  auto base2 = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {6});
  auto target_left = base2.narrow(0, 0, 4);  // [1,2,3,4]
  auto source_right = base2.narrow(0, 1, 4); // [2,3,4,5]
  target_left.copy_(source_right);
  EXPECT_EQ(ytl::test::flat_values<int>(base2),
            (std::vector<int>{2, 3, 4, 5, 5, 6}));

  // Overlap through a transposed view.
  auto matrix = ytl::from_vector(std::vector<int>{1, 2, 3, 4}, {2, 2});
  auto transpose = matrix.transpose(0, 1); // shape (2,2)
  auto dst_row = transpose.narrow(0, 0, 1); // logical [1, 3]
  auto src_row = transpose.narrow(0, 1, 1); // logical [2, 4]
  dst_row.copy_(src_row);
  EXPECT_EQ(ytl::test::flat_values<int>(matrix),
            (std::vector<int>{2, 2, 4, 4}));
}

TEST(Conversion, CopyErrors) {
  auto dst = ytl::zeros({2, 3});
  auto wrong_last = ytl::zeros({2});
  EXPECT_THROW(dst.copy_(wrong_last), ytl::ShapeError);
  auto too_many_dims = ytl::zeros({1, 2, 3});
  EXPECT_THROW(dst.copy_(too_many_dims), ytl::ShapeError);
  auto empty = ytl::zeros({0});
  auto empty_dst = ytl::zeros({2, 0});
  EXPECT_NO_THROW(empty_dst.copy_(empty));
  EXPECT_THROW((void)ytl::zeros({2}).copy_(ytl::zeros({0})), ytl::ShapeError);
}

TEST(Conversion, ErrorContextIncludesOpShapeDTypeDevice) {
  try {
    (void)ytl::zeros({2, 3}).copy_(ytl::zeros({2}));
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "Tensor::copy_");
    EXPECT_EQ(error.shape(), "(2,3)");
    EXPECT_EQ(error.dtype(), "F32");
    EXPECT_EQ(error.device(), "CPU");
    EXPECT_TRUE(ytl::test::error_contains(error, "op=Tensor::copy_"));
    EXPECT_TRUE(ytl::test::error_contains(error, "shape=(2,3)"));
    EXPECT_TRUE(ytl::test::error_contains(error, "dtype=F32"));
    EXPECT_TRUE(ytl::test::error_contains(error, "device=CPU"));
  }
  try {
    (void)ytl::zeros({2, 2}, ytl::DType::I32).item();
    FAIL() << "expected ShapeError";
  } catch (const ytl::ShapeError &error) {
    EXPECT_EQ(error.op(), "Tensor::item");
    EXPECT_EQ(error.shape(), "(2,2)");
    EXPECT_EQ(error.dtype(), "I32");
    EXPECT_EQ(error.device(), "CPU");
    EXPECT_TRUE(ytl::test::error_contains(error, "numel=4"));
  }
  try {
    (void)ytl::zeros({2}).to(static_cast<ytl::DType>(99));
    FAIL() << "expected DTypeError";
  } catch (const ytl::DTypeError &error) {
    EXPECT_EQ(error.op(), "Tensor::to");
    EXPECT_EQ(error.shape(), "(2)");
    EXPECT_EQ(error.dtype(), "Unknown(99)");
    EXPECT_EQ(error.device(), "CPU");
  }
}

TEST(Conversion, FillScalarRulesAndViews) {
  auto f = ytl::zeros({2, 3}, ytl::DType::F32);
  EXPECT_EQ(&f.fill_(3.75), &f);
  EXPECT_EQ(ytl::test::flat_values<float>(f),
            (std::vector<float>{3.75F, 3.75F, 3.75F, 3.75F, 3.75F, 3.75F}));

  auto i32 = ytl::zeros({3}, ytl::DType::I32);
  i32.fill_(-2.9);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i32),
            (std::vector<std::int32_t>{-2, -2, -2}));
  i32.fill_(true);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(i32),
            (std::vector<std::int32_t>{1, 1, 1}));

  auto bools = ytl::zeros({4}, ytl::DType::Bool);
  bools.fill_(-5);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools),
            (std::vector<bool>{true, true, true, true}));
  bools.fill_(0.0);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools),
            (std::vector<bool>{false, false, false, false}));
  const float nan = std::numeric_limits<float>::quiet_NaN();
  bools.fill_(nan);
  EXPECT_EQ(ytl::test::flat_values<bool>(bools),
            (std::vector<bool>{true, true, true, true}));

  auto base = ytl::zeros({2, 3}, ytl::DType::F32);
  auto row = base.narrow(0, 0, 1);
  row.fill_(4.0);
  EXPECT_EQ(ytl::test::flat_values<float>(base),
            (std::vector<float>{4, 4, 4, 0, 0, 0}));

  auto scalar = ytl::zeros({}, ytl::DType::I64);
  scalar.fill_(12.7);
  EXPECT_EQ(std::get<std::int64_t>(scalar.item()), 12);

  auto empty = ytl::zeros({0, 2});
  empty.fill_(3.0);
  EXPECT_EQ(empty.numel(), 0);
}

TEST(Conversion, CloneDeepCopyBasics) {
  auto base = ytl::from_vector(std::vector<double>{1.5, -2.5, 3.5}, {3});
  auto cloned = base.clone();
  EXPECT_EQ(cloned.shape(), base.shape());
  EXPECT_EQ(cloned.strides(), base.strides());
  EXPECT_NE(cloned.storage().data(), base.storage().data());
  EXPECT_EQ(ytl::test::flat_values<double>(cloned),
            (std::vector<double>{1.5, -2.5, 3.5}));
  cloned.fill_(0.0);
  EXPECT_EQ(ytl::test::flat_values<double>(base),
            (std::vector<double>{1.5, -2.5, 3.5}));

  auto scalar = ytl::from_vector(std::vector<int>{7}, {});
  auto scalar_clone = scalar.clone();
  EXPECT_EQ(scalar_clone.shape(), ytl::Shape{});
  EXPECT_EQ(scalar_clone.item<std::int32_t>(), 7);
  EXPECT_NE(scalar_clone.data_ptr(), scalar.data_ptr());
}

TEST(Conversion, CopyFromBlobOverlappingExternalAliases) {
  alignas(64) std::int32_t buffer[6] = {1, 2, 3, 4, 5, 6};
  auto destination = ytl::from_blob(buffer + 1, {4}, ytl::DType::I32);
  auto source = ytl::from_blob(buffer, {4}, ytl::DType::I32);
  destination.copy_(source);
  EXPECT_EQ(ytl::test::flat_values<std::int32_t>(destination),
            (std::vector<std::int32_t>{1, 2, 3, 4}));
  EXPECT_EQ(std::vector<std::int32_t>(buffer, buffer + 6),
            (std::vector<std::int32_t>{1, 1, 2, 3, 4, 6}));

  alignas(64) std::int32_t same_base[4] = {10, 20, 30, 40};
  auto destination_same = ytl::from_blob(same_base, {4}, ytl::DType::I32);
  auto source_same = ytl::from_blob(same_base, {4}, ytl::DType::I32);
  destination_same.copy_(source_same);
  EXPECT_EQ(std::vector<std::int32_t>(same_base, same_base + 4),
            (std::vector<std::int32_t>{10, 20, 30, 40}));

  alignas(64) std::int32_t left[4] = {1, 2, 3, 4};
  alignas(64) std::int32_t right[4] = {5, 6, 7, 8};
  auto destination_disjoint = ytl::from_blob(left, {4}, ytl::DType::I32);
  auto source_disjoint = ytl::from_blob(right, {4}, ytl::DType::I32);
  destination_disjoint.copy_(source_disjoint);
  EXPECT_EQ(std::vector<std::int32_t>(left, left + 4),
            (std::vector<std::int32_t>{5, 6, 7, 8}));
}
