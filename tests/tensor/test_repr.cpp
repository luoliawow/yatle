#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "ytl/tensor.hpp"

TEST(Repr, SmallTensorsAndEntryPoints) {
  auto matrix = ytl::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
  EXPECT_EQ(ytl::to_string(matrix),
            "tensor(shape=[2, 3], dtype=F32, device=CPU, "
            "data=[[1, 2, 3], [4, 5, 6]])");
  EXPECT_EQ(ytl::repr(matrix), ytl::to_string(matrix));
  EXPECT_EQ(matrix.repr(), ytl::to_string(matrix));
  std::ostringstream stream;
  stream << matrix;
  EXPECT_EQ(stream.str(), ytl::to_string(matrix));

  auto values = ytl::from_vector(std::vector<double>{0.5, -1.25, 2.0}, {3});
  EXPECT_EQ(ytl::to_string(values),
            "tensor(shape=[3], dtype=F64, device=CPU, data=[0.5, -1.25, 2])");

  auto bools =
      ytl::from_vector(std::vector<bool>{true, false, true, false}, {2, 2});
  EXPECT_EQ(ytl::to_string(bools),
            "tensor(shape=[2, 2], dtype=Bool, device=CPU, "
            "data=[[true, false], [true, false]])");

  auto ints = ytl::from_vector(std::vector<std::int32_t>{-3, 0, 7}, {1, 3});
  EXPECT_EQ(ytl::to_string(ints),
            "tensor(shape=[1, 3], dtype=I32, device=CPU, data=[[-3, 0, 7]])");
}

TEST(Repr, ZeroDimAndEmpty) {
  auto scalar = ytl::from_vector(std::vector<float>{3.5F}, {});
  EXPECT_EQ(ytl::to_string(scalar),
            "tensor(shape=[], dtype=F32, device=CPU, data=3.5)");

  auto bool_scalar = ytl::from_vector(std::vector<bool>{false}, {});
  EXPECT_EQ(ytl::to_string(bool_scalar),
            "tensor(shape=[], dtype=Bool, device=CPU, data=false)");

  auto empty = ytl::zeros({2, 0, 3}, ytl::DType::F64);
  EXPECT_EQ(ytl::to_string(empty),
            "tensor(shape=[2, 0, 3], dtype=F64, device=CPU, data=[])");
  auto empty_1d = ytl::zeros({0});
  EXPECT_EQ(ytl::to_string(empty_1d),
            "tensor(shape=[0], dtype=F32, device=CPU, data=[])");
}

TEST(Repr, NonContiguousPrintsLogicalOrder) {
  auto base = ytl::from_vector(std::vector<int>{1, 2, 3, 4, 5, 6}, {2, 3});
  auto transposed = base.transpose(0, 1);
  EXPECT_EQ(ytl::to_string(transposed),
            "tensor(shape=[3, 2], dtype=I32, device=CPU, "
            "data=[[1, 4], [2, 5], [3, 6]])");

  auto strided = ytl::from_vector(std::vector<int>{0, 1, 2, 3, 4, 5}, {6})
                     .slice(0, 1, 6, 2);
  EXPECT_EQ(ytl::to_string(strided),
            "tensor(shape=[3], dtype=I32, device=CPU, data=[1, 3, 5])");
}

TEST(Repr, LargeTensorSummary) {
  auto large = ytl::arange(0, 100);
  EXPECT_EQ(ytl::to_string(large),
            "tensor(shape=[100], dtype=I64, device=CPU, "
            "data=[0, 1, 2, 3, ..., 96, 97, 98, 99])");

  auto boundary = ytl::arange(0, 65);
  EXPECT_EQ(ytl::to_string(boundary),
            "tensor(shape=[65], dtype=I64, device=CPU, "
            "data=[0, 1, 2, 3, ..., 61, 62, 63, 64])");

  auto full_limit = ytl::arange(0, 64);
  const std::string full_text = ytl::to_string(full_limit);
  EXPECT_EQ(full_text.find("..."), std::string::npos);
  EXPECT_NE(full_text.find("data=[0, 1, 2, 3"), std::string::npos);
  EXPECT_NE(full_text.find("60, 61, 62, 63]"), std::string::npos);
}
