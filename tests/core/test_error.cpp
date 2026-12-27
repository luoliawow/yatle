#include <gtest/gtest.h>

#include <limits>
#include <string>

#include "ytl/core/error.hpp"

namespace {

bool contains(const std::string &text, std::string_view needle) {
  return text.find(needle) != std::string::npos;
}

} // namespace

TEST(Error, DerivedTypesAndContext) {
  const ytl::ShapeError error("add", "shapes are not broadcastable", "(2,3)",
                              "F32", "cpu");
  EXPECT_EQ(error.op(), "add");
  EXPECT_EQ(error.shape(), "(2,3)");
  EXPECT_EQ(error.dtype(), "F32");
  EXPECT_EQ(error.device(), "cpu");

  const std::string what = error.what();
  EXPECT_TRUE(contains(what, "op=add"));
  EXPECT_TRUE(contains(what, "shape=(2,3)"));
  EXPECT_TRUE(contains(what, "dtype=F32"));
  EXPECT_TRUE(contains(what, "device=cpu"));
  EXPECT_TRUE(contains(what, "shapes are not broadcastable"));
}

TEST(Error, HierarchyAndCatchability) {
  EXPECT_THROW(throw ytl::ShapeError("op", "bad shape"), ytl::Error);
  EXPECT_THROW(throw ytl::DTypeError("op", "bad dtype"), ytl::Error);
  EXPECT_THROW(throw ytl::DeviceError("op", "bad device"), ytl::Error);
  EXPECT_THROW(throw ytl::IOError("op", "io failure"), ytl::Error);
  EXPECT_THROW(throw ytl::IndexError("op", "out of range"), ytl::Error);

  const ytl::Error simple("plain message");
  EXPECT_STREQ(simple.what(), "plain message");
  EXPECT_TRUE(simple.op().empty());
}

TEST(Error, ParseU64SuccessAndFailure) {
  const auto parsed = ytl::parse_u64("123456789");
  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(*parsed, 123456789U);

  const std::string max_text =
      std::to_string(std::numeric_limits<std::uint64_t>::max());
  const auto max_parsed = ytl::parse_u64(max_text);
  ASSERT_TRUE(max_parsed.has_value());
  EXPECT_EQ(*max_parsed, std::numeric_limits<std::uint64_t>::max());

  const auto empty = ytl::parse_u64("");
  ASSERT_FALSE(empty.has_value());
  EXPECT_EQ(empty.error().offset, 0U);

  const auto non_digit = ytl::parse_u64("12x4");
  ASSERT_FALSE(non_digit.has_value());
  EXPECT_EQ(non_digit.error().offset, 2U);

  const auto negative = ytl::parse_u64("-1");
  ASSERT_FALSE(negative.has_value());
  EXPECT_EQ(negative.error().offset, 0U);

  const auto overflow = ytl::parse_u64("18446744073709551616");
  ASSERT_FALSE(overflow.has_value());
  EXPECT_TRUE(contains(overflow.error().message, "overflow"));
}

TEST(Error, InternalInvariantCheck) {
  EXPECT_NO_FATAL_FAILURE(YTL_CHECK(true, "never fails"));
  EXPECT_DEATH(YTL_CHECK(false, "invariant boom"), "invariant boom");
}
