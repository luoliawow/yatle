#include <gtest/gtest.h>

#include "ytl/ytl.h"

TEST(Smoke, BasicAssertions) {
  EXPECT_EQ(2 + 2, 4);
  EXPECT_FALSE(ytl::name(ytl::DType::F32).empty());
}
