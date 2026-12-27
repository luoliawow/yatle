#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "ytl/core/rng.hpp"

TEST(Rng, SameSeedSameSequence) {
  ytl::rng::Generator lhs(123);
  ytl::rng::Generator rhs(123);
  for (int index = 0; index < 32; ++index) {
    EXPECT_EQ(lhs.uniform_double(), rhs.uniform_double());
    EXPECT_EQ(lhs.normal_float(), rhs.normal_float());
  }
}

TEST(Rng, DifferentSeedsProduceDifferentSequences) {
  ytl::rng::Generator lhs(1);
  ytl::rng::Generator rhs(2);
  bool differs = false;
  for (int index = 0; index < 8; ++index) {
    if (lhs.uniform_float() != rhs.uniform_float()) {
      differs = true;
      break;
    }
  }
  EXPECT_TRUE(differs);
}

TEST(Rng, StateSaveAndRestore) {
  ytl::rng::Generator generator(42);
  for (int index = 0; index < 5; ++index) {
    (void)generator.uniform_double();
  }
  const std::string state = generator.save_state();

  std::vector<double> expected;
  for (int index = 0; index < 8; ++index) {
    expected.push_back(generator.uniform_double());
  }

  ASSERT_TRUE(generator.load_state(state));
  for (double value : expected) {
    EXPECT_EQ(generator.uniform_double(), value);
  }
}

TEST(Rng, InvalidStateIsRejected) {
  ytl::rng::Generator generator(5);
  const double next = generator.uniform_double();

  ytl::rng::Generator untouched(5);
  EXPECT_FALSE(untouched.load_state("not-a-valid-state"));
  EXPECT_EQ(untouched.uniform_double(), next);
}

TEST(Rng, UniformRange) {
  ytl::rng::Generator generator(7);
  for (int index = 0; index < 10000; ++index) {
    const double wide = generator.uniform_double();
    const float narrow = generator.uniform_float();
    EXPECT_GE(wide, 0.0);
    EXPECT_LT(wide, 1.0);
    EXPECT_GE(narrow, 0.0F);
    EXPECT_LT(narrow, 1.0F);
  }
}

TEST(Rng, NormalDistributionMoments) {
  ytl::rng::Generator generator(9);
  constexpr int count = 20000;
  double sum = 0.0;
  double sum_squares = 0.0;
  for (int index = 0; index < count; ++index) {
    const double value = generator.normal_double(0.0, 1.0);
    sum += value;
    sum_squares += value * value;
  }
  const double mean = sum / count;
  const double variance = sum_squares / count - mean * mean;
  EXPECT_NEAR(mean, 0.0, 0.05);
  EXPECT_NEAR(std::sqrt(variance), 1.0, 0.05);
}

TEST(Rng, ManualSeedControlsDefaultGenerator) {
  ytl::rng::manual_seed(99);
  ytl::rng::Generator expected(99);
  for (int index = 0; index < 8; ++index) {
    EXPECT_EQ(ytl::rng::default_generator().uniform_double(),
              expected.uniform_double());
  }
}
