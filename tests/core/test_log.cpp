#include <gtest/gtest.h>

#include <string>

#include "ytl/core/log.hpp"

TEST(Log, LevelsAndFormatting) {
  testing::internal::CaptureStderr();
  ytl::log::error("err {}", 1);
  ytl::log::warn("warn {}", 2);
  ytl::log::info("info {}", 3);
  const std::string output = testing::internal::GetCapturedStderr();

  EXPECT_NE(output.find("[error] err 1"), std::string::npos);
  EXPECT_NE(output.find("[warn] warn 2"), std::string::npos);
  EXPECT_NE(output.find("[info] info 3"), std::string::npos);
}

TEST(Log, DebugHonorsCompileTimeSwitch) {
  testing::internal::CaptureStderr();
  ytl::log::debug("dbg {}", 99);
  const std::string output = testing::internal::GetCapturedStderr();

#if YATLE_ENABLE_DEBUG_LOG
  EXPECT_NE(output.find("[debug] dbg 99"), std::string::npos);
#else
  EXPECT_TRUE(output.empty());
#endif
}
