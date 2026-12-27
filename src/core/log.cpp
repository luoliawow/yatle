#include "ytl/core/log.hpp"

#include <cstdio>
#include <mutex>
#include <print>

namespace ytl::log::detail {

void write_line(Level level, std::string_view message) {
  static std::mutex mutex;
  const std::scoped_lock lock(mutex);
  std::print(stderr, "[{}] {}\n", level_name(level), message);
  std::fflush(stderr);
}

} // namespace ytl::log::detail
