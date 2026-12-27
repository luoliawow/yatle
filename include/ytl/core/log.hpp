#pragma once

#include <format>
#include <string_view>
#include <utility>

#ifndef YATLE_ENABLE_DEBUG_LOG
#define YATLE_ENABLE_DEBUG_LOG 0
#endif

namespace ytl::log {

enum class Level : unsigned char { error, warn, info, debug };

[[nodiscard]] constexpr std::string_view level_name(Level level) noexcept {
  switch (level) {
  case Level::error:
    return "error";
  case Level::warn:
    return "warn";
  case Level::info:
    return "info";
  case Level::debug:
    return "debug";
  }
  return "unknown";
}

namespace detail {
void write_line(Level level, std::string_view message);
} // namespace detail

template <typename... Args>
void log_at(Level level, std::format_string<Args...> fmt, Args &&...args) {
  if (level == Level::debug) {
    if constexpr (YATLE_ENABLE_DEBUG_LOG != 0) {
      detail::write_line(level, std::format(fmt, std::forward<Args>(args)...));
    } else {
      (void)fmt;
      ((void)args, ...);
    }
  } else {
    detail::write_line(level, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
void error(std::format_string<Args...> fmt, Args &&...args) {
  log_at(Level::error, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void warn(std::format_string<Args...> fmt, Args &&...args) {
  log_at(Level::warn, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void info(std::format_string<Args...> fmt, Args &&...args) {
  log_at(Level::info, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void debug(std::format_string<Args...> fmt, Args &&...args) {
#if YATLE_ENABLE_DEBUG_LOG
  detail::write_line(Level::debug, std::format(fmt, std::forward<Args>(args)...));
#else
  (void)fmt;
  ((void)args, ...);
#endif
}

} // namespace ytl::log
