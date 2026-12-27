#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ytl {

class Error : public std::runtime_error {
public:
  explicit Error(std::string message);
  Error(std::string op, std::string message, std::string shape = {},
        std::string dtype = {}, std::string device = {});

  [[nodiscard]] const std::string& op() const noexcept { return op_; }
  [[nodiscard]] const std::string& shape() const noexcept { return shape_; }
  [[nodiscard]] const std::string& dtype() const noexcept { return dtype_; }
  [[nodiscard]] const std::string& device() const noexcept { return device_; }

private:
  std::string op_;
  std::string shape_;
  std::string dtype_;
  std::string device_;
};

class ShapeError : public Error {
public:
  using Error::Error;
};

class DTypeError : public Error {
public:
  using Error::Error;
};

class DeviceError : public Error {
public:
  using Error::Error;
};

class IOError : public Error {
public:
  using Error::Error;
};

class IndexError : public Error {
public:
  using Error::Error;
};

struct IOParseError {
  std::string message;
  std::size_t offset = 0;
};

// Recoverable parsing path: invalid input returns std::unexpected instead of throwing.
[[nodiscard]] std::expected<std::uint64_t, IOParseError>
parse_u64(std::string_view text);

namespace detail {
[[noreturn]] void invariant_failed(const char* file, int line,
                                   const char* expression,
                                   std::string_view message);
} // namespace detail

} // namespace ytl

#define YTL_CHECK(condition, message)                                           \
  ((condition) ? static_cast<void>(0)                                           \
               : ::ytl::detail::invariant_failed(__FILE__, __LINE__,            \
                                                  #condition, (message)))

#define YTL_ASSERT(condition, message) YTL_CHECK(condition, message)
