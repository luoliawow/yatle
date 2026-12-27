#include "ytl/core/error.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace ytl {
namespace {

std::string compose_error_message(std::string_view op, std::string_view message,
                                  std::string_view shape, std::string_view dtype,
                                  std::string_view device) {
  std::string result;
  result.reserve(op.size() + message.size() + shape.size() + dtype.size() +
                 device.size() + 48);
  result += "op=";
  result += op.empty() ? std::string_view{"<unknown>"} : op;
  if (!shape.empty()) {
    result += " shape=";
    result += shape;
  }
  if (!dtype.empty()) {
    result += " dtype=";
    result += dtype;
  }
  if (!device.empty()) {
    result += " device=";
    result += device;
  }
  result += ": ";
  result += message;
  return result;
}

} // namespace

Error::Error(std::string message) : std::runtime_error(std::move(message)) {}

Error::Error(std::string op, std::string message, std::string shape,
             std::string dtype, std::string device)
    : Error(compose_error_message(op, message, shape, dtype, device)) {
  op_ = std::move(op);
  shape_ = std::move(shape);
  dtype_ = std::move(dtype);
  device_ = std::move(device);
}

std::expected<std::uint64_t, IOParseError> parse_u64(std::string_view text) {
  if (text.empty()) {
    return std::unexpected(IOParseError{"empty input", 0});
  }

  std::uint64_t value = 0;
  for (std::size_t index = 0; index < text.size(); ++index) {
    const auto character = static_cast<unsigned char>(text[index]);
    if (character < '0' || character > '9') {
      return std::unexpected(
          IOParseError{"expected a decimal digit", index});
    }
    const auto digit = static_cast<std::uint64_t>(character - '0');
    constexpr auto max_value = std::numeric_limits<std::uint64_t>::max();
    if (value > (max_value - digit) / 10U) {
      return std::unexpected(IOParseError{"integer overflow", index});
    }
    value = value * 10U + digit;
  }
  return value;
}

namespace detail {

void invariant_failed(const char* file, int line, const char* expression,
                      std::string_view message) {
  std::fprintf(stderr, "YATLE invariant failed at %s:%d: (%s) %.*s\n", file,
               line, expression, static_cast<int>(message.size()),
               message.data());
  std::fflush(stderr);
  std::abort();
}

} // namespace detail
} // namespace ytl
