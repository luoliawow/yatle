#pragma once

#include <cstdint>
#include <string_view>

namespace ytl {

enum class Device : std::uint8_t { CPU };

[[nodiscard]] constexpr bool is_valid(Device device) noexcept {
  return device == Device::CPU;
}

[[nodiscard]] constexpr std::string_view name(Device device) noexcept {
  return device == Device::CPU ? "CPU" : "Unknown";
}

} // namespace ytl
