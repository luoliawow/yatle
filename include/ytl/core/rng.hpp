#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <string_view>

namespace ytl::rng {

using Seed = std::uint64_t;

// RNG policy: deterministic per-generator stream; not required to match
// PyTorch's RNG bit-for-bit. The default generator is not thread-safe;
// callers on multiple threads should use independent Generator instances or
// provide external synchronization.
class Generator {
public:
  explicit Generator(Seed seed = 0);

  void seed(Seed value);

  [[nodiscard]] float uniform_float();
  [[nodiscard]] double uniform_double();
  [[nodiscard]] float normal_float(float mean = 0.0f, float stddev = 1.0f);
  [[nodiscard]] double normal_double(double mean = 0.0, double stddev = 1.0);

  // Serializes the underlying engine state; load_state returns false and
  // leaves the generator unchanged if the text is invalid.
  [[nodiscard]] std::string save_state() const;
  [[nodiscard]] bool load_state(std::string_view state);

private:
  std::philox4x64 engine_;
};

// Resets the process-wide default generator.
void manual_seed(Seed seed);

[[nodiscard]] Generator &default_generator();

} // namespace ytl::rng
