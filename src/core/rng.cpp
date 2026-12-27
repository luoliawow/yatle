#include "ytl/core/rng.hpp"

#include <random>
#include <sstream>
#include <string>
#include <utility>

namespace ytl::rng {

Generator::Generator(Seed seed_value) : engine_(seed_value) {}

void Generator::seed(Seed value) { engine_.seed(value); }

float Generator::uniform_float() {
  return std::generate_canonical<float, 24>(engine_);
}

double Generator::uniform_double() {
  return std::generate_canonical<double, 53>(engine_);
}

float Generator::normal_float(float mean, float stddev) {
  std::normal_distribution<float> distribution(mean, stddev);
  return distribution(engine_);
}

double Generator::normal_double(double mean, double stddev) {
  std::normal_distribution<double> distribution(mean, stddev);
  return distribution(engine_);
}

std::string Generator::save_state() const {
  std::ostringstream output;
  output << engine_;
  return output.str();
}

bool Generator::load_state(std::string_view state) {
  std::istringstream input{std::string{state}};
  std::philox4x64 candidate;
  input >> candidate;
  if (input.fail()) {
    return false;
  }
  engine_ = std::move(candidate);
  return true;
}

void manual_seed(Seed seed_value) { default_generator().seed(seed_value); }

Generator &default_generator() {
  static Generator generator{0};
  return generator;
}

} // namespace ytl::rng
