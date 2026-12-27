#include <benchmark/benchmark.h>

#include "ytl/core/rng.hpp"

static void BM_RngUniform(benchmark::State &state) {
  ytl::rng::Generator generator(42);
  for ([[maybe_unused]] auto iteration : state) {
    benchmark::DoNotOptimize(generator.uniform_double());
  }
}

BENCHMARK(BM_RngUniform);

BENCHMARK_MAIN();
