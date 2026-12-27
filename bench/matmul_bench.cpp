#include <benchmark/benchmark.h>

#include "ytl/ops/matmul.hpp"
#include "ytl/tensor.hpp"

static void BM_MatmulF32_1024(benchmark::State &state) {
  auto lhs = ytl::full({1024, 1024}, 1.0F, ytl::DType::F32);
  auto rhs = ytl::full({1024, 1024}, 1.0F, ytl::DType::F32);
  for (auto iteration : state) {
    (void)iteration;
    auto result = ytl::ops::matmul(lhs, rhs);
    benchmark::DoNotOptimize(result.data_ptr());
    benchmark::ClobberMemory();
  }
  const double n = static_cast<double>(state.iterations());
  state.counters["flops"] = benchmark::Counter(
      n * 2.0 * 1024.0 * 1024.0 * 1024.0, benchmark::Counter::kIsRate);
}

BENCHMARK(BM_MatmulF32_1024)
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

BENCHMARK_MAIN();
