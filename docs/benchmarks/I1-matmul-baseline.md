# I1 matmul 基线报告（AR-PERF-01 I1 段 / AR-OP-05 初始基线）

- 日期：2026-12-28
- 基线代码：`dev/i1-ops-unary-activations`（基于 `main` ffe7e4b；实现提交 c98c5e6 + ca9f6fb（PR #10））
- 实现：`src/ops/matmul.cpp` 朴素三重循环（k 升序、单线程、确定性、无 `-ffast-math`、非连续输入先连续化）
- 基准程序：`bench/matmul_bench.cpp`（Google Benchmark），target `yatle_bench_matmul`，输入 `full({1024,1024}, 1.0f, F32)`，连续布局
- 环境：WSL2 Arch Linux x86_64；CPU AMD Ryzen 7 9800X3D 8-Core（16 逻辑 CPU，实测 benchmark 单线程 `threads=1`）；`g++ (GCC) 16.2.1 20260810`；CMake 4.5.2；Ninja 1.13.2；构建 `dev-release`（Release，无 `-ffast-math`，`-Wall -Wextra -Wpedantic -Werror`）
- 复现命令：

```bash
cmake --preset dev-release
cmake --build --preset dev-release --target yatle_bench_matmul
./build/dev-release/yatle_bench_matmul \
  --benchmark_min_time=0.3s --benchmark_repetitions=3 \
  --benchmark_format=json \
  --benchmark_out=docs/benchmarks/raw/I1-matmul-baseline.json
```

## 结果（1024³ F32 matmul，3 次重复）

| 重复 | 耗时 (ms) | 吞吐 (GFLOP/s，2·N³/耗时) |
|---|---:|---:|
| 1 | 3391.92 | 0.633 |
| 2 | 3280.33 | 0.655 |
| 3 | 3394.63 | 0.633 |
| 中位数 | 3391.92 | 0.633 |
| 均值 | 3355.63 | 0.640 |
| 标准差 | 65.22 | — |

- 波动：3 次重复范围 3280.33–3394.63 ms（cv ≈ 1.94%）；单线程、无并行/分块/SIMD 优化（I1 明确不做，I4 按 AR-PERF-02 目标 ≥5× 对比优化）；计时包含每次 matmul 新建输出 Tensor 的分配及输入内存读取，口径固定用于同实现前后对比。
- 原始数据：`docs/benchmarks/raw/I1-matmul-baseline.json`。
- 说明：本报告为 I1 朴素实现基线，不构成 I4 优化后结论；基准冒烟 `yatle_bench_smoke` 不替代本基线。
