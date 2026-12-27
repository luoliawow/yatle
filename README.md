# YATLE — Yet Another Tensor Learning Engine

`yatle` 是一个用 C++26 从零实现、CPU 优先、对标 PyTorch 的学习型深度学习框架。C++ 命名空间为 `ytl`，公共头文件根目录为 `include/ytl/`，聚合头为 `<ytl/ytl.h>`。

> 当前进度：I0（准备与工具链）与 I1 Tensor（AR-TEN-01～06）已验收；I1 阶段 1（AR-OP-01、OBS-I1-04/05、AR-INF-07）已通过 SE 复验（PR #9 `a12e245`，见 [AR-I1-ops-stage1.md](docs/requirements/reviews/AR-I1-ops-stage1.md)）；I1 OP 全量已实现（AR-OP-02 一元数学、AR-OP-03 I1 段 relu/sigmoid/tanh、AR-OP-05 matmul、AR-OP-06 归约/argmax，按 Q-I1-01/SDD v1.1 使用 `ytl::ops` 并提供 `# backend=torch` oracle），AR-PERF-01 I1 matmul 基线已采集，待 SE 验收；I1 剩余 io/oracle 收口继续推进。需求与设计基线见 [RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md)、[SDD-I0](docs/design/SDD-yatle-v1.0-I0.md)、[SDD-I1-tensor](docs/design/SDD-yatle-v1.0-I1-tensor.md) 与 [SDD-I1-ops-io v1.1](docs/design/SDD-yatle-v1.0-I1-ops-io.md)。

## 环境要求

- WSL2 Arch Linux（x86_64），工作目录在 WSL 原生文件系统（不要直接在 `/mnt/c` 编译）。
- GCC 16.x、CMake 4.x、Ninja、Git、Python（仅工具脚本）。
- 测试/基准依赖：GoogleTest、Google Benchmark（当前通过系统包 `gtest 1.18.0`、`benchmark 1.10.0` 提供）。
- PyTorch 仅用于本地独立 oracle venv 生成夹具（不入仓库、不进 CI；C++ 测试只读入库文本夹具）。
- 详细实测版本见 [docs/environment.md](docs/environment.md)。

```bash
sudo pacman -S --needed base-devel gcc cmake ninja git python gtest benchmark
g++ --version
cmake --version
ninja --version
```

## 构建与测试

所有命令均可从仓库根目录复制执行（不启用 `-ffast-math`）：

```bash
# Debug
cmake --preset dev-debug
cmake --build --preset dev-debug
ctest --preset dev-debug

# Release
cmake --preset dev-release
cmake --build --preset dev-release
ctest --preset dev-release

# ASan + UBSan
cmake --preset asan
cmake --build --preset asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
ctest --preset asan

# CI 预设（Release，等价于干净环境 CI 构建）
cmake --preset ci
cmake --build --preset ci
ctest --preset ci
```

### 探针与基准冒烟

```bash
./build/dev-debug/yatle_probe
./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s
```

- 探针输出与 C++26 特性矩阵见 [docs/cpp26-support.md](docs/cpp26-support.md)。
- 特性策略与回退见 [docs/adr/ADR-0002-cpp26-features.md](docs/adr/ADR-0002-cpp26-features.md)。
- 基准冒烟不构成性能基线结论（I1 matmul 基线属 AR-PERF-01）。

### Tensor oracle 夹具（需要 PyTorch 的本地步骤）

Oracle venv 与仓库、CI 隔离；CI 和 C++ 测试不安装/不导入 PyTorch。重生成夹具前先在独立 venv 安装 CPU 版 PyTorch（当前实测 `torch 2.16.0+cpu`，Python 3.14.10）：

```bash
# 示例：使用仓库外独立 venv（路径可自定）
uv venv /tmp/opencode/oracle-venv
uv pip install --python /tmp/opencode/oracle-venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu torch
/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_tensor_fixtures.py
/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_op_fixtures.py
/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_unary_fixtures.py
/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_matmul_reduce_fixtures.py
```

- 生成文件 `tests/tensor/fixtures/tensor_oracle_v1.txt` 与 `tests/ops/fixtures/{op,unary,matmul_reduce}_oracle_v1.txt` 必须包含 `# backend=torch` 文件头；对应 C++ oracle 测试会强制校验该来源头，拒绝 `reference-fallback` 或缺失来源头的夹具。
- matmul 基线命令（AR-PERF-01 I1 段）：`./build/dev-release/yatle_bench_matmul --benchmark_min_time=0.3s --benchmark_repetitions=3 --benchmark_format=json --benchmark_out=docs/benchmarks/raw/I1-matmul-baseline.json`，报告见 [docs/benchmarks/I1-matmul-baseline.md](docs/benchmarks/I1-matmul-baseline.md)。
- 转换与边界语义及与 PyTorch 的已知偏差记录在 [docs/notes/i1-tensor-semantics.md](docs/notes/i1-tensor-semantics.md)。
- AR-OP-01 逐元素运算规则与边界记录在 [docs/notes/i1-ops-semantics.md](docs/notes/i1-ops-semantics.md)。

## 构建选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `YATLE_ENABLE_DEBUG_LOG` | Debug/ASan=ON；Release/CI=OFF | 编译期控制 `ytl::log::debug` 输出 |
| `YATLE_ENABLE_REFLECTION` | OFF | 实验性反射（探针需要 `-freflection`） |
| `YATLE_ENABLE_CONTRACTS` | OFF | 实验性契约（探针需要 `-fcontracts`） |
| `YATLE_ENABLE_SIMD` | OFF | 实验性 `std::simd` |
| `YATLE_ENABLE_EXPANSION_STATEMENTS` | OFF | 实验性展开语句 |
| `YATLE_BUILD_TESTS` | ON | 构建 GoogleTest/CTest 测试 |
| `YATLE_BUILD_BENCHMARKS` | ON | 构建 Google Benchmark 冒烟 |
| `YATLE_BUILD_EXAMPLES` | OFF | 示例（I0 仅占位） |
| `YATLE_BUILD_PROBE` | ON | 构建 `yatle_probe` |

四个实验开关相互独立且默认关闭；核心库与验收测试不依赖实验特性；全关配置必须可构建并通过测试。

## 目录结构

```text
include/ytl/                 公共 API（头文件路径即接口契约）
  ytl.h                      聚合头
  device.hpp                 设备枚举（当前仅 CPU）
  tensor.hpp                 Tensor 接口与工厂声明
  ops.hpp                    ops 聚合头（当前含 elementwise）
  ops/{elementwise,unary,activations,matmul,reduce}.hpp  I1 前向算子声明（ytl::ops）
  core/{error,log,rng,dtype,storage}.hpp
src/core/                    core 实现
src/tensor/                  Tensor 实现（tensor/factory/views/conversion/repr）
src/ops/                     I1 前向算子实现（elementwise 等）
src/internal/                内部实现头（不进入 include/ytl）
tests/core/                  core GoogleTest 单测
tests/tensor/                Tensor 单测与 oracle 消费测试
tests/tensor/fixtures/       入库离线 Tensor oracle 夹具（backend=torch）
tests/ops/                   I1 算子单测与 oracle 消费测试
tests/ops/fixtures/          入库离线 ops oracle 夹具（backend=torch）
tools/probe/                 yatle_probe 特性探针
tools/oracle/                PyTorch 离线夹具生成脚本（CI 不执行）
bench/                       Google Benchmark（smoke 与 matmul 基线）
examples/                    示例占位（I0 不实现）
docs/                        需求、设计、ADR、环境与笔记
```

## 文档索引

| 文档 | 说明 |
|---|---|
| [docs/requirements/RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md) | v1.0 需求基线（IR/SR/AR） |
| [docs/design/SDD-yatle-v1.0-I0.md](docs/design/SDD-yatle-v1.0-I0.md) | I0 设计基线 |
| [docs/design/SDD-yatle-v1.0-basic-feature.md](docs/design/SDD-yatle-v1.0-basic-feature.md) | 底层公共框架 + 环境同批交付 SDD（v1.0 设计基线） |
| [docs/design/SDD-yatle-v1.0-I1-tensor.md](docs/design/SDD-yatle-v1.0-I1-tensor.md) | 迭代 I1 Tensor 设计基线（v1.0） |
| [docs/requirements/work-orders/WO-I0.md](docs/requirements/work-orders/WO-I0.md) | I0 工作令 |
| [docs/requirements/work-orders/WO-I1.md](docs/requirements/work-orders/WO-I1.md) | I1 工作令（Tensor 复验与 I1 剩余范围） |
| [docs/requirements/reviews/AR-I0.md](docs/requirements/reviews/AR-I0.md) | I0 验收报告 |
| [docs/requirements/reviews/AR-I1-tensor.md](docs/requirements/reviews/AR-I1-tensor.md) | I1 Tensor 阶段验收报告（含 BUG-001～007） |
| [docs/requirements/reviews/AR-I1-ops-stage1.md](docs/requirements/reviews/AR-I1-ops-stage1.md) | I1 阶段 1 验收报告（AR-OP-01、OBS-I1-04/05、AR-INF-07） |
| [docs/requirements/deliveries/I0-delivery.md](docs/requirements/deliveries/I0-delivery.md) | I0 交付记录 |
| [docs/requirements/deliveries/I1-tensor-delivery.md](docs/requirements/deliveries/I1-tensor-delivery.md) | I1 Tensor 交付记录 |
| [docs/environment.md](docs/environment.md) | 实测环境记录 |
| [docs/architecture.md](docs/architecture.md) | 架构、分层与依赖规则 |
| [docs/cpp26-support.md](docs/cpp26-support.md) | C++26 特性探针结果 |
| [docs/adr/ADR-0001-toolchain.md](docs/adr/ADR-0001-toolchain.md) | 工具链与依赖决策 |
| [docs/adr/ADR-0002-cpp26-features.md](docs/adr/ADR-0002-cpp26-features.md) | C++26 特性采用与回退策略 |
| [docs/notes/dtype-promotion.md](docs/notes/dtype-promotion.md) | DType 提升与显式转换规则 |
| [docs/notes/i1-tensor-semantics.md](docs/notes/i1-tensor-semantics.md) | I1 Tensor 语义、oracle 与偏差记录 |
| [docs/notes/adding-an-op-checklist.md](docs/notes/adding-an-op-checklist.md) | 新增算子接入清单 |
| [docs/notes/devlog-0001.md](docs/notes/devlog-0001.md) | 开发日志 #1（I0） |
| [docs/notes/devlog-0002.md](docs/notes/devlog-0002.md) | 开发日志 #2（I1 Tensor 检视修复与 oracle） |
| [docs/requirements/templates/](docs/requirements/templates/) | 协作模板（BR/CR/交付说明/验收报告/澄清问题单） |

## 约束与范围

- 核心库与验收测试只依赖 GCC 16 已验证的 C++26 能力；反射/契约/`std::simd`/展开语句仅作为默认关闭的实验开关。
- 用户输入错误抛 `ytl::Error` 派生异常；可恢复 I/O 解析返回 `std::expected`；内部不变量用 `YTL_CHECK`/`YTL_ASSERT`。
- RNG 统一使用 `ytl::rng`，不要求与 PyTorch 逐位一致。
- 当前已落地 `core`、I1 Tensor（AR-TEN-01～06）与 I1 OP 范围（AR-OP-01/02/03[I1]/05/06）；I1 剩余 io/oracle 收口按 `WO-I1` 推进。CUDA、Python 绑定、图编译、量化等仍不在 v1.0 范围。
- 本 README 不替代需求/设计基线；范围与验收以 RDS/SDD/WO 为准。
