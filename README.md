# YATLE — Yet Another Tensor Learning Engine

> **基线状态（2026-12-27 更正）**：按项目所有者决定，**v1.0 需求基线暂缓**，状态为 **“待项目所有者评审（基线暂缓）”**。原 BR-001 未经项目所有者本人评审/签署，不生效；**暂停 I1 及后续任何开发/验收推进，不再新增基线或下发工作令**。纠正记录见 [docs/requirements/reviews/BR-001-correction.md](docs/requirements/reviews/BR-001-correction.md)，审阅指南见 [docs/requirements/reviews/RDS-v1.0-review-guide.md](docs/requirements/reviews/RDS-v1.0-review-guide.md)。以下进度与设计/SDD 文档仅为历史实施与待评审提案，不作为已锁定基线或生效约束。

`yatle` 是一个用 C++26 从零实现、CPU 优先、对标 PyTorch 的学习型深度学习框架。C++ 命名空间为 `ytl`，公共头文件根目录为 `include/ytl/`，聚合头为 `<ytl/ytl.h>`。

> 历史进度（基线暂缓前，仅供了解代码现状）：I0 工具链/底层框架与 I1 Tensor 模块（AR-TEN-01～06）代码已合并且 SE 有历史自检/复验记录（79/79 测试通过，PyTorch 离线 oracle `backend=torch` 90 cases）；I1 其余 ops/io/benchmark 尚未交付，已暂停。历史需求评审稿见 [docs/requirements/RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md)（v1.0-RC3，待项目所有者评审）；设计评审稿见 `docs/design/SDD-yatle-v1.0-*.md`（设计基线暂缓，不生效）。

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
```

- 生成文件 `tests/tensor/fixtures/tensor_oracle_v1.txt` 必须包含 `# backend=torch` 文件头；`tests/tensor/test_oracle.cpp` 会校验该来源头，拒绝 `reference-fallback` 夹具。
- 转换与边界语义及与 PyTorch 的已知偏差记录在 [docs/notes/i1-tensor-semantics.md](docs/notes/i1-tensor-semantics.md)。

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
  core/{error,log,rng,dtype,storage}.hpp
src/core/                    core 实现
src/tensor/                  Tensor 实现（tensor/factory/views/conversion/repr）
src/internal/                内部实现头（不进入 include/ytl）
tests/core/                  core GoogleTest 单测
tests/tensor/                Tensor 单测与 oracle 消费测试
tests/tensor/fixtures/       入库离线 oracle 夹具（backend=torch）
tools/probe/                 yatle_probe 特性探针
tools/oracle/                PyTorch 离线夹具生成脚本（CI 不执行）
bench/                       Google Benchmark 冒烟
examples/                    示例占位（I0 不实现）
docs/                        需求、设计、ADR、环境与笔记
```

## 文档索引

| 文档 | 说明 |
|---|---|
| [docs/requirements/RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md) | v1.0 需求基线（IR/SR/AR） |
| [docs/design/SDD-yatle-v1.0-I0.md](docs/design/SDD-yatle-v1.0-I0.md) | I0 设计说明书（评审稿；设计基线暂缓，待项目所有者评审） |
| [docs/design/SDD-yatle-v1.0-basic-feature.md](docs/design/SDD-yatle-v1.0-basic-feature.md) | 底层公共框架 + 环境同批交付 SDD（评审稿；设计基线暂缓） |
| [docs/design/SDD-yatle-v1.0-I1-tensor.md](docs/design/SDD-yatle-v1.0-I1-tensor.md) | 迭代 I1 Tensor 设计说明书（评审稿；设计基线暂缓） |
| [docs/requirements/work-orders/WO-I0.md](docs/requirements/work-orders/WO-I0.md) | I0 工作令 |
| [docs/requirements/work-orders/WO-I1.md](docs/requirements/work-orders/WO-I1.md) | I1 工作令（Tensor 复验与 I1 剩余范围） |
| [docs/requirements/reviews/AR-I0.md](docs/requirements/reviews/AR-I0.md) | I0 验收报告 |
| [docs/requirements/reviews/AR-I1-tensor.md](docs/requirements/reviews/AR-I1-tensor.md) | I1 Tensor 阶段验收报告（含 BUG-001～007） |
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
| [docs/design/SDD-yatle-v1.0-I1-ops-io.md](docs/design/SDD-yatle-v1.0-I1-ops-io.md) | 迭代 I1 剩余 ops/io/oracle/bench 设计说明书（评审稿；设计基线暂缓） |
| [docs/requirements/reviews/BR-001-correction.md](docs/requirements/reviews/BR-001-correction.md) | 基线状态纠正记录：BR-001 未生效、v1.0 基线暂缓、暂停推进 |
| [docs/requirements/reviews/RDS-v1.0-review-guide.md](docs/requirements/reviews/RDS-v1.0-review-guide.md) | RDS v1.0 项目所有者审阅指南（章节路径与待确认项） |
| [docs/requirements/templates/](docs/requirements/templates/) | 协作模板（BR/CR/交付说明/验收报告/澄清问题单） |

## 约束与范围

- 核心库与验收测试只依赖 GCC 16 已验证的 C++26 能力；反射/契约/`std::simd`/展开语句仅作为默认关闭的实验开关。
- 用户输入错误抛 `ytl::Error` 派生异常；可恢复 I/O 解析返回 `std::expected`；内部不变量用 `YTL_CHECK`/`YTL_ASSERT`。
- RNG 统一使用 `ytl::rng`，不要求与 PyTorch 逐位一致。
- 当前代码已落地 `core` 与 I1 Tensor（历史实现）；**因 v1.0 基线暂缓，暂停 I1 其余 ops/io/benchmark 及后续开发/验收推进**，待项目所有者本人评审确认后另行决定。CUDA、Python 绑定、图编译、量化等仍在待评审的 v1.0 范围外提案中。
- 本 README 不替代需求/设计文档；范围与验收以经项目所有者本人签署的 RDS/SDD/WO 为准；当前基线暂缓，`RDS-yatle-v1.0.md`、SDD、WO 均不作为生效约束。
