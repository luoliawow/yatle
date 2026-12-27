# YATLE — Yet Another Tensor Learning Engine

`yatle` 是一个用 C++26 从零实现、CPU 优先、对标 PyTorch 的学习型深度学习框架。C++ 命名空间为 `ytl`，公共头文件根目录为 `include/ytl/`，聚合头为 `<ytl/ytl.h>`。

> 当前进度：迭代 I0（准备与工具链）进行中；已交付基础环境与底层公共框架 `dtype` / `storage` / `error` / `log` / `rng`。需求与设计基线见 [docs/requirements/RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md) 与 [docs/design/SDD-yatle-v1.0-I0.md](docs/design/SDD-yatle-v1.0-I0.md)。

## 环境要求

- WSL2 Arch Linux（x86_64），工作目录在 WSL 原生文件系统（不要直接在 `/mnt/c` 编译）。
- GCC 16.x、CMake 4.x、Ninja、Git、Python（仅工具脚本；I0 不安装 PyTorch）。
- 测试/基准依赖：GoogleTest、Google Benchmark（当前通过系统包 `gtest 1.18.0`、`benchmark 1.10.0` 提供）。
- 详细实测版本见 [docs/environment.md](docs/environment.md)。

```bash
sudo pacman -S --needed base-devel gcc cmake ninja git python gtest benchmark
g++ --version
cmake --version
ninja --version
```

## 构建与测试

所有命令均可从仓库根目录复制执行（I0 不启用 `-ffast-math`）：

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
- I0 基准仅为冒烟，不构成性能基线结论。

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
  core/{error,log,rng,dtype,storage}.hpp
src/core/                    实现
src/internal/                内部实现头（不进入 include/ytl）
tests/core/                  GoogleTest 单测（由 CTest 发现）
tools/probe/                 yatle_probe 特性探针
bench/                       Google Benchmark 冒烟
examples/                    示例占位（I0 不实现）
docs/                        需求、设计、ADR、环境与笔记
```

## 文档索引

| 文档 | 说明 |
|---|---|
| [docs/requirements/RDS-yatle-v1.0.md](docs/requirements/RDS-yatle-v1.0.md) | v1.0 需求基线（IR/SR/AR） |
| [docs/design/SDD-yatle-v1.0-I0.md](docs/design/SDD-yatle-v1.0-I0.md) | I0 设计基线 |
| [docs/design/SDD-yatle-v1.0-basic-feature.md](docs/design/SDD-yatle-v1.0-basic-feature.md) | 底层公共框架 + 环境同批交付 SDD（v1.0 设计基线） |
| [docs/design/SDD-yatle-v1.0-I1-tensor.md](docs/design/SDD-yatle-v1.0-I1-tensor.md) | 迭代 I1 Tensor 基础设计说明（v0.1 评审稿） |
| [docs/requirements/work-orders/WO-I0.md](docs/requirements/work-orders/WO-I0.md) | I0 工作令 |
| [docs/environment.md](docs/environment.md) | 实测环境记录 |
| [docs/architecture.md](docs/architecture.md) | 架构、分层与依赖规则 |
| [docs/cpp26-support.md](docs/cpp26-support.md) | C++26 特性探针结果 |
| [docs/adr/ADR-0001-toolchain.md](docs/adr/ADR-0001-toolchain.md) | 工具链与依赖决策 |
| [docs/adr/ADR-0002-cpp26-features.md](docs/adr/ADR-0002-cpp26-features.md) | C++26 特性采用与回退策略 |
| [docs/notes/dtype-promotion.md](docs/notes/dtype-promotion.md) | DType 提升规则表 |
| [docs/notes/adding-an-op-checklist.md](docs/notes/adding-an-op-checklist.md) | 新增算子接入清单 |
| [docs/notes/devlog-0001.md](docs/notes/devlog-0001.md) | 开发日志 #1 |
| [docs/requirements/templates/](docs/requirements/templates/) | 协作模板（BR/CR/交付说明/验收报告/澄清问题单） |

## 约束与范围

- 核心库与验收测试只依赖 GCC 16 已验证的 C++26 能力；反射/契约/`std::simd`/展开语句仅作为默认关闭的实验开关。
- 用户输入错误抛 `ytl::Error` 派生异常；可恢复 I/O 解析返回 `std::expected`；内部不变量用 `YTL_CHECK`/`YTL_ASSERT`。
- RNG 统一使用 `ytl::rng`，不要求与 PyTorch 逐位一致。
- I0 不包含 Tensor/算子/autograd/nn 功能实现、oracle 夹具正式交付、benchmark 性能基线、PyTorch 环境安装与 CUDA。
- 本 README 不替代需求/设计基线；范围与验收以 RDS/SDD/WO 为准。
