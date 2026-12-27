# YATLE 环境记录（I0）

- 记录日期：2026-12-27（更新：底层公共框架与质量门禁落地）
- 适用范围：迭代 I0（AR-INF-01～AR-INF-08）；v1.0 验收全部在 CPU 上完成
- 工作目录：`/root/code/yatel`（WSL 原生文件系统，不在 `/mnt/c`）

## 1. 宿主与系统

| 项 | 实测值 |
|---|---|
| 宿主/WSL | Windows + WSL2（`wsl.exe -l -v`：`* archlinux Running 2`） |
| `uname -a` | `Linux WIN-AU39G2B0B7B 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Tue Oct 27 00:24:11 UTC 2026 x86_64 GNU/Linux` |
| 发行版 | Arch Linux（rolling） |
| 架构 | x86_64 |

## 2. 工具链（实测）

| 工具 | 实测值 | 备注 |
|---|---|---|
| `g++` | `g++ (GCC) 16.2.1 20260810` | 符合 GCC 16.x 基线 |
| `cmake` | `cmake version 4.5.2` | 已安装（I0 步骤 1 补装） |
| `ninja` | `1.13.2` | 已安装（I0 步骤 1 补装） |
| `python` | `Python 3.14.10` | I0 仅确认可用；oracle 环境自 I1 起另行建立 |
| `git` | `git version 2.98.0` | 版本控制 |
| `uv` | `0.14.0` | 本地 `.venv/` 工具环境（不属运行时依赖） |
| `gtest` | `1.18.0-1` | 系统包，供 GoogleTest/CTest 使用 |
| `benchmark` | `1.10.0-1` | 系统包，供 Google Benchmark 冒烟使用 |

## 3. 硬件

| 项 | 实测值 | 说明 |
|---|---|---|
| CPU | AMD Ryzen 7 9800X3D 8-Core Processor，16 逻辑 CPU（8 核 × 2 线程） | 后续基准报告记录 |
| 内存 | 约 15 GiB（`free -h`：15Gi） | — |
| GPU | NVIDIA GeForce RTX 5070 Ti，16303 MiB | 仅记录；v1.0/I0 不使用 |

## 4. 构建与验证命令（本地实测）

```bash
cmake --preset dev-debug && cmake --build --preset dev-debug && ctest --preset dev-debug
cmake --preset dev-release && cmake --build --preset dev-release && ctest --preset dev-release
cmake --preset asan && cmake --build --preset asan && \
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --preset asan
cmake --preset ci && cmake --build --preset ci && ctest --preset ci
./build/dev-debug/yatle_probe
./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s
```

- 本地结果（2026-12-27）：四个预设均配置/构建成功，`ctest` 21/21 通过；探针退出码 0，输出见 `docs/cpp26-support.md`；基准冒烟可运行。
- CMake 特性检查（配置阶段 `check_cxx_source_compiles`）：`std::execution::just` 编译失败（记为部分可用），其余被测特性可用（反射/契约需 `-freflection`/`-fcontracts`，仅探针检查，核心默认不使用）。

## 5. 约束与说明

- I0 **不安装 PyTorch**、不创建 oracle venv、不安装 CUDA/GPU 驱动（I1 起按 RDS 3.2 建独立 oracle 环境）。
- 项目构建默认禁用 `-ffast-math`；核心 target 启用 `-Wall -Wextra -Wpedantic -Werror`。
- 四个实验特性开关（`YATLE_ENABLE_REFLECTION`、`YATLE_ENABLE_CONTRACTS`、`YATLE_ENABLE_SIMD`、`YATLE_ENABLE_EXPANSION_STATEMENTS`）默认 OFF 且相互独立；全关配置必须可构建/通过测试。
- 依赖获取：GoogleTest / Google Benchmark 当前采用 Arch 系统包（版本见上）；如需切换 FetchContent 固定版本，需在 ADR-0001/交付说明记录。
- CI：仓库提供 `Dockerfile`（`archlinux:base-devel` + `cmake ninja git python gtest benchmark`）与 `.github/workflows/ci.yml`；**本地 WSL 无 docker/podman，容器/远端 CI 尚未实际运行**，首次运行后需记录镜像 digest、容器内包版本与日志链接。
- 环境发生变更（安装/升级编译器、CMake、依赖）后需更新本表并在交付说明中注明。

## 6. 复测命令

```bash
uname -a
grep -E '^(NAME|PRETTY_NAME|ID|VERSION)=' /etc/os-release
g++ --version
cmake --version
ninja --version
python --version
git --version
pacman -Q gcc cmake ninja gtest benchmark
lscpu | grep -E 'Model name|^CPU\(s\)'
free -h
```
