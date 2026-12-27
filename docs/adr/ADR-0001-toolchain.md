# ADR-0001：工具链、构建系统与依赖策略

| 项 | 内容 |
|---|---|
| 状态 | **已接受（Accepted）**——2026-12-27 |
| 日期 | 2026-12-27 |
| 提案/记录 | Dev（实现与实测），SE 审阅 |
| 决定 | 工具链为 WSL2 Arch Linux + GCC 16.x + CMake 4.x + Ninja + C++26；测试/基准采用系统包 GoogleTest 1.18.0 / Google Benchmark 1.10.0；CI 使用仓库内 Dockerfile 的 Arch 同源 GCC16 容器 |
| 影响 | 构建、CI、依赖获取方式、文档与证据记录；不改变需求范围与验收准则 |

## 1. 背景

RDS v1.0 `SR-SYS-01`/`AR-INF-01`/`AR-INF-03` 要求：WSL2 Arch Linux + GCC 16.x + CMake + Ninja 可从干净环境复现 Debug/Release/ASan 构建；核心 target 启用 `-std=c++26`、`-Wall -Wextra -Wpedantic -Werror`、禁用 `-ffast-math`；CI 覆盖 Linux GCC16 Debug/Release 与独立 ASan+UBSan，且不依赖 PyTorch。

## 2. 决策

1. **编译器与语言标准**
   - 使用 Arch 官方仓库 GCC 16.x（实测 `g++ 16.2.1 20260810`）。
   - CMake 设置 `CMAKE_CXX_STANDARD 26`、`CXX_STANDARD_REQUIRED ON`、`CXX_EXTENSIONS OFF`，并设置 `target_compile_features(yatle PUBLIC cxx_std_26)`。
   - 不使用 MSVC/clang-cl 或 C++20 降级作为 I0 方案。
2. **构建系统**
   - CMake 最低 4.0（实测 4.5.2），生成器 Ninja（实测 1.13.2）。
   - 固定预设名：`dev-debug`、`dev-release`、`asan`、`ci`。
   - 公共库 `yatle`（别名 `yatle::yatle`），测试 `yatle_core_tests`，探针 `yatle_probe`，基准 `yatle_bench_smoke`。
   - 自身 target 仅私有启用 `-Wall -Wextra -Wpedantic -Werror`；第三方依赖不把告警归咎于本项目。
   - 不设置 `-ffast-math`；`asan` 预设使用 `-fsanitize=address,undefined -fno-omit-frame-pointer` 并同步设置链接选项。
3. **依赖获取**
   - I0 使用 Arch 系统包：`gtest 1.18.0-1`、`benchmark 1.10.0-1`（`find_package(GTest REQUIRED)`、`find_package(benchmark REQUIRED)`），避免构建期网络下载；版本记录于 `docs/environment.md`。
   - 后续如需更严格可复现，可改为 FetchContent 固定 tag 并在 ADR/交付说明记录；变更须评估 CI 网络与缓存。
4. **CI 载体**
   - 仓库内 `Dockerfile` 基于 Arch Linux `base-devel` 镜像，安装 `cmake ninja git python gtest benchmark`（不安装 PyTorch/CUDA）。
   - `.github/workflows/ci.yml` 在容器中执行 Debug/Release 构建与 `ctest`、ASan+UBSan 独立任务、探针与基准冒烟；日志作为 artifact 上传。
   - 容器基础镜像 digest 与容器内包版本在首次实际 CI 运行时记录到交付说明/`docs/environment.md`；本地 WSL 无容器工具时，以本地等价命令实测作为过渡证据并说明。

## 3. 备选与取舍

| 备选 | 未采纳原因 |
|---|---|
| FetchContent 获取 GoogleTest/Google Benchmark | 构建期依赖网络；I0 先用系统包并记录版本，后续可评估切换 |
| 使用其他发行版或官方 `gcc:16` 镜像 | 与本地 WSL Arch 不同源，工具链差异风险更高 |
| 降级 C++20 或改用 MSVC/clang-cl | 违背 RDS 基线（C++26 + GCC 16.x） |
| 在 CI 安装 PyTorch 用于测试 | 违背 `SR-SYS-01`/`SR-IO-02`/`AR-INF-03`；oracle 为离线工具链（I1 起） |

## 4. 影响与风险

- Arch rolling 包版本持续滚动；通过 Dockerfile + 首次运行记录 digest/包版本 + CMake 探针降低漂移风险。
- 系统包依赖需要 CI 容器与本地均安装 `gtest`/`benchmark`；Dockerfile 与 README 已列出安装命令。
- 本地 WSL 未安装容器工具（docker/podman），`Dockerfile`/CI 工作流首次远端运行需在 CI 载体可用后补证据；在此之前不声称 CI 已绿灯。

## 5. 证据

- 实测环境：`docs/environment.md`。
- 构建/测试：`cmake --preset dev-debug|dev-release|asan|ci` 均配置/构建/`ctest` 通过（21/21）。
- 探针与特性：`docs/cpp26-support.md`。
- 构建配置：`CMakeLists.txt`、`CMakePresets.json`、`Dockerfile`、`.github/workflows/ci.yml`。

## 6. 回退策略

- 若未来 GCC/CMake 升级导致构建失败：锁定 Arch 包版本或使用已记录 digest 的容器镜像；不得静默降级到 C++20 或改用其他编译器，需先提交澄清/CR。
- 若系统包不可用：切换 FetchContent 并固定版本标签，记录于本 ADR/交付说明。
- 若 CI 容器不可用：保留本地等价命令与日志，必要时经 SE 确认过渡方案；测试/CI 不得从 v1.0 永久裁剪。
