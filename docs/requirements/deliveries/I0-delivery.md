# I0 迭代交付记录（SE 补登记）

> **基线状态更正（2026-12-27）**：RDS v1.0 基线暂缓（原 BR-001 未经项目所有者本人签署，见 [../reviews/BR-001-correction.md](../reviews/BR-001-correction.md)）；本交付记录仅为历史工作记录，相关验收/完成状态不构成生效结论；暂停 I1 及后续开发/验收，待项目所有者本人评审基线后决定是否确认。

- 提交范围（commit/tag）：`002ea5a`（core 框架 + I0 门禁）、`a758ce7`（CMake 检查模块化/compile_commands/basic SDD 基线），经 PR #1 合并至 `main`（merge `0632666`）
- 迭代目标与承诺 AR：I0 工具链与工程底座，AR-INF-01～AR-INF-08
- 环境（实测，详见 `docs/environment.md`）：WSL2 Arch Linux x86_64；`g++ 16.2.1 20260810`；CMake `4.5.2`；Ninja `1.13.2`；Python `3.14.10`；Git `2.98.0`；GoogleTest `1.18.0`、Google Benchmark `1.10.0`（系统包）；CPU Ryzen 7 9800X3D；GPU RTX 5070 Ti 仅记录
- 登记说明：本文件由 SE 依据 Dev（Yatle Dev Assoc.）2026-12-27 交接与仓库/CI 实测证据补登记；原 `I0-delivery.md` 未在合并前提交。Dev Assoc. 已按 2026-12-27 仓库状态完成 OBS-I0-01/OBS-I0-02 文档校对与补充（见 §5 与本轮提交 `ce21832`），**最终待 Dev 确认/署名**。

## 1. 逐 AR 交付情况

| AR 编号 | 状态 | 实现摘要 | 证据（命令、日志、报告路径） | 偏差/遗留 |
|---|---|---|---|---|
| AR-INF-01 | 完成 | CMake 4.x + Ninja、C++26、`-Wall -Wextra -Wpedantic -Werror`、无 `-ffast-math`；预设 `dev-debug`/`dev-release`/`asan`/`ci`；库/测试/探针/基准 target | `CMakeLists.txt`、`CMakePresets.json`、`README.md`；SE 在 `git archive` 干净副本复跑四预设构建 + `ctest` 通过（73/73）；OBS-I0-01 已同步后本地四预设 79/79（`ce21832`） | —（README 状态文字已更新） |
| AR-INF-02 | 完成 | `yatle_probe`（15 项特性实测）；四个独立实验开关默认 OFF；全关配置通过；ADR-0001/0002 | `tools/probe/yatle_probe.cpp`、`docs/cpp26-support.md`、`docs/adr/ADR-0001-toolchain.md`、`docs/adr/ADR-0002-cpp26-features.md`；SE 复跑探针退出 0；四开关分别 ON 与全 ON 配置/构建/测试均通过（73/73） | `std::execution::just` 不可用（如实记录，不依赖） |
| AR-INF-03 | 完成 | GoogleTest/CTest（SE 复核时 73 tests，2026-12-27 检视修复后 79 tests）、Google Benchmark 冒烟、GitHub Actions（Arch GCC16 容器，Debug/Release + 独立 ASan+UBSan，无 torch）、Dockerfile | `.github/workflows/ci.yml`、`Dockerfile`；SE 复跑四预设 73/73（含 ASan+UBSan）；CI run 52117553959 两个 job 均 completed/success：<https://github.com/luoliawow/yatle/actions/runs/52117553959>；`environment.md` 已记录 CI 与 oracle 约束 | CI 日志 artifact 未由 SE 下载逐字节核验；README/environment 中“CI 尚未运行”表述已更新 |
| AR-INF-04 | 完成 | `ytl::Error` + ShapeError/DTypeError/DeviceError/IOError/IndexError；统一上下文格式；`parse_u64` 返回 `std::expected`；`YTL_CHECK`/`YTL_ASSERT` | `include/ytl/core/error.hpp`、`src/core/error.cpp`、`tests/core/test_error.cpp`；SE 复跑通过 | — |
| AR-INF-05 | 完成 | `ytl::log` error/warn/info/debug，`std::format`/`std::print`，stderr、mutex、编译期 debug 开关 | `include/ytl/core/log.hpp`、`src/core/log.cpp`、`tests/core/test_log.cpp`；Release 无 debug 输出测试通过 | — |
| AR-INF-06 | 完成 | `ytl::rng` manual_seed/Generator/均匀/正态/状态保存恢复；`std::philox4x64` | `include/ytl/core/rng.hpp`、`src/core/rng.cpp`、`tests/core/test_rng.cpp`；Tensor `rand/randn` 已统一接入默认生成器（`Factory.RandAndRandnUseDefaultGenerator`） | 不要求与 PyTorch RNG 逐位一致（ADR-0002） |
| AR-INF-07 | 开发（跨 I0–I1，未完成） | 架构分层、公共/内部头边界、依赖检查命令、新增算子接入清单 | `docs/architecture.md`、`docs/notes/adding-an-op-checklist.md`、`include/ytl/ytl.h`；SE 执行头边界/`using namespace std`/`-ffast-math` 检查通过 | 清单需在 AR-OP-01 交付时实际使用并复核；按 RDS 跨迭代 AR 最后一段验收后置“完成” |
| AR-INF-08 | 完成 | README、docs/adr、docs/notes、协作文档模板（BR/CR/交付/验收/澄清）、devlog #1/#2 | `README.md`、`docs/requirements/templates/*`、`docs/notes/devlog-0001.md`、`docs/notes/devlog-0002.md`、`docs/adr/ADR-0001/0002`、`reviews/BR-001.md` | OBS-I0-01 状态文字已同步（README/environment/architecture/devlog #2）；I0 交付说明由 SE 补登记、Dev Assoc. 已校对，待 Dev 最终确认 |

## 2. 测试与对拍结果摘要

- 单元测试：SE 在 `/tmp` 干净副本（`git archive HEAD`）执行
  - `cmake --preset dev-debug && cmake --build --preset dev-debug && ctest --preset dev-debug` → 73/73 通过
  - `cmake --preset dev-release && cmake --build --preset dev-release && ctest --preset dev-release` → 73/73 通过
  - `cmake --preset ci && cmake --build --preset ci && ctest --preset ci` → 73/73 通过
  - `cmake --preset asan && cmake --build --preset asan && ctest --preset asan` → 73/73 通过（预设含 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`、`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`）
- 探针：`./build/dev-debug/yatle_probe` 退出码 0，15 项输出与 `docs/cpp26-support.md` 一致
- 编译选项抽查（`compile_commands.json`）：`-std=c++26`、`-Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`；四个 `YATLE_ENABLE_*=0` 默认全关
- 实验开关：分别将 REFLECTION / CONTRACTS / SIMD / EXPANSION_STATEMENTS 设为 ON，以及四者同时 ON，配置/构建/`ctest` 均 73/73 通过
- 依赖检查（`docs/architecture.md` §6 命令）：公共头无内部头引用、无 `using namespace std`、`include/ytl/core` 无反向依赖、构建配置无 `-ffast-math`
- Sanitizer：ASan+UBSan 73/73 通过（在 `dev-debug` 与 `asan` 预设下复跑稳定，无 flaky）
- Oracle / Gradcheck / 基准：I0 不要求；基准冒烟 `yatle_bench_smoke` 存在（未作为性能结论）

## 3. 设计说明与偏差

- 基础框架范围按 `SDD-yatle-v1.0-basic-feature.md` v1.0 执行：`dtype`/`storage` 随 I0 先落地，完整 I1 验收在 I1 进行。
- 测试/基准依赖采用 Arch 系统包（gtest 1.18.0 / benchmark 1.10.0），记录于 ADR-0001/`docs/environment.md`；CI 使用 `archlinux:base-devel` 容器（与本地 Arch 同源 GCC16）。
- 过程偏差（历史记录）：`WO-I1` 未在 I1 Tensor 实现前签发（原记录称 SDD-I1-Tensor 已基线；现设计基线随需求基线暂缓）；I0/I1 正式交付说明未提交。SE 已在本次复核中补登记交付记录并补发后续工作令/计划（现均随基线暂缓暂停）。

## 4. 问题、风险与需要 SE 决策的事项

- OBS-I0-01（文档，轻微）：已由 Dev Assoc. 于 2026-12-27 同步：`README.md` 更新进度/SDD-I1 v1.0/目录/文档索引/oracle 步骤；`docs/environment.md` 更新 79/79 本地结果、CI run 链接与独立 oracle venv 约束；`docs/architecture.md` 同步 I1 Tensor 边界；新增 `docs/notes/devlog-0002.md`，`devlog-0001.md` 保留 I0 历史快照并加说明。
- OBS-I0-02（流程，一般）：交付说明缺失；SE 以本文件补登记，Dev Assoc. 已按当前仓库状态校对 §1/§4/§5，**待 Dev 最终确认/署名**。
- 未完成项：AR-INF-07 待 AR-OP-01 交付时复核接入清单；`CR-001`（basic-feature 范围）未见正式记录，当前不影响已交付范围与验收。

## 5. 文档校对补充（2026-12-27，Dev Assoc.）

- 校对提交：`ce21832`（I1 Tensor SE 检视修复同期，含 README/architecture/environment/devlog-0001/0002 与 I1 Tensor 修复；不含 SE 维护的 RDS/RTM/TRACE/AR 评审文件）。
- 本地复核（同提交）：`dev-debug`/`dev-release`/`ci`/`asan` 四预设均 **79/79 通过**；`yatle_probe` 退出码 0；基准冒烟退出码 0。
- 仍由 Dev 最终确认/署名：本交付记录与 `I1-tensor-delivery.md` 的 Dev 确认；`CR-001` 流程项。

## 6. SE 文档同步复验确认（2026-12-27，PR #2）

- OBS-I0-01 **关闭**：SE 复核 `README.md`、`docs/environment.md`、`docs/architecture.md`、`docs/notes/devlog-0001.md`/`devlog-0002.md`，状态、测试数（79）、CI 链接、Tensor 目录与 oracle 约束已同步，无虚假 CI/oracle 声明；新增 OBS-I1-05（README 仍写“等待 SE 复验”，Dev 下一轮同步）。
- OBS-I0-02：交付记录由 SE 补登记、Dev Assoc. 校对；**Dev 最终确认/署名仍待项目所有者**。
- I0 验收结论维持：AR-INF-01～06、08 完成；AR-INF-07 跨 I1 保持开发（待 AR-OP-01 复核接入清单）。
