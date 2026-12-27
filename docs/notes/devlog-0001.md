# Devlog #1 — 迭代 I0：基础环境、底层公共框架与质量门禁

> 说明：本文件保留 I0 当时的过程与证据快照（21 个单测）；I1 Tensor 与 SE 检视修复后的当前状态见 [devlog-0002.md](devlog-0002.md)。

- 日期：2026-12-27
- 范围：I0（AR-INF-01～AR-INF-08）及 SE 限定的底层公共框架 `dtype`/`storage`/`error`/`log`/`rng`
- 关联提交：`bc8db6f`（初始骨架与最小 CMake）及本次后续提交

## 1. 过程记录

1. **环境准备**
   - 实测 WSL2 Arch Linux x86_64：GCC 16.2.1、CMake 4.5.2、Ninja 1.13.2、Python 3.14.10、Git 2.98.0。
   - `docs/environment.md` 记录环境、CPU/内存/GPU（RTX 5070 Ti 仅记录，I0 不使用）。
   - 创建 SDD-I0 §2.2 目录骨架，初始化 Git 仓库，初始提交 `bc8db6f`。
   - 发现本地缺少 `cmake`/`ninja` 后安装；安装 Google Benchmark 1.10.0 系统包（GoogleTest 1.18.0 已存在）。
2. **构建与质量门禁**
   - `CMakeLists.txt` 扩展为真实静态库 `yatle`（别名 `yatle::yatle`），4 个预设：`dev-debug`、`dev-release`、`asan`、`ci`。
   - 自身 target 启用 `-Wall -Wextra -Wpedantic -Werror`；未启用 `-ffast-math`。
   - 四个实验开关默认 OFF 且独立；全关配置构建与单测通过。
   - CMake `check_cxx_source_compiles` 实测 15 项特性/能力；`yatle_probe` 输出特性矩阵。
   - 接入 GoogleTest/CTest（21 个单测）与 Google Benchmark 冒烟 target `yatle_bench_smoke`。
3. **底层公共框架实现**
   - `core/error`：`ytl::Error` + `ShapeError`/`DTypeError`/`DeviceError`/`IOError`/`IndexError`；统一上下文消息格式；`parse_u64` 返回 `std::expected`；`YTL_CHECK`/`YTL_ASSERT` 死亡测试覆盖。
   - `core/log`：四级日志，`std::format`/`std::print` 输出 stderr，mutex 保护；`YATLE_ENABLE_DEBUG_LOG` 控制 debug 输出。
   - `core/rng`：`std::philox4x64`；同种子同序列、异种子不同、状态的保存/恢复与非法状态拒绝；正态分布基本统计检验。
   - `core/dtype`：五种 dtype 属性、提升规则、C++ 类型映射。
   - `core/storage`：共享引用计数、64 字节对齐、注入 allocator 与统计、`from_blob` + deleter、非法参数异常。
   - 聚合头 `include/ytl/ytl.h`。
4. **文档与协作**
   - README、架构文档、dtype 提升表、接入清单、cpp26-support、ADR-0001/0002、协作模板、环境记录更新、CI 工作流与 Dockerfile。

## 2. 问题与处理

| 问题 | 处理 |
|---|---|
| `std::vector`/`from_blob` 等 `[[nodiscard]]` 返回在 `EXPECT_THROW` 中触发 `-Werror=unused-result` | 在测试表达式中显式 `(void)` 转换 |
| CMake 反射检查最初把 `^^int` 放在运行时 `constexpr` 比较中失败 | 改为 `consteval` + `static_assert` 检测；确认 GCC 16.2.1 需 `-freflection` |
| 探针 `value == value` 触发 `-Werror=tautological-compare` | 改为两个同种子 `philox4x64` 首输出比较 |
| `std::execution` 仅有 `<execution>` 头，`std::execution::just` 不可用 | 探针如实记录为部分可用，不引入依赖 |
| 本地无 docker/podman，无法在 WSL 内构建容器镜像 | 提供 `Dockerfile` + GitHub Actions 工作流；本地用四预设等价命令验证，CI 实际运行待远端/容器工具可用后补证据 |

## 3. 验证结果（本地实测）

| 项目 | 命令 | 结果 |
|---|---|---|
| Debug 构建/测试 | `cmake --preset dev-debug && cmake --build --preset dev-debug && ctest --preset dev-debug` | 21/21 通过 |
| Release 构建/测试 | `cmake --preset dev-release && cmake --build --preset dev-release && ctest --preset dev-release` | 21/21 通过（debug 日志关闭测试覆盖） |
| ASan+UBSan | `cmake --preset asan && cmake --build --preset asan && ctest --preset asan` | 21/21 通过 |
| CI 预设 | `cmake --preset ci && cmake --build --preset ci && ctest --preset ci` | 21/21 通过 |
| 探针 | `./build/dev-debug/yatle_probe` | 输出 15 项特性结果，退出码 0 |
| 基准冒烟 | `./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s` | 可运行（BM_RngUniform） |

## 4. 关键决策与待确认

- 基础功能范围按 SE 指示限定为底层公共框架（`dtype/storage/error/log/rng`）；`SDD-yatle-v1.0-basic-feature.md` 已按此重写并经 SE 确认进入 v1.0 设计基线。
- 测试/基准依赖采用系统包（gtest 1.18.0 / benchmark 1.10.0），已记录于 `docs/environment.md` 与 ADR-0001。
- 待 Dev/SE 确认：CR-001 范围与迭代归属、`AR-TEN-01/02` 是否提前验收、CI 载体可用性、系统包 vs FetchContent。
- 下一步：I0 验收与 CI 证据见 `AR-I0.md`/`I0-delivery.md`；I1 Tensor 与后续修复见 [devlog-0002.md](devlog-0002.md)。
