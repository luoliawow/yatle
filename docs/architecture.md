# YATLE 架构与依赖规则

- 文档日期：2026-12-27（I0 基线，I1 Tensor 落地后同步）
- 依据：RDS v1.0 §3.3 / DEC-01～DEC-10；`SDD-yatle-v1.0-I0.md` §2、§6；`SDD-yatle-v1.0-I1-tensor.md` v1.0

## 1. 分层与依赖方向

依赖只能自上而下，禁止反向依赖与循环依赖：

```text
examples/ (I1+)
   │
nn · optim · data · training (I3+)
   │
autograd (I2+)
   │
ops (I1+)
   │
tensor (I1+)
   │
core  ← I0：error / log / rng / dtype / storage
   │
C++26 标准库（+ 默认关闭的可选实验特性）
```

- I0 落地的模块：`core/error`、`core/log`、`core/rng`、`core/dtype`、`core/storage`，以及探针、测试、基准与构建/CI 基础设施。
- I1 已落地 `tensor` 模块：`include/ytl/device.hpp`、`include/ytl/tensor.hpp`，实现位于 `src/tensor/`（`tensor`/`factory`/`views`/`conversion`/`repr`），内部结构与访问器位于 `src/internal/tensor_impl.hpp`；测试位于 `tests/tensor/`。
- 基础功能与 Tensor 设计评审稿见 `docs/design/SDD-yatle-v1.0-basic-feature.md`、`docs/design/SDD-yatle-v1.0-I1-tensor.md`（设计基线随 RDS v1.0 基线暂缓，待项目所有者评审；正式范围以经所有者签署的 RDS/CR/WO 为准）。
- ops、autograd、nn 等按 RDS/WO 在后续迭代交付，不得在 Tensor/core 中反向依赖。

## 2. 目录与头文件边界

| 路径 | 内容 | 规则 |
|---|---|---|
| `include/ytl/` | 公共 API 头文件 | 公共契约；修改需遵循设计基线/CR |
| `include/ytl/ytl.h` | 公共聚合头 | 聚合 `internal` 之外的公共头（core、`device.hpp`、`tensor.hpp`） |
| `include/ytl/core/*.hpp` | core 公共头 | 禁止包含 `src/` 下内部头或第三方头；禁止反向包含 tensor/ops/autograd/nn |
| `include/ytl/device.hpp`、`tensor.hpp` | I1 公共头 | 不包含 `src/` 下内部头；`tensor.hpp` 当前仅前向声明 `internal::TensorImpl`（SUGG-01 后续评估隐藏实现） |
| `src/core/*.cpp` | core 实现 | 可包含 `include/ytl/` 与 `src/internal/` |
| `src/tensor/*.cpp` | Tensor 实现 | 通过公共 API/内部访问器工作，不反向依赖 ops/autograd/nn |
| `src/internal/` | 内部实现头 | 不得被公共头包含，不进入公共 include 路径 |
| `tests/core/`、`tests/tensor/` | GoogleTest 单测 | 只使用公共 API（死亡测试/内部宏例外按 SDD）；oracle 夹具位于 `tests/tensor/fixtures/` |
| `tools/probe/` | `yatle_probe` | 独立可执行，不进入 `yatle` 库依赖 |
| `tools/oracle/` | PyTorch 离线夹具生成脚本 | 仅本地 oracle venv 运行；CI/C++ 测试不导入 torch |
| `bench/` | Google Benchmark 冒烟 | 独立可执行 |
| `examples/` | 示例占位 | I0 不实现示例 |
| `docs/` | 需求/设计/ADR/环境/笔记 | 需求基线文件仅 SE 维护 |

规则：

1. 公共 API 位于 `namespace ytl`（子命名空间 `ytl::log`、`ytl::rng`）；头文件路径与命名属于接口契约。
2. 公共头不得暴露不必要的第三方/实现依赖；内部实现细节只放 `src/`。
3. 禁止 `using namespace std;`；禁止非必要的全局可变状态（RNG 默认生成器除外，使用约束见 `rng.hpp` 注释）。
4. 公共库 target `yatle`（别名 `yatle::yatle`）；探针 `yatle_probe`；测试 `yatle_core_tests`/`yatle_tensor_tests`；基准 `yatle_bench_smoke`。
5. 不引入 `-ffast-math`；自身 target 启用 `-Wall -Wextra -Wpedantic -Werror`。

## 3. 错误与日志策略

- **用户输入错误**（非法 shape/dtype/device/参数/索引）→ 抛出 `ytl::Error` 派生异常（`ShapeError`/`DTypeError`/`DeviceError`/`IOError`/`IndexError`），消息统一包含 `op` 与 `shape`/`dtype`（可用时含 `device`）上下文。
- **可恢复 I/O 解析错误** → 返回 `std::expected<T, IOParseError>`（示例：`parse_u64`），不抛异常。
- **内部不变量** → `YTL_CHECK` / `YTL_ASSERT`，失败输出文件/行号/条件/消息并终止；不得用于校验外部用户输入。
- **日志** → `ytl::log::{error,warn,info,debug}`，基于 `std::format`/`std::print`，输出到 stderr；`YATLE_ENABLE_DEBUG_LOG` 为 0 时 `debug` 无输出且不调用格式化。库内不强制调用方使用日志宏。

## 4. RNG 约定

- 所有随机性入口统一使用 `ytl::rng`（`Generator` / `manual_seed` / `default_generator`）；后续 Tensor `rand/randn`、初始化、Dropout、DataLoader shuffle 不得各自造 RNG。
- 当前实现基于 `std::philox4x64`；同种子同序列、异种子不同序列、状态保存/恢复一致。
- 不要求与 PyTorch RNG 逐位一致；默认生成器不保证线程安全，并行场景使用独立 `Generator`。

## 5. 新增模块/算子接入路径

- 新增算子清单：`docs/notes/adding-an-op-checklist.md`（shape 校验、前向 kernel、反向节点、单测、oracle、gradcheck、性能记录、文档/偏差登记）。
- 新模块必须遵守分层方向；公共头放 `include/ytl/` 对应子目录，实现放 `src/`，测试放 `tests/`，并在设计文档/交付说明中记录接口与证据。

## 6. 依赖与循环检查（I0 骨架版）

可用的简单检查示例（不依赖第三方工具）：

```bash
# 1) 公共头不得包含 src/ 或内部头
! grep -R -nE '#include\s+"(src/|ytl/internal/)' include/ytl

# 2) 禁止 using namespace std
! grep -R -n 'using namespace std' include src tests tools bench

# 3) 检查 core 公共头没有反向包含 tensor/ops/autograd/nn
! grep -R -nE '#include\s+"ytl/(tensor|ops|autograd|nn)/' include/ytl/core

# 4) 禁止在构建配置中启用 -ffast-math
! grep -R -n -- '-ffast-math' CMakeLists.txt CMakePresets.json cmake 2>/dev/null
```

后续模块落地时可在 CI 中增加脚本化头文件依赖/无环检查；I0 先以规则与命令约定为主。

## 7. 构建与特性开关

- 预设：`dev-debug`、`dev-release`、`asan`、`ci`（见 `CMakePresets.json`）。
- 选项：`YATLE_ENABLE_DEBUG_LOG`、四个实验开关（`YATLE_ENABLE_REFLECTION`、`YATLE_ENABLE_CONTRACTS`、`YATLE_ENABLE_SIMD`、`YATLE_ENABLE_EXPANSION_STATEMENTS`，默认 OFF 且独立）、`YATLE_BUILD_TESTS/BENCHMARKS/PROBE`。
- 实验特性策略与回退见 `docs/adr/ADR-0002-cpp26-features.md`；探针结果见 `docs/cpp26-support.md`。
