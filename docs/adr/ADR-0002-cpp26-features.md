# ADR-0002：C++26 特性采用、实验开关与回退策略

| 项 | 内容 |
|---|---|
| 状态 | **已接受（Accepted）**——2026-12-27 |
| 日期 | 2026-12-27 |
| 提案/记录 | Dev（探针实测），SE 审阅 |
| 决定 | 核心库只使用 GCC 16.2.1 无条件可用的标准能力；反射、契约、`std::simd`、展开语句作为四个默认 OFF、彼此独立的实验开关；`std::execution` 只记录不引入依赖；RNG 采用 `std::philox4x64` |
| 影响 | 编译选项、探针、核心库依赖边界、RNG 实现与文档；不降低 C++26 标准 |

## 1. 背景

RDS v1.0 `SR-SYS-02` 要求：核心库与验收测试只依赖 GCC 16 已验证的 C++26 能力；反射、契约、`std::simd`、展开语句必须可用独立开关关闭，全部关闭时核心库仍可构建并通过验收；`yatle_probe` 实测并记录特性矩阵，ADR-0001/0002 记录证据与回退。

## 2. 实测结果（详见 `docs/cpp26-support.md`）

- 无条件可用：`std::expected`、`std::print`/`std::format`、`std::span`、`std::mdspan`/`std::submdspan`、`std::inplace_vector`、`std::function_ref`、`std::copyable_function`、`std::philox4x64`（`<random>`）。
- 需要额外编译选项：反射（`-freflection` + `<meta>` + `^^` 常量求值，如 `consteval std::meta::info probe(){ return ^^int; }`）；契约（`-fcontracts`，`pre(...)` 可编译）。
- 默认标准下可用：`std::simd::vec<int>`（`<simd>`）；展开语句 `template for`（`-std=c++26`，`__cpp_expansion_statements 202506L`）。
- 部分可用：`<execution>` 头存在，但 `std::execution::just` 不可编译（sender/receiver 库未提供/未启用）。

## 3. 决策

1. **核心库依赖集合**：`core/error` 使用 `std::expected`；`core/log` 使用 `std::format`/`std::print`；`core/rng` 使用 `std::philox4x64`；`core/dtype`、`core/storage` 为普通 C++26/C++17 能力。核心库与验收测试不使用反射、契约、`std::simd`、展开语句、`std::execution`。
2. **四个实验开关**（CMake `option`，默认 OFF，互相独立）：
   - `YATLE_ENABLE_REFLECTION`（探针支持时加 `-freflection`）
   - `YATLE_ENABLE_CONTRACTS`（探针支持时加 `-fcontracts`）
   - `YATLE_ENABLE_SIMD`
   - `YATLE_ENABLE_EXPANSION_STATEMENTS`
   - 开关值以编译定义 `YATLE_ENABLE_*=0/1` 暴露给 `yatle` 与 `yatle_probe`。
3. **不支持的开关处理**：若用户显式将反射/契约开关设为 ON 而 CMake 源码编译探针失败，配置阶段输出 `WARNING`，不应用对应编译选项，探针持续报告不可用；核心构建不依赖实验特性（不会因某开关失败而阻断核心与全关配置）。
4. **全关配置为默认与验收基线**：`dev-debug`、`dev-release`、`ci`、`asan` 四个预设均不开启实验开关；全关配置必须构建并通过全部单测。
5. **探针机制**：CMake `check_cxx_source_compiles` 实测每项特性（含 `-freflection`/`-fcontracts` 额外选项），`yatle_probe` 输出开关状态与特性可用性，并在可用时进行运行期最小实例化；不抄写文档结论。
6. **`std::execution`**：仅记录 `<execution>` 头/执行策略存在与 `std::execution::just` 不可用；不引入任何依赖（RDS 范围外/非必需）。
7. **RNG 算法**：选用 GCC 16 标准库 `std::philox4x64`；`save_state`/`load_state` 序列化 engine 状态；明确不要求与 PyTorch RNG 逐位一致（`SR-IO-02`/`SR-SYS-07` 决策 DEC-09）。

## 4. 备选与取舍

| 备选 | 未采纳原因 |
|---|---|
| 要求反射/契约/`std::simd` 必须在 GCC16 默认开启 | 与 SR-SYS-02 独立可关闭约束冲突，且反射/契约需额外选项，会阻塞核心构建 |
| 核心库使用 `std::simd` 优化 | I0 无性能需求；保持核心可移植与默认配置简单，性能优化留 I4 |
| RNG 用自实现 Philox/PCG 或 `std::mt19937_64` | `std::philox4x64` 已在目标工具链实测可用且标准库维护；若未来工具链不可用，回退到 `std::mt19937_64` 并记录 |
| 引入 `std::execution` sender/receiver | 当前 GCC16 标准库不提供 `std::execution::just`，且 RDS 明确不引入依赖 |

## 5. 影响与风险

- 实验特性代码只允许出现在探针或独立实验 target 中，不得进入核心公共 API/核心库；避免后续误用时通过 `YATLE_ENABLE_*` 宏与代码审查控制。
- 使用 `std::print`/`std::format` 与 `std::philox4x64` 绑定 GCC 16 标准库；如切换工具链需重新运行探针并评估（见 ADR-0001 回退策略）。
- 契约/反射开关当前仅用于探针实测，不作为核心功能；后续若启用须另立 CR/ADR。

## 6. 证据

- `docs/cpp26-support.md`（探针原始输出与矩阵）。
- `tools/probe/yatle_probe.cpp`、`CMakeLists.txt`（feature checks 与开关）。
- 全关配置（`dev-debug`/`dev-release`/`ci`/`asan`）构建与测试通过记录（交付说明/devlog）。

## 7. 回退策略

1. 若某实验特性在目标工具链不可用：探针如实记录不可用；对应开关保持/回退为 OFF；核心与验收不受影响。
2. 若 `std::philox4x64` 不可用：`core/rng` 改用 `std::mt19937_64`（确定性、可序列化状态）并在 ADR/交付说明记录；接口与验收语义不变。
3. 若 `std::print` 不可用：`core/log` 可回退到 `std::fprintf(stderr, "%s", formatted)`，仍保留 `std::format` 与四级语义；不得引入第三方日志库。
4. 若 `std::expected` 不可用：需先提交澄清/CR 评估替代方案（不得静默改变错误路径语义）。
5. 所有回退实现均须满足既有单测（同种子序列、状态恢复、日志输出、`expected` 错误路径）并重新记录探针结果。
