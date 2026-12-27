# C++26 特性探针与平台支持记录（I0）

- 记录日期：2026-12-27
- 环境：WSL2 Arch Linux x86_64；`g++ (GCC) 16.2.1 20260810`；CMake 4.5.2；Ninja 1.13.2
- 编译标准：`-std=c++26`（`CMAKE_CXX_EXTENSIONS OFF`）
- 探针 target：`yatle_probe`（`tools/probe/yatle_probe.cpp`）
- 构建检查方式：CMake `check_cxx_source_compiles` 逐项编译小型程序；`yatle_probe` 在可编译时再做运行期最小实例化验证。
- 本文只记录本机实测；其他环境以重新运行 CMake 配置与 `yatle_probe` 为准。

## 1. 开关默认配置（全部 OFF）

- `YATLE_ENABLE_REFLECTION=OFF`
- `YATLE_ENABLE_CONTRACTS=OFF`
- `YATLE_ENABLE_SIMD=OFF`
- `YATLE_ENABLE_EXPANSION_STATEMENTS=OFF`
- `YATLE_ENABLE_DEBUG_LOG=ON`（dev-debug / asan 预设；dev-release / ci 为 OFF）

全实验开关关闭配置（`dev-debug`/`dev-release`/`ci`）均构建成功并通过全部单测。

## 2. 探针输出（dev-debug 实测）

命令：

```bash
cmake --preset dev-debug
cmake --build --preset dev-debug
./build/dev-debug/yatle_probe
```

输出：

```text
probe print/format: 42
yatle_probe
compiler: 16.2.1 20260810
cplusplus: 202400
switch: YATLE_ENABLE_REFLECTION=0
switch: YATLE_ENABLE_CONTRACTS=0
switch: YATLE_ENABLE_SIMD=0
switch: YATLE_ENABLE_EXPANSION_STATEMENTS=0
switch: YATLE_ENABLE_DEBUG_LOG=1
feature: std::expected                available=yes detail=std::expected<int,int>
feature: std::print/std::format       available=yes detail=std::format + std::print
feature: std::span                    available=yes detail=std::span<int>
feature: std::mdspan                  available=yes detail=std::mdspan<int, extents<int,2,3>>
feature: std::submdspan               available=yes detail=std::submdspan + std::full_extent
feature: std::inplace_vector          available=yes detail=std::inplace_vector<int,4>
feature: std::function_ref            available=yes detail=std::function_ref<int(int)>
feature: std::copyable_function       available=yes detail=std::copyable_function<int(int)>
feature: std::simd                    available=yes detail=std::simd::vec<int>
feature: std::philox_engine           available=yes detail=std::philox4x64
feature: std::execution (<execution>) available=yes detail=header available; sender/receiver just=no
feature: reflection                   available=yes detail=C++26 ^^ / std::meta::info (flag: -freflection)
feature: contracts                    available=yes detail=pre/post contracts (flag: -fcontracts)
feature: expansion statements         available=yes detail=template for expansion statement
```

> 注：`probe print/format: 42` 由 `std::print(stderr, ...)` 输出，位于 stdout 之前属于输出缓冲差异，不影响结果。

## 3. 特性矩阵与结论

| 特性 | 实测可用性 | 额外开关/说明 | 核心库是否依赖 |
|---|---|---|---|
| `std::expected` | ✅ 可用 | 无 | 是（`core/error` 的可恢复解析路径） |
| `std::print` / `std::format` | ✅ 可用 | 无 | 是（`core/log`） |
| `std::span` | ✅ 可用 | 无 | I0 先用于测试/后续 Tensor 视图 |
| `std::mdspan` | ✅ 可用 | 无 | 否（仅探针/可选） |
| `std::submdspan` | ✅ 可用 | 无 | 否 |
| `std::inplace_vector` | ✅ 可用 | 无 | 否 |
| `std::function_ref` | ✅ 可用 | 无 | 否 |
| `std::copyable_function` | ✅ 可用 | 无 | 否 |
| `std::simd`（`std::simd::vec<int>`） | ✅ 可用 | 实验开关 `YATLE_ENABLE_SIMD`；无额外编译器选项 | 否（默认关闭） |
| `std::philox_engine`（`std::philox4x64`） | ✅ 可用 | 无 | 是（`core/rng`） |
| `std::execution` | ⚠️ 部分可用 | `<execution>` 头/执行策略存在；`std::execution::just` 不可用（sender/receiver 未实现/未启用） | 否（RDS 明确不引入依赖） |
| 反射（`^^` / `std::meta::info`） | ✅ 可用（需 `-freflection`） | 实验开关 `YATLE_ENABLE_REFLECTION` 默认 OFF；探针/ADR 隔离 | 否 |
| 契约（`pre`/`post`） | ✅ 可用（需 `-fcontracts`） | 实验开关 `YATLE_ENABLE_CONTRACTS` 默认 OFF | 否 |
| 展开语句（`template for`） | ✅ 可用 | 实验开关 `YATLE_ENABLE_EXPANSION_STATEMENTS` 默认 OFF；`-std=c++26` 下默认可用 | 否 |

结论：

- 核心库只使用无条件可用的标准能力（`std::expected`、`std::print`/`format`、`std::philox4x64` 等）；反射、契约、`std::simd`、展开语句保持默认关闭，不作为核心构建前提。
- `std::execution` 仅记录头文件可用，不引入 sender/receiver 依赖。
- 未观察到需要降级到旧标准的情况；详细决策与回退策略见 `docs/adr/ADR-0001-toolchain.md`、`docs/adr/ADR-0002-cpp26-features.md`。
