# YATLE 设计说明书（SDD）——迭代 I0：准备与工具链

| 项 | 内容 |
|---|---|
| 文档编号 | YATLE-SDD-I0-001 |
| 版本/状态 | **v1.0 评审稿（设计基线暂缓，待项目所有者评审）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0-RC3（待项目所有者评审；基线暂缓，YATLE-RDS-001）§3、§5、§6、§9；BR-001（历史，未生效，见 BR-001-correction）；WO-I0（历史，暂停）；ADR-0000 |
| 作者/批准 | SE 编制；**未经项目所有者本人评审签署，不作为已锁定设计基线** |
| 适用范围 | 迭代 I0：AR-INF-01～AR-INF-08（8 个 AR，待评审提案） |
| 目标 | 为 I0 交付提供架构边界、公共接口契约、构建/CI/测试/文档设计提案，使 I1（Tensor）可直接依赖 |
| 变更规则 | 基线暂缓期间本文为评审稿，不生效；恢复后设计变更须走 CR 或由 SE 修订 SDD 并记录；实现细节由 Dev 在不违反本文约束下决定 |

> **基线状态更正（2026-12-27）**：项目所有者指出 RDS 尚未经其本人评审，原 BR-001 未经本人签署；按 `docs/requirements/reviews/BR-001-correction.md`，本文设计基线随需求基线暂缓，**暂停 I1 及后续开发/验收**，不得再以本文作为已锁定设计基线或开工依据；待项目所有者本人评审确认后重新确定状态。

> 说明：本 SDD 是“设计基线”而非逐行实现方案。本文固定模块边界、目录/头文件约定、公共 API 语义、构建选项、CI 门禁与验收证据映射；未规定的内部实现由 Dev 自主设计，并在 I0 交付说明中记录关键取舍。

## 1. 设计目标与范围

### 1.1 目标

1. 在 WSL2 Arch Linux + GCC 16.x 上建立可复现的 C++26 工程底座：CMake 预设、Ninja 构建、警告即错误、默认禁用 `-ffast-math`。
2. 建立可重复的质量门禁：GoogleTest/CTest、Google Benchmark 冒烟接入、CI（Debug/Release + 独立 ASan+UBSan，不安装/不依赖 PyTorch）。
3. 以 `yatle_probe` 实测 C++26 特性可用性，并将反射、契约、`std::simd`、展开语句隔离为默认关闭的独立实验开关。
4. 交付 I1 可直接复用的 `core` 基础接口：错误层级与检查宏、分级日志、统一 RNG（种子/采样/状态保存恢复）。
5. 落地架构文档、公共/内部头边界、新增算子接入清单、协作文档模板与 devlog #1。

### 1.2 明确不做（I0 范围外）

- 不实现 Tensor/Storage/视图/算子/autograd/nn/optim 数据等功能代码；
- 不正式交付 PyTorch oracle 夹具、不安装 PyTorch CPU 环境（AR-IO-03 自 I1 开始）；
- 不采集/提交性能基线（AR-PERF-01 自 I1 开始）；
- 不引入 CUDA、Python 绑定、C++ Modules、`std::execution` 依赖、第三方日志库或重量级抽象；
- 不做反射自动注册等功能（仅探针验证与开关隔离）。

## 2. 总体架构与目录边界

### 2.1 分层与依赖方向（RDS §3.3、DEC-01～DEC-10）

依赖只能自上而下，禁止反向/循环依赖：

```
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
core  ← I0 交付：error / log / rng / (I1: dtype/storage/parallel)
   │
标准库（+ 默认关闭的可选实验特性）
```

I0 仅交付 `core` 的三个子模块与工程支撑；I1 再在 `core` 下增加 dtype/storage，在 `tensor` 上建立 TensorImpl/视图/工厂。

### 2.2 仓库目录与头文件约定

| 路径 | 用途 | 归属（I0） |
|---|---|---|
| `CMakeLists.txt`、`CMakePresets.json` | 构建入口与预设 | AR-INF-01 |
| `cmake/` | 辅助模块（依赖查找、选项、警告/sanitizer 配置） | AR-INF-01 |
| `include/ytl/ytl.h` | 公共聚合头（I0 先包含 core 公共头） | AR-INF-04/05/06 |
| `include/ytl/core/error.hpp` | 错误层级、上下文与检查宏公开面 | AR-INF-04 |
| `include/ytl/core/log.hpp` | 分级日志公开面 | AR-INF-05 |
| `include/ytl/core/rng.hpp` | RNG 公开面 | AR-INF-06 |
| `src/core/error.cpp`、`src/core/log.cpp`、`src/core/rng.cpp` | 实现 | AR-INF-04/05/06 |
| `src/internal/`（或 `src/detail/`） | 内部实现头，禁止进入 `include/ytl/` | AR-INF-07 |
| `tests/` | GoogleTest 单测与示例测试，统一由 CTest 发现 | AR-INF-03/04/05/06 |
| `tools/probe/yatle_probe.cpp` | 独立探针 target `yatle_probe` | AR-INF-02 |
| `bench/` | Google Benchmark 冒烟/后续基准 | AR-INF-03（I0 冒烟） |
| `examples/` | 目录占位与 README 说明（不实现示例） | AR-INF-01 |
| `docs/architecture.md` | 架构与依赖规则 | AR-INF-07 |
| `docs/notes/adding-an-op-checklist.md` | 新增算子接入清单 | AR-INF-07 |
| `docs/cpp26-support.md`、`docs/adr/ADR-0001-toolchain.md`、`docs/adr/ADR-0002-cpp26-features.md` | 特性实测与 ADR | AR-INF-02 |
| `docs/environment.md` 或 README 环境节 | 实测环境版本记录 | AR-INF-01/08 |
| `docs/notes/devlog-0001.md` | 迭代 0 开发日志 | AR-INF-08 |
| `docs/requirements/` 下模板/评审/交付/验收 | 协作流程 | AR-INF-08 |

约束：
1. 公共 API 全部位于 `namespace ytl` 的子命名空间（`ytl::log`、`ytl::rng`、`ytl::io` 等），公共头位于 `include/ytl/`；头文件路径与命名即接口契约的一部分。
2. 实现细节头只放 `src/`，不得被公共头包含；公共头避免暴露不必要的第三方/实现依赖。
3. 编译单元不得出现 `using namespace std;`；禁止全局可变状态（RNG 默认生成器除外，见 §3.4）。
4. I0 公共库 target 名称 `yatle`（别名 `yatle::yatle`）；探针 `yatle_probe`；测试与基准 target 由 CMake 自动发现；后续模块可拆子 target，但公共包含路径保持 `include/ytl/`。

## 3. core 接口设计契约

### 3.1 `core/error`（AR-INF-04，SR-SYS-03）

**类型层级（`include/ytl/core/error.hpp`，`namespace ytl`）**

- 基类 `ytl::Error`：继承 `std::runtime_error`；`what()` 返回含定位上下文的消息（至少包含操作/算子名、相关 shape/dtype/device 或参数信息，视错误类型而定）。
- 必需派生类（名称固定）：`ShapeError`、`DTypeError`、`DeviceError`、`IOError`、`IndexError`；允许增加其它派生类但不得破坏上述类型关系与可捕获性。
- 上下文：错误对象应能以结构化或统一格式化方式携带 `op` 与 `shape`/`dtype` 等信息；提供统一的格式化/组装入口，避免各模块拼接风格不一致。具体字段与构造函数签名由 Dev 在实现中定稿，但需满足单测可验证“消息包含 op/shape/dtype 关键上下文”，且异常可通过基类多态捕获。

**内部检查宏（`namespace ytl` 或全局前缀 `YTL_*`）**

- 提供内部不变量检查宏（如 `YTL_ASSERT`/`YTL_CHECK`，名称可在 ADR-0001 定稿），语义：检查条件，失败时输出包含文件/行号/条件/消息的诊断并终止（可被配置关闭或契约替代）；**不得**用于校验外部用户输入。
- 必须区分“用户输入错误 → 抛出上述异常”“I/O 解析错误 → 可恢复返回”“内部不变量 → 断言/契约”三类路径（RDS DEC-03）。
- 内部宏不进入公共 API 文档承诺的稳定 ABI 范围，但头文件位置与开关语义需在架构文档记录。

**可恢复 I/O 错误路径**

- 在 I0 提供至少一个 `std::expected` 风格的示例/单测（例如解析接口返回 `std::expected<T, IOErrorInfo>` 或等价错误类型），证明解析错误不抛异常、错误信息可定位；为 I1 safetensors 解析提供范式。
- 不得用异常处理可恢复的 I/O 解析控制流；反之，非法用户参数/索引必须抛异常而非返回静默错误结果或越界。

### 3.2 `core/log`（AR-INF-05，SR-SYS-03）

- 头文件 `<ytl/core/log.hpp>`，命名空间 `ytl::log`。
- 提供四级：`error`、`warn`、`info`、`debug`；基于 `std::print`/`std::format` 风格格式化，不引入第三方日志库。
- 编译期可关闭 debug：CMake 选项 `YATLE_ENABLE_DEBUG_LOG`（默认随构建类型：`dev-debug`/`asan` 开启，`dev-release`/`ci` Release 关闭）；关闭时 debug 调用应不产生运行时输出且尽量被编译消除（或至少无输出）。具体宏/函数形式由 Dev 定稿，但必须满足“Release 构建无调试输出”的单测/验证。
- 输出目标默认标准错误；日志行包含级别与消息，线程安全/原子行写入不做跨线程顺序保证但不得数据竞争；无全局初始化顺序依赖。
- 公共 API 不应把日志宏强加到核心库调用方；库内仅在必要处使用，避免噪声。

### 3.3 `core/rng`（AR-INF-06，SR-SYS-07、SR-NN-06 预留）

- 头文件 `<ytl/core/rng.hpp>`，命名空间 `ytl::rng`；提供统一随机入口，后续 Tensor `rand/randn`、初始化、Dropout、DataLoader shuffle 均复用，不各自造 RNG。
- 必需能力与语义：
  1. `manual_seed(seed)`（`std::uint64_t` 或等价无符号整型）重置全局默认生成器；
  2. 全局生成器封装/访问；可显式构造独立 `Generator`（`Generator(seed)` 或 `seed()`）；
  3. 均匀采样（至少 `float` 与 `double`，区间 `[0,1)`）与正态采样（标准正态或 `mean`/`stddev` 参数化）；
  4. 状态保存/恢复：状态可转为可序列化/可比较的值或字节序列，恢复后后续序列与不中断一致；
  5. 同种子同序列、异种子不同序列（统计上不同即可）；不要求与 PyTorch RNG 逐位一致（ADR-0002/相关 ADR 记录）。
- 算法选择：优先利用 GCC 16 标准库中可用的 `<random>` C++26 组件（如 `std::philox_engine`，以 `yatle_probe` 实测为准）；若不可用，允许采用确定性的标准库/自实现算法回退，但必须在 ADR 或实现说明中记录，且满足上述可复现/可保存要求。不得依赖平台特定的未定义行为或未初始化内存。
- 线程模型：v1.0 I0 不要求并发安全 RNG；明确记录默认生成器的使用约束（单线程/外部同步），为后续并行预留独立生成器接口。

## 4. 构建系统与 C++26 特性策略

### 4.1 CMake 与预设（AR-INF-01）

- 工程名/包名 `yatle`，最低 CMake 4.x（若发行版为 4.x）；使用 Ninja 生成器；`CMAKE_CXX_STANDARD 26`、`CMAKE_CXX_STANDARD_REQUIRED ON`、`CMAKE_CXX_EXTENSIONS OFF`（或等价显式 `-std=c++26`），确保实际编译命令使用 C++26 标准而非 gnu 扩展模式（除非 ADR 记录例外）。
- 警告：对 yatle 自身 target（库、探针、测试、基准、示例）启用 `-Wall -Wextra -Wpedantic -Werror`；第三方依赖（GoogleTest/Google Benchmark）通过 `SYSTEM` include 或独立 target 处理，不把其告警归咎于本项目，但本项目源码必须零警告。
- 默认禁用 `-ffast-math`（不得在任何预设/目标中默认开启）；浮点确定性与对拍要求见 RDS DEC-08。
- 必需预设：
  - `dev-debug`：Ninja + Debug + 测试开启 + 调试日志开启 + 实验开关全关；
  - `dev-release`：Ninja + Release + 测试开启 + 调试日志关闭 + 实验开关全关；
  - `asan`：Debug（或 RelWithDebInfo）+ `-fsanitize=address,undefined`（含链接选项）+ 测试开启；
  - `ci`：CI 使用的 Release/Debug 配置（可由 workflow 显式组合调用 `dev-debug`/`dev-release`/`asan`，但预设名 `ci` 必须可用并定义清晰）。
- 构建选项（名称固定，默认值如下）：
  - `YATLE_ENABLE_REFLECTION=OFF`、`YATLE_ENABLE_CONTRACTS=OFF`、`YATLE_ENABLE_SIMD=OFF`、`YATLE_ENABLE_EXPANSION_STATEMENTS=OFF`（四个实验开关相互独立；全部关闭时核心与验收测试必须可构建通过）；
  - `YATLE_ENABLE_DEBUG_LOG`（随预设默认，见 §3.2）；
  - 可选 `YATLE_BUILD_TESTS`/`YATLE_BUILD_BENCHMARKS`/`YATLE_BUILD_EXAMPLES`（默认测试开启，基准/示例可配置，但预设中测试开启、示例/基准骨架可构建）。
- 目标：`yatle` 库（公共头 + core 源文件）、`yatle_probe` 可执行、测试 target 由 CTest 注册、Google Benchmark 冒烟 target；示例目录占位/README 说明。
- 一键命令：README 提供从干净目录 `cmake --preset dev-debug && cmake --build --preset dev-debug && ctest --preset dev-debug`（或等价命令）并附实测环境版本；要求命令可复制执行。

### 4.2 C++26 特性探针与实验开关（AR-INF-02，SR-SYS-02）

- `yatle_probe` 为独立可执行 target，不进入 `yatle` 公共库运行时依赖；输出可读的“特性 / 可用性 / 编译器/标准/开关”表或键值行，退出码语义：探针成功完成（无论特性是否可用）返回 0；编译/构建失败才非零。
- 覆盖清单（至少）：`std::expected`、`std::print`/`std::format`、`std::span`、`std::mdspan`/`std::submdspan`、`std::inplace_vector`、`std::function_ref`/`std::copyable_function`、`std::simd`、`std::philox_engine`、反射（`-freflection` 及语言支持）、契约、展开语句、`std::execution`（记录可用性，不引入依赖）。
- 探测方式：编译期 `__has_include`/特性宏/`requires`/小型探测表达式 + 运行期最小实例化输出；对需要额外编译选项的特性（尤其反射）在 CMake 中用 `check_cxx_source_compiles`/独立编译检查并记录实际开关；不得以“抄文档”代替实测。
- 实验开关策略：
  1. 四个实验特性（反射、契约、`std::simd`、展开语句）默认关闭，彼此独立；
  2. 核心 `yatle` 库与验收测试不得依赖实验特性；关闭全部开关的配置必须构建并通过测试；
  3. 用户显式开启某开关但当前工具链不支持时，配置阶段给出清晰错误/提示；或将该特性在探针中标记不可用并保持关闭（具体路径在 ADR-0002 固定，默认策略从后者出发）；
  4. 探针/实验 target 可独立构建，不影响核心构建时间与依赖。
- 文档交付：`docs/cpp26-support.md`（环境、命令、原始结果、特性矩阵与结论）、`ADR-0001-toolchain.md`（编译器/CMake/依赖策略）、`ADR-0002-cpp26-features.md`（采用/不采用/开关/回退策略）；ADR 记录证据与可回退性。

## 5. 测试、基准与 CI 设计

### 5.1 测试接入（AR-INF-03，SR-SYS-04）

- GoogleTest 接入（FetchContent 或系统包均可，需记录获取方式/版本；离线/CI 可复现）；测试目标统一通过 `include(GoogleTest)`/`gtest_discover_tests`（或等价）注册到 CTest。
- I0 至少交付：构建/烟雾测试 1 个、`core/error` 单测（层级/捕获/上下文/expected 路径/内部宏路径）、`core/log` 单测（级别/Release 关闭 debug）、`core/rng` 单测（同种子同序列/异种子/状态恢复/分布基本合理性）以及实验开关关闭配置的构建测试说明。
- Google Benchmark 冒烟 target：至少一个可编译运行的简单 benchmark（不要求性能结论，不纳入 I0 性能基线结论；I1 起扩展）。
- 测试命名/目录与后续模块对齐（`tests/core/` 等）；测试不得依赖网络/外部数据/PyTorch。

### 5.2 CI 设计（AR-INF-03，SR-SYS-01/04）

- `.github/workflows/ci.yml`（或等价 CI 配置）：至少两个逻辑任务：
  1. `build-test`：Linux GCC16 容器中执行 `dev-debug`、`dev-release` 的配置/构建/`ctest`（可用 matrix 或串行步骤）；验证 `-Werror` 与 `-ffast-math` 未默认启用；
  2. `asan-ubsan`：使用 `asan` 预设执行构建与 `ctest`，设置 `ASAN_OPTIONS`/`UBSAN_OPTIONS` 使错误导致失败（如 `halt_on_error=1`），不得忽略 sanitizer 报告。
- 容器/工具链：优先仓库内 `Dockerfile`（基于 Arch Linux 或与本地 Arch 同源的 GCC16 容器，安装 gcc 16.x、cmake、ninja、git、python 等构建/测试依赖）；记录镜像 digest/包版本于交付说明；如采用其他发行版/GCC16 镜像须说明理由。CI 中**不安装 PyTorch**、不下载 GPU 驱动。
- 产物：构建/测试日志可下载（artifact 或运行记录链接）；交付说明引用 CI 运行记录；本地等价命令写入 README。
- 可选：实验开关关闭配置的 CI 构建步骤（必须验证全关配置可构建通过）；不要求 I0 上 TSan（I4 线程代码起）。

## 6. 文档与流程设计（AR-INF-07、AR-INF-08，SR-SYS-03/05/06）

1. `docs/architecture.md`：分层图、依赖方向规则、公共/内部头边界、异常/错误策略、模块接入约定、与 RDS §3 的对应；提供可执行的简单依赖检查命令/脚本（检查 include 方向/无环，I0 骨架即可）。
2. `docs/notes/adding-an-op-checklist.md`：新增算子接入清单，至少覆盖 shape 校验、前向 kernel、反向节点、单测、oracle、gradcheck、性能记录、文档/偏差登记；I1 首个算子（AR-OP-01）交付时实际使用并复核。
3. 协作文档模板：BR 申请/记录、CR、澄清问题单、交付说明、验收报告，可直接引用 RDS 附录 A；模板入库并在 BR-001 与 I0 交付中实际使用。
4. `README.md`：项目简介（yatle/ytl、范围与链接）、快速开始、WSL2 Arch 安装与版本检查、构建/测试/CI 命令、文档索引；`docs/environment.md`（或 README 环境节）记录实测环境（内核/WSL、GCC、CMake、Ninja、Python、Git、CPU、可选 GPU）。
5. `docs/notes/devlog-0001.md`：I0 过程记录（决策、问题、实测结果、耗时）。
6. `docs/adr/ADR-0001-toolchain.md`、`docs/adr/ADR-0002-cpp26-features.md`：按 ADR-0000 格式，状态/决定/备选/影响/证据/回退。
7. 文档索引入口（README/需求工件索引）能检索全部交付物；I0 交付说明路径 `docs/requirements/deliveries/I0-delivery.md`。

## 7. 需求—设计—验收追溯

| AR | 父 SR | 设计章节 | 关键交付物 | 验收证据（SE 复核） |
|---|---|---|---|---|
| AR-INF-01 | SR-SYS-01 | §2、§4.1 | CMakeLists、CMakePresets（dev-debug/dev-release/asan/ci）、目录骨架、README 构建节 | 干净环境预设构建 + ctest 通过；`-Werror` 干净；无 `-ffast-math` |
| AR-INF-02 | SR-SYS-01、SR-SYS-02 | §4.2 | `yatle_probe`、四个实验开关、`docs/cpp26-support.md`、ADR-0001/0002 | 探针特性矩阵实测；全关配置构建/测试通过；ADR 回退策略 |
| AR-INF-03 | SR-SYS-04 | §5 | GTest/CTest、Google Benchmark 冒烟、CI 配置/Dockerfile | 本地 ctest 通过；CI Debug/Release + ASan/UBSan 通过；无 torch |
| AR-INF-04 | SR-SYS-03 | §3.1 | `include/ytl/core/error.hpp` + 实现 + 单测 | 异常层级/消息上下文/内部宏/`std::expected` 路径测试通过 |
| AR-INF-05 | SR-SYS-03 | §3.2 | `include/ytl/core/log.hpp` + 实现 + 单测 | 四级日志；Release 无 debug 输出；无第三方日志库 |
| AR-INF-06 | SR-SYS-07、SR-NN-06 | §3.3 | `include/ytl/core/rng.hpp` + 实现 + 单测 | 同种子/异种子/状态恢复后续序列一致；ADR 记录不对齐 PyTorch RNG |
| AR-INF-07 | SR-SYS-05 | §2、§6 | `docs/architecture.md`、头边界约定、`adding-an-op-checklist.md`、依赖检查 | 依赖方向/无环检查；文档评审；接入清单可用 |
| AR-INF-08 | SR-SYS-06 | §6 | README 骨架、模板、devlog-0001、文档索引 | 模板实际用于 BR-001/I0；ADR/devlog 入库；文档可检索 |

## 8. 交给 I1 的设计接口冻结项

I1 开始时（WO-I1 生效前）以下项应保持稳定或按 CR/设计变更记录演进：

1. 公共头根 `include/ytl/` 与聚合头 `<ytl/ytl.h>`；命名空间 `ytl` 下 `ytl::log`、`ytl::rng`、`ytl::io`；
2. 错误类型 `ytl::Error` 及派生类、内部检查宏语义与错误三类处理路径；
3. 构建开关 `YATLE_ENABLE_*`（四个实验开关 + 调试日志）与 CMake 预设名；
4. RNG 公共入口（`manual_seed`、Generator、均匀/正态、状态保存恢复）及“统一使用 RNG”的约束；
5. 测试/基准目录与 CTest 发现机制、CI 无 torch 约定；
6. 目录/头文件依赖方向与接入清单；`docs/architecture.md` 作为 I1 模块落点依据。
