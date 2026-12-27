# YATLE 设计说明书（SDD）——底层公共框架（Basic Core Framework）+ 环境基线同批交付

| 项 | 内容 |
|---|---|
| 文档编号 | YATLE-SDD-BASIC-002 |
| 版本/状态 | **v1.0 评审稿（设计基线暂缓，待项目所有者评审）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0-RC3（待项目所有者评审；基线暂缓）；`SDD-yatle-v1.0-I0.md`（评审稿）；`WO-I0.md`（历史，暂停）；`BR-001.md`（历史，未生效）；SE 原提案记录 |
| 范围修订 | 原 SE 提案：基础功能限定为底层公共框架 `dtype`、`storage`、`error`、`log`、`rng`（待项目所有者评审） |
| 变更规则 | 基线暂缓期间本文为评审稿，不生效；恢复后设计变更须走 CR 或由 SE 修订 SDD 并记录；涉及迭代分配与工作令边界调整的，须经项目所有者确认 |

> 说明：本文定义“底层公共框架 + 同批环境需求”的范围、接口契约与验收证据；**设计基线暂缓（2026-12-27）**，原“v1.0 设计基线已锁定/唯一基线”声明随 `BR-001-correction.md` 暂停，本文仅作待项目所有者评审的设计评审稿。项目所有者本人评审确认 RDS 并签署基线后，再由 SE 重新确定设计基线状态。

## 1. 目标

在 I0 已完成的基础环境（commit `bc8db6f`：WSL2 Arch + GCC 16.2.1 + CMake 4.5.2 + Ninja 1.13.2 + 目录骨架 + 最小 CMake）之上：

1. 交付**底层公共框架**（`include/ytl/core/{dtype,storage,error,log,rng}.hpp` 及实现与单测），作为后续 Tensor/ops/autograd/nn 的统一复用基础；
2. 同批完成**剩余环境准备**（构建预设、探针/特性策略、测试/基准/CI、文档与模板），不裁剪 v1.0 的测试/CI/证据要求。

## 2. 范围

### 2.1 底层公共框架（本批核心）

| 模块 | 公共头 | 核心内容 | 关联 AR / SR |
|---|---|---|---|
| dtype | `include/ytl/core/dtype.hpp` | `DType` 枚举 `F32/F64/I64/I32/Bool`；`itemsize`/`name`/`is_floating`/`is_integral`/`is_bool`/`is_valid`；隐式提升 `promote`；`dtype_of_v<T>` 类型映射；提升规则文档化 | AR-TEN-01 基础部分（SR-TEN-01） |
| storage | `include/ytl/core/storage.hpp` | 共享引用计数 `Storage`；64 字节对齐分配 `kStorageAlignment=64`；可注入 `Allocator` 与 `AllocatorStats`（分配/释放字节统计）；`DefaultAllocator`；`from_blob(data,nbytes,dtype,deleter)` 外部内存与一次性释放 | AR-TEN-02 基础部分（SR-TEN-02） |
| error | `include/ytl/core/error.hpp` | `ytl::Error`（继承 `std::runtime_error`）+ `ShapeError`/`DTypeError`/`DeviceError`/`IOError`/`IndexError`；统一消息格式含 `op/shape/dtype/device`；`parse_u64` 返回 `std::expected` 可恢复解析路径；内部不变量宏 `YTL_CHECK`/`YTL_ASSERT` 失败输出文件/行/条件/消息并 `abort` | AR-INF-04（SR-SYS-03） |
| log | `include/ytl/core/log.hpp` | 命名空间 `ytl::log`；四级 `error/warn/info/debug`；基于 `std::format`/`std::print` 输出到 stderr（mutex 保护整行）；编译期开关 `YATLE_ENABLE_DEBUG_LOG` 关闭 debug 输出；不引入第三方日志库 | AR-INF-05（SR-SYS-03） |
| rng | `include/ytl/core/rng.hpp` | 命名空间 `ytl::rng`；`Generator`（优先 `std::philox4x64`）；`manual_seed`、`default_generator`；`uniform_float/uniform_double` 区间 `[0,1)`；`normal_float/normal_double`；`save_state/load_state` 文本状态序列化与校验；不要求与 PyTorch RNG 逐位一致 | AR-INF-06（SR-SYS-07、SR-NN-06） |
| 聚合头 | `include/ytl/ytl.h` | 包含上述五个公共头 | AR-INF-04/05/06 |

实现文件：`src/core/error.cpp`、`log.cpp`、`rng.cpp`、`storage.cpp`；内部实现细节如需拆头，仅放 `src/internal/`，不得进入 `include/ytl/`。

### 2.2 同批交付的环境准备（承接 SDD-I0 / WO-I0 未完成部分）

- 构建：`dev-debug`、`dev-release`、`asan`、`ci` 四个预设；真实静态库 target `yatle`（别名 `yatle::yatle`）；自身 target 启用 `-Wall -Wextra -Wpedantic -Werror`；默认禁用 `-ffast-math`。
- 特性探针与开关：`yatle_probe` 实测覆盖 expected/print/format/span/mdspan/submdspan/inplace_vector/function_ref/copyable_function/simd/philox_engine/execution/反射/契约/展开语句；四个实验开关 `YATLE_ENABLE_REFLECTION/CONTRACTS/SIMD/EXPANSION_STATEMENTS` 默认 OFF 且相互独立；全关配置可构建并通过测试；`docs/cpp26-support.md`、ADR-0001/0002。
- 测试与基准：GoogleTest（系统包 1.18.0）+ CTest（`gtest_discover_tests`）；Google Benchmark（系统包 1.10.0）冒烟 target `yatle_bench_smoke`。
- CI：`.github/workflows/ci.yml` + `Dockerfile`（Arch 同源 GCC16 容器）；Debug/Release 构建与 `ctest` + 独立 ASan+UBSan 任务；CI 不安装 PyTorch；容器与包版本记录在交付说明/`docs/environment.md`。
- 文档与流程：`docs/architecture.md`、公共/内部头边界、`docs/notes/adding-an-op-checklist.md`、`docs/notes/dtype-promotion.md`、README、`docs/environment.md` 补全、协作模板（RDS A.1～A.5）、`docs/notes/devlog-0001.md`、交付说明。

### 2.3 本批不做（后续迭代）

- Tensor/TensorImpl/视图/工厂/拷贝转换/repr（AR-TEN-03～06）以及 `to/item/copy_` 等（AR-TEN-05）——待下一批或 I1；
- 一元/激活、matmul、归约、softmax 等算子（AR-OP-01～07）；
- autograd、nn、optim、data、training、CNN、Transformer、性能优化；
- oracle 夹具正式交付与 PyTorch 环境安装（自 I1 起）；
- CUDA、Python 绑定、Modules、量化等 v1.0 范围外内容。

> 注：本批交付的 `dtype`/`storage` 是 AR-TEN-01/02 的公共基础部分；其完整 I1 验收范围（与 Tensor 联动的分发、转换、生命周期对拍等）仍按 RDS/WO-I1 在 I1 验收，除非 CR-001 明确将 AR-TEN-01/02 提前纳入本批。若提前纳入，需同步更新 RTM 与工作令。

## 3. 接口与语义契约

### 3.1 `core/error`

- `Error(std::string message)` 简单消息；`Error(op, message, shape="", dtype="", device="")` 统一格式为 `op=<op>[ shape=<...>][ dtype=<...>][ device=<...>]: <message>`；派生类继承构造；可被 `ytl::Error` 多态捕获。
- 三类错误路径：用户输入错误抛异常；可恢复解析错误返回 `std::expected<T, IOParseError>`（示例 `parse_u64`：空串/非数字/溢出均返回 `unexpected`，带 `offset`）；内部不变量用 `YTL_CHECK`/`YTL_ASSERT`，失败打印 `YATLE invariant failed at file:line: (expr) message` 并 `abort`。

### 3.2 `core/log`

- `ytl::log::{error,warn,info,debug}` 使用 `std::format_string` + `std::format`；`debug` 在 `YATLE_ENABLE_DEBUG_LOG==0` 时不调用输出（参数仅用于避免未使用告警）；输出行 `[level] message\n` 到 stderr，内部 mutex 保证单行不交错。
- CMake 选项 `YATLE_ENABLE_DEBUG_LOG`：Debug/ASan 预设 ON，Release/CI 预设 OFF；编译定义传播到链接 `yatle` 的 target。

### 3.3 `core/rng`

- `Generator(Seed = 0)` 使用 `std::philox4x64`；`seed(value)` 重置；`uniform_*` 使用 `std::generate_canonical`（`[0,1)`）；`normal_*` 使用局部 `std::normal_distribution`（不保留跨调用缓存，状态仅由 engine 决定）。
- `save_state()` 返回 engine 文本序列化；`load_state()` 解析失败返回 `false` 且保持原状态不变。
- `manual_seed`/`default_generator` 单线程模型；多线程须使用独立 `Generator` 或外部同步（文档记录）。
- 明确不要求与 PyTorch RNG 逐位一致（ADR-0002 记录）。

### 3.4 `core/dtype`

- 五种 dtype；枚举底层 `std::uint8_t`；`itemsize`：F32=4、F64=8、I64=8、I32=4、Bool=1；`name` 返回 "F32"/"F64"/"I64"/"I32"/"Bool"。
- 隐式提升规则：相同类型→原类型；任一侧 F64→F64；任一侧 F32→F32；Bool/I32 与 I64→I64；Bool 与 I32→I32；Bool 与 Bool→Bool。显式转换由后续 Tensor `to()` 控制；完整表见 `docs/notes/dtype-promotion.md`。
- `dtype_of_v<T>` 支持 `float/double/std::int64_t/std::int32_t/bool`。

### 3.5 `core/storage`

- `Storage` 可默认构造为空；`allocate(nbytes, dtype, allocator=DefaultAllocator)` 返回共享引用存储，非零字节按 `kStorageAlignment=64` 对齐；`from_blob(data, nbytes, dtype, deleter)` 外部内存，要求非零时 `data != nullptr`、`nbytes` 为 `itemsize` 整数倍，否则抛 `ShapeError`/`DTypeError`。
- 拷贝共享同一底层块，最后一份析构时释放：内部分配调用 `allocator->deallocate`，外部块调用 `deleter`（至多一次）。
- `DefaultAllocator` 使用 C++ 对齐 `operator new/delete`，线程安全维护 `AllocatorStats`（allocations/deallocations/bytes_allocated/bytes_deallocated/live_bytes）。
- `is_external()/empty()/data()/nbytes()/dtype()/allocator()` 查询接口；本批不做 stride/offset（属于 Tensor 元数据）。

## 4. 质量门禁与验收证据

- 构建/测试命令：
  - `cmake --preset dev-debug && cmake --build --preset dev-debug && ctest --preset dev-debug`
  - `cmake --preset dev-release && cmake --build --preset dev-release && ctest --preset dev-release`
  - `cmake --preset asan && cmake --build --preset asan && ctest --preset asan`
  - `cmake --preset ci && cmake --build --preset ci && ctest --preset ci`
- 单测：`tests/core/test_smoke.cpp`、`test_error.cpp`、`test_log.cpp`、`test_rng.cpp`、`test_dtype.cpp`、`test_storage.cpp`，覆盖错误层级/上下文/`expected`/死亡测试、日志四级与 Release 关闭 debug、RNG 同种子/异种子/状态恢复/分布基本统计、DType 属性/提升/类型映射、Storage 对齐/共享/统计/`from_blob`/非法参数。
- 探针：`./build/dev-debug/yatle_probe` 输出特性矩阵（实测编译检查 + 运行验证）；结果写入 `docs/cpp26-support.md`；`docs/adr/ADR-0001-toolchain.md`、`ADR-0002-cpp26-features.md` 记录取舍/开关/回退。
- 基准冒烟：`./build/dev-debug/yatle_bench_smoke` 可运行（不构成 I0 性能结论）。
- CI：`.github/workflows/ci.yml` 在 Linux GCC16 容器中运行 Debug/Release + ASan/UBSan + 探针 + 全关配置；不安装 torch；日志可下载。
- 文档：架构/头边界/接入清单/dtype 提升表/模板/README/devlog/environment 入库；交付说明逐 AR 附提交哈希、命令与证据路径。

## 5. 交付顺序（建议/当前进度）

1. **基础环境**：已完成（`bc8db6f`：工具链、环境记录、目录骨架、最小 CMake）。
2. **底层公共框架**：`dtype/storage/error/log/rng` 头文件、实现、单测（本批）。
3. **环境门禁**：CMake 四预设、`-Werror`、探针/ADR、GTest/CTest/GBench、CI/Dockerfile、全关配置验证。
4. **文档与收口**：架构/清单/模板/README/devlog、合并交付说明、SE 审计与验收。
5. **CR 与 RTM**：`CR-001` 确认本批范围与迭代归属；验收后更新 RTM 与 `.reqmgr`。

## 6. 对基线的确切影响（供 CR-001 分析）

- 需求内容、验收准则、优先级不变；IR 10 / SR 38 / AR 69 数量不变、无孤儿项。
- 变化为**迭代分配与工作令边界**：原 I0 剩余环境项与本批底层公共框架合并交付；`AR-INF-04/05/06` 由本批底层框架完成；`AR-INF-01/02/03/07/08` 的环境/门禁/文档部分在本批闭合；`AR-TEN-01/02` 的公共基础部分随本批提供，完整 I1 验收仍按 RDS。
- `AR-INF-03`（测试/CI）仍必须在本批交付中落地，不得裁剪；仅其验收时点随合并批次调整。
- RTM 需更新受影响 AR 的迭代/状态字段；`WO-I0` 需修订或由新工作令替代；`.reqmgr` 派生视图随后同步。

## 7. 遗留事项（基线后跟踪）

1. 是否正式发 `CR-001` 确认本批范围（底层公共框架 + 剩余环境）与迭代命名/截止日期？
2. `AR-TEN-01/02` 是否随本批提前验收，还是仅交付公共基础、完整验收留在 I1？
3. CI 载体：GitHub Actions 远端是否可用；若暂不可用，是否接受仓库内本地容器构建记录作为过渡证据（需 CR/WO 明确）？
4. GoogleTest/Google Benchmark 采用系统包（当前实测 gtest 1.18.0 / benchmark 1.10.0）是否接受，还是要求 FetchContent 固定版本？
