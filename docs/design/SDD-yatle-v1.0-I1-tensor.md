# YATLE 设计说明书（SDD）——迭代 I1：Tensor 基础

| 项 | 内容 |
|---|---|
| 文档编号 | YATLE-SDD-I1-TEN-001 |
| 版本/状态 | **v1.0 评审稿（设计基线暂缓，待项目所有者评审）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0-RC3（待项目所有者评审；基线暂缓；SR-TEN-01～04、AR-TEN-01～06、SR-SYS-03/05、SR-OP-01/02/03/05/06、SR-IO-01/02、SR-PERF-01）；`SDD-yatle-v1.0-I0.md`（评审稿）；`SDD-yatle-v1.0-basic-feature.md`（评审稿）；`docs/architecture.md`；SE 原提案记录 |
| 适用范围 | 迭代 I1 的 Tensor 模块（AR-TEN-01～06，待评审提案）；同时定义 ops/io/bench 消费 Tensor 的公共接口边界 |
| 变更规则 | 基线暂缓期间本文为评审稿，不生效；恢复后设计变更须走 CR 或由 SE 修订并记录 |

> **基线状态更正（2026-12-27）**：按 `docs/requirements/reviews/BR-001-correction.md`，RDS v1.0 基线暂缓、暂停 I1 及后续开发/验收；本文原“v1.0 设计基线已锁定”声明不生效，仅作待项目所有者评审的设计评审稿，不得作为开工/验收依据。已合并 Tensor 代码作为历史实施保留，待项目所有者评审基线后决定如何复审/处置。

> 说明：本文固定 Tensor 模块的公共接口契约、元数据/视图语义、错误行为与验收证据映射；未规定的内部实现（类内组织、kernel 细节、容器选型）由 Dev 在不违反本文与 RDS §3 约束下决定，并在 I1 交付说明记录关键取舍。

## 1. 目标与范围

### 1.1 目标

在 I0 已交付的 `core/{dtype,storage,error,log,rng}` 与构建/测试/CI 基础上，交付 I1 Tensor 基础能力：

- 五种 dtype 的完整属性、访问器/分发与显式转换规则（AR-TEN-01，延续 I0 的 `dtype.hpp` 基础部分）；
- 带 `storage_offset` 的共享引用计数 Storage 使用面与生命周期安全（AR-TEN-02，延续 I0 的 `storage.hpp` 基础部分）；
- `TensorImpl` 元数据（sizes/strides/storage_offset/numel、0 维、`is_contiguous`、负维度处理）与工厂接口（AR-TEN-03）；
- 视图族 `view/reshape`、`transpose/permute`、`squeeze/unsqueeze`、`expand`、`narrow/slice`、`contiguous/clone`（AR-TEN-04）；
- `to(DType/Device)`、`item()/item<T>()`、`copy_`、`fill_`、`clone` 与标量提取规则（AR-TEN-05）；
- Tensor repr：shape/dtype/device 与数值摘要（AR-TEN-06）。

I1 其余 AR（AR-OP-01/02/03[relu,sigmoid,tanh]/05/06、AR-IO-01/02（张量级）/03、AR-PERF-01（matmul 基线））按 RDS/WO-I1 交付；它们只通过本文定义的 Tensor 公共接口消费 Tensor，不反向侵入 TensorImpl 内部实现。

### 1.2 明确不做（本设计范围外）

- 自动微分元数据/计算图（`AutogradMeta`、`grad_fn`、VersionCounter、`requires_grad` 等，I2 AR-AG-01 起）；I2 可在 `TensorImpl` 上挂接元数据，但 I1 不实现反向；
- 高级索引/select/index_select/gather（AR-TEN-07，I2）；
- 逐元素/一元/激活/matmul/归约等算子实现（由 I1 其他 AR 另行设计/交付）；
- safetensors 文件格式实现（AR-IO-01/02 另行设计）；
- CUDA/Python 绑定/量化/稀疏/高级索引等 v1.0 范围外内容；
- 性能优化（I4；I1 的 matmul 仅允许朴素实现并记录基线）。

## 2. 目录、目标与依赖边界

| 路径 | 内容 | 归属 |
|---|---|---|
| `include/ytl/core/dtype.hpp` | 扩展 dtype 分发/访问器与转换规则声明 | AR-TEN-01 |
| `include/ytl/core/storage.hpp` | 复用 I0 Storage 接口；补充需要的最小辅助（不改既有语义） | AR-TEN-02 |
| `include/ytl/tensor.hpp` | `Tensor` 公共 API：元数据查询、工厂、视图、转换/拷贝、repr 入口 | AR-TEN-03～06 |
| `include/ytl/device.hpp`（可选） | `Device` 枚举（v1.0 仅 CPU） | AR-TEN-05 |
| `src/internal/tensor_impl.hpp` | `TensorImpl` 与内部元数据/检查辅助 | AR-TEN-03～05 |
| `src/tensor/tensor.cpp` | `Tensor` 生命周期、元数据、`is_contiguous`、bounds 检查 | AR-TEN-03 |
| `src/tensor/factory.cpp` | 工厂接口实现（含 RNG 接入） | AR-TEN-03 |
| `src/tensor/views.cpp` | 视图/连续化/clone 实现 | AR-TEN-04 |
| `src/tensor/conversion.cpp` | `to/item/copy_/fill_/clone` 等 | AR-TEN-05 |
| `src/tensor/repr.cpp` | repr 格式化 | AR-TEN-06 |
| `tests/tensor/*` | 单测 + oracle 消费测试 | AR-TEN-03～06 |
| `include/ytl/ytl.h` | 聚合头新增 `#include "ytl/tensor.hpp"` | — |

依赖方向：`core → tensor → ops / io / autograd`；`tensor` 只能依赖 `core` 与 C++ 标准库，不得包含 `ops/io/autograd/nn` 头；任何反向依赖视为架构违规。内部头仅放 `src/internal/`，公共头不得包含内部头。

公共 target：`yatle`（`yatle::yatle`）新增上述源文件；测试继续由 CTest 发现；`yatle_probe` 不依赖 Tensor；`yatle_bench_smoke` 保持。

## 3. 公共接口与语义契约

### 3.1 DType 分发与显式转换（AR-TEN-01）

I0 已提供 `DType` 枚举（F32/F64/I64/I32/Bool）、`itemsize/name/is_floating/is_integral/is_bool/is_valid`、`promote` 与 `dtype_of_v<T>`（见 `docs/notes/dtype-promotion.md`）。I1 补充：

- **访问器/分发**：提供按 dtype 的访问器（如 `visit_dtype(DType, visitor)` 或等价模板分发）供 ops/kernel 使用；未知/非法 dtype 抛 `DTypeError`（消息含 op/dtype 上下文）。
- **类型映射**：Storage 元素类型与 dtype 一一对应：F32↔`float`、F64↔`double`、I64↔`std::int64_t`、I32↔`std::int32_t`、Bool↔`bool`（存储按 `sizeof(bool)=1` 字节，见 `itemsize(Bool)=1`）。
- **显式转换（`to(DType)`/`copy_`）**：转换语义在交付时以 PyTorch oracle 确认并固定：
  - 同 dtype 转换为无操作或拷贝（明确返回策略并在单测固定）；
  - 整数→整数保持数值（超出目标范围时按实现的确定性转换规则处理并在文档/测试记录）；
  - 浮点→整数截断向零（NaN/Inf/越界行为须明确并有测试/偏差记录，不得静默 UB）；
  - 整数/浮点→Bool：非零为 true、零为 false；
  - Bool→数值：false=0、true=1；
  - 不支持的组合（如非法 dtype 值）抛 `DTypeError`。
- 隐式提升仍只按 `promote()` 表；算术算子不得自行定义未记录提升。

### 3.2 Storage 与 `storage_offset`（AR-TEN-02）

- 复用 I0 `Storage` 的共享引用计数、64 字节对齐分配、可注入 `Allocator`（含 `AllocatorStats`）、`from_blob` + deleter；ASan/UBSan 无泄漏/越界。
- `storage_offset` 以**元素个数**为单位记录在 `TensorImpl`（非 Storage 内），视图通过调整 offset/strides 共享同一 Storage；必须校验 `offset + 最大访问下标 < storage 元素数`（以 dtype/字节边界计算），越界抛 `ShapeError`。
- owned Storage 保证 64 字节对齐；`from_blob` 外部内存由调用方保证满足 dtype 对齐要求（不要求 64B），Storage 不复制/不接管释放之外的职责。
- 空 Storage / 零元素 Tensor：不访问 `data()`；`nbytes=0`、`numel=0` 合法。
- 生命周期：`Tensor` 拷贝共享 `TensorImpl` 与 `Storage`；视图共享 Storage；最后一个引用释放时释放（owned via allocator，external via deleter 至多一次）。

### 3.3 `TensorImpl` 元数据与不变量（AR-TEN-03）

建议字段（内部实现可调整名称/组织，语义固定）：

| 字段 | 语义 |
|---|---|
| `storage` | 共享 `Storage`（或等价共享句柄） |
| `dtype` | `DType`，决定元素类型与 `itemsize` |
| `device` | `Device`（v1.0 仅 `CPU`；非 CPU 抛 `DeviceError` 或按设计记录未支持） |
| `sizes` | `std::vector<std::int64_t>`，每维 ≥0；0 维 = 空 vector |
| `strides` | 与 sizes 等长，元素步长（非负）；0 维 = 空 vector |
| `storage_offset` | 元素偏移，≥0，位于 Storage 内有效范围 |
| `numel` | 元素总数；0 维为 1；任一维为 0 时为 0；乘法需防溢出 |
| `is_contiguous` | 按 PyTorch 规则计算（忽略 size≤1 的维度的 stride；详见 §3.4） |

不变量与边界：

- 形状构造函数/工厂/视图入口统一校验：维度数、每维 ≥0、`numel` 乘法溢出（用 `std::numeric_limits<std::int64_t>` 检查，溢出抛 `ShapeError`）、`storage` 容量足够（`offset + span <= storage_numel`）。
- **0 维张量**：`sizes={}`、`strides={}`、`numel=1`；`repr` 显示标量；item/算子在 0 维上正常。
- **空张量**：任一维为 0 → `numel=0`；`is_contiguous()` 为 true；不得读取数据指针；`item()`/归约等按 PyTorch 语义报错或返回约定值（在各 AR 测试覆盖）。
- **负维度参数**：所有带 `dim` 的接口接受 `[-ndim, ndim-1]`，按 `dim < 0 ? dim + ndim : dim` 归一化；越界抛 `IndexError`（0 维张量传 dim 同样抛 `IndexError`，`squeeze()` 无参数除外）。
- **`is_contiguous`**：从最后一维向前，若 `size > 1` 则期望 stride 等于累计乘积；允许 size=1 的任意 stride 与 size=0 的约定；具体规则在单测与 oracle 中固定（含 transpose/expand/narrow 结果）。
- `Tensor` 是值语义句柄（共享底层 `TensorImpl`）；`Tensor` 的复制/移动/赋值不复制数据；公共 API 保持 `const` 查询与显式可变操作（`copy_`/`fill_`）。

### 3.4 工厂接口（AR-TEN-03）

公共命名空间 `ytl`，工厂返回 `Tensor`；默认 dtype 与可选参数在实现前由 Dev 记录并在单测固化；语义：

| 工厂 | 语义要点 |
|---|---|
| `zeros(shape, dtype=F32, device=CPU)` | 全 0；支持 0 维/空张量 |
| `ones(shape, dtype=F32, ...)` | 全 1（Bool 为 true） |
| `full(shape, value, dtype=?, ...)` | 用标量填充；标量转换规则同显式转换；Bool 取值约定明确 |
| `empty(shape, dtype=F32, ...)` | 分配存储不初始化；不得读取未初始化值（repr 只对已初始化内容做格式化测试） |
| `arange(start, end, step=1, dtype=?)` | 半开区间 `[start,end)`；`step != 0`；方向不一致时为空；输出长度/值按 PyTorch 对拍；非法 step/溢出抛异常 |
| `rand(shape, dtype=F32, ...)` | 均匀 `[0,1)`，使用 `ytl::rng::default_generator()`；仅支持浮点 dtype（F32/F64），其他抛 `DTypeError` |
| `randn(shape, dtype=F32, ...)` | 标准正态，使用 `ytl::rng::default_generator()`；仅浮点 dtype，其他抛 `DTypeError` |
| `from_blob(data, sizes, dtype, deleter={}, device=CPU)` | 外部内存包裹为 Storage，不复制；非零 `numel` 时 `data != nullptr`；`nbytes == numel*itemsize` 由调用方/参数约定保证；越界访问按 Tensor 边界检查 |
| `from_vector(vector<T>, sizes, ...)` | 复制输入数据到 owned Storage；`vector.size()==numel`（或按 dtype 转换规则）否则 `ShapeError`；C++ 类型与 dtype 对应见 §3.1 |
| `eye(n, m=n, dtype=F32, ...)` | 单位矩阵；`n,m` 非负；按 dtype 填充 1/0 |

所有工厂都需检查 shape 合法性、numel 溢出、dtype/device 支持；错误消息含 op/shape/dtype 上下文。`rand/randn` 不另造 RNG；同种子可复现由 `core/rng` 保证。

### 3.5 视图与拷贝语义（AR-TEN-04）

视图共享 Storage 且不复制数据；返回新 `Tensor`（共享原 Storage，新 `TensorImpl` 元数据）；别名修改对视图/原张量可见（I1 的 `copy_`/`fill_` 与后续 ops 均遵循）。

| 操作 | 语义与约束 |
|---|---|
| `view(shape)` | 仅当当前布局可无拷贝重解释时成功；兼容性按 PyTorch 规则（含 size=1 维、0 维、空张量）；形状中最多一个 `-1` 自动推导；不可 view 抛 `ShapeError` |
| `reshape(shape)` | 可 view 时等价 `view`；否则先 `contiguous()` 再 view（返回新存储的 Tensor）；非法形状/`-1` 推导失败抛 `ShapeError` |
| `transpose(dim0, dim1)` | 交换两维的 size/stride；同样 `dim0==dim1` 时返回等价视图；越界/负维归一化失败抛 `IndexError` |
| `permute(dims)` | 按给定维度顺序重排 sizes/strides；要求 `dims` 是 `[0,ndim)` 的排列；否则 `IndexError`/`ShapeError` |
| `squeeze()` / `squeeze(dim)` | 去除 size=1 的维度；无参去除所有 size=1 维；指定 dim 时若该维 size!=1 保持不变（PyTorch 语义）；越界 `IndexError` |
| `unsqueeze(dim)` | 在 `dim ∈ [-ndim-1, ndim]` 插入 size=1 维并计算 stride；越界 `IndexError` |
| `expand(shape)` | 广播视图：允许目标维等于当前维或当前维为 1（扩展后 stride=0）；`-1` 保持当前维；不能缩小/不兼容抛 `ShapeError` |
| `narrow(dim, start, length)` | 在 dim 上取连续区间视图；`length>=0`、范围合法；越界抛 `IndexError`/`ShapeError`；offset 增加 `start*stride[dim]` |
| `slice(dim, start, stop, step=1)` | 基本切片视图；step>0；负数 start/stop 按 Python 语义归一化；不越界读取；越界/非法 step 抛异常（负 step 支持策略在实现前记录，若以拷贝实现须在交付说明注明） |
| `contiguous()` | 已连续时返回共享原存储的等价格式（或按约定返回等价 Tensor）；非连续时按逻辑顺序复制到新 owned 连续存储 |
| `clone()` | 深拷贝；目标 strides/内存格式与 PyTorch 对拍后固定（I1 先用 oracle 明确并记录） |

边界：

- 所有视图操作必须重新校验元数据不变量（numel、offset+span、strides 非负、维度范围）；禁止产生越界视图。
- 0 维张量的 `view({})`/`reshape({})`、`squeeze`/`unsqueeze`、`expand` 行为按 PyTorch 对拍。
- 空张量的 transpose/permute/expand/narrow 行为按 PyTorch 对拍，不访问数据。
- `view/reshape` 的 `-1` 推导与 numel 为 0 的特殊规则（PyTorch 对 0 元素与 -1 的组合）需单测覆盖；无法推导抛 `ShapeError`。

### 3.6 转换、拷贝与标量提取（AR-TEN-05）

**命名约定（PyTorch 对齐）**：尾部下划线表示**原地（in-place）操作**，直接修改当前张量数据并返回 `*this`（如 `copy_`、`fill_`，后续 `add_`/`mul_`/`zero_` 等沿用同一规则）；不带下划线的接口为非原地操作，返回新张量或只读结果（如 `clone()`、`to(...)`、`item()`）。该约定与 RDS 评审稿 / RTM 中既有术语（`SR-TEN-03`、`AR-TEN-05` 中的 `copy_`、`fill_`）一致，避免调用方误判是否会修改源张量。

| 接口 | 语义要点 |
|---|---|
| `to(DType dtype)` / `to(Device device)` | 返回目标 dtype/device 的 Tensor；v1.0 仅 CPU，非 CPU 抛 `DeviceError`；dtype 转换规则见 §3.1；是否共享/复制在单测与 oracle 固定，默认返回新 Tensor（源不变） |
| `item()` | 仅 `numel()==1` 可用；多元素抛 `ShapeError`；返回类型按 dtype（或提供 `item<T>()` 显式类型）；Bool 返回 bool，整数/浮点按约定 |
| `item<T>()` | 仅单元素；类型不匹配/非法转换抛 `DTypeError`；转换规则明确并测试 |
| `copy_(src)` | 原地拷贝；要求 `src` 可广播到 `*this` shape（或 shape 相同；按 PyTorch 语义对拍）；dtype 转换按 §3.1；返回 `*this`；`&src == this` 时无操作；重叠视图使用安全临时策略或明确报错并测试 |
| `fill_(value)` | 原地以标量填充；标量转换规则同 §3.1；返回 `*this` |
| `clone()` | 见 §3.5，深拷贝且与源不共享存储 |

所有原地操作必须保持 Tensor 元数据不变量；不得越界写。

### 3.7 repr（AR-TEN-06）

- 输出含 `shape`、`dtype`、`device` 与数值摘要；用于 `operator<<`/`to_string`（具体入口名由 Dev 定稿并记录，至少一个可测入口）。
- 小张量完整打印（阈值由 Dev 定稿并文档化，如 ≤ 64 或多个阈值）；大张量摘要（打印首尾/代表性元素与省略标记）；0 维打印为标量（无括号）；空张量打印空内容并明确 shape。
- 非连续视图按逻辑顺序打印（不要求连续化存储）；浮点格式化精度/科学计数法规则固定并单测。
- 不得读取越界内存；对 `empty` 不初始化内存不作数值断言测试（仅元数据/形状测试）；repr 相关测试在 ASan/UBSan 下运行。
- repr 不依赖 autograd/ops；只依赖 core 与 Tensor 元数据。

## 4. 错误处理与边界矩阵

- 用户错误统一通过 `ytl::Error` 派生异常：shape 非法/不兼容/溢出 → `ShapeError`；dtype 不支持/非法转换 → `DTypeError`；device 不支持 → `DeviceError`；dim/索引越界 → `IndexError`；内部不变量用 `YTL_CHECK`/`YTL_ASSERT`。
- 错误消息必须包含 `op`、相关 `shape`、`dtype`（必要时 device）；异常可由 `ytl::Error` 多态捕获。
- 必须测试的错误用例：负 shape、numel 溢出、非法 reshape/-1 推导失败、view 不兼容、transpose/permute 非法 dim/重复 dim、squeeze/unsqueeze 越界、expand 不兼容、narrow/slice 越界与负 step 策略、from_blob 空指针/长度不匹配、copy_ 不可广播、item 多元素、item 非法类型、非 CPU device、rand/randn 非浮点 dtype、非法 dtype 枚举值。
- 不得静默越界/崩溃；ASan/UBSan 下错误用例也需无越界访问。

## 5. 测试、oracle 与验收证据映射

| AR | 设计章节 | 主要测试/证据 |
|---|---|---|
| AR-TEN-01 | §3.1 | dtype 属性/分发/非法 dtype/提升规则/转换规则单测；提升表文档；PyTorch 转换 oracle |
| AR-TEN-02 | §3.2 | Storage 拷贝/销毁/视图共享生命周期、64B 对齐断言、allocator 统计、`from_blob` deleter；ASan/UBSan 无泄漏/越界 |
| AR-TEN-03 | §3.3、§3.4 | TensorImpl 元数据、0 维/空张量、负维度、numel 溢出、违法 shape；各工厂单测 + oracle（zeros/ones/full/empty/arange/rand/randn/from_blob/from_vector/eye）；同种子 rand/randn 可复现 |
| AR-TEN-04 | §3.5 | 视图值/别名/非连续/0 维 oracle；view/reshape 兼容与回退、非法 reshape/切片、expand/permute/squeeze/unsqueeze；`contiguous`/`clone` 值与内存独立；ASan |
| AR-TEN-05 | §3.6 | `to` dtype 转换 oracle；item 单元素/多元素/非法类型；`copy_`（含广播、dtype 不同、重叠/自拷贝）；`fill_`；`clone` |
| AR-TEN-06 | §3.7 | repr 小/大/0 维/空/非连续格式单测；ASan 下无越界/未初始化读取路径；错误消息上下文复用 |

Oracle 策略（AR-IO-03 配合）：Python 离线工具链（I1 建立独立 venv；CI 不装 torch）按固定 seed 生成输入/期望输出夹具入库；C++ 测试读取夹具比对；容差集中在测试配置中管理；夹具期望值不得由 Dev 单方面修改；语义变化需说明或 CR。

## 6. 与上下游模块的接口约定

- **ops（I1：AR-OP-01/02/03/05/06）**：通过 `Tensor` 公共 API 读取元数据/数据指针（或受控访问器）；不得直接修改 `TensorImpl` 内部字段；输出新 Tensor 通过工厂/内部构造接口创建；广播/归约/矩阵乘的 shape 校验使用公共错误类型。
- **io（AR-IO-01/02）**：safetensors 读写通过 Tensor 元数据（shape/dtype/device）与连续化/字节访问接口工作；dtype 映射使用 `DType`；不依赖 Tensor 内部布局细节。
- **bench（AR-PERF-01 matmul 基线）**：使用 `Tensor` 连续 F32 2D 输入和朴素 matmul（I1 允许），不在 I1 做性能优化。
- **autograd（I2）**：`TensorImpl` 预留可挂接 autograd 元数据的位置（设计上允许 I2 增加 `AutogradMeta`/VersionCounter，不破坏 I1 公共 API）；I1 不暴露 `requires_grad` 行为或反向接口。
- **YATLE_ENABLE_* 实验开关**：Tensor 核心不依赖反射/契约/`std::simd`/展开语句；`std::simd` 优化留 I4（AR-PERF-02）。

## 7. 里程碑与交付顺序（建议）

1. 扩展 `dtype` 分发/访问器与显式转换规则（AR-TEN-01）与 Storage 生命周期测试（AR-TEN-02）。
2. `TensorImpl` 元数据与不变量、`is_contiguous`、`numel` 溢出与错误矩阵（AR-TEN-03 骨架）。
3. 工厂接口（含 `from_blob`/`from_vector`/`eye`、`rand/randn` 接 `ytl::rng`）（AR-TEN-03）。
4. 视图族与 `contiguous/clone`（AR-TEN-04）。
5. `to/item/copy_/fill_/clone`（AR-TEN-05）。
6. repr（AR-TEN-06）。
7. PyTorch oracle 夹具（与 AR-IO-03 配合）、单测、ASan/UBSan、CI 与文档；提交 I1 交付说明后由 SE 审计验收。

## 8. 风险与待确认事项

| 风险/问题 | 建议 |
|---|---|
| view/reshape 的 PyTorch 兼容细节（size=1 维、0 维、空张量与 -1 推导） | 以 PyTorch 固定输入 oracle 固化；边界单测覆盖 |
| `slice` 负 step、`clone` 内存格式、`to` 同 dtype 是否共享、`item<T>` 转换范围 | 在实现前固定并写入交付说明/测试；与 PyTorch oracle 对齐 |
| 浮点→整数 NaN/Inf/越界转换行为 | 交付时实测 PyTorch/GCC 行为并记录；必要时明确约定/偏差清单，不得 UB |
| 非连续输入的处理正确性/性能 | I1 先保证正确性（可 contiguous 临时拷贝）；性能留 I4 |
| TensorImpl 与 I2 autograd 的扩展点 | I1 保持元数据封装；预留内部挂接点，避免公共 API 提前暴露 |
| oracle 环境与网络/夹具可复现性（I1 起） | 建独立离线 venv、固定 seed、夹具入库、容差配置集中；CI 不装 torch |

> 本文为 I1 Tensor 设计基线（v1.0，2026-12-27 SE 确认“可以基线”）。与 RDS/WO 的对应关系、接口命名如与既有基线冲突，以 RDS 为准；本基线后的设计变更须走 CR 或由 SE 修订并记录。
