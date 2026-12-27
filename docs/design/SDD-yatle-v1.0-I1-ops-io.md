# YATLE 设计说明书（SDD）——迭代 I1 剩余范围：前向算子、safetensors、oracle 与基准

| 项 | 内容 |
|---|---|
| 文档编号 | YATLE-SDD-I1-OPS-IO-001 |
| 版本/状态 | **v1.1（设计基线，已锁定；2026-12-27 修订：Q-I1-01 ops 命名空间澄清）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0 基线（SR-OP-01/02/03/05、SR-IO-01/02、SR-PERF-01、SR-SYS-04/05、AR-OP-01/02/03[I1 部分]/05/06、AR-IO-01/02/03[I1 阶段]、AR-PERF-01[I1 阶段]、AR-INF-07）；`SDD-yatle-v1.0-I1-tensor.md` v1.0；`SDD-yatle-v1.0-basic-feature.md` v1.0；`docs/architecture.md`；`WO-I1.md` v1.1；`Q-I1-01`（`docs/notes/clarifications.md`） |
| 适用范围 | 迭代 I1 剩余范围（AR-OP-01、02、03[relu/sigmoid/tanh]、05、06；AR-IO-01、02[张量级]、03[I1 阶段]；AR-PERF-01[matmul 基线]；AR-INF-07 接入清单复核） |
| 变更规则 | 本基线后的设计变更须走 CR 或由 SE 修订 SDD 并记录；需求仍以 RDS v1.0 为唯一基线 |

> 说明：本文固定 I1 剩余范围的公共接口、语义边界、错误行为与证据映射；未规定的内部结构、kernel 实现策略与文件组织由 Dev 在不违反本文与 RDS §3 约束下决定，并在交付说明记录关键取舍。I1 只交付前向；反向/autograd 属 I2+。

## 0. 修订记录

| 版本 | 日期 | 修订人 | 修订说明 | 状态 |
|---|---|---|---|---|
| v1.0 | 2026-12-27 | SE | I1 剩余范围初始设计基线（ops/io/oracle/bench） | 历史 |
| v1.1 | 2026-12-27 | SE | 按 Q-I1-01 澄清命名空间：新增 ops 公共函数统一置于 `ytl::ops`（解决 `ytl::ops::log` 与 I0 日志命名空间 `ytl::log` 冲突）；`ytl::add/sub/mul/div` 保留在 `ytl` 并在 `ytl::ops` 导出别名；I0 日志 API 不变；不改 RDS 范围/验收准则/迭代 | 生效（本次修订） |

## 1. 目标与范围

### 1.1 目标

在已验收的 `core` 与 Tensor（AR-TEN-01～06，PR #1/#2）之上，交付 I1 剩余能力：

- 逐元素二元运算 add/sub/mul/div（含标量重载与完整广播）与一元数学运算（AR-OP-01/02）；
- relu/sigmoid/tanh 激活前向（AR-OP-03 的 I1 段；GELU 留 I3）；
- 朴素 matmul 前向（1D/2D/批量广播/混合维度）与 I1 matmul 初始基准（AR-OP-05、AR-PERF-01 I1 段）；
- sum/mean/max/min（dim/keepdim/负维度/全维/多 dim）与 argmax 前向（AR-OP-06）；
- safetensors 读写（F32/F64/I64/I32/Bool、metadata、小端、严格校验）与双向互操作（AR-IO-01/02 I1 段；state_dict 便捷接口留 I3）；
- PyTorch 离线 oracle 流水线的 ops 扩展（AR-IO-03 I1 阶段）与 AR-INF-07 清单在 AR-OP-01 的实际复核；
- 修复 OBS-I1-04（`resolve_shape` 对空张量大维度 `view`/`reshape` 误拒），更新 README 复验状态（OBS-I1-05）。

### 1.2 明确不做（本设计范围外）

- 自动微分/计算图/requires_grad/版本计数/反向实现（I2+；AR-AG-*）；I1 ops 不建立 autograd 节点；
- GELU（I3）、softmax/log_softmax（AR-OP-04，I2）、cat/stack/split/chunk（AR-OP-07，I2）、where/masked_fill（AR-OP-08，I3）、Conv2d/MaxPool2d、Embedding/loss、LayerNorm、Dropout、优化器/数据加载/训练示例；
- matmul 性能优化/分块/多线程/std::simd（I4；I1 只允许朴素实现并记录基线）；TSan（I4）；
- safetensors 的 state_dict 键映射/严格加载便捷接口（AR-IO-04，I3）、`torch.save` pickle、ONNX、CUDA、Python 绑定等范围外内容；
- 新增第三方依赖（JSON 解析器须自实现或仅用标准库；不得引入运行时第三方库进入 `yatle` 公共依赖）；
- 新增/修改 RDS 需求、改变验收准则或容差门槛（变更须走 CR）。

### 1.3 前置遗留

- OBS-I1-04：`resolve_shape` 对 `{0, INT64_MAX, INT64_MAX}` 等空张量大维度形状 `view`/`reshape` 仍因非零维乘积溢出误拒；在阶段 1 首个交付（AR-OP-01 批次）中修复并补 `view`/`reshape` 单测。
- OBS-I1-05：README 当前进度仍写“等待 SE 复验”；Dev 下一轮同步为“复验通过”。

## 2. 目录、目标与依赖边界

| 路径 | 内容 | 归属 |
|---|---|---|
| `include/ytl/ops/elementwise.hpp` | add/sub/mul/div 及标量重载声明 | AR-OP-01 |
| `include/ytl/ops/unary.hpp` | neg/pow/exp/log/sqrt/abs 声明 | AR-OP-02 |
| `include/ytl/ops/activations.hpp` | relu/sigmoid/tanh 声明 | AR-OP-03 |
| `include/ytl/ops/matmul.hpp` | matmul 声明 | AR-OP-05 |
| `include/ytl/ops/reduce.hpp` | sum/mean/max/min/argmax 声明 | AR-OP-06 |
| `include/ytl/ops.hpp` | ops 聚合头（被 `include/ytl/ytl.h` 包含） | AR-OP-01～06 |
| `include/ytl/io/safetensors.hpp` | safetensors 读写公共接口与数据结构 | AR-IO-01/02 |
| `src/ops/*.cpp` | 算子实现（kernel/形状推导/广播） | AR-OP-* |
| `src/io/safetensors.cpp` | safetensors 解析/写入实现 | AR-IO-01/02 |
| `src/internal/` | 内部头（仅 `src/` 可见，不得进入 `include/ytl/`） | 全部 |
| `tests/ops/*` | 算子单测与 oracle 消费测试 | AR-OP-*、AR-IO-03 |
| `tests/io/*` | safetensors 单测与双向互操作测试 | AR-IO-01/02 |
| `tools/oracle/gen_op_fixtures.py`（或等价脚本） | PyTorch 离线 ops 夹具生成脚本（CI 不执行） | AR-IO-03 |
| `tests/ops/fixtures/`、`tests/io/fixtures/` | 入库离线夹具（文件头 `# backend=torch`） | AR-IO-03 |
| `bench/matmul_bench.cpp`（及 `bench/` 辅助） | Google Benchmark matmul 基线 | AR-PERF-01 |
| `docs/benchmarks/I1-matmul-baseline.md` | matmul 基线报告（含环境/命令/数据/波动） | AR-PERF-01 |

依赖方向：`core → tensor → ops`；`io` 依赖 `core`/`tensor`（不依赖 ops/autograd）；**ops/io 不得依赖 autograd/nn/data**；`tensor` 不得依赖 ops/io（禁止反向/循环依赖）。`include/ytl/ytl.h` 聚合 core、device、tensor、ops 公共头（io 头是否并入聚合头由 Dev 定并在交付说明记录；至少可直接包含 `<ytl/io/safetensors.hpp>`）。公共库 target `yatle` 增加上述源文件；测试由 CTest 发现；`yatle_probe` 保持独立。

## 3. 公共接口与语义契约

### 3.1 通用约定（适用于所有 ops / io）

- **命名空间约定（Q-I1-01 修订）**：通用类型与错误位于 `ytl`；I0 日志命名空间 `ytl::log` **保持不变**（不得与其冲突）；**新增 ops 公共函数统一位于子命名空间 `ytl::ops`**（一元数学、激活、matmul、归约及后续新增 ops 均使用 `ytl::ops::*`）；已交付的 `ytl::add/sub/mul/div` 保留在 `namespace ytl`（兼容既有调用），并在 `namespace ytl::ops` 通过 using-declaration 导出别名（`using ::ytl::add;` 等），不重命名/不迁移/不移除原 API；io 位于 `ytl::io`。公共 API 使用 `Tensor`、`DType`、`Shape`、`Device`、`Scalar` 等既有类型；错误使用 `ytl::Error` 派生异常（`ShapeError`/`DTypeError`/`DeviceError`/`IndexError`）并包含 `op`、`shape`、`dtype`、`device` 上下文；非法 dtype 枚举值抛 `DTypeError`。
- **dtype 提升**：逐元素/激活/归约的隐式 dtype 规则只使用 `promote()`（`docs/notes/dtype-promotion.md`，`promote` 对非法枚举抛 `DTypeError`）；不得自造未记录的提升表。matmul 要求两侧 dtype 相同（否则 `DTypeError`），输出保持该 dtype。标量重载按 PyTorch wrapped-scalar 语义：标量与张量 dtype 同类别时结果保持张量 dtype（如 F32+float→F32、I32+小整数→I32），整数标量超出张量整数范围或类别混合时按 PyTorch 实测提升结果；所有标量边界用例须由 oracle/单测固定并在 `docs/notes/` 记录。
- **广播**：遵循 PyTorch 右对齐广播：从末维向前，维度相等或其中一侧为 1 可广播，缺失维按 1；结果 shape 按广播规则推导；不兼容抛 `ShapeError`。支持 0 维、空张量（结果 numel=0 时不访问数据/不执行 kernel）、非连续视图输入。
- **非连续输入**：I1 以正确性为先，允许先 `contiguous()` 临时拷贝或按 stride 遍历；输出 Tensor 为新建连续布局（除非后续设计明确保留；I1 统一连续输出并在交付说明记录）；输入不被修改。
- **无 autograd**：I1 ops 只返回前向 Tensor，不设置 grad_fn/requires_grad；不提供反向；不带下划线的接口为非原地（返回新 Tensor）。I1 不要求 in-place ops（`add_` 等留后续迭代/不实现）。
- **确定性/无 UB**：同输入重复运行结果确定；NaN/Inf 传播遵循 IEEE/PyTorch（如浮点除零、log/sqrt 负数输入产生 NaN/Inf，不因产生 NaN/Inf 报错）；整数除法/取模除零不得 UB，应抛异常（具体异常类型以 PyTorch 行为实测并在交付说明记录）；不得读取未初始化内存（`empty` 张量参与运算前须已初始化，测试不得依赖未初始化值）。
- **实验开关**：ops/io 核心不得依赖反射/契约/std::simd/展开语句（默认全关可构建验收）。

### 3.2 逐元素二元运算（AR-OP-01，`ytl/ops/elementwise.hpp`）

- 提供 `add(const Tensor&, const Tensor&)`、`sub(...)`、`mul(...)`、`div(...)`（**保留在 `namespace ytl`**，并在 `namespace ytl::ops` 通过 `using ::ytl::add/sub/mul/div;` 导出别名，见 §3.1/Q-I1-01），支持张量-张量广播；提供标量重载（算术标量位于左或右，如 `add(t, scalar)`/`add(scalar, t)`、`sub(t, scalar)`/`sub(scalar, t)`、`mul`、`div`），标量按 §3.1 规则转换/提升。
- 输出 shape = 广播形状；输出 dtype = 广播后的 promote 结果（或 wrapped-scalar 规则）；支持 F32/F64/I64/I32/Bool 中 PyTorch 支持的组合；不支持组合（如 Bool 参与算术若 PyTorch 不支持）抛 `DTypeError` 并在文档记录；整数除零按 §3.1 处理。
- 支持 0 维、空张量、非连续输入（如 transpose/slice/expand 视图）、标量重载；错误消息含 op/shape/dtype/device。
- 测试：手写边界单测 + PyTorch oracle（随机广播 shape、非连续输入、0 维、空张量、标量、各 dtype 提升组合、错误 shape 抛 `ShapeError`）。

### 3.3 一元数学运算（AR-OP-02，`ytl/ops/unary.hpp`）

- 在 **`namespace ytl::ops`** 提供 `ytl::ops::neg`、`ytl::ops::pow`、`ytl::ops::exp`、`ytl::ops::log`、`ytl::ops::sqrt`、`ytl::ops::abs` 前向（`log` 不得置于 `ytl::` 全局命名空间，以免与 I0 日志命名空间 `ytl::log` 冲突）；`pow` 支持张量-张量（广播）与标量指数重载；其余为一元张量接口。
- 输出 shape/dtype/device 与输入一致（`pow` 按 promote；整数/浮点支持范围按 PyTorch 实测固定，不支持组合抛 `DTypeError`）；`neg`/`abs` 支持适合的整数/浮点 dtype（Bool 行为按 PyTorch，不支持则 `DTypeError`）；`exp/log/sqrt` 仅浮点输入（整数输入按 PyTorch 行为处理，不支持则 `DTypeError`）。
- 边界：log/sqrt 负输入与零按 IEEE/PyTorch 产生 NaN/-Inf 等；`abs` 对最小整数（如 I32/I64 最小值）按确定性/无 UB 规则处理并记录；0 维/空/非连续输入支持。
- 测试：前向 PyTorch oracle（0 维、非连续、边界/特殊值）+ 单测错误用例。

### 3.4 激活前向（AR-OP-03 的 I1 段，`ytl/ops/activations.hpp`）

- 在 **`namespace ytl::ops`** 提供 `ytl::ops::relu(const Tensor&)`、`ytl::ops::sigmoid(const Tensor&)`、`ytl::ops::tanh(const Tensor&)` 前向；GELU 不在 I1（I3 交付）。
- `relu` 支持浮点与整数 dtype（PyTorch 语义：max(x,0)）；`sigmoid`/`tanh` 仅浮点（整数输入按 PyTorch 实测/报 `DTypeError`）；输出 shape/dtype 同输入（或按 PyTorch 规则）；支持 0 维/空/非连续输入。
- 数值稳定：sigmoid 对极大正/负输入不产生 NaN/溢出（如 tanh/分段稳定实现）；tanh 对极大值稳定；误差在容差内（F32 atol=1e-5/rtol=1e-4；F64 atol=1e-12/rtol=1e-12，可在交付说明提出依据并经 SE 确认）。
- 测试：PyTorch 前向 oracle（含极端输入如 ±1e38/±100）+ 单测 dtype/shape/错误用例。

### 3.5 matmul 前向（AR-OP-05，`ytl/ops/matmul.hpp`）

- 在 **`namespace ytl::ops`** 提供 `ytl::ops::matmul(const Tensor&, const Tensor&)` 前向，语义对齐 PyTorch：
  - 1D×1D → 0 维标量（点积）；1D×2D → 前置 1 后矩阵乘并去掉前置维；2D×1D → 去掉末尾维；2D×2D → 标准矩阵乘；ND×ND（N>2）→ 批量 matmul，batch 维按广播规则；ND×1D/1D×ND 按 PyTorch 规则扩展。
  - 形状不匹配（内维不相等、batch 不可广播）抛 `ShapeError`；dtype 不一致抛 `DTypeError`；非 CPU 抛 `DeviceError`；非法 dim 不适用。
  - 空张量/0 维/非连续输入按 PyTorch 语义处理（如 0 维不能 matmul，按 PyTorch 行为抛错并在单测固定；内维为 0 的空结果有定义并按 oracle 测试）。
  - 初版允许朴素三重循环（必要时对非连续输入 contiguous 拷贝）；浮点累加顺序确定，不在 I1 使用 std::simd/多线程/分块优化；输出连续。
- 测试：多形态 oracle（1D/2D/批量广播/混合维度/非连续/奇数尺寸/空维度）+ 形状/dtype 错误单测；I1 基准见 §3.10。

### 3.6 归约前向（AR-OP-06，`ytl/ops/reduce.hpp`）

- 在 **`namespace ytl::ops`** 提供 `ytl::ops::sum`、`ytl::ops::mean`、`ytl::ops::max`、`ytl::ops::min`、`ytl::ops::argmax`：
  - 全维归约：`sum(t)`、`mean(t)`、`max(t)`、`min(t)`、`argmax(t)` 返回 0 维 Tensor（PyTorch 全维归约结果）。
  - 指定维：`sum(t, std::int64_t dim, bool keepdim = false)` 等；多维：`sum(t, const Shape& dims, bool keepdim = false)` 等（dims 可为空表示全维？语义须与 PyTorch 对拍固定并写入文档/测试；建议空 dims 等价全维或按 PyTorch 行为，禁止歧义）。负数 dim 归一化；越界抛 `IndexError`；重复 dim 按 PyTorch 行为（去重或报错）以 oracle/单测固定。
  - `keepdim=true` 保留被归约维为 size 1；输出 shape 按 PyTorch。
  - 输出 dtype 规则以 PyTorch 为准并在交付说明列出表（如浮点保持 dtype；Bool/整数 sum 的提升规则、mean 对整数输入的处理、max/min/argmax 输出 dtype）；由 oracle/单测固化，不得自行猜测。
  - 空维度边界：对空轴 sum 返回 0、mean 返回 NaN、max/min 对空轴报错、argmax 对空张量报错等按 PyTorch 行为实现并用测试固定。
  - max/min 并列值：数值结果不变；argmax 并列时返回第一个最大值的索引（PyTorch 语义，单测固定）；argmax 返回 I64。
  - 支持全维/多 dim/keepdim/0 维/空/非连续输入；输出连续。
- 测试：PyTorch oracle（全维、单 dim、多 dim、keepdim、负维度、空轴、并列 max/min/argmax、0 维、非连续）+ 错误用例（越界 dim、非法 dtype、空轴 max/min/argmax 报错）。

### 3.7 safetensors 读写（AR-IO-01/02 I1 段，`ytl/io/safetensors.hpp`）

- 命名空间 `ytl::io`；公共数据结构（名称可在交付说明微调但语义固定）：
  ```cpp
  struct SafetensorsError { std::string message; std::size_t offset; }; // 或复用 IOParseError
  struct SafetensorsFile {
    std::map<std::string, Tensor> tensors;
    std::map<std::string, std::string> metadata;
  };
  std::expected<SafetensorsFile, IOParseError>
  read_safetensors_file(std::string_view path);
  std::expected<void, IOParseError>
  write_safetensors_file(std::string_view path,
                         const std::map<std::string, Tensor>& tensors,
                         const std::map<std::string, std::string>& metadata = {});
  ```
  - 解析/文件读取/写入失败返回 `std::expected` 的 `IOParseError`（含可定位 message 与 byte offset；offset 0 表示文件级错误），不抛解析异常；调用方传入不支持 dtype/非法 Tensor 等用户参数错误抛 `DTypeError`/`ShapeError` 并含上下文。
- 格式与校验（对齐 safetensors 官方格式及 Python `safetensors`/PyTorch 实测）：
  - 文件 = 8 字节小端 `uint64` 头长度 N + N 字节 UTF-8 JSON 头 + 数据段；JSON 头包含可选 `"__metadata__": {string:string}` 与各张量项 `{"dtype": "...", "shape": [...], "data_offsets": [begin, end]}`；`data_offsets` 相对数据段起点；数据段按小端存储。
  - 支持 dtype：F32/F64/I64/I32/Bool（映射 `F32/F64/I64/I32/BOOL`；Bool 1 字节）；未知/不支持 dtype 抛/返回错误（读返回 `IOParseError`，写抛 `DTypeError`）。
  - 严格校验：magic 由头长度+文件大小间接确定（头长度必须 ≤ 文件剩余长度且为合法 JSON UTF-8）；拒绝截断、头越界、未知/缺失字段、形状含负数或乘积溢出、`begin > end`、`end > data_size`、偏移重叠/越界、重复键、非法张量名（空名/非 UTF-8）、Bool 非法字节（非 0/1）等；metadata 值必须为字符串。
  - 写入：任意 stride/STORAGE 偏移/非连续张量先按逻辑顺序连续化、小端写出；支持多张量与 metadata（空 metadata 不写 `__metadata__`）；输出可被 Python safetensors 逐值读取；写入布局（键顺序/是否对齐/填充）由 Dev 确定并在交付说明记录，写入后自读往返一致。
  - 大文件/溢出：头部长度、偏移与文件大小计算使用无符号/防溢出检查；读入分配失败等返回可定位错误或标准内存异常按文档记录。
  - `state_dict` 便捷接口与 nn 键映射不属本阶段（AR-IO-04，I3）。
- 测试：C++ 往返（多 dtype/多张量/metadata/非连续源）、Python safetensors 生成夹具读入逐值一致、C++ 写出文件由 Python safetensors 读取逐值一致（离线脚本/夹具入库，CI 不依赖 Python 包）、损坏/截断/越界/未知 dtype/重复键/非法 Bool/偏移重叠错误用例（`std::expected` 错误，不崩溃、不越界；ASan/UBSan）。

### 3.8 Oracle 流水线与容差（AR-IO-03 I1 阶段）

- 在 `tools/oracle/` 增加 ops 夹具生成脚本（可复用现有脚本结构/做法），使用仓库外独立 PyTorch venv（`torch 2.16.0+cpu` 或经 SE 确认的新版本，CI 不安装 torch），固定随机 seed；生成文件头包含 `# backend=torch`；C++ 测试强制校验来源头（仿照 `test_oracle.cpp`）。
- 命名与格式：用例按 `op_<name>_<dtype>_<variant>` 命名（或以等价规则在文档记录）；夹具包含输入 shape/values/可选 `input_via`（构造非连续/视图）、期望 shape/stride/offset/values 或期望值摘要；错误用例一般由手写单测覆盖（oracle 覆盖合法数值路径）。
- 容差集中配置：`tests/tolerance.hpp` 或 `tests/ops/tolerance.hpp` 统一管理；F32 前向默认 `atol=1e-5, rtol=1e-4`，F64 `atol=1e-12, rtol=1e-12`；matmul/归约等累积型可按规模放宽并在交付说明给出依据与 SE 确认；整数/Bool 精确比较（允许 NaN/Inf 的 `isnan`/`isinf` 规则）。
- 覆盖：AR-OP-01（随机广播 shape、标量、非连续、0 维、空、dtype 组合）、AR-OP-02/03、AR-OP-05（1D/2D/批量广播/非连续/奇数尺寸/空维度）、AR-OP-06（全维/dim/多 dim/keepdim/空轴/并列）；softmax 夹具随 AR-OP-04（I2）交付补齐（RDS AR-IO-03 持续项，最终在对应算子交付时闭环）。
- 夹具入库且 CI 不安装 torch；生成脚本可一键重跑且重生成结果与入库夹具逐字节一致（SE 复核）；夹具期望值不得由 Dev 单方面修改，语义变更走 CR/说明。

### 3.9 AR-INF-07 接入清单复核

- AR-OP-01 交付时，Dev 在交付说明逐项引用 `docs/notes/adding-an-op-checklist.md`（需求/设计、接口与实现、测试/oracle、Sanitizer、性能记录、文档收口）并勾选；SE 复核后关闭 AR-INF-07（跨 I0–I1）。

### 3.10 matmul 基准基线（AR-PERF-01 I1 段）

- Google Benchmark target（如 `yatle_bench_matmul`，纳入 `bench/` 与 CMake benchmarks；可复用 `yatle_bench_smoke` 模式），测 1024³ F32 matmul（输入连续）naive 实现耗时；记录重复次数/波动、GFLOPS 或 ms。
- 环境信息：编译器版本、构建类型/关键编译选项（无 `-ffast-math`）、CPU 型号/逻辑核数、线程配置（I1 单线程）；通过固定命令（如 `--benchmark_format=json` + 说明/脚本）输出可复现报告。
- 报告 `docs/benchmarks/I1-matmul-baseline.md`：命令、环境、原始数据（ms/GFLOPS）、重复运行波动范围、日期/提交哈希；原始 JSON 可入库 `docs/benchmarks/raw/`；不得将冒烟 benchmark 当作基线结论。
- I1 不进行 matmul 优化（I4 AR-PERF-02）；基线用于 I4 ≥5× 对比。

## 4. 错误处理与边界矩阵（最低覆盖）

- 广播不兼容 / 形状不匹配 / 内维不匹配 / rank 不支持：`ShapeError`（含 op/shape/dtype/device）。
- dim 越界、重复/非法 dim（按语义）：`IndexError` 或 `ShapeError`（按类型约定并测试）；空张量归约边界按 PyTorch。
- dtype 不支持/不一致/非法枚举：`DTypeError`；非 CPU：`DeviceError`；I/O 解析/文件错误：`std::expected<IOParseError>`。
- 特殊值：NaN/±Inf 传播、log/sqrt 负/零、exp/sigmoid/tanh 极值、float 除零、整数除零、`abs` 最小整数、matmul/归约空维度/0 维/非连续/非对齐 offset——逐项有单测或 oracle 覆盖，不崩溃/不越界/无 UB；ASan+UBSan 通过。
- 所有错误用例在 ASan/UBSan 下无越界/UB；错误消息上下文有断言覆盖（至少每个模块 1 个上下文断言测试，且模式覆盖 op/shape/dtype/device）。

## 5. 测试、oracle 与验收证据映射

| AR | 设计章节 | 主要证据 |
|---|---|---|
| AR-OP-01 | §3.1/§3.2 | 广播随机 shape PyTorch oracle（含不可广播 `ShapeError`）、非连续/0 维/空/标量重载/dtype 提升、错误用例；AR-INF-07 清单复核 |
| AR-OP-02 | §3.1/§3.3 | 前向 PyTorch oracle（0 维/非连续/边界值/特殊值）、dtype 支持与错误用例 |
| AR-OP-03（I1 段） | §3.1/§3.4 | relu/sigmoid/tanh 前向 oracle（含极端输入）、dtype/shape 错误单测（GELU 留 I3） |
| AR-OP-05 | §3.5 | 1D/2D/批量广播/混合维度/非连续/奇数尺寸/空维度 oracle 通过；形状/dtype 错误单测；不崩溃/ASan |
| AR-OP-06 | §3.6 | 归约 oracle（全维/单 dim/多 dim/keepdim/负维度/空轴/并列/0 维/非连续）；输出 dtype 规则表与测试；错误用例 |
| AR-IO-01 | §3.7 | Python safetensors 生成夹具逐值读取、metadata、损坏/截断/越界/未知 dtype/重复键/非法 Bool 错误返回 `std::expected` |
| AR-IO-02（I1 段） | §3.7 | C++ 写出被 Python safetensors 逐值读取；C++ 往返；多张量/metadata/非连续/不支持 dtype 报错；state_dict 留 I3 |
| AR-IO-03（I1 阶段） | §3.8 | 一键生成脚本 + `backend=torch` 来源校验 + 夹具入库 + C++ 测试消费（至少 AR-OP-01、matmul 首批）；软容差集中配置；CI 不装 torch；softmax 随 I2 补齐 |
| AR-PERF-01（I1 段） | §3.10 | `docs/benchmarks/I1-matmul-baseline.md` + 原始数据 + 环境/命令/波动；固定命令可重跑 |
| AR-INF-07 | §3.9 | AR-OP-01 交付说明逐项勾选 `adding-an-op-checklist.md`，SE 复核后关闭 |
| 公共门禁 | §3/§4 | 四预设构建/`ctest`、ASan+UBSan 通过、CI 两 job success 且无 torch；`-Werror` 零警告；无反向/循环依赖；文档/偏差记录同步 |

## 6. 与上下游模块的接口约定

- **autograd（I2）**：I1 ops 仅返回前向 Tensor，不暴露 grad_fn/requires_grad；I2 可在 ops 上接入反向节点/元数据，不破坏 I1 公共 API。I1 不要求 in-place 接口。
- **nn/optim/data（I3+）**：未来只通过 ops/Tensor 公共 API 组合；不得要求 ops 侵入内部 `TensorImpl` 字段。
- **io 与 nn（I3）**：state_dict/键映射在 AR-IO-04 设计；本阶段 io 仅处理张量名→Tensor 与 metadata。
- **实验开关**：不依赖实验特性；所有代码在默认全关配置可构建验收。

## 7. 里程碑与交付顺序（建议）

1. **阶段 1（AR-OP-01 + 收口）**：修复 OBS-I1-04/OBS-I1-05；实现 add/sub/mul/div + 广播 + 标量重载；补 oracle 流水线基础与 AR-OP-01 夹具；交付时按清单复核关闭 AR-INF-07。
2. **阶段 2（AR-OP-02、03[relu,sigmoid,tanh]）**：一元数学与激活前向 + oracle/单测。
3. **阶段 3（AR-OP-05 + AR-PERF-01 I1 基线）**：matmul 前向 + 基准套件/报告。
4. **阶段 4（AR-OP-06）**：归约/argmax 前向 + oracle/单测。
5. **阶段 5（AR-IO-01/02/03 I1 阶段）** 可与阶段 2–4 并行：safetensors 读写 + Python 双向互操作夹具 + ops oracle 流水线收口。
6. **I1 交付**：提交 `deliveries/I1-delivery.md`（逐 AR 提交哈希/证据/偏差），SE 派生只读审计子 agent + 独立复跑后出 `AR-I1.md`，更新 RTM/TRACE；I1 Gate 满足后签发下一工作令。

## 8. 风险与待确认事项

| 风险/问题 | 建议 |
|---|---|
| PyTorch 版本/平台语义差异（dtype 提升、整数除法、归约空轴/输出 dtype、matmul 1D/批量边界、abs 最小整数） | 以固定版本 PyTorch（2.16.0+cpu）离线 oracle 实测为准确认，差异登记在 `docs/notes/` 并在交付说明列偏差；重大语义变化走 CR |
| safetensors JSON 解析自实现（无第三方依赖） | 严格按格式校验并覆盖损坏/截断/越界/重复键/未知 dtype 错误矩阵；与 Python safetensors 双向夹具验证 |
| 中文/非 ASCII 张量名与 metadata 的 UTF-8 处理 | 读写按 UTF-8；非法 UTF-8/空名拒绝并测试；边界在交付说明记录 |
| matmul 基准环境/波动 | 固定机器/Release 构建/单线程；报告记录环境、原始数据与波动；I1 不做优化 |
| oracle 容差累积误差（matmul/归约） | 容差集中配置；按规模放宽须说明依据并经 SE 确认，不得放宽容差掩盖缺陷 |
| 并行开发导致接口/夹具冲突 | 先冻结本文接口与夹具命名；AR-IO-03 夹具脚本统一由阶段 1 建立骨架，后续算子按同一格式追加 |

> 本文为 I1 剩余范围设计基线 v1.1（2026-12-27，SE 修订并记录 Q-I1-01 命名空间澄清；v1.0 见修订记录）。与 RDS/WO 的对应关系或接口命名如与既有基线冲突，以 RDS 为准并更新本文；本基线后的设计变更须走 CR 或由 SE 修订并记录。
