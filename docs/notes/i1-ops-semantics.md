# I1 算子语义与实现取舍记录

- 日期：2026-12-27
- 范围：AR-OP-01（`include/ytl/ops/elementwise.hpp` / `src/ops/elementwise.cpp`）
- 相关路径：`src/internal/ops_utils.hpp`、`tests/ops/*`、`tools/oracle/gen_op_fixtures.py`、`tests/ops/fixtures/op_oracle_v1.txt`

## 1. 公共 API

- 提供 `ytl::add/sub/mul/div`：张量-张量广播重载、`Scalar` 左右重载与算术标量模板重载（标量可在左/右，如 `add(t, 1)`、`sub(10, t)`）。
- 以上接口并入聚合头 `<ytl/ytl.h>`（通过 `include/ytl/ops.hpp`）；ops 仅依赖 core/tensor，不依赖 autograd/nn/data。
- 输出始终为新建连续 Tensor；输入不被修改；I1 不提供原地接口与 autograd 节点。

## 2. 广播、dtype 与标量规则（对齐 PyTorch 2.16.0+cpu）

- **广播**：右对齐；维度相等或一侧为 1 可广播（结果取另一侧，含 0 维扩展）；缺失维按 1；不可广播抛 `ShapeError`，消息内含两侧 shape 与 op/shape/dtype/device 上下文。
- **张量-张量 dtype**：使用 `promote()`；`Bool` 参与 `add`/`mul` 时结果为 `Bool`（分别逻辑 OR/AND）；`Bool` 参与 `sub` 抛 `DTypeError`（与 PyTorch 一致）。
- **除法**：true division；提升结果若为整数或 Bool，则输出 `F32`；`F64` 输出保持 `F64`，其余浮点保持 `F32`。除零遵循 IEEE/PyTorch：`x/0` 对非零有限数产生 ±Inf，`0/0` 产生 NaN，NaN/±Inf 传播；**整数/整数 true division 同样先转为输出浮点再除，除零返回 F32 的 ±Inf/NaN，不抛异常、不做整数除法、不产生 UB**（与 PyTorch 2.16.0+cpu 实测一致；SDD §3.1“整数除零”按此 true division 语义执行；整数取模/整除算子不在本迭代）。
- **标量 wrapped-scalar**：
  - 默认标量 dtype：Bool→`Bool`、整数→`I64`、float/double→`F32`；
  - 若张量为整数（`I32`/`I64`）且标量为整数/Bool，则结果保持张量 dtype（如 `I32 + 1 -> I32`、`I32 + 2^40 -> I32` 按位宽回绕）；
  - 其余用 `promote()`（如 `Bool + 1 -> I64`、`Bool + 1.5 -> F32`、`I32 + 1.5 -> F32`、`F64 + 1 -> F64`、`F32 + 1.5 -> F32`）；
  - `Bool` 标量参与 `sub` 与 Bool 张量相减均抛 `DTypeError`（对齐 PyTorch 实测）；标量在左/右的减法与除法按操作数顺序执行。
- **整数溢出**：add/sub/mul 的整数结果按二补码位宽回绕（无符号运算 + `std::bit_cast`），与 PyTorch 一致且无 UB。

## 3. 边界与布局

- 支持 0 维（结果 0 维）、空张量（`numel==0` 直接返回同 shape 空输出，不访问数据）、非连续视图输入（transpose/slice/narrow/expand 等按逻辑顺序遍历）。
- 输入 dtype/device 非法时抛 `DTypeError`/`DeviceError`；所有错误消息含 `op`/`shape`/`dtype`/`device` 上下文。
- OBS-I1-04 修复：`resolve_shape` 与 `compute_numel` 在存在 0 维时直接得到 `numel=0`，不再对无关的极端非零维乘积报溢出；`zeros({0,1}).view/reshape({INT64_MAX, INT64_MAX, 0})` 等空张量形状可用，含 `-1` 的歧义形状仍抛 `ShapeError`。
- OBS-I1-05 修复：README 当前进度已同步为 Tensor 复验通过与阶段 1 进展。
- 视图构造/非连续/0 维/标量广播：oracle 显式覆盖真实 0 维（`lhs_shape`/`rhs_shape`/`result_shape` 为空，包含单侧 0 维广播）、`narrow`/`expand`/`permute`/`unsqueeze` 构造、rhs rank 高于 lhs 的广播、非连续 + 混合 dtype 广播、左右标量重载（含 add/mul 左侧）、NaN/±Inf/0÷0 与整数 true division 除零；C++ 测试强制校验 `# backend=torch` 来源头及夹具类别计数。

## 4. Oracle 与测试

- 生成脚本：`tools/oracle/gen_op_fixtures.py`；独立仓库外 venv（`torch 2.16.0+cpu`）运行，固定 seed `20261227`；输出 `tests/ops/fixtures/op_oracle_v1.txt`，包含 `# backend=torch` 与 `# torch_version=2.16.0+cpu` 头，共 263 个 case：25 对 dtype 矩阵 × 四种 op 去除 Bool 减法、随机广播、转置/slice/narrow/expand/permute/unsqueeze 非连续输入、真实 0 维（双 0 维及 0 维×1D）与空张量广播、rhs 高 rank 广播、非连续+混合 dtype 广播、左侧/右侧标量重载（含 add/mul 左侧）、I32 大整数回绕、NaN/±Inf/0÷0、整数 true division 除零与浮点标量除零边界。`make_tensor` 对所有 shape（含空 tuple `()`）统一执行 `reshape(tuple(shape))`；重生成与入库夹具逐字节一致，无 torch 环境退出码 2。
- C++ 消费测试：`tests/ops/test_elementwise_oracle.cpp` 强制校验 `# backend=torch` 来源头（缺失/其他来源直接失败）；容差复用 `tests/tensor/tolerance.hpp`（F32 atol=1e-5/rtol=1e-4；F64 1e-12/1e-12；整数/Bool 精确）。
- 手写单测：`tests/ops/test_elementwise.cpp` 覆盖广播/非连续/0 维/空张量、dtype 提升、Bool 语义、标量左右与回绕、错误上下文、OBS-I1-04 极端形状 view/reshape。
- CI 不安装 PyTorch；无 torch 环境运行 `gen_op_fixtures.py` 会以退出码 2 拒绝生成。

## 5. AR-OP-02 一元数学运算（`include/ytl/ops/unary.hpp`）

- 接口位于 `namespace ytl::ops`（Q-I1-01）：`neg/pow/exp/log/sqrt/abs`；`log` 固定为 `ytl::ops::log`，不与 I0 日志命名空间 `ytl::log` 冲突。`pow` 提供张量-张量广播与标量指数重载。
- `neg`/`abs`：输出 dtype 同输入；Bool 抛 `DTypeError`（对齐 PyTorch）；整数按二补码回绕（`abs(INT_MIN)` 保持 `INT_MIN`，无 UB）；浮点 `abs` 使用 `std::fabs`。
- `exp`/`log`/`sqrt`：F32/F64 保持输入 dtype；Bool/I32/I64 按 PyTorch 输出 F32；`log`/`sqrt` 负输入与零产生 NaN/-Inf/NaN（IEEE/PyTorch 传播，不报错）。
- `pow`：
  - 张量-张量用 `promote()` 输出 dtype，支持广播；Bool/Bool 抛 `DTypeError`；整数结果按位宽回绕，负整数指数按 PyTorch 实测（`1^-n=1`、`(-1)^n` 按奇偶、其余为 0）；浮点结果用 `std::pow`。
  - 标量指数按 wrapped-scalar 规则：整数张量配整数/Bool 标量保持张量 dtype（如 I32^2→I32），Bool 张量配 Bool 标量→Bool，其余按 `promote()`（整数张量配浮点标量→F32，F64→F64）；整数结果遇负整数标量指数抛 `ytl::Error`（op=`pow`，含上下文，对齐 PyTorch “Integers to negative integer powers are not allowed”）；Bool/Bool 张量形式不支持。
- **整数标量指数范围校验（BUG-007）**：整数结果 dtype 为 `I32` 时，整数标量转换前必须位于 `int32` 范围，越界（如 `1<<31`、`1<<40`）抛 `ytl::Error`（op=`pow`，含 shape/dtype/device 上下文，对齐 PyTorch “value cannot be converted to type int without overflow”）；`INT32_MAX` 合法并按位宽回绕（如 I32 `[2,3]` 的 `INT32_MAX` 次幂为 `[0,-1431655765]`）；`INT32_MIN` 属负指数错误优先；`I64` 标量自身在范围内不触发该错误。
- 支持 0 维、空张量、非连续输入、Bool/整数/浮点边界与特殊值（NaN/±Inf）。

## 6. AR-OP-03 激活前向（`include/ytl/ops/activations.hpp`）

- `namespace ytl::ops`：`relu/sigmoid/tanh`（GELU 留 I3）；输出新建连续 Tensor。
- `relu`：支持整数与浮点，输出 dtype 同输入；Bool 抛 `DTypeError`；NaN 保持 NaN，负数归零，正数/零不变（PyTorch 语义）。
- `sigmoid`/`tanh`：F32/F64 保持 dtype，Bool/整数按 PyTorch 输出 F32；签名/分段实现保证 ±1e38/±100 等极值稳定不溢出，NaN 传播；误差门槛 F32 atol=1e-5/rtol=1e-4、F64 atol=1e-12/rtol=1e-12。
- 支持 0 维、空张量、非连续输入；错误含 op/shape/dtype/device。

## 7. AR-OP-05 matmul 前向（`include/ytl/ops/matmul.hpp`）

- `namespace ytl::ops::matmul`：两侧 dtype 必须相同（否则 `DTypeError`），Bool 不支持（`DTypeError`），非 CPU `DeviceError`；0 维输入抛 `ShapeError`。
- 覆盖 1D×1D（0 维点积）、1D×2D、2D×1D、2D×2D、ND×ND 批量广播（batch 维右对齐广播）、ND×1D、1D×ND；内维/batch 不匹配抛 `ShapeError`。
- 朴素三重循环（k 升序、单线程、确定性）；非连续输入先 `contiguous()`；输出连续；空内维（K=0）返回全 0 结果（含 0 维点积 0）；空外维返回对应空 shape；整数累加按位宽回绕无 UB；浮点累加顺序确定。
- 实现保留 AR-PERF-01 I1 基线所需朴素行为（I4 再优化）。

## 8. AR-OP-06 归约与 argmax（`include/ytl/ops/reduce.hpp`）

- `namespace ytl::ops`：`sum/mean/max/min/argmax`，支持全维、单 dim、多 dims（`Shape`）、`keepdim`、负维度；0 维张量 `dim=0/-1` 合法且结果保持 0 维；越界/重复 dim 抛 `IndexError`；`dims` 为空按 PyTorch 等价全维（`keepdim=true` 输出各维为 1）。
- 输出 dtype 规则（PyTorch 2.16.0+cpu 实测）：`sum` 对 Bool/I32/I64 输出 I64，F32/F64 保持；`mean` 仅接受 F32/F64（整数/Bool 抛 `DTypeError`）；`max/min` 输出同输入 dtype（含 Bool）；`argmax` 输出 I64，Bool 输入抛 `DTypeError`。
- 空维度边界：`sum` 空轴返回 0；`mean` 空轴/全空返回 NaN；`max/min/argmax` 全维空张量抛 `ShapeError`，指定归约轴 size=0 **始终**抛 `IndexError`（BUG-006：先检查被归约轴 size==0，即使输出 `numel==0`，如 `(0,0).max/min/argmax(dim=0/1, keepdim=true/false)`）；若归约轴非零但输出含 0 维则返回空结果（如 `(2,0).max(dim=0)` -> shape `{0}`）。
- `max/min` 输出值 Tensor（不返回 PyTorch 的 `(values, indices)` 元组；索引由独立 `argmax` 提供）；并列值数值不变，`argmax` 取第一个最大值（逻辑行主序扁平索引 / 指定 dim 坐标）；输出连续；非连续输入按逻辑索引归约；NaN 按 PyTorch 实测传播（首个 NaN 成为 max/min 结果与 argmax 位置）。
- `argmax` 仅提供全维与单 dim 重载（PyTorch 不支持多 dim argmax）；多 dim 归约仅 `sum/mean/max/min` 提供。`max/min` 多 dim 使用与 PyTorch `amax/amin` 一致的数值语义对拍。

## 9. 阶段 2–4 Oracle 与测试

- `tools/oracle/gen_unary_fixtures.py` -> `tests/ops/fixtures/unary_oracle_v1.txt`（`# backend=torch`，`torch 2.16.0+cpu`，seed `20261227`，142 cases）：一元/激活 dtype 矩阵、特殊值 NaN/±Inf/±1e38/±100/负数、0 维、空张量、所有一元/激活算子的 transpose/slice 非连续输入（含 neg/abs/relu）、pow 张量广播/负指数/非连续与右侧标量指数各类 dtype 组合（SDD 无标量底数重载）。
- `tools/oracle/gen_matmul_reduce_fixtures.py` -> `tests/ops/fixtures/matmul_reduce_oracle_v1.txt`（`# backend=torch`，182 cases）：matmul 1D/2D/批量广播/ND×1D/1D×ND/非连续/奇数尺寸/空内维与空外维；reduce 全维/单 dim/多 dims/keepdim/负维度/空轴/0 维/非连续/argmax 并列与 NaN、`max/min` 用 `amax/amin` 数值对拍。
- C++ 测试：`tests/ops/test_unary_oracle.cpp`、`tests/ops/test_matmul_reduce_oracle.cpp` 强制校验 `# backend=torch`，并按 op/dtype/variant 断言夹具类别覆盖（每个一元/激活 op 的 F32/F64/I32/I64 及 Bool 规则、非连续、特殊值；matmul 多形态与 dtype；各归约 op 的 dtype/keepdim/多 dims）；`test_unary_activations.cpp`、`test_matmul_reduce.cpp` 覆盖错误上下文（op/shape/dtype/device）、dtype 规则、空/0 维/非连续、并列/NaN、空张量错误、整数溢出回绕（I64 INT64_MIN abs/neg、I32/I64 matmul、sum I64 溢出）。
- 独立 venv 重生成与入库夹具逐字节一致；无 torch 环境两个生成脚本均退出码 2；CI 不安装/不导入 PyTorch。
- AR-PERF-01 I1 基线：`bench/matmul_bench.cpp`（target `yatle_bench_matmul`）测 1024³ F32 matmul；`docs/benchmarks/I1-matmul-baseline.md` 与原始 JSON `docs/benchmarks/raw/I1-matmul-baseline.json` 记录环境/命令/数据/波动。

- 口径说明：matmul 基线每次迭代包含 `ytl::ops::matmul` 输出 Tensor 的新分配（1024×1024 F32 输出 4 MiB）与 `ClobberMemory`，用于 I4 `AR-PERF-02` 对比同一 naive 实现基线。
