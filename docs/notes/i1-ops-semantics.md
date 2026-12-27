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
- **除法**：true division；提升结果若为整数或 Bool，则输出 `F32`；`F64` 输出保持 `F64`，其余浮点保持 `F32`。浮点除零按 IEEE 产生 ±Inf/NaN；整数输入先转为输出浮点再除，不以整数除法产生 UB。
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

## 4. Oracle 与测试

- 生成脚本：`tools/oracle/gen_op_fixtures.py`；独立仓库外 venv（`torch 2.16.0+cpu`）运行，固定 seed `20261227`；输出 `tests/ops/fixtures/op_oracle_v1.txt`，包含 `# backend=torch` 与 `# torch_version=2.16.0+cpu` 头，共 196 个 case（25 对 dtype 矩阵 × 四种 op 去除 Bool 减法、随机广播、转置/slice/narrow 非连续输入、0 维、空张量广播、标量与左右重载、I32 大整数回绕）。
- C++ 消费测试：`tests/ops/test_elementwise_oracle.cpp` 强制校验 `# backend=torch` 来源头（缺失/其他来源直接失败）；容差复用 `tests/tensor/tolerance.hpp`（F32 atol=1e-5/rtol=1e-4；F64 1e-12/1e-12；整数/Bool 精确）。
- 手写单测：`tests/ops/test_elementwise.cpp` 覆盖广播/非连续/0 维/空张量、dtype 提升、Bool 语义、标量左右与回绕、错误上下文、OBS-I1-04 极端形状 view/reshape。
- CI 不安装 PyTorch；无 torch 环境运行 `gen_op_fixtures.py` 会以退出码 2 拒绝生成。
