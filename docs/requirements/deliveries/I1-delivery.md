# I1 交付记录（分阶段登记，待最终验收）

- 迭代：I1（`WO-I1` v1.1；`SDD-yatle-v1.0-I1-ops-io.md` v1.0）
- 当前阶段：阶段 1（AR-OP-01 + OBS-I1-04/05 修复 + AR-INF-07 接入清单复核）
- 分支/提交：`dev/i1-ops-elementwise` 实现提交 `5c5d8a1`；已由项目所有者合并至 `main`（PR #6 merge `e91d9ae`，2026-12-27）
- 状态：**阶段 1 SE 验收不通过（BUG-002/003/004，回退“开发”）**（见 `docs/requirements/reviews/AR-I1-ops-stage1.md`）；OBS-I1-04/05 已关闭；本阶段不申请 I1 整体验收（其余 AR-OP-02/03[relu,sigmoid,tanh]/05/06、AR-IO-01/02/03、AR-PERF-01 尚未交付）

## 1. 阶段 1 交付范围与证据

| AR / 遗留 | 状态 | 实现摘要 | 证据 |
|---|---|---|---|
| AR-OP-01 | 不通过（回退“开发”；BUG-002/003/004） | `include/ytl/ops/elementwise.hpp`、`src/ops/elementwise.cpp`、`src/internal/ops_utils.hpp`、`include/ytl/ops.hpp`：add/sub/mul/div 张量广播与 `Scalar`/算术标量左右重载；右对齐广播、dtype 提升/整除规则、非连续输入、0 维、空张量、连续输出、错误上下文 | `tests/ops/test_elementwise.cpp`；`tests/ops/test_elementwise_oracle.cpp` 强制校验 `# backend=torch`；`tests/ops/fixtures/op_oracle_v1.txt`（196 cases，`torch 2.16.0+cpu`，seed `20261227`）；`tools/oracle/gen_op_fixtures.py`；SE 复跑四预设 85/85、独立 venv 重生成逐字节一致；**但 oracle 缺真实 0 维用例（4 个 zero_dim case 实为 shape [1]）、若干覆盖声明不符，见 `reviews/AR-I1-ops-stage1.md` §3** |
| OBS-I1-04 | 关闭 | `resolve_shape`/`compute_numel` 在形状含 0 维时先判零元素，跳过无关极端非零维乘积溢出检查；`zeros({0,1}).view/reshape({INT64_MAX,INT64_MAX,0})` 可用，含 `-1` 歧义仍抛 `ShapeError` | 单测 `Views.ResolveShapeEmptyExtremeExtents`（`tests/ops/test_elementwise.cpp`）；SE 复现通过（见 §5） |
| OBS-I1-05 | 关闭 | `README.md` 当前进度更新为 Tensor 复验通过、阶段 1 AR-OP-01/OBS 状态与 ops oracle 说明 | `README.md`、`docs/notes/i1-ops-semantics.md` |
| AR-INF-07（I1 段） | 暂不关闭（保持“开发”） | 按 `docs/notes/adding-an-op-checklist.md` 逐项复核见 §3 | 本交付说明 §3；SE 复核见 `reviews/AR-I1-ops-stage1.md`（待 AR-OP-01 修复复审后复核关闭） |

## 2. 验证结果

- 四预设构建与测试：`dev-debug`、`dev-release`、`ci`、`asan` 均 **85/85 通过**（ASan+UBSan 开启泄漏/UB 终止）；命令：
  `cmake --build --preset <preset> && ctest --preset <preset> --output-on-failure`。
- Oracle：独立仓库外 venv（`torch 2.16.0+cpu`，Python 3.14.10）运行 `python tools/oracle/gen_op_fixtures.py` 生成 `tests/ops/fixtures/op_oracle_v1.txt`（196 cases，`# backend=torch`）；C++ 测试只读文本夹具，CI 不安装/不导入 PyTorch；无 torch 环境脚本退出码 2 拒绝生成。
- 偏差/边界：记录于 `docs/notes/i1-ops-semantics.md`（wrapped-scalar 规则、Bool 减法不支持、整数 true division 输出 F32、整数回绕、标量 Bool 参与 sub 不支持，均对齐 PyTorch 2.16.0+cpu 实测）。
- 探针与基准冒烟：`yatle_probe` 退出码 0，`yatle_bench_smoke` 退出码 0（阶段 1 未改基准实现）。

## 3. AR-INF-07 接入清单复核（`docs/notes/adding-an-op-checklist.md`）

### 3.1 需求与设计
- [x] 关联需求：AR-OP-01（父 SR-OP-01，迭代 I1，RDS/SDD §3.1/§3.2）；OBS-I1-04/05 同批修复。
- [x] 设计确认：输入/输出 shape、dtype、device、广播、标量重载、0 维/空/非连续语义按 `SDD-yatle-v1.0-I1-ops-io.md` v1.0 实现。
- [x] 与 PyTorch 语义对照：196 个 `backend=torch` oracle 用例覆盖 dtype 矩阵、随机广播、非连续、0 维、空、标量左右与回绕；差异/规则记录于 `docs/notes/i1-ops-semantics.md`。
- [x] 未改变基线范围/验收准则/夹具期望值；未修改 RDS/RTM/SDD。

### 3.2 接口与实现
- [x] 公共头位于 `include/ytl/ops/elementwise.hpp` 并由 `include/ytl/ops.hpp`/`ytl.h` 聚合；实现位于 `src/ops/elementwise.cpp`；依赖方向 core→tensor→ops，无循环/反向依赖。
- [x] 输入校验：非法 dtype 抛 `DTypeError`、非 CPU 抛 `DeviceError`、不可广播抛 `ShapeError`；错误消息含 op/shape/dtype/device 上下文（单测断言）。
- [x] kernel：支持非连续/0 维/空张量，不访问空张量数据，不读取未初始化内存；整数回绕无 UB；输入不被修改。
- [x] 输出经 `internal::make_owned_impl` 分配新连续 Tensor，不绕过统一 RNG（本算子不含随机逻辑）。
- [x] I1 无 autograd/反向（I2 起）；不提供 in-place 接口。

### 3.3 测试与验收证据
- [x] 单测：正常路径、广播、错误用例、非连续、0 维、空张量、标量左右重载、OBS-I1-04 极端 shape。
- [x] Oracle 对拍：固定 seed/夹具入库、`# backend=torch` 来源头强校验、容差复用集中配置 `tests/tensor/tolerance.hpp`（F32 1e-5/1e-4，F64 1e-12/1e-12，整数/Bool 精确）；未修改期望值门槛。
- [x] Gradcheck：I1 前向算子不涉及可微，不适用（I2 起）。
- [x] Sanitizer：ASan+UBSan 85/85 通过。
- [x] 性能记录：本阶段算子为 naive 逐元素实现，未引入基准门槛；matmul 基线属阶段 3（AR-PERF-01），不适用本算子。
- [x] 回归：四预设 `ctest` 全量通过（85/85）；CI 结果待本分支 PR 触发后补充。

### 3.4 文档与收口
- [x] 接入清单在本交付说明/PR 中逐项勾选；新增公共 API、语义、已知边界与偏差已写入 `docs/notes/i1-ops-semantics.md` 与 README。
- [x] 证据路径与提交哈希见本文件与 PR；RTM/基线字段由 SE 维护，本阶段未改。
- [x] 交付说明列明验证命令、夹具/测试证据与关键设计取舍（本文件 §1～§3）。

## 4. 后续阶段
- 阶段 2：AR-OP-02/03（neg/pow/exp/log/sqrt/abs、relu/sigmoid/tanh）前向与 oracle；
- 阶段 3：AR-OP-05 matmul 前向 + AR-PERF-01 1024³ F32 基线；
- 阶段 4：AR-OP-06 归约/argmax；
- 阶段 5：AR-IO-01/02/03 safetensors 双向互操作与 ops oracle 流水线收口；
- 最终提交 I1 整体验收申请（本文件持续更新）。

## 5. SE 阶段 1 验收复核记录（2026-12-27）

- 验收报告：`docs/requirements/reviews/AR-I1-ops-stage1.md`（结论：**阶段 1 不通过，BUG-002，回退“开发”**）。
- 合并记录：PR #6 由项目所有者合并至 `main`（实现 commit `5c5d8a1`，merge `e91d9ae`）；交付代码保留，验收状态按 BUG-002 回退。
- SE 独立复跑：干净副本 `git archive 5c5d8a1` 四个预设（`dev-debug`/`dev-release`/`ci`/`asan`）均 **85/85 通过**；`yatle_probe`、`yatle_bench_smoke` 退出码 0；编译参数含 `-std=c++26 -Wall -Wextra -Wpedantic -Werror`、无 `-ffast-math`、公共头/依赖方向检查通过。
- CI：PR #6 run `52132772282` 与分支 push run `52132766585` 的两个 job（Linux GCC16 Debug/Release + probe；Linux GCC16 ASan+UBSan）均 completed/success；工作流未安装/依赖 PyTorch。链接：<https://github.com/luoliawow/yatle/actions/runs/52132772282>、<https://github.com/luoliawow/yatle/actions/runs/52132766585>（SE 核对运行页/API，未下载 artifact 逐字节核验）。
- Oracle 复核发现（BUG-002，严重）：`tests/ops/fixtures/op_oracle_v1.txt` 文件头 `# backend=torch`、`torch_version=2.16.0+cpu`、196 cases，独立 venv 重生成逐字节一致，来源头强校验有效；**但 4 个 `*_zero_dim` case 的 `lhs_shape`/`rhs_shape`/`result_shape` 均为 `1`（实为一维张量），夹具中无 `result_shape=` 为空的行**——`gen_op_fixtures.py` 的 `make_tensor()` 在 `shape=[]` 时跳过 `reshape`。因此 RDS 要求的 0 维 PyTorch oracle 实际缺失，notes/交付说明的覆盖声明不实。另缺 `narrow`/`expand`/`permute`/`unsqueeze`、rhs 高 rank 广播、非连续+广播、左侧 add/mul、NaN/Inf/0÷0 等用例（BUG-003），以及整数 true division 除零行为说明（BUG-004）。
- 关闭项：OBS-I1-04、OBS-I1-05 关闭（修复与 SE 定点复现通过）；AR-OP-01 不通过（回退开发；BUG-002/003/004）；AR-INF-07 暂不关闭（保持开发，待 AR-OP-01 修复复审后复核）；SR-SYS-05、IR-09 保持开发。
- 修复要求（Dev，立即）：`make_tensor` 对所有 shape 都 `reshape(tuple(shape))`（含空 tuple）；重新生成 `backend=torch` 夹具并增加真实 0 维/非连续/广播/标量/特殊值覆盖；C++ oracle 测试增加夹具类别/来源断言；补左侧 add/mul 与 NaN/±Inf/0÷0 测试；更新 notes/交付说明覆盖与除零说明、commit/CI 记录；重跑四预设与 CI 后提交复审。
- 非阻塞遗留：OBS-I1-06（本文件 §3.3 文字与索引同步）；SUGG-02（测试归属/生成脚本冗余行/索引整理）。
- 下一阶段：WO-I1 阶段 2（AR-OP-02 一元数学运算、AR-OP-03 relu/sigmoid/tanh）可在修复同期按分支+PR 推进；阶段 1 关闭以 BUG-002 修复复审通过为准。
