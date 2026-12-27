# I1 交付记录（分阶段登记，待最终验收）

- 迭代：I1（`WO-I1` v1.1；`SDD-yatle-v1.0-I1-ops-io.md` v1.1）
- 当前阶段：阶段 1 已验收（AR-OP-01、OBS-I1-04/05、AR-INF-07，PR #9）；阶段 2–4 OP 全量待复验（AR-OP-02、AR-OP-03[I1 段]、AR-OP-05、AR-OP-06、AR-PERF-01[I1 段]）
- 分支/提交：阶段 1 已合并 `main`（PR #9 `a12e245`）；阶段 2–4 分支 `dev/i1-ops-unary-activations`，基于 `main` ffe7e4b；实现提交 `c98c5e6`（PR #10 首版）+ `ca9f6fb`（BUG-005/006/007 与审计项修复；文档同步提交见 PR head）
- 状态：**阶段 2–4 待 SE 复验**（BUG-005/006/007 已修复；不申请 I1 整体验收，AR-IO-01/02/03 等尚未交付）

## 1. 阶段 1 交付范围与证据

| AR / 遗留 | 状态 | 实现摘要 | 证据 |
|---|---|---|---|
| AR-OP-01 | 待 SE 复审（BUG-002/003/004 已修复） | `include/ytl/ops/elementwise.hpp`、`src/ops/elementwise.cpp`、`src/internal/ops_utils.hpp`、`include/ytl/ops.hpp`：add/sub/mul/div 张量广播与 `Scalar`/算术标量左右重载；右对齐广播、dtype 提升/整除规则、非连续输入、0 维、空张量、连续输出、错误上下文 | `tests/ops/test_elementwise.cpp`；`tests/ops/test_elementwise_oracle.cpp` 强制校验 `# backend=torch` 及夹具类别计数（0 维结果/输入、narrow/expand/permute/unsqueeze、rhs 高 rank、非连续+混合 dtype 广播、左侧 add/mul、NaN/Inf/0÷0）；`tests/ops/fixtures/op_oracle_v1.txt`（263 cases，真实 0 维 `result_shape=` 空行，`torch 2.16.0+cpu`，seed `20261227`）；`tools/oracle/gen_op_fixtures.py`（`make_tensor` 对所有 shape 含 `()` 统一 reshape） |
| OBS-I1-04 | 已修复 | `resolve_shape`/`compute_numel` 在形状含 0 维时先判零元素，跳过无关极端非零维乘积溢出检查；`zeros({0,1}).view/reshape({INT64_MAX,INT64_MAX,0})` 可用，含 `-1` 歧义仍抛 `ShapeError` | 单测 `Views.ResolveShapeEmptyExtremeExtents`（`tests/ops/test_elementwise.cpp`） |
| OBS-I1-05 | 已修复 | `README.md` 当前进度更新为 Tensor 复验通过、阶段 1 AR-OP-01/OBS 状态与 ops oracle 说明 | `README.md`、`docs/notes/i1-ops-semantics.md` |
| AR-INF-07（I1 段） | 待 SE 复核关闭 | 按 `docs/notes/adding-an-op-checklist.md` 逐项复核见 §3 | 本交付说明 §3 |

## 2. 验证结果

- 四预设构建与测试：`dev-debug`、`dev-release`、`ci`、`asan` 均 **85/85 通过**（ASan+UBSan 开启泄漏/UB 终止）；命令：
  `cmake --build --preset <preset> && ctest --preset <preset> --output-on-failure`。
- Oracle：独立仓库外 venv（`torch 2.16.0+cpu`，Python 3.14.10）运行 `python tools/oracle/gen_op_fixtures.py` 生成 `tests/ops/fixtures/op_oracle_v1.txt`（263 cases，`# backend=torch`，含真实 0 维输入/结果、narrow/expand/permute/unsqueeze、rhs 高 rank 广播、非连续+混合 dtype 广播、左右标量重载、NaN/±Inf/0÷0 与整数 true division 除零）；重生成与入库夹具逐字节一致；C++ 测试只读文本夹具，CI 不安装/不导入 PyTorch；无 torch 环境脚本退出码 2 拒绝生成。
- 偏差/边界：记录于 `docs/notes/i1-ops-semantics.md`（wrapped-scalar 规则、Bool 减法不支持、整数 true division 输出 F32 且除零按 IEEE 返回 ±Inf/NaN 不抛异常、整数回绕、标量 Bool 参与 sub 不支持、0/0→NaN，均对齐 PyTorch 2.16.0+cpu 实测）。
- 探针与基准冒烟：`yatle_probe` 退出码 0，`yatle_bench_smoke` 退出码 0（阶段 1 未改基准实现）。

## 3. AR-INF-07 接入清单复核（`docs/notes/adding-an-op-checklist.md`）

### 3.1 需求与设计
- [x] 关联需求：AR-OP-01（父 SR-OP-01，迭代 I1，RDS/SDD §3.1/§3.2）；OBS-I1-04/05 同批修复。
- [x] 设计确认：输入/输出 shape、dtype、device、广播、标量重载、0 维/空/非连续语义按 SDD-yatle-v1.0-I1-ops-io.md 实现（阶段 1 为 v1.0，后由 Q-I1-01 澄清为 v1.1）。
- [x] 与 PyTorch 语义对照：263 个 `backend=torch` oracle 用例覆盖 dtype 矩阵、随机广播、非连续、0 维、空、标量左右与回绕；差异/规则记录于 `docs/notes/i1-ops-semantics.md`。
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


## 6. 阶段 1 BUG-002/003/004 修复记录（2026-12-27 复审提交）

- 修复 BUG-002（oracle 0 维证据）：`tools/oracle/gen_op_fixtures.py` 的 `make_tensor` 对所有 shape（含空 tuple `()`）统一 `reshape(tuple(shape))`；重生成夹具（263 cases，`# backend=torch`），新增真实 0 维结果（4 个 `result_shape=` 为空行）与 0 维×1D 广播用例；`test_elementwise_oracle.cpp` 增加 `FixtureCoverageAndProvenance` 断言（0 维结果/输入、narrow/expand/permute/unsqueeze、rhs 高 rank、非连续+混合 dtype 广播、左侧 add/mul、NaN/Inf、整数除零）。
- 修复 BUG-003（覆盖缺口）：新增 `narrow`/`expand`/`permute`/`unsqueeze` 视图、rhs rank>lhs、非连续+混合 dtype 广播、全部 op 左侧标量（含 add/mul）、NaN/±Inf/0÷0、浮点/整数 true division 除零等 PyTorch oracle；补 `0/0→NaN`、整数 true division 除零与 0 维广播单测。
- 修复 BUG-004（文档说明）：`docs/notes/i1-ops-semantics.md` §2/§3/§4 明确整数/整数 true division 先转浮点并按 IEEE 返回 F32 的 ±Inf/NaN（0/0→NaN），不抛异常、无整数除法 UB；同步覆盖声明与夹具 case 数。
- 验证：`dev-debug`/`dev-release`/`ci`/`asan` 四预设 **86/86 通过**（含新增 `FixtureCoverageAndProvenance` 用例）；probe/bench smoke 退出码 0；夹具重生成逐字节一致；无 torch 脚本退出码 2。
- commit/CI：提交哈希与 CI run 链接由本分支 PR 检查记录承载（四预设 86/86、probe/bench smoke 退出 0、oracle 重生成逐字节一致）。

## 阶段 2–4：I1 OP 全量交付记录（AR-OP-02/03[I1]/05/06 + AR-PERF-01 I1 基线，2026-12-28）

- 分支/提交：`dev/i1-ops-unary-activations`（基于 `main` ffe7e4b；实现与文档统一在本阶段 PR，待 SE 验收、所有者决定合并）
- 状态：**待 SE 验收**；Q-I1-01 命名空间按 SDD v1.1 执行（新增 ops 统一 `ytl::ops`，`ytl::add/sub/mul/div` 保留并导出 `ytl::ops` using 别名）。

| AR | 状态 | 实现摘要 | 证据 |
|---|---|---|---|
| AR-OP-02 | 待 SE 验收 | `include/ytl/ops/unary.hpp`、`src/ops/unary.cpp`：`ytl::ops::neg/pow/exp/log/sqrt/abs`；neg/abs Bool 拒绝、整数回绕；exp/log/sqrt 整数/Bool→F32；pow 张量广播/标量 wrapped-scalar/负指数规则 | `tests/ops/test_unary_activations.cpp`、`tests/ops/test_unary_oracle.cpp`；`tests/ops/fixtures/unary_oracle_v1.txt`（142 cases，`# backend=torch`，覆盖 dtype/特殊值 NaN±Inf±1e38/0 维/全 op 非连续/pow 标量指数与广播） |
| AR-OP-03（I1 段） | 待 SE 验收 | `include/ytl/ops/activations.hpp`、`src/ops/activations.cpp`：`ytl::ops::relu/sigmoid/tanh`；relu 整数/浮点/NaN、Bool 拒绝；sigmoid 分段稳定、tanh 极值稳定；整数/Bool→F32 | 同上 oracle/单测（含 ±1e38/±100/NaN/Inf、0 维、空、非连续；GELU 留 I3） |
| AR-OP-05 | 待 SE 验收 | `include/ytl/ops/matmul.hpp`、`src/ops/matmul.cpp`：`ytl::ops::matmul` 1D/2D/ND 批量广播/混合维度、naive 三重循环、非连续先连续化、空内维返回 0、shape/dtype/device/0 维错误 | `tests/ops/test_matmul_reduce.cpp`、`tests/ops/test_matmul_reduce_oracle.cpp`；`matmul_reduce_oracle_v1.txt`（182 cases 含 matmul 多形态/非连续/奇数/空/整数）；`docs/benchmarks/I1-matmul-baseline.md` + raw JSON |
| AR-OP-06 | 待 SE 验收 | `include/ytl/ops/reduce.hpp`、`src/ops/reduce.cpp`：`ytl::ops::sum/mean/max/min/argmax` 全维/单 dim/多 dims/keepdim/负 dim；输出 dtype 规则；空轴/空张量/0 维/NaN/并列 argmax 语义；argmax 仅全维与单 dim（对齐 PyTorch 不支持多 dim argmax） | 同上 oracle/单测（含 NaN、空轴、keepdim、多 dims、并列 argmax、0 维、非连续、transpose） |
| AR-PERF-01（I1 段） | 待 SE 验收 | `bench/matmul_bench.cpp`（target `yatle_bench_matmul`）1024³ F32 Release 单线程基线 | `docs/benchmarks/I1-matmul-baseline.md`、`docs/benchmarks/raw/I1-matmul-baseline.json`：3 次重复中位 3391.92 ms（均值 3355.63、range 3280.33–3394.63、cv≈1.94%，≈0.63 GFLOP/s） |

- 验证：四个预设 `dev-debug`/`dev-release`/`ci`/`asan` 均 **99/99 通过**；`yatle_probe`、`yatle_bench_smoke` 退出码 0；`yatle_bench_matmul` 正常产出基线 JSON；oracle 夹具（142 + 182 cases）独立 venv 重生成逐字节一致；无 torch 环境新生成脚本均退出码 2；CI 不安装/不导入 PyTorch。CI run `52137884320`（push）与 `52137891685`（PR sync）两个 job 均 completed/success。
- 文档与语义：`docs/notes/i1-ops-semantics.md` 补充 §5–§9（一元/激活/matmul/归约/命名空间与 oracle 基线说明）；`docs/notes/clarifications.md`、`docs/design/SDD-yatle-v1.0-I1-ops-io.md` v1.1 随本阶段统一归档；README 进度/命令/目录已同步。
- 未包含（不属于 I1 OP）：AR-OP-03 的 GELU（I3）、AR-OP-04/07（I2）、AR-OP-08/11（I3）、AR-OP-09/10（I5）、AR-OP-12（I6）；AR-IO-01/02/03 收口与 I1 整体验收待后续阶段。

- BUG-005 修复（0 维重复 dims）：`resolve_reduce_dims` 在 `ndim==0` 时把 `0` 与 `-1` 视为同一维度并跟踪已见标记，重复 `Shape{0,-1}`/`Shape{0,0}` 抛 `IndexError`（sum/mean/max/min 共用）；已补 0 维重复 dims 单测。
- BUG-006 修复（空归约轴）：`max/min/argmax` 在输出 `numel==0` 提前返回前检查被归约轴 size==0，`(0,0)` 的 dim=0/1/keepdim=true/false 均抛 `IndexError`；保留 `(2,0).max(dim=0)` 返回空 shape `{0}`；补单测与 `(2,0)` 回归。
- BUG-007 修复（pow 标量指数溢出）：整数张量（I32）配整数标量在转换前检查 int32 范围，`1<<31`/`1<<40` 抛含上下文的 `ytl::Error`，`INT32_MAX` 合法并回绕（`[2,3]^INT32_MAX = [0,-1431655765]`），负指数错误优先；补单测并写入 `i1-ops-semantics.md`。
- 非阻塞审计项同批修复：`test_unary_activations.cpp`/`test_matmul_reduce.cpp` 增加 op/shape/dtype/device 上下文断言；`gen_unary_fixtures.py` 为 neg/abs/relu 补齐 transpose/slice 非连续用例（夹具 142 cases）；oracle 覆盖断言按 op/dtype/variant 加强；补 I64 abs/neg INT64_MIN、I32/I64 matmul、sum I64 溢出回绕回归；基线报告注明计时含输出分配。

### 阶段 2–4 接入清单复核（`docs/notes/adding-an-op-checklist.md`）
- [x] 需求与设计：AR-OP-02/03[I1]/05/06 父 SR 明确，按 SDD v1.1 §3.3–§3.6/§3.10 实现；PyTorch 2.16.0+cpu 离线 oracle 对照，偏差写入 `docs/notes/i1-ops-semantics.md`；未改 RDS 范围/验收准则。
- [x] 接口与实现：公共头 `include/ytl/ops/{unary,activations,matmul,reduce}.hpp` 聚合至 `ytl/ops.hpp`/`ytl.h`；新增函数位于 `ytl::ops`（Q-I1-01），依赖 core→tensor→ops，无循环/反向；输入校验错误含 op/shape/dtype/device；非连续/0 维/空张量安全；输出新连续 Tensor；实验开关全关可构建。
- [x] 测试与验收证据：手写边界/错误上下文/整数回绕单测；PyTorch oracle（`# backend=torch`，来源头强校验，142 + 182 cases，按 op/dtype/variant 覆盖断言）；ASan+UBSan 通过；四预设 99/99；matmul 基线报告/raw JSON；无 torch 脚本退出码 2；重生成逐字节一致。
- [x] 文档与收口：接入清单在本节/PR 勾选；API/语义/已知限制/基线口径写入 `i1-ops-semantics.md`、README、`docs/benchmarks/I1-matmul-baseline.md`；RTM/基线字段由 SE 更新；交付说明记录验证命令与关键取舍。
