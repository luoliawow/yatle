# I1 OP 全量验收与复验报告（AR-OP-02/03[I1]/05/06 + AR-PERF-01[I1 段]）

- 验收对象（commit/tag、交付说明）：PR #10（`dev/i1-ops-unary-activations` → `main`，基于 `main` `ffe7e4b`）当前 head `31c451650c91da0bfb65d8a1ebfa8c2bd65f5603`（文档同步提交）；实现提交 `c98c5e6`（I1 OP 全量实现）与 `ca9f6fb`（BUG-005/006/007 与审计项修复）；交付说明 `docs/requirements/deliveries/I1-delivery.md`（阶段 2–4 记录与接入清单）
- 验收日期 / 验收人（SE）：2026-12-28 / Yatle SE（含 SE 侧只读审计复核）
- 验收依据：RDS v1.0 基线（所有者确认见 `reviews/BR-002.md`）、`SDD-yatle-v1.0-I1-ops-io.md` v1.1（Q-I1-01，`docs/notes/clarifications.md`）、`WO-I1.md` v1.1、`docs/notes/adding-an-op-checklist.md`、`docs/architecture.md`
- 验收范围：AR-OP-02（`ytl::ops::neg/pow/exp/log/sqrt/abs`）、AR-OP-03 的 I1 段（`relu/sigmoid/tanh`，GELU 留 I3）、AR-OP-05（`ytl::ops::matmul`）、AR-OP-06（`sum/mean/max/min/argmax`）、AR-PERF-01 的 I1 段（matmul 基线）；不包含 I1 其余 AR（AR-IO-01/02/03 等）与 I1 整体验收

## 0. 结论摘要

- **阶段 2–4 验收：通过**。
  - AR-OP-02：**通过**；AR-OP-05：**通过**；AR-OP-06：**通过**（BUG-005/006 修复后）。
  - AR-OP-03（I1 段 relu/sigmoid/tanh）：**I1 段通过**（跨迭代 AR，GELU 留 I3，RTM 保持“开发”至最后一段交付验收）。
  - AR-PERF-01（I1 段 1024³ F32 matmul 基线）：**I1 段通过**（跨迭代 AR，I3 训练基线/I4 定稿留后续，RTM 保持“开发”）。
  - BUG-005（0 维重复 dims）、BUG-006（空归约轴提前返回）、BUG-007（pow 整数标量范围溢出）均 **关闭**。
- 合并状态：PR #10 open、`mergeable=true`、未合并；SE 未自行合并，等待项目所有者处理。若合并前再改动代码需重新复验。

## 1. 首轮检视与修复

- 首版 `21e8bd3`（基于 `a12e245`）检视发现：
  - **BUG-005（一般）**：0 维张量 `Shape` 多 dims 重复（`{0,-1}`/`{0,0}`）未抛 `IndexError`；PyTorch 对 `dim=(0,-1)` 在 0 维张量抛重复维度错误。
  - **BUG-006（Major）**：`max/min/argmax` 在输出 `numel==0` 时提前返回、未检查被归约轴 `size==0`；`zeros({0,0})` 的 dim=0/1/keepdim 返回空而非 `IndexError`；须保留 `(2,0).max(dim=0) -> shape {0}` 的 PyTorch 行为。
  - **BUG-007（Major）**：`pow(I32 张量, 整数标量)` 未在窄化前校验 int32 范围；`1<<40`/`1<<31` 被回绕执行而非 overflow 错误；`INT32_MAX` 应合法并回绕。
  - 其他审计项：matmul/reduce/activation 错误上下文断言缺失；`gen_unary_fixtures.py` 对 neg/abs/relu 跳过非连续用例；oracle 覆盖断言偏弱；缺整数溢出回绕回归；交付说明头部/SDD 版本/commit 哈希/checklist 与基线报告 commit/计时口径待同步；另需 rebase 到 `main` `ffe7e4b`（保留 PR #7/#8/#9）。
- 修复提交 `ca9f6fb` + 文档 `31c4516` 逐项处理上述问题；本报告为复验结论。

## 2. 独立复跑与证据核对（head `31c4516`）

- 干净副本：`/tmp/se-pr10c` 由 `git archive 31c4516` 生成：
  - `dev-debug`/`dev-release`/`ci`/`asan` 四预设 `ctest`：均 **99/99 通过**（含 BUG-005/006/007 与审计项新增测试）；构建零 warning/error；`yatle_probe`、`yatle_bench_smoke` 退出码 0。
  - 编译命令抽查：`-std=c++26 -Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`；无 `using namespace std;`。
  - 依赖边界：`include/ytl` 公共头无内部头引用；`src/ops/*` 仅依赖 core/tensor/internal；无反向/循环依赖；`include/ytl/ytl.h` 聚合 `ops.hpp`；`ytl::ops::add/sub/mul/div` using 别名有效（`elementwise.hpp`）。
- Oracle 证据：
  - `tests/ops/fixtures/unary_oracle_v1.txt`：`# backend=torch`、`torch_version=2.16.0+cpu`、**142 cases**；`matmul_reduce_oracle_v1.txt`：同头、**182 cases**。
  - 在干净副本用独立 venv `/tmp/opencode/oracle-venv/bin/python` 运行 `gen_unary_fixtures.py` 与 `gen_matmul_reduce_fixtures.py`：退出 0，输出分别 `wrote 142 cases`/`wrote 182 cases`；生成文件与入库夹具 **逐字节一致**。
  - 无 torch 系统 Python 运行两脚本均退出码 2；C++ oracle 测试强校验 `# backend=torch` 来源头，并按 op/dtype/variant 断言覆盖（真实 0 维、空、非连续含 neg/abs/relu、特殊值 NaN/±Inf、pow 标量/张量广播、matmul 多形态、各归约 op/keepdim/多 dims 等）；`RunsAllTorchCases` 逐 case 比较全部 142 + 182 条。
- 缺陷定点复验（在干净副本编译运行，对照 PyTorch 2.16.0+cpu 实测）：
  - BUG-005：`sum/mean/max/min(scalar, Shape{0,-1})`、`Shape{0,0}`、`Shape{-1,0}` 均抛 `IndexError`（重复维度）；`sum(scalar, Shape{0})` 仍合法；单测覆盖。
  - BUG-006：`max/min/argmax(zeros({0,0}), dim=0/1, keepdim=false/true)` 均抛 `IndexError`（含 op/shape/dtype/device 上下文）；`(2,0).max/min/argmax(dim=0)` 返回空 shape `{0}`；`(2,0)` 归约 dim=1 抛 `IndexError`；all_dims 空仍按文档 `ShapeError`；单测覆盖。
  - BUG-007：`pow(I32{2,3}, 1<<40)`、`1<<31` 抛含上下文 `Error`（"value cannot be converted to type int without overflow"）；`pow(I32{2,3}, INT32_MAX)` 返回 I32 `[0, -1431655765]`；`INT32_MIN` 触发负指数错误优先；I64 标量 `1<<40` 在 I64 张量上合法；单测与 `i1-ops-semantics.md` 覆盖。
  - 审计项：整数溢出回绕回归（I64 `abs/neg(INT64_MIN)`、I32/I64 matmul 溢出、sum I64 溢出）通过；错误上下文断言覆盖 matmul/reduce/activation/unary；gen_unary 非连续覆盖所有一元/激活算子（夹具 135→142）；覆盖断言按 op/dtype/variant 加强。
- 基准与文档：
  - `docs/benchmarks/I1-matmul-baseline.md` 与 raw JSON 数据一致（重复 3391.916/3280.334/3394.632 ms；mean 3355.627；median 3391.916；stddev 65.22；cv 1.9436%；≈0.63 GFLOP/s）；SE 在干净副本以 `dev-release` 快速复跑 `yatle_bench_matmul` 得到 ~3413 ms（量级一致）；报告已记录实现提交 `c98c5e6 + ca9f6fb`、`main ffe7e4b` 及“计时含输出分配”口径。
  - 交付说明头部已更新为 SDD v1.1/阶段 2–4、commit/CI 记录、checklist §4 逐项勾选；`docs/notes/i1-ops-semantics.md` §5–§9 与实现/夹具一致（含 Q-I1-01 命名空间、BUG-007/006 说明、覆盖声明）。
  - `docs/notes/clarifications.md`、`docs/design/SDD-yatle-v1.0-I1-ops-io.md` v1.1 与当前 `main` 一致（无差异）。
- CI（GitHub Actions API/运行页核对）：
  - 实现/修复提交 `ca9f6fb`：run `52137891685`（PR sync）与 `52137884320`（push）的 Linux GCC16 Debug/Release + probe、Linux GCC16 ASan+UBSan 两个 job 均 completed/success。
  - head `31c4516`（仅文档同步提交）的 PR run `52138450945` 两个 job（Linux GCC16 Debug/Release + probe；Linux GCC16 ASan+UBSan）均 completed/success；push run `52138445204` 见 GitHub Actions 页面（实现与代码质量以 `ca9f6fb` 两 run 全 success + 本报告 `31c4516` 干净副本四预设 99/99 为准）。
  - 链接：<https://github.com/luoliawow/yatle/actions/runs/52137891685>、<https://github.com/luoliawow/yatle/actions/runs/52137884320>、<https://github.com/luoliawow/yatle/actions/runs/52138450945>；CI 不安装/依赖 PyTorch（SE 未下载 artifact 逐字节核验）。

## 3. 逐 AR 结论

| AR | 结论 | 证据核对 | 遗留/RTM |
|---|---|---|---|
| AR-OP-02 | **通过** | `ytl::ops::neg/pow/exp/log/sqrt/abs` 按 SDD v1.1/Q-I1-01；neg/abs 整数回绕（含 I64 INT64_MIN 无 UB）、Bool 拒绝；exp/log/sqrt 整数/Bool→F32、负/零/特殊值符合 PyTorch；pow 张量广播/标量 wrapped-scalar/负指数/范围校验符合 PyTorch；135→142-case oracle（含全 op 非连续）与 99/99 测试、ASan/UBSan 通过 | 无；RTM → 完成 |
| AR-OP-03（I1 段） | **通过（I1 段）** | `ytl::ops::relu/sigmoid/tanh` 前向；relu 整数/浮点/NaN、Bool 拒绝；sigmoid 分段稳定、tanh 极值稳定（±1e38/±100/±Inf/NaN）；整数/Bool→F32；oracle 特殊值/非连续/0 维/空覆盖通过；GELU 未在 I1 实现（留 I3） | 跨迭代 AR：RTM 保持“开发”至 I3 GELU 交付验收 |
| AR-OP-05 | **通过** | `ytl::ops::matmul` 1D/2D/ND 批量广播/混合维度/非连续/奇数/空内维/空外维/整数回绕；shape/dtype/0 维错误与上下文；182-case oracle 中 matmul 19 cases 与单测通过；I1 基线报告/raw JSON 入库 | 无；RTM → 完成 |
| AR-OP-06 | **通过** | `ytl::ops::sum/mean/max/min/argmax` 全维/单 dim/多 dims/keepdim/负 dim；dtype 规则（sum Bool/I32/I64→I64、mean 仅浮点、max/min 同输入、argmax I64/Bool 拒绝）；空轴/空张量/0 维/NaN/并列 argmax 首索引；BUG-005/006 修复并复测；整数 sum 回绕；oracle/单测通过 | 无；RTM → 完成 |
| AR-PERF-01（I1 段） | **通过（I1 段）** | 1024³ F32 matmul 朴素单线程 Release 基线；`yatle_bench_matmul` 可重跑；报告 + raw JSON + 环境/命令/3 次重复波动（中位 3391.92 ms、cv≈1.94%、≈0.63 GFLOP/s）一致；已注明计时含输出分配 | 跨迭代 AR：I3 训练基线、I4 定稿待后续；RTM 保持“开发” |
| 公共门禁/文档 | **通过** | 四预设 99/99、ASan/UBSan、CI 不装 torch、无 `-ffast-math`、依赖方向/公共头清洁；清单 §4 勾选、语义文档/README/交付记录同步；Q-I1-01 命名空间落实 | 轻微：`gen_op_fixtures.py` 留有一行被覆盖的 `rhs_shape = lhs_shape.copy()` 死代码（SUGG 非阻塞）；交付说明“待 SE 复验”状态可在后续阶段同步 |

## 4. 缺陷关闭清单

| 编号 | 级别 | 状态 | 复验依据 |
|---|---|---|---|
| BUG-005 | 一般 | **关闭** | `resolve_reduce_dims` 0 维重复 dims 抛 `IndexError`；单测/复现通过 |
| BUG-006 | Major | **关闭** | `max/min/argmax` 先检查被归约轴 `size==0`；`(0,0)` dim=0/1/keepdim 均 IndexError，`(2,0)` dim0 仍返回空 `{0}`；复现/单测通过 |
| BUG-007 | Major | **关闭** | `pow` I32 整数标量范围校验；`1<<31`/`1<<40` 报 overflow，`INT32_MAX` 合法回绕，负指数错误优先；复现/单测/文档通过 |
| 审计 Minor 项 | 一般/轻微 | **关闭/处理** | 上下文断言、非连续 neg/abs/relu 覆盖、覆盖断言加强、溢出回归、交付/基线文档同步均完成 |

**阶段结论：I1 阶段 2–4（AR-OP-02/03[I1 段]/05/06、AR-PERF-01[I1 段]）验收通过。** 本结论不构成 I1 迭代整体验收；I1 剩余范围（AR-IO-01/02/03、AR-OP-03 GELU 留 I3、AR-PERF-01 后续段等）待后续交付。

## 5. 需求与 RTM 更新

- AR 状态：AR-OP-02、AR-OP-05、AR-OP-06 → **完成**；AR-OP-03、AR-PERF-01 → **开发**（I1 段通过，跨迭代待最后一段）；AR-OP-01/AR-INF-07 保持完成。
- 父项卷积：SR-OP-01、SR-OP-02、SR-OP-03 → **完成**；SR-OP-05、SR-PERF-01 保持“分析”；IR-02/IR-04 仍“分析”（其他 SR 未完成）。
- 下一步：项目所有者合并 PR #10；随后按 `WO-I1` 推进 I1 剩余 AR-IO-01/02/03（safetensors 双向互操作与 ops oracle 收口）并准备 I1 整体交付；所有提交继续走分支+PR，SE/Dev 不自行合并。
