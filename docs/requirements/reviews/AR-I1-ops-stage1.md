# I1 阶段 1 验收与复验报告（AR-OP-01 + OBS-I1-04/05 + AR-INF-07 清单复核）

- 验收对象（commit/tag、交付说明）：
  - 首轮：PR #6（`dev/i1-ops-elementwise` → `main`），实现提交 `5c5d8a1a8a220481d49c9c4d66e92b976bcc900d`，已由项目所有者合并（merge `e91d9ae`，2026-12-27）
  - 修复复审：PR #9（`fix/i1-op01-oracle-evidence`），提交 `a12e245b57399a164b6a817e0eeecf30c7bb8e90`（open，等待项目所有者合并；本复验结论以该提交为准）
  - 交付说明：`docs/requirements/deliveries/I1-delivery.md`（阶段 1，含 BUG-002/003/004 修复记录 §6）
- 验收日期 / 验收人（SE）：2026-12-27（首轮）/ 2026-12-28（修复复验，Dev 提交 `a12e245`） / Yatle SE（含 SE 侧只读代码审计）
- 验收依据：RDS v1.0 基线（所有者确认记录 `reviews/BR-002.md`）、`SDD-yatle-v1.0-I1-ops-io.md`（v1.1 Q-I1-01 为阶段 2 命名空间修订，不影响阶段 1）、`WO-I1.md` v1.1 阶段 1、`docs/notes/adding-an-op-checklist.md`、`docs/architecture.md`
- 验收范围：AR-OP-01（逐元素 add/sub/mul/div + 标量重载 + 广播）、OBS-I1-04（空张量大维度 `view`/`reshape`）、OBS-I1-05（README 状态同步）、AR-INF-07（首个算子接入清单复核）；不包含 I1 其余 AR 与 I1 整体验收

## 0. 结论摘要

- **阶段 1 验收：通过（以 PR #9 提交 `a12e245` 合并入 `main` 为前提/后续动作）**。
  - 首轮 PR #6 实现代码未发现功能性缺陷，OBS-I1-04/05 修复正确；但 oracle 证据存在 **BUG-002（严重）**：4 个 `*_zero_dim` 用例实际为 shape `[1]`、夹具无真实 0 维 `result_shape` 空行，notes/交付说明覆盖声明不实；并有覆盖缺口 **BUG-003** 与说明缺口 **BUG-004**。首轮结论为不通过、回退“开发”。
  - PR #9（`a12e245`）修复上述问题：`make_tensor` 对所有 shape（含空 tuple）统一 `reshape`；夹具重生成 263 cases（`# backend=torch`，真实 0 维 4 条，0 维×1D 广播 4 条，narrow/expand/permute/unsqueeze 各 4 条，左侧 add/mul 标量 15 条各、NaN 9/Inf 23 相关，rhs 高 rank 广播 4 条，非连续+混合 dtype 广播 8 条，整数 true division 除零 2 条）；`FixtureCoverageAndProvenance` 断言来源头与类别覆盖；新增 0 维广播、0/0→NaN、整数除零单测；notes/交付说明更新。
  - 复验通过：AR-OP-01 **通过**；OBS-I1-04/05 **关闭**；AR-INF-07 **复核关闭**；BUG-002/003/004 **关闭**。
- 前置动作：PR #9 仍为 open，需项目所有者合并后再将本结论并入主线（本验收报告与 RTM/TRACE 更新在 SE 文档 PR 中同步，等待所有者处理）。本结论不构成 I1 迭代整体验收。

## 1. 首轮独立复跑与审计发现（PR #6 / `5c5d8a1`）

- 干净副本 `git archive 5c5d8a1`：`dev-debug`/`dev-release`/`ci`/`asan` 四预设 **85/85 通过**；probe/bench smoke 退出 0；`-std=c++26 -Wall -Wextra -Wpedantic -Werror`、无 `-ffast-math`；公共头/依赖方向检查通过。
- Oracle 来源真实（`# backend=torch`、`torch_version=2.16.0+cpu`），独立 venv 重生成逐字节一致；无 torch 脚本退出 2；来源头强制校验有效。
- 审计发现（均已在 PR #9 修复，详见 §2/§3）：
  - **BUG-002（严重）**：`gen_op_fixtures.py` `make_tensor` 在 `shape=[]` 时跳过 reshape，4 个 `*_zero_dim` case 实际 shape 为 `1`；夹具无 `result_shape=` 空行；0 维 PyTorch oracle 缺失。
  - **BUG-003（一般）**：缺 narrow/expand/permute/unsqueeze、rhs 高 rank 广播、非连续+混合 dtype 广播、左侧 add/mul 标量、NaN/±Inf/0÷0 等覆盖。
  - **BUG-004（轻微）**：notes/交付说明未明确整数 true division 除零返回 F32 ±Inf/NaN 不抛异常（与 SDD §3.1 整数除零条款需区分）。
  - 实现/OBS 修复未发现功能缺陷；CI PR run `52132772282` 与 push run `52132766585` 两 job 均 success（首轮记录）。
- PR #6 首轮结论因此更正为 **不通过（BUG-002/003/004，回退“开发”）**；OBS-I1-04/05 关闭。

## 2. 修复复审独立验证（PR #9 / `a12e245`）

- 干净副本：`/tmp/se-pr9` 由 `git archive a12e245` 生成：
  - `dev-debug`/`dev-release`/`ci`/`asan` 四预设 `ctest`：均 **86/86 通过**（含新增 `ElementwiseOracle.FixtureCoverageAndProvenance`）；构建零 warning/error；`yatle_probe`、`yatle_bench_smoke` 退出码 0。
  - 代码实现自 PR #6 未改动；PR #9 仅修改 oracle 生成脚本/夹具、测试与文档（`git diff --stat` 确认无产品代码变更），首轮实现审计/ASan/UBSan 结论继续有效。
- Oracle 复核：
  - 文件头 `# backend=torch`、`# torch_version=2.16.0+cpu`，`[case]` **263** 个；独立 venv `/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_op_fixtures.py` 重生成与入库夹具 **逐字节一致**；无 torch 的系统 Python 运行退出码 2。
  - 夹具统计（SE 独立解析）：空 `result_shape` **4** 行（真实 0 维结果）；0 维相关 case 8 条（4 条双 0 维 + 4 条 0 维×1D 广播，`lhs_shape=` 空 / `rhs_shape=3` / 结果 `3`）；`lhs_via`/`rhs_via` 含 `narrow`/`expand`/`permute`/`unsqueeze` 各 4 条（另有 transpose 16、slice 4）；`scalar_side=left`：add 15、mul 15、sub 8、div 16；NaN 相关 9 条、Inf 相关 23 条；rhs rank>lhs 广播 4 条；非连续+混合 dtype 广播 8 条；整数 `true_division_by_zero` 2 条（I32/I64）。
  - `tests/ops/test_elementwise_oracle.cpp` 新增 `FixtureCoverageAndProvenance`：强校验 `# backend=torch` 来源头并断言 `zero_dim_results>=4`、`zero_dim_inputs>=8`、`via_narrow/expand/permute/unsqueeze>0`、`rhs_higher_rank>0`、`noncontig_mixed_dtype>0`、`scalar_left_add_mul>0`、`nan_results>0`、`inf_results>0`、`int_div_zero==2`；`RunsAllTorchCases` 仍逐 case 比较 263 条。
  - 单测补充：`0/0 -> NaN`、整数 true division 除零（`[1,0,-1,5]/0 -> [inf,nan,-inf,inf]`）、0 维×1D 广播。
- 文档/契约：`docs/notes/i1-ops-semantics.md` 明确整数/整数 true division 先转浮点再除，除零按 IEEE 返回 F32 ±Inf/NaN（0/0→NaN），不抛异常、无整数除法 UB；覆盖声明更新为 263 cases 且与夹具一致；交付说明 §6 记录修复内容。`int_div_zero` 等断言与说明一致。
- CI（PR #9）：PR run `52134332545`（Linux GCC16 Debug/Release + probe；Linux GCC16 ASan+UBSan）及分支 push run `52134325446` 的两 job 均 completed/success（SE 核对 GitHub API/运行页；未下载 artifact 逐字节核验）；链接：<https://github.com/luoliawow/yatle/actions/runs/52134332545>、<https://github.com/luoliawow/yatle/actions/runs/52134325446>。
- 说明：`gen_op_fixtures.py` 中随机广播用例仍保留一处被覆盖的 `rhs_shape = lhs_shape.copy()` 死代码（建议后续清理，不影响结果/覆盖，因另有 4 条 rhs 高 rank 等显式用例）；`tests/ops` 仍跨模块 include `tests/tensor/tolerance.hpp`（SUGG-02 非阻塞）。

## 3. 缺陷关闭与遗留

| 编号 | 首轮问题 | 复验结论 | 证据 |
|---|---|---|---|
| BUG-002 | oracle 0 维用例实为 shape `[1]`，无真实 0 维；覆盖声明不实 | **关闭** | `make_tensor` 统一 reshape；263 cases 中 `result_shape=` 空行 4、0 维输入/结果与 0 维广播用例；`FixtureCoverageAndProvenance` 断言；SE 独立解析一致 |
| BUG-003 | 缺 narrow/expand/permute/unsqueeze、rhs 高 rank、非连续+混合 dtype、左侧 add/mul、NaN/Inf/0÷0 覆盖 | **关闭** | 夹具新增对应类别（数量见 §2）；oracle 逐 case 通过；单测补 0/0、除零、0 维广播 |
| BUG-004 | 整数 true division 除零说明缺失/与 SDD §3.1 条款需区分 | **关闭** | `i1-ops-semantics.md` 与交付说明 §6 明确 IEEE F32 ±Inf/NaN、不抛异常、无整数 UB；单测/oracle 覆盖 |
| OBS-I1-04 | 空张量大维度 view/reshape 被误拒 | **关闭（维持）** | 首轮已复现通过；PR #9 未改实现；测试继续通过 |
| OBS-I1-05 | README 状态同步 | **关闭（维持）** | 首轮核对；PR #9 未改 README 语义 |
| SUGG-02 | 测试归属/生成脚本死代码/tolerance 路径/索引 | 遗留建议（非阻塞） | 记录于本报告，后续整理 |
| OBS-I1-06 | 交付说明 commit/CI 记录与旧覆盖声明同步 | **关闭（已随 PR #9 §6 更新；commit/CI 由 PR 记录承载）** | 交付说明 §6 更新为 263 cases、BUG 修复与验证；本次 SE 复核记录 CI 链接 |

## 4. 逐项结论（复验后）

| AR / 遗留 | 结论 | 证据核对 | 遗留 |
|---|---|---|---|
| AR-OP-01 | **通过** | 公共 API/广播/标量左右/wrapped-scalar/整数回绕/空张量/连续输出/错误上下文在首轮已验证；PR #9 补齐真实 0 维与前述覆盖，263-case PyTorch oracle 与 86/86 测试通过；ASan/UBSan 与 CI 通过 | 无阻塞（SUGG-02 非阻塞） |
| OBS-I1-04 | **关闭** | 首轮定点复现 + 回归通过 | 无 |
| OBS-I1-05 | **关闭** | README 已同步 | 无 |
| AR-INF-07（I1 段） | **复核关闭** | 交付说明 §3 按 `adding-an-op-checklist.md` 逐项勾选，oracle 覆盖/CI 证据随 PR #9 补齐；SE 复核一致 | 无 |

**阶段结论：WO-I1 阶段 1 验收通过（AR-OP-01、AR-INF-07 关闭；OBS-I1-04/05 关闭；BUG-002/003/004 关闭）。** 本结论不构成 I1 迭代整体验收；AR-OP-02/03、AR-OP-05、AR-OP-06、AR-IO-01/02/03、AR-PERF-01 待后续阶段交付。

## 5. 需求与 RTM 更新

- 状态变更（RTM）：
  - AR-OP-01 → **完成**；AR-INF-07 → **完成**；
  - 父项按卷积：SR-SYS-05 → **完成**；IR-09 → **完成**；SR-OP-01 仍为“分析”（AR-OP-02 尚未交付）；IR-06 仍为“分析”（其他 SR/AR 未完成）。
- 新 CR/候选需求：无。
- 下一步：项目所有者合并 PR #9（修复）与本次 SE 记录 PR（若 PR #9 合并在前，RTM 更新顺序一致）；按 `WO-I1` 阶段 2 推进 AR-OP-02（按 Q-I1-01/SDD v1.1，`ytl::ops::neg/pow/exp/log/sqrt/abs`）与 AR-OP-03（`ytl::ops::relu/sigmoid/tanh`），沿用同一 ops oracle 流水线（`# backend=torch`、来源头/类别断言、CI 不装 torch）与分支+PR 流程。
