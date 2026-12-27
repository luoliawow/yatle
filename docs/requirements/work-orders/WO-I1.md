# 工作令 WO-I1：迭代 1（Tensor 复验与 I1 剩余范围）

> **状态更正（2026-12-27）**：按 `docs/requirements/reviews/BR-001-correction.md`，原 BR-001 未经项目所有者本人签署、不生效，RDS v1.0 基线暂缓；本工作令**暂停、不作为当前有效指令**，仅作历史记录保留。按项目所有者决定，**暂停 I1 及后续任何开发/验收推进，不再新增基线或下发工作令**；待项目所有者本人评审确认基线后再决定是否恢复/重发。以下阶段 1～3 计划与进展仅为暂停前历史记录/提案。

| 项 | 内容 |
|---|---|
| 工作令编号 | WO-I1 |
| 版本/状态 | **暂停（历史记录；原 v1.1 执行中已中止，待项目所有者评审基线）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0-RC3 评审稿（§5、§6、§9.1，基线暂缓）；`AR-I0.md`、`AR-I1-tensor.md`、`AR-I1-tensor-recheck.md`（历史自检记录，待所有者评审）；`SDD-yatle-v1.0-I1-tensor.md`（评审稿）；`SDD-yatle-v1.0-basic-feature.md`（评审稿）；`SDD-yatle-v1.0-I1-ops-io.md`（评审稿） |
| 发出人（SE） | Yatle SE |
| 执行人（Dev） | 项目所有者 |
| 目标周期 | 自本 WO 发出至 2027-01-28（I1 基线窗口；Tensor 已提前合并，剩余范围可在 Dev 估时确认后前移） |
| 目标 | 关闭 BUG-001 与 I0 文档遗留；完成 I1 剩余 ops/io/oracle/benchmark 范围，满足 RDS I1 Gate 并提交 `I1-delivery.md` 申请整体验收 |

> 说明（历史记录，已随 2026-12-27 基线暂缓暂停）：原 v1.1 记录称 I1 Tensor 首轮问题 BUG-001～007 由 PR #2（`ce21832`，merge `4d9cabb`）修复、SE 复验通过、AR-TEN-01～06 置“完成”；上述均为暂停前历史自检记录，未经项目所有者本人评审确认，不构成生效验收结论。OBS-I1-04（`resolve_shape` 在 `{0,INT64_MAX,INT64_MAX}` 的 `view`/`reshape` 溢出误拒）与 OBS-I1-05（README 状态同步）作为历史待办保留待所有者评审后决定。`SDD-yatle-v1.0-I1-ops-io.md` 现为设计评审稿（设计基线暂缓），未生效；暂停期间不得开工。

## 1. 交付范围（本轮承诺 AR）

| 阶段 | AR | 交付物（要点） | 验收证据（SE 复核） |
|---|---|---|---|
| 0 复验与收口 | AR-TEN-01、03、04、05 | 修复 BUG-001～007（真实 PyTorch 离线 oracle 重生成 `backend=torch` 夹具并补齐 empty/item/0 维/空视图覆盖；空张量 `narrow`/`slice` 非零 start；浮点→窄浮点越界确定性转换；非法 dtype `promote`；空/单元素 stride 溢出；错误消息上下文）；转换/边界语义与 PyTorch 对照，偏差须记录并说明 | 夹具文件头 `backend=torch` 且测试校验该头；`tools/oracle/gen_tensor_fixtures.py` 在独立离线 oracle venv 一键重跑；新增/更新的单测与 oracle 通过；ASan/UBSan 通过；BUG-001～007 关闭 |
| 0 复验与收口 | AR-TEN-02、06 | 已通过（保持回归） | 回归测试通过 |
| 0 复验与收口 | AR-INF-07（I1 段） | 在 AR-OP-01 交付时按 `docs/notes/adding-an-op-checklist.md` 逐项勾选并复核 | 交付说明列出清单核对结果；SE 复核后置“完成” |
| 1 前向算子 | AR-OP-01 | add/sub/mul/div（含标量重载）、广播 shape/stride 推导、逐元素 kernel；支持 0 维、非连续、空张量 | 广播随机 shape oracle（含不可广播抛 `ShapeError`）、非连续输入、错误用例 |
| 1 前向算子 | AR-OP-02 | neg/pow/exp/log/sqrt/abs 前向（0 维/非连续/边界值）；log/sqrt 负输入行为对齐 PyTorch 或记录偏差 | 前向 PyTorch oracle 通过；偏差文档 |
| 1 前向算子 | AR-OP-03（I1 段） | relu/sigmoid/tanh 前向（GELU 留 I3） | 前向 oracle 通过 |
| 1 前向算子 | AR-OP-05 | matmul 前向 1D×1D、2D、批量广播、混合维度与形状错误处理；朴素三重循环；处理非连续输入 | 多形态 oracle（batched broadcast、非连续、奇数尺寸）通过；`ShapeError`；初始基线耗时记录 |
| 1 前向算子 | AR-OP-06 | sum/mean/max/min（dim/keepdim/负维度/全维）与 argmax；空维度/并列语义/输出 dtype 规则 | 归约 oracle（含边界、keepdim、并列）、错误用例 |
| 2 序列化与 oracle | AR-IO-01 | safetensors 读取：JSON 头、dtype/shape/offset 映射、小端载入；magic/头长/偏移/文件大小校验 | Python safetensors 生成夹具读取逐值一致；metadata；损坏/截断/越界/未知 dtype 报错 |
| 2 序列化与 oracle | AR-IO-02（I1 段） | safetensors 写入：连续化、小端、对齐、多张量、metadata；C++ 往返；不支持 dtype 报错（state_dict 便捷接口留 I3） | C++ 写→Python safetensors 逐值一致；Python 写→C++ 读；错误用例 |
| 2 序列化与 oracle | AR-IO-03（I1 阶段） | PyTorch 离线夹具生成流水线（固定 seed、命名、容差集中配置）；Tensor + AR-OP-01/matmul/softmax 后续所需夹具架构；CI 不装 torch | 一键重生成脚本可用；本迭代首批夹具入库并被 C++ 测试消费；夹具命名/容差文档完整 |
| 3 性能基线 | AR-PERF-01（I1 段） | Google Benchmark 套件与 naive matmul 基线；记录编译器、flags、CPU、线程配置；输出可重复报告 | 1024³ F32 matmul 基线报告提交 `docs/benchmarks`；环境信息/波动记录；命令可重跑 |

**不在本 WO**：GELU（I3）、softmax/log_softmax 反向/前向（AR-OP-04 属 I2）、AR-IO-02 state_dict 部分（I3）、AR-IO-04、AR-PERF-01 训练基线/定稿（I3/I4）、其他 I2+ 范围；CUDA/Python 绑定/图编译/量化等范围外内容。

## 2. 执行顺序（Dev 可调整顺序但须在交付说明记录）

1. **BUG-001～007 修复（最高优先）**：建立独立离线 PyTorch oracle 环境（不入仓库、不进 CI），重生成 `tests/tensor/fixtures/tensor_oracle_v1.txt`（`backend=torch`）并补齐 SDD §5 覆盖清单；复核转换规则（浮点→整数 NaN/Inf/越界、浮点→F32 越界、整数回绕、Bool 转换）、视图布局（空/0 维/expand/squeeze/permute/clone 等）与 PyTorch 的差异；修复空张量 `narrow`/`slice`、float→窄 float 越界 UB、非法 dtype `promote`、空/单元素 stride 溢出与错误上下文；更新 `docs/notes/i1-tensor-semantics.md` 中偏差记录并提交复验。若 Python 3.14 或网络导致 PyTorch 不可装，按 `Q-I1-01` 提澄清，**不得**以 reference-fallback 冒充 oracle，也不得放宽验收。
2. **文档与交付记录同步**：更新 `README.md`、`docs/environment.md`、`docs/notes/devlog-0001.md`（或新增 devlog #2）到当前状态（Tensor 已合并、73+ 新测试数、CI run 链接与结果、真实 PyTorch oracle 状态）；确认/更正 `deliveries/I0-delivery.md` 与 `deliveries/I1-tensor-delivery.md`。
3. **等待/使用 SE 设计基线**：`SDD-yatle-v1.0-I1-ops-io.md` 签发后，Dev 先用 1 次回复反讲 ops/io/bench 接口/错误/证据映射，再开始 AR-OP-01/02/03/05/06、AR-IO-01/02/03、AR-PERF-01。
4. **交付顺序建议**：AR-OP-01（并关闭 AR-INF-07）→ AR-OP-02/03(relu,sigmoid,tanh) → AR-OP-05 + AR-PERF-01 基线 → AR-OP-06 → AR-IO-01/02/03（或并行）；ops 夹具统一进 AR-IO-03 流水线。
5. **I1 交付**：提交 `docs/requirements/deliveries/I1-delivery.md`（模板 RDS A.3），逐 AR 附提交哈希、可复现命令、夹具/测试/CI 证据与偏差；SE 派生只读审计子 agent、独立复跑并出 `AR-I1.md`。

## 3. SE 验收方式（预告）

1. 复跑四个预设构建与 `ctest`（含 ASan+UBSan），核对 CI run 两个 job success、无 torch 依赖。
2. 核对 oracle 夹具 `backend=torch`、生成脚本可一键重跑、容差集中配置；随机/固定 seed 输入覆盖广播/非连续/0 维/空张量/错误用例。
3. 检查 ops 接口/错误消息/广播/归约语义与 `SDD-yatle-v1.0-I1-ops-io.md`、`docs/notes/adding-an-op-checklist.md` 一致；AR-INF-07 清单复核。
4. 检查 safetensors 与 Python 双向互操作夹具及损坏文件错误路径；检查 benchmark 基线报告与可重跑命令。
5. 逐 AR 给出 通过 / 有条件通过 / 不通过；不通过登记 BUG 回退“开发”；I1 Gate 全满足后更新 RTM/TRACE 与签发下一工作令。

## 4. 交付要求

- 交付说明路径 `docs/requirements/deliveries/I1-delivery.md`；若分阶段提交，须在说明中逐阶段列出 AR 状态并保持证据可追溯。
- 澄清问题用 `Q-I1-nn`（问题→方案→Dev 建议→是否阻塞→SE 答复→记录位置）；阻塞问题不得猜测开工。
- 不裁剪 oracle、gradcheck、单测、CI、保存/加载验证与证据可复现性；flaky 不通过。
- 设计基线后的接口/语义/范围变更走 CR 或 SE 修订 SDD 并记录。

## 5. 进展记录（暂停前历史；当前已暂停）

- **2026-12-27 暂停（项目所有者决定）**：RDS v1.0 基线暂缓；暂停 I1 及后续开发/验收推进，不再新增基线或下发工作令；本 WO 及以下计划/进展均不作为当前有效指令或生效验收结论，待项目所有者本人评审确认基线后再决定。
- **历史记录（暂停前）**：PR #2（`fix/i1-tensor-review` → `main`，merge `4d9cabb`；修复提交 `ce21832`）修复 BUG-001～007；SE 曾复跑四预设 79/79 通过并记录 `backend=torch` 90 cases 与 CI success；`AR-I1-tensor-recheck.md` 曾出具（现为历史自检记录，未经项目所有者评审确认）。交付记录 `deliveries/I1-tensor-delivery.md` §6 仍待项目所有者确认/署名。
- **原计划（已暂停，待所有者评审后决定）**：阶段 1 AR-OP-01（含 OBS-I1-04 修复与 AR-INF-07 接入清单复核）→ AR-OP-02/03 → AR-OP-05 + AR-PERF-01 基线 → AR-OP-06 → AR-IO-01/02/03；仅在项目所有者本人评审确认基线并明确恢复/重发工作令后才可执行。
