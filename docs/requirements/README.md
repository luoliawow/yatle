# YATLE v1.0 需求管理工件索引

> 产品命名：**yatle**（YATLE — Yet Another Tensor Learning Engine；自指读法 *YATLE's a Tensor Learning Engine*），C++ 命名空间 **`ytl`**；决策见 [ADR-0000](../adr/ADR-0000-product-name.md)。
> 当前阶段：**RDS v1.0 已基线（项目所有者本人审阅确认“OK，可以按原计划进行”，2026-12-27，经所有者代理转达；记录见 `reviews/BR-002.md`）**；I0 已验收（AR-INF-01～08 完成）；I1 Tensor 经 PR #2 修复并复验通过（AR-TEN-01～06 全部完成，BUG-001～007 关闭）；`WO-I1` v1.1 阶段 1 已验收通过（PR #9 `a12e245`，已合并；AR-OP-01 完成、AR-INF-07 关闭、OBS-I1-04/05 关闭）；阶段 2–4 I1 OP 全量验收通过（PR #10 `31c4516`/实现 `ca9f6fb`，待所有者合并；AR-OP-02/05/06 完成，AR-OP-03、AR-PERF-01 I1 段通过并保持“开发”至 I3/I4，BUG-005/006/007 关闭；见 `reviews/AR-I1-op-full.md`）；I1 剩余 io/oracle 收口（AR-IO-01/02/03）按 `WO-I1` 与 `SDD-yatle-v1.0-I1-ops-io.md` v1.1 推进。原 `BR-001.md` 中“Dev ✓”非项目所有者本人签署，仅作历史过程记录；所有者确认以 `BR-002.md` 为准。
> 角色：SE 负责需求基线、设计基线与验收；Dev（项目所有者）负责实现与证据。

| 工件 | 用途 | 当前状态 / 下一步 |
|---|---|---|
| [RDS-yatle-v1.0.md](RDS-yatle-v1.0.md) | 需求设计说明书：IR/SR/AR、架构约束、验证策略、SE-Dev 工作模式、模板 | **v1.0 基线版**；变更须走 CR |
| [TRACE-yatle-v1.0.md](TRACE-yatle-v1.0.md) | 自动生成的 IR→SR、SR→AR 追溯矩阵与迭代分布 | 已生成；IR=10、SR=38、AR=69，无孤儿项 |
| [RTM-yatle-v1.0.csv](RTM-yatle-v1.0.csv) | 需求台账：层级、摘要、父项、类型、优先级、迭代、验收证据、基线、状态、责任人 | 基线 v1.0；AR-INF-01～08、AR-TEN-01～06、AR-OP-01/02/05/06 完成；AR-OP-03、AR-PERF-01 开发（I1 段通过，跨迭代）；其余分析（SE 随验收更新） |
| [generate_rtm.py](generate_rtm.py) | 从 RDS 需求表校验并生成 TRACE/RTM | 修改 RDS 后运行：`python generate_rtm.py`（注意保留人工列） |
| [work-orders/WO-I0.md](work-orders/WO-I0.md) | 迭代 0 工作令：准备与工具链（AR-INF-01～08） | 已完成验收（见 `AR-I0.md`） |
| [work-orders/WO-I1.md](work-orders/WO-I1.md) | 迭代 1 工作令：Tensor 复验 + I1 剩余 ops/io/oracle/bench | **v1.1 执行中**（阶段 0/1 完成；阶段 2–4 I1 OP 全量验收通过，PR #10 待所有者合并；剩余 AR-IO-01/02/03 收口） |
| [reviews/BR-001.md](reviews/BR-001.md) | BR-001 原基线评审记录与 Q-BR 答复 | 历史过程记录；“Dev ✓”非所有者本人签署，不作签署凭证；内容随原计划由 BR-002 承接 |
| [reviews/BR-002.md](reviews/BR-002.md) | 项目所有者基线确认记录（RDS v1.0 恢复） | 所有者本人审阅并确认“OK，可以按原计划进行”（2026-12-27，经代理转达）；恢复 v1.0 基线与 WO-I1 阶段 1；PR #4 已关闭未合并 |
| [reviews/AR-I0.md](reviews/AR-I0.md) | I0 验收报告（含 AR-INF-01～08 结论与 OBS） | 已出具：7 项通过/完成，AR-INF-07 跨 I1 |
| [reviews/AR-I1-tensor.md](reviews/AR-I1-tensor.md) | I1 Tensor 阶段首轮验收报告（AR-TEN-01～06） | 历史记录：AR-TEN-02/06 通过；01/03/04/05 不通过（BUG-001～007） |
| [reviews/AR-I1-tensor-recheck.md](reviews/AR-I1-tensor-recheck.md) | I1 Tensor 阶段复验报告（PR #2，BUG-001～007） | 已出具：BUG-001～007 关闭，AR-TEN-01～06 全部通过；OBS-I1-04/05 非阻塞 |
| [reviews/AR-I1-ops-stage1.md](reviews/AR-I1-ops-stage1.md) | I1 阶段 1 验收与复验报告（PR #6 + PR #9：AR-OP-01 + OBS-I1-04/05 + AR-INF-07） | 已出具：首轮不通过（BUG-002/003/004）；PR #9 `a12e245` 修复复审通过（263 cases、86/86、CI success）；AR-OP-01 通过、AR-INF-07 关闭、OBS-I1-04/05 关闭；SUGG-02 非阻塞 |
| [reviews/AR-I1-op-full.md](reviews/AR-I1-op-full.md) | I1 阶段 2–4 全量验收与复验报告（PR #10：AR-OP-02/03[I1]/05/06 + AR-PERF-01[I1 段]） | 已出具：通过（首轮 BUG-005/006/007 经 `ca9f6fb` 修复关闭；142+182 oracle cases、四预设 99/99、CI success；AR-OP-02/05/06 完成，AR-OP-03/AR-PERF-01 跨迭代保持开发） |
| [deliveries/I0-delivery.md](deliveries/I0-delivery.md) | I0 交付记录（SE 补登记） | SE 复验确认；待 Dev 最终确认/署名 |
| [deliveries/I1-tensor-delivery.md](deliveries/I1-tensor-delivery.md) | I1 Tensor 交付记录（SE 补登记） | SE 复验确认；待 Dev 最终确认/署名 |
| [deliveries/I1-delivery.md](deliveries/I1-delivery.md) | I1 交付记录（分阶段；阶段 1「AR-OP-01」、阶段 2–4「I1 OP 全量」） | 阶段 1 通过（PR #9）；阶段 2–4 通过 SE 复验（PR #10，见 AR-I1-op-full）；I1 整体验收待 AR-IO 收口 |
| [../design/SDD-yatle-v1.0-I0.md](../design/SDD-yatle-v1.0-I0.md) | 迭代 I0 设计说明书（设计基线） | v1.0 已锁定 |
| [../design/SDD-yatle-v1.0-I1-tensor.md](../design/SDD-yatle-v1.0-I1-tensor.md) | 迭代 I1 Tensor 设计基线 | v1.0 已锁定；AR-TEN-01～06 验收完成 |
| [../design/SDD-yatle-v1.0-I1-ops-io.md](../design/SDD-yatle-v1.0-I1-ops-io.md) | 迭代 I1 剩余范围（ops/io/oracle/bench）设计基线 | v1.1 生效（Q-I1-01 已合并）；阶段 1 与阶段 2–4 验收通过；剩余 AR-IO-01/02/03 收口 |
| `.reqmgr/`（项目根） | requirement-manager 导入视图（SR→REQ，AR→task） | 38 需求 / 69 任务；I0 相关需求 active，任务 todo |

## 使用约定

1. **SE 维护**：RDS、SDD、RTM/TRACE、工作令、评审记录、CR 决定；SE 不直接修改产品代码。
2. **Dev 交付**：代码、测试、夹具、基准、文档初稿与《交付说明》（模板见 RDS 附录 A.3）。
3. **追溯**：只改 RDS 的需求表后重跑 `generate_rtm.py`，不要手改 TRACE/RTM 的父项关系；“状态/基线/责任人”等人工列由 SE 按流程维护。
4. **变更**：v1.0 已基线；范围、验收准则、优先级、迭代分配的任何变更必须走 CR（模板见 RDS 附录 A.2），经 SE 影响分析并由 CCB（SE+Dev）确认后生效。设计基线变更同样需 SE 确认/修订 SDD。
5. **当前轮次（I1）**：Tensor 阶段已关闭；按 `WO-I1.md` v1.1 与 `SDD-yatle-v1.0-I1-ops-io.md` v1.0 推进 I1 剩余 ops/io/oracle/bench（先反讲设计基线，阶段 1 修复 OBS-I1-04/05）；交付时提交 `docs/requirements/deliveries/I1-delivery.md`，逐 AR 附证据；澄清问题用 `Q-I1-nn`。
