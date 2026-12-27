# YATLE v1.0 需求管理工件索引

> 产品命名：**yatle**（YATLE — Yet Another Tensor Learning Engine；自指读法 *YATLE's a Tensor Learning Engine*），C++ 命名空间 **`ytl`**；决策见 [ADR-0000](../adr/ADR-0000-product-name.md)。
> 当前阶段：**RDS v1.0 已基线（BR-001 通过，2026-12-27）**；I0 已验收（AR-INF-01～06、08 完成；AR-INF-07 跨入 I1）；I1 Tensor 已合并（AR-TEN-02/06 验收通过；AR-TEN-01/03/04/05 因 BUG-001 回退开发）；WO-I1 生效，I1 剩余范围进行中。
> 角色：SE 负责需求基线、设计基线与验收；Dev（项目所有者）负责实现与证据。

| 工件 | 用途 | 当前状态 / 下一步 |
|---|---|---|
| [RDS-yatle-v1.0.md](RDS-yatle-v1.0.md) | 需求设计说明书：IR/SR/AR、架构约束、验证策略、SE-Dev 工作模式、模板 | **v1.0 基线版**；变更须走 CR |
| [TRACE-yatle-v1.0.md](TRACE-yatle-v1.0.md) | 自动生成的 IR→SR、SR→AR 追溯矩阵与迭代分布 | 已生成；IR=10、SR=38、AR=69，无孤儿项 |
| [RTM-yatle-v1.0.csv](RTM-yatle-v1.0.csv) | 需求台账：层级、摘要、父项、类型、优先级、迭代、验收证据、基线、状态、责任人 | 基线 v1.0；I0 的 AR-INF 已进入开发；后续由 SE 在验收后更新状态 |
| [generate_rtm.py](generate_rtm.py) | 从 RDS 需求表校验并生成 TRACE/RTM | 修改 RDS 后运行：`python generate_rtm.py`（注意保留人工列） |
| [work-orders/WO-I0.md](work-orders/WO-I0.md) | 迭代 0 工作令：准备与工具链（AR-INF-01～08） | 已完成验收（见 `AR-I0.md`） |
| [work-orders/WO-I1.md](work-orders/WO-I1.md) | 迭代 1 工作令：Tensor 复验 + I1 剩余 ops/io/oracle/bench | **v1.0 生效** |
| [reviews/BR-001.md](reviews/BR-001.md) | BR-001 基线评审记录与 Q-BR 答复 | 已关闭：评审通过，基线 v1.0 |
| [reviews/AR-I0.md](reviews/AR-I0.md) | I0 验收报告（含 AR-INF-01～08 结论与 OBS） | 已出具：7 项通过/完成，AR-INF-07 跨 I1 |
| [reviews/AR-I1-tensor.md](reviews/AR-I1-tensor.md) | I1 Tensor 阶段验收报告（AR-TEN-01～06） | 已出具：AR-TEN-02/06 通过；AR-TEN-01/03/04/05 不通过（BUG-001） |
| [deliveries/I0-delivery.md](deliveries/I0-delivery.md) | I0 交付记录（SE 补登记） | 待 Dev 确认 |
| [deliveries/I1-tensor-delivery.md](deliveries/I1-tensor-delivery.md) | I1 Tensor 交付记录（SE 补登记） | 待 Dev 确认 |
| [../design/SDD-yatle-v1.0-I0.md](../design/SDD-yatle-v1.0-I0.md) | 迭代 I0 设计说明书（设计基线） | v1.0 已锁定；Dev 按此实现并提交交付说明 |
| `.reqmgr/`（项目根） | requirement-manager 导入视图（SR→REQ，AR→task） | 38 需求 / 69 任务；I0 相关需求 active，任务 todo |

## 使用约定

1. **SE 维护**：RDS、SDD、RTM/TRACE、工作令、评审记录、CR 决定；SE 不直接修改产品代码。
2. **Dev 交付**：代码、测试、夹具、基准、文档初稿与《交付说明》（模板见 RDS 附录 A.3）。
3. **追溯**：只改 RDS 的需求表后重跑 `generate_rtm.py`，不要手改 TRACE/RTM 的父项关系；“状态/基线/责任人”等人工列由 SE 按流程维护。
4. **变更**：v1.0 已基线；范围、验收准则、优先级、迭代分配的任何变更必须走 CR（模板见 RDS 附录 A.2），经 SE 影响分析并由 CCB（SE+Dev）确认后生效。设计基线变更同样需 SE 确认/修订 SDD。
5. **当前轮次（I1）**：先关闭 BUG-001（真实 PyTorch 离线 oracle 复核 Tensor）与文档遗留，再按 `WO-I1.md` 执行 I1 剩余范围；交付时提交 `docs/requirements/deliveries/I1-delivery.md`，逐 AR 附证据；澄清问题用 `Q-I1-nn`。
