# YATLE v1.0 需求管理工件索引

> 产品命名：**yatle**（YATLE — Yet Another Tensor Learning Engine；自指读法 *YATLE's a Tensor Learning Engine*），C++ 命名空间 **`ytl`**；决策见 [ADR-0000](../adr/ADR-0000-product-name.md)。
> 当前阶段（**2026-12-27 基线暂缓**）：**待项目所有者评审（基线暂缓）**。项目所有者本人指出 RDS 尚未经其评审确认，原 BR-001 中“Dev 确认/Dev ✓”并非所有者本人签署，BR-001 不生效（见 [reviews/BR-001-correction.md](reviews/BR-001-correction.md)）。**暂停 I1 及后续任何开发/验收推进，不再新增基线或下发工作令**。此前 I0/I1 Tensor 的交付、验收、复验与工作令记录仅为历史实施/自检记录，不作为生效基线、验收结论或当前指令；RDS 审阅指南见 [reviews/RDS-v1.0-review-guide.md](reviews/RDS-v1.0-review-guide.md)。
> 角色：SE 负责需求基线、设计基线与验收；Dev（项目所有者）负责实现与证据。

| 工件 | 用途 | 当前状态 / 下一步 |
|---|---|---|
| [RDS-yatle-v1.0.md](RDS-yatle-v1.0.md) | 需求设计说明书：IR/SR/AR、架构约束、验证策略、SE-Dev 工作模式、模板 | **v1.0-RC3 评审稿；待项目所有者评审（基线暂缓）**；变更/CR 流程未生效 |
| [TRACE-yatle-v1.0.md](TRACE-yatle-v1.0.md) | 自动生成的 IR→SR、SR→AR 追溯矩阵与迭代分布 | 已生成（待评审提案）；IR=10、SR=38、AR=69，无孤儿项；状态待所有者评审 |
| [RTM-yatle-v1.0.csv](RTM-yatle-v1.0.csv) | 需求台账：层级、摘要、父项、类型、优先级、迭代、验收证据、基线、状态、责任人 | 基线列：**待所有者评审（基线暂缓）**；状态列为历史实施/自检记录，不构成生效验收结论 |
| [generate_rtm.py](generate_rtm.py) | 从 RDS 需求表校验并生成 TRACE/RTM | 修改 RDS 后运行：`python generate_rtm.py`（会重置状态列；当前默认基线列为待所有者评审/暂缓） |
| [reviews/RDS-v1.0-review-guide.md](reviews/RDS-v1.0-review-guide.md) | 面向项目所有者的 RDS 审阅指南（章节路径/关键决策点/待确认项） | 已提供；供项目所有者本人评审 |
| [reviews/BR-001-correction.md](reviews/BR-001-correction.md) | 基线状态纠正记录（BR-001-CORR-01） | BR-001 未生效；v1.0 基线暂缓；暂停 I1 及后续推进 |
| [work-orders/WO-I0.md](work-orders/WO-I0.md) | 迭代 0 工作令：准备与工具链（AR-INF-01～08） | 历史执行记录；基线暂缓后不作为生效指令（待所有者评审） |
| [work-orders/WO-I1.md](work-orders/WO-I1.md) | 迭代 1 工作令：Tensor 复验 + I1 剩余 ops/io/oracle/bench | **暂停/待所有者评审**；不再下发新工作令 |
| [reviews/BR-001.md](reviews/BR-001.md) | BR-001 原评审记录与 Q-BR 答复 | **历史记录，未生效**：未经项目所有者本人签署，原“通过/已关闭”不成立 |
| [reviews/AR-I0.md](reviews/AR-I0.md) | I0 验收报告（含 AR-INF-01～08 结论与 OBS） | 历史自检记录；待所有者评审基线后确认 |
| [reviews/AR-I1-tensor.md](reviews/AR-I1-tensor.md) | I1 Tensor 阶段首轮验收报告（AR-TEN-01～06） | 历史记录；待所有者评审基线后确认 |
| [reviews/AR-I1-tensor-recheck.md](reviews/AR-I1-tensor-recheck.md) | I1 Tensor 阶段复验报告（PR #2，BUG-001～007） | 历史自检记录；待所有者评审基线后确认 |
| [deliveries/I0-delivery.md](deliveries/I0-delivery.md) | I0 交付记录（SE 补登记） | 历史记录；待所有者评审 |
| [deliveries/I1-tensor-delivery.md](deliveries/I1-tensor-delivery.md) | I1 Tensor 交付记录（SE 补登记） | 历史记录；待所有者评审 |
| [../design/SDD-yatle-v1.0-I0.md](../design/SDD-yatle-v1.0-I0.md) | 迭代 I0 设计说明书 | 评审稿（设计基线暂缓，待所有者评审） |
| [../design/SDD-yatle-v1.0-basic-feature.md](../design/SDD-yatle-v1.0-basic-feature.md) | 底层公共框架与环境设计说明书 | 评审稿（设计基线暂缓，待所有者评审） |
| [../design/SDD-yatle-v1.0-I1-tensor.md](../design/SDD-yatle-v1.0-I1-tensor.md) | 迭代 I1 Tensor 设计说明书 | 评审稿（设计基线暂缓，待所有者评审） |
| [../design/SDD-yatle-v1.0-I1-ops-io.md](../design/SDD-yatle-v1.0-I1-ops-io.md) | 迭代 I1 剩余范围（ops/io/oracle/bench）设计说明书 | 评审稿（设计基线暂缓，待所有者评审；不作为开工依据） |
| `.reqmgr/`（项目根） | requirement-manager 导入视图（SR→REQ，AR→task） | 派生视图，未随基线暂缓同步；以 RDS/RTM 为准 |

## 使用约定

1. **SE 维护**：需求/设计文档、RTM/TRACE、工作令、评审记录、CR 影响分析；SE 不直接修改产品代码，不代项目所有者签署基线/BR/验收。
2. **项目所有者评审与签署**：基线、范围、验收准则、迭代分配须经项目所有者本人评审确认并签署；代理/自动化不得代签。
3. **Dev 交付**：代码、测试、夹具、基准、文档初稿与《交付说明》（模板见 RDS 附录 A.3）。
4. **追溯**：只改 RDS 的需求表后重跑 `generate_rtm.py`，不要手改 TRACE/RTM 的父项关系；人工列由 SE 按流程维护。当前基线暂缓，`generate_rtm.py` 默认输出基线列“待所有者评审（基线暂缓）”。
5. **当前状态（暂停推进）**：v1.0 基线暂缓，**暂停 I1 及后续任何开发/验收推进，不再新增基线或下发工作令**；范围/验收/迭代分配变更待项目所有者评审确认后再恢复 CR/CCB 流程。请项目所有者先审阅 [reviews/RDS-v1.0-review-guide.md](reviews/RDS-v1.0-review-guide.md) 与 `RDS-yatle-v1.0.md`（v1.0-RC3）。
