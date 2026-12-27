# 新增算子接入清单（Adding an Op Checklist）

适用范围：I1 起每个新增算子/数据类型/设备后端接入时逐项核对；I0 仅建立骨架，第一个算子（AR-OP-01）交付时实际使用并复核。

## 1. 需求与设计

- [ ] 关联需求：明确父 SR/AR 编号、迭代与验收准则（RDS/RTM）。
- [ ] 设计：确认输入/输出 shape、dtype、device、广播/归约维度、keepdim、标量重载与边界语义（含空张量、0 维、非连续视图）。
- [ ] 与 PyTorch 语义对照；任何已知偏差记录到文档与偏差清单，并有对应测试或说明。
- [ ] 如涉及基线范围变化，先走 CR；不得自行改验收准则/夹具期望值。

## 2. 接口与实现

- [ ] 公共头位于 `include/ytl/` 对应模块（如 `include/ytl/ops/...`），实现位于 `src/`；遵守 `core→tensor→ops→autograd→nn` 依赖方向，无循环/反向依赖。
- [ ] 输入校验：shape 可广播/维度匹配、dtype 支持与提升、device 一致、索引范围；非法输入抛出 `ShapeError`/`DTypeError`/`DeviceError`/`IndexError` 并包含 op/shape/dtype 上下文。
- [ ] 前向 kernel：相对 I1 naive 基线实现行为正确；支持非连续输入/0 维/空张量；不读取未初始化内存。
- [ ] 输出分配走 `core/storage` / Tensor 工厂，不绕过统一 RNG（随机算子使用 `ytl::rng`）。
- [ ] 如可微：反向节点、广播梯度归约、与其他算子组合；处理 `no_grad`/版本计数等 autograd 约束（I2 起）。

## 3. 测试与验收证据

- [ ] 单测：正常路径、边界值、错误用例（shape/dtype/device/索引）、非连续/0 维/空张量、标量重载。
- [ ] Oracle 对拍：固定输入/夹具入库（离线 PyTorch 工具链生成，CI 不装 torch），容差集中管理；夹具期望值不得由 Dev 单方面修改。
- [ ] Gradcheck（可微算子）：覆盖广播/非连续/0 维/keepdim 等；通过解析梯度与数值梯度比对。
- [ ] Sanitizer：ASan+UBSan 通过，无泄漏/越界/UB。
- [ ] 性能记录：基准命令、环境、结果与基线对比（I1 起按 AR-PERF-01 要求）。
- [ ] 回归：`ctest` 全量通过；CI 绿灯；无 flaky 测试。

## 4. 文档与收口

- [ ] 接入清单在 PR/交付说明中勾选完成；新增公共 API、偏差、已知限制入文档/README/教程。
- [ ] 更新 RTM/证据索引（由 SE 维护基线字段；Dev 提供证据路径与提交哈希）。
- [ ] 交付说明列明验证命令、日志/报告路径与关键设计取舍。
