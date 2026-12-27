# 澄清问题记录（Clarifications）

## Q-I1-01：`ytl::log` 命名空间与 `log(Tensor)` 函数命名冲突

- 关联 AR：AR-OP-02（`log` 接口名）；涉及 AR-OP-03、AR-OP-05、AR-OP-06 及后续 ops 的命名空间约定
- 问题描述：`include/ytl/core/log.hpp` 已定义 I0 日志命名空间 `ytl::log`（`ytl::log::info` 等），而 `SDD-yatle-v1.0-I1-ops-io.md` §3.1/§3.3 原要求 `ytl` 命名空间提供 `log(const Tensor&)`；同一作用域无法同时存在命名空间 `ytl::log` 与函数 `ytl::log`，直接声明编译失败。
- 可选方案：
  - A. 一元数学算子放在子命名空间 `ytl::ops`（如 `ytl::ops::log`），并把 `neg/pow/exp/sqrt/abs` 等新 ops 统一到 `ytl::ops`；
  - B. 仅将 `log` 改名（如 `ytl::natural_log` / `ytl::log_tensor`），其余仍在 `ytl`；
  - C. 修改 I0 既有 `ytl::log` 日志命名空间（破坏已验收 I0 API，需 CR）。
- Dev 建议：A（统一 `ytl::ops` 子命名空间避免与既有 `ytl::log` 冲突；已交付 elementwise 的兼容处理请 SE 明确）。
- 是否阻塞：是（阻塞 AR-OP-02 的 `log` 接口与测试最终命名；`neg/pow/exp/sqrt/abs` 与激活可先按 SDD 推进）。
- **SE 答复（2026-12-27）**：采纳 **A（细化）**，不采用 B/C（不改 I0 已验收日志 API，不引入与 PyTorch 不一致的 `natural_log` 等别名）：
  1. **新增 ops 公共函数统一置于 `namespace ytl::ops`**：AR-OP-02 为 `ytl::ops::neg`、`ytl::ops::pow`、`ytl::ops::exp`、`ytl::ops::log`、`ytl::ops::sqrt`、`ytl::ops::abs`；AR-OP-03 为 `ytl::ops::relu`、`ytl::ops::sigmoid`、`ytl::ops::tanh`；AR-OP-05 为 `ytl::ops::matmul`；AR-OP-06 为 `ytl::ops::sum`、`mean`、`max`、`min`、`argmax`。后续新增 ops（含 I2+）默认沿用 `ytl::ops`。
  2. **已交付 elementwise 兼容处理**：PR #6 已合并的 `ytl::add/sub/mul/div` 保留在 `namespace ytl`（不重命名、不迁移、不移除已有签名），并在 `namespace ytl::ops` 通过 `using ::ytl::add; using ::ytl::sub; using ::ytl::mul; using ::ytl::div;` 导出别名，使调用方可统一使用 `ytl::ops::add` 等；`ytl::add` 等原调用保持有效。
  3. **I0 日志命名空间 `ytl::log` 保持不变**（`ytl::log::error/warn/info/debug` 等原 API 不动）；无须 CR，因为不改 RDS 需求范围/验收准则/迭代分配，仅在设计基线内澄清命名空间约定。
  4. **接口名明确**：`log(Tensor)` 使用 `ytl::ops::log`（声明于 `include/ytl/ops/unary.hpp` / 聚合头 `ytl/ops.hpp` / `ytl/ytl.h`）；测试与文档不得再写 `ytl::log(const Tensor&)`。
  5. 与 PyTorch 对齐的数值/边界语义、`pow` 标量指数与广播等其余约定不变；本澄清不改变 AR-OP-02 的验收证据要求。
- 决定记录位置：`docs/design/SDD-yatle-v1.0-I1-ops-io.md` v1.1（§0 修订记录、§3.1、§3.2～§3.6）；本文件；变更分支 `docs/q-i1-01-ops-namespace`（PR 见仓库，等待所有者合并）。
