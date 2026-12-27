# I1 阶段 1 验收报告（AR-OP-01 + OBS-I1-04/05 + AR-INF-07 清单复核）

- 验收对象（commit/tag、交付说明）：PR #6（`dev/i1-ops-elementwise` → `main`）实现提交 `5c5d8a1a8a220481d49c9c4d66e92b976bcc900d`；已由项目所有者合并至 `main`（merge `e91d9ae`，2026-12-27）；交付说明 `docs/requirements/deliveries/I1-delivery.md`（阶段 1）
- 验收日期 / 验收人（SE）：2026-12-27 / Yatle SE
- 验收依据：RDS v1.0 基线（所有者确认记录 `reviews/BR-002.md`）、`SDD-yatle-v1.0-I1-ops-io.md` v1.0、`WO-I1.md` v1.1 阶段 1、`docs/notes/adding-an-op-checklist.md`、`docs/architecture.md`
- 验收范围：AR-OP-01（逐元素 add/sub/mul/div + 标量重载 + 广播）、OBS-I1-04（空张量大维度 `view`/`reshape`）、OBS-I1-05（README 状态同步）、AR-INF-07（首个算子接入清单复核关闭）；不包含 I1 其余 AR 与 I1 整体验收

## 1. 独立复跑与证据核对

- 干净副本：`/tmp/se-pr6` 由 `git archive 5c5d8a1` 生成，独立配置/构建/测试：
  - `dev-debug`、`dev-release`、`ci`、`asan` 四预设 `ctest`：均 **85/85 通过**（asan 预设含 `ASAN_OPTIONS`/`UBSAN_OPTIONS`）；构建日志零 warning/error。
  - `./build/dev-debug/yatle_probe` 退出码 0；`./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s` 退出码 0。
  - 编译命令抽查（`compile_commands.json`）：`-std=c++26 -Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`；无 `using namespace std;`。
  - 依赖边界：`include/ytl` 公共头无内部头引用；`include/ytl/core` 与 `include/ytl/tensor.hpp` 无反向依赖 ops/autograd/nn/data；`src/tensor` 不包含 ops；`src/ops/*` 仅依赖 core/tensor 与内部头；`include/ytl/ytl.h` 已聚合 `ytl/ops.hpp`。
- Oracle 证据：
  - `tests/ops/fixtures/op_oracle_v1.txt` 文件头为 `# backend=torch`、`# torch_version=2.16.0+cpu`，`[case]` 196 个；覆盖 4 种运算的 dtype 矩阵、随机广播、transpose/slice 非连续输入、0 维、空张量广播、标量左右重载、I32 大整数回绕。
  - 在干净副本用独立 venv `/tmp/opencode/oracle-venv/bin/python`（torch 2.16.0+cpu）运行 `tools/oracle/gen_op_fixtures.py`：退出 0，输出 `wrote 196 cases`；生成文件与仓库入库夹具 **逐字节一致**。
  - 系统 Python（无 torch）运行生成脚本：退出码 2 并给出明确错误；`tests/ops/test_elementwise_oracle.cpp` 强制校验 `# backend=torch` 来源头，缺失/其他来源拒绝；容差复用 `tests/tensor/tolerance.hpp`（F32 1e-5/1e-4；F64 1e-12/1e-12；整数/Bool 精确）。
- 定点复核：
  - OBS-I1-04：`zeros({0,1}).view({0, INT64_MAX, INT64_MAX})` 与 `.reshape({INT64_MAX, INT64_MAX, 0})` 成功、`numel==0`；`view({0, INT64_MAX, INT64_MAX, -1})` 仍抛 `ShapeError`；`zeros({0,INT64_MAX,INT64_MAX})` 等既有测试保持通过；`-1` 歧义与非法维度规则未回归。
  - AR-OP-01 抽查：广播、非连续 transpose、0 维、空张量广播、标量左右、Bool 语义、整数 true division 输出 F32、整数回绕与错误上下文均由单测/oracle 通过；与 PyTorch 2.16.0+cpu 实测规则（Bool 减法报错、整数标量保持整数张量 dtype 并回绕、div 整数→F32）一致。
  - OBS-I1-05：`README.md` 已同步 Tensor 复验通过、阶段 1 AR-OP-01/OBS-I1-04/05、ops oracle 步骤与目录结构，与当前仓库一致。
- 远端 CI（GitHub Actions，已核对运行页/API）：
  - PR #6 run `52132772282`：Linux GCC16 Debug/Release + probe（job `161203276675`）与 Linux GCC16 ASan+UBSan（job `161203277110`）均 completed/success。
  - 分支 push run `52132766585`：两 job 均 completed/success。
  - 链接：<https://github.com/luoliawow/yatle/actions/runs/52132772282>、<https://github.com/luoliawow/yatle/actions/runs/52132766585>；CI 未安装/依赖 PyTorch（SE 未下载 artifact 日志逐字节核验）。
- 只读代码审计：SE 侧独立只读审计（源码/夹具/测试/文档核对）未发现阻塞或严重缺陷；代码结构、整数无符号回绕实现（`std::bit_cast`）、广播视图 stride 处理、空张量早退路径与 ASan/UBSan 结果均与 SDD/实现说明一致。

## 2. 逐项结论

| AR / 遗留 | 结论 | 证据核对 | 遗留 |
|---|---|---|---|
| AR-OP-01 | **通过** | 公共 API 位于 `include/ytl/ops/elementwise.hpp` 并通过 `ytl/ops.hpp`/`ytl.h` 聚合；`add/sub/mul/div` 张量广播、`Scalar` 与算术标量左右重载、`promote`/wrapped-scalar 规则、Bool/整数/浮点语义、非连续/0 维/空张量、连续输出、错误上下文均通过单测、196-case PyTorch oracle 与 ASan/UBSan；文档 `docs/notes/i1-ops-semantics.md` 记录规则与偏差 | 无 |
| OBS-I1-04 | **关闭** | `resolve_shape`/`compute_numel` 含 0 维早判零元素、跳过无关极端非零维乘积溢出；`Views.ResolveShapeEmptyExtremeExtents` + SE 定点复现通过；`-1` 歧义保持报错 | 无 |
| OBS-I1-05 | **关闭** | `README.md` 状态/目录/oracle 步骤已同步；`docs/notes/i1-ops-semantics.md` 记录 OBS 修复 | 无 |
| AR-INF-07（I1 段） | **通过（关闭）** | 交付说明 §3 已按 `docs/notes/adding-an-op-checklist.md` 逐项勾选（需求/设计、接口/实现、测试/oracle、Sanitizer、性能记录 N/A、回归、文档收口）；SE 复核清单与实际证据一致 | 无 |

**阶段结论：AR-OP-01 通过；OBS-I1-04/05 关闭；AR-INF-07 复核关闭。WO-I1 阶段 1 验收通过。** 本结论不构成 I1 迭代整体验收；AR-OP-02/03、AR-OP-05、AR-OP-06、AR-IO-01/02/03、AR-PERF-01 待后续阶段交付。

## 3. 观察与建议（非阻塞）

| 编号 | 级别 | 内容 | 建议 |
|---|---|---|---|
| OBS-I1-06 | 轻微（文档） | `docs/requirements/deliveries/I1-delivery.md` §3.3 仍写“CI 结果待本分支 PR 触发后补充”，实际 CI 已全部 success；§1 行状态仍为“待 SE 验收” | Dev 在下一阶段交付时同步交付记录状态与 CI 链接；SE 已在本文件与交付记录中登记本次复验/CI 结果 |
| SUGG-02 | 建议 | `Views.ResolveShapeEmptyExtremeExtents` 放在 `tests/ops/test_elementwise.cpp` 中（内容属 Tensor `view/reshape`）；`gen_op_fixtures.py` 广播用例中有一次可删的 `rhs_shape = lhs_shape.copy()` 覆盖；`docs/requirements/README.md` 的交付记录索引可补 `I1-delivery.md` 行 | 后续整理；不阻塞阶段 1 |

## 4. 需求与 RTM 更新

- 状态变更（RTM）：
  - AR-OP-01：分析 → **完成**；AR-INF-07：开发 → **完成**（接入清单复核关闭）；
  - 父项按卷积更新：SR-SYS-05 → **完成**；IR-09 → **完成**；SR-OP-01 仍为“分析”（AR-OP-02 尚未交付）；IR-06 仍为“分析”（其他 SR/AR 未完成）。
- 新 CR/候选需求：无。
- 下一步：按 `WO-I1.md` 阶段 2 推进 AR-OP-02（neg/pow/exp/log/sqrt/abs）与 AR-OP-03 I1 段（relu/sigmoid/tanh），沿用同一 ops oracle 流水线（`# backend=torch`、C++ 来源头校验、CI 不装 torch）与分支+PR 流程（等待项目所有者合并，SE/Dev 不自行合并）。
