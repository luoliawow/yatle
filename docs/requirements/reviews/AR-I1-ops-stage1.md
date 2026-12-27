# I1 阶段 1 验收报告（AR-OP-01 + OBS-I1-04/05 + AR-INF-07 清单复核）

- 验收对象（commit/tag、交付说明）：PR #6（`dev/i1-ops-elementwise` → `main`）实现提交 `5c5d8a1a8a220481d49c9c4d66e92b976bcc900d`；已由项目所有者合并至 `main`（merge `e91d9ae`，2026-12-27）；交付说明 `docs/requirements/deliveries/I1-delivery.md`（阶段 1）
- 验收日期 / 验收人（SE）：2026-12-27 / Yatle SE（含 SE 侧只读代码审计复核）
- 验收依据：RDS v1.0 基线（所有者确认记录 `reviews/BR-002.md`）、`SDD-yatle-v1.0-I1-ops-io.md` v1.0、`WO-I1.md` v1.1 阶段 1、`docs/notes/adding-an-op-checklist.md`、`docs/architecture.md`
- 验收范围：AR-OP-01（逐元素 add/sub/mul/div + 标量重载 + 广播）、OBS-I1-04（空张量大维度 `view`/`reshape`）、OBS-I1-05（README 状态同步）、AR-INF-07（首个算子接入清单复核）；不包含 I1 其余 AR 与 I1 整体验收

## 0. 验收结论摘要

- **阶段 1 验收：不通过（回退“开发”）**。实现代码未发现功能性缺陷，OBS-I1-04/05 修复正确且验证通过；但 **oracle 夹具存在验收证据缺陷（BUG-002）**：交付/说明声称的 0 维 oracle 用例实际全部是 shape `[1]` 的一维张量，夹具中没有任何真正的 0 维张量或空 `result_shape` 用例；同时若干 oracle 覆盖声明（`narrow`/`expand`/`permute`/`unsqueeze`、左侧 `add`/`mul` 标量重载、NaN/Inf 等特殊值）与夹具不符。按 RDS §7.3 登记 BUG 并回退“开发”，修复并重新生成夹具后复审。
- **OBS-I1-04 / OBS-I1-05：关闭**（修复与独立复现通过）。
- **AR-INF-07：暂不关闭**（随 AR-OP-01 修复复审后再复核关闭）。

## 1. 独立复跑与证据核对

- 干净副本：`/tmp/se-pr6` 由 `git archive 5c5d8a1` 生成，独立配置/构建/测试：
  - `dev-debug`、`dev-release`、`ci`、`asan` 四预设 `ctest`：均 **85/85 通过**（asan 预设含 `ASAN_OPTIONS`/`UBSAN_OPTIONS`）；构建日志零 warning/error。
  - `./build/dev-debug/yatle_probe` 退出码 0；`./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s` 退出码 0。
  - 编译命令抽查（`compile_commands.json`）：`-std=c++26 -Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`；无 `using namespace std;`。
  - 依赖边界：`include/ytl` 公共头无内部头引用；`include/ytl/core` 与 `include/ytl/tensor.hpp` 无反向依赖 ops/autograd/nn/data；`src/tensor` 不包含 ops；`src/ops/*` 仅依赖 core/tensor 与内部头；`include/ytl/ytl.h` 已聚合 `ytl/ops.hpp`。
- Oracle 证据（发现缺陷）：
  - `tests/ops/fixtures/op_oracle_v1.txt` 文件头为 `# backend=torch`、`# torch_version=2.16.0+cpu`，`[case]` 196 个；覆盖 4 种运算的 dtype 矩阵、广播、transpose/slice 非连续输入、标量左右重载、I32 大整数回绕。
  - 在干净副本用独立 venv `/tmp/opencode/oracle-venv/bin/python`（torch 2.16.0+cpu）运行 `tools/oracle/gen_op_fixtures.py`：退出 0，**输出与入库夹具逐字节一致**（脚本可复现、来源为真实 PyTorch）。
  - 系统 Python（无 torch）运行生成脚本：退出码 2；C++ 测试强制校验 `# backend=torch` 来源头；容差复用 `tests/tensor/tolerance.hpp`。
  - **缺陷核实（BUG-002）**：`tools/oracle/gen_op_fixtures.py` 的 `make_tensor()` 仅在 `tuple(shape)` 为真时 `reshape`，传入 `shape=[]`（0 维）时跳过 reshape，`torch.tensor([2.5])` 保持 shape `[1]`。夹具中 4 个 `*_zero_dim` case 的 `lhs_shape`/`rhs_shape`/`result_shape` 全部为 `1`；全文 `result_shape=` 为空的行数为 **0**；`lhs_via`/`rhs_via` 只有 `transpose`/`slice`（无 `narrow`/`expand`/`permute`/`unsqueeze`）；`scalar_side=left` 中 `add`/`mul` 为 0 条；无 `nan`/`inf` 特殊值用例。因此 RDS SR-OP-01 要求的“前向 oracle 通过（随机 shape 含广播、非连续、0 维）”中的**0 维 oracle 实际未覆盖**，且 notes/交付说明的覆盖声明不实。
- 定点复核（通过项）：
  - OBS-I1-04：`zeros({0,1}).view({0, INT64_MAX, INT64_MAX})` 与 `.reshape({INT64_MAX, INT64_MAX, 0})` 成功、`numel==0`；`view({0, INT64_MAX, INT64_MAX, -1})` 仍抛 `ShapeError`；`zeros({0,INT64_MAX,INT64_MAX})` 等既有测试保持通过；`-1` 歧义与非法维度规则未回归。
  - AR-OP-01 实现抽查：广播、非连续 transpose、真实 0 维手写用例（`mul(0d, 0d)`）、空张量广播、标量左右、Bool 语义、整数 true division 输出 F32、整数回绕与错误上下文均由单测通过；与 PyTorch 2.16.0+cpu 实测规则（Bool 减法报错、整数标量保持整数张量 dtype 并回绕、div 整数→F32 且除零返回 Inf/NaN）一致。
  - OBS-I1-05：`README.md` 已同步 Tensor 复验通过、阶段 1 AR-OP-01/OBS-I1-04/05、ops oracle 步骤与目录结构；仍有少量索引/状态细节见 OBS-I1-06/SUGG-02。
- 远端 CI（GitHub Actions，已核对运行页/API）：
  - PR #6 run `52132772282`：Linux GCC16 Debug/Release + probe（job `161203276675`）与 Linux GCC16 ASan+UBSan（job `161203277110`）均 completed/success。
  - 分支 push run `52132766585`：两 job 均 completed/success。
  - 链接：<https://github.com/luoliawow/yatle/actions/runs/52132772282>、<https://github.com/luoliawow/yatle/actions/runs/52132766585>；CI 未安装/依赖 PyTorch（SE 未下载 artifact 日志逐字节核验）。
- 只读代码审计：SE 侧独立只读审计确认核心实现无功能性缺陷、OBS-I1-04 修复正确；发现 oracle 覆盖缺陷 BUG-002 与若干覆盖/文档缺口（见 §3）。

## 2. 逐项结论

| AR / 遗留 | 结论 | 证据核对 | 遗留 |
|---|---|---|---|
| AR-OP-01 | **不通过**（回退“开发”） | 公共 API 位于 `include/ytl/ops/elementwise.hpp` 并通过 `ytl/ops.hpp`/`ytl.h` 聚合；`add/sub/mul/div` 张量广播、`Scalar` 与算术标量左右重载、`promote`/wrapped-scalar 规则、非连续/空张量、连续输出、错误上下文通过单测与 ASan/UBSan；实现未发现功能缺陷。**但** PyTorch oracle 缺失真实 0 维用例（BUG-002），且 notes/交付说明声称的覆盖与夹具不符；RDS SR-OP-01 要求的 0 维/非连续等 oracle 证据不足 | BUG-002（oracle 覆盖缺陷） |
| OBS-I1-04 | **关闭** | `resolve_shape`/`compute_numel` 含 0 维早判零元素、跳过无关极端非零维乘积溢出；`Views.ResolveShapeEmptyExtremeExtents` + SE 定点复现通过；`-1` 歧义保持报错 | 无（测试归属建议见 SUGG-02） |
| OBS-I1-05 | **关闭** | `README.md` 状态/目录/oracle 步骤已同步；`docs/notes/i1-ops-semantics.md` 记录 OBS 修复 | 无（索引细节见 SUGG-02） |
| AR-INF-07（I1 段） | **暂不关闭（保持“开发”）** | 交付说明 §3 已按 `docs/notes/adding-an-op-checklist.md` 逐项勾选；但 checklist 证据项（oracle 覆盖/CI 记录）需随 BUG-002 修复更新，SE 将在 AR-OP-01 复审通过后复核关闭 | 待 BUG-002 修复复审 |

**阶段结论：WO-I1 阶段 1 验收不通过（BUG-002），AR-OP-01/AR-INF-07 回退/保持“开发”；OBS-I1-04/05 关闭。** 本结论不构成 I1 迭代整体验收；AR-OP-02/03、AR-OP-05、AR-OP-06、AR-IO-01/02/03、AR-PERF-01 待后续阶段交付。

## 3. 缺陷与发现清单

| 编号 | 严重级别 | 关联 AR | 现象与复现 | 建议修复 / 期限 |
|---|---|---|---|---|
| BUG-002 | **严重（阻塞验收）** | AR-OP-01、AR-INF-07 | **Oracle 0 维用例实际不是 0 维，且覆盖声明与夹具不符**。`tools/oracle/gen_op_fixtures.py` `make_tensor()`（约 74–79 行）仅在 `tuple(shape)` 为真时 `reshape`；`shape=[]` 时跳过，`torch.tensor([2.5])` 保持 shape `[1]`。夹具 4 个 `*_zero_dim` case（如 `op_add_F32_F64_zero_dim`）`lhs_shape=1`/`rhs_shape=1`/`result_shape=1`；全文无 `result_shape=` 为空的 case；`docs/notes/i1-ops-semantics.md:34` 与 `deliveries/I1-delivery.md:30` 声称有 0 维 oracle 覆盖不实 | Dev；立即修复并提交复审：`make_tensor` 对所有 shape 都 `reshape(tuple(shape))`（含空 tuple）；重新生成夹具（真实 0 维 `result_shape=` 空与 `lhs_shape`/`rhs_shape` 空）；C++ oracle 测试增加夹具类别/来源断言（至少存在真实 0 维结果、非连续、广播、空张量、标量等）；更新 notes/交付说明的覆盖声明并补真实 0 维测试（含 0 维 broadcast 与标量重载）；重跑四预设与 CI |
| BUG-003 | 一般（覆盖缺口） | AR-OP-01、AR-IO-03 | oracle 未覆盖 `narrow`/`expand`/`permute`/`unsqueeze`（`lhs_via`/`rhs_via` 只有 `transpose`/`slice`）；无 `rhs` rank > `lhs` rank 的广播用例；无“非连续+广播”、无“混合 dtype+广播”；左侧 `add`/`mul` 标量重载 0 条；无 `nan`/`inf` 特殊值用例（无 NaN 传播、`0/0 -> NaN`、浮点除零/溢出用例）；生成脚本有被覆盖的死代码 `rhs_shape = lhs_shape.copy()`，`torch.manual_seed` 未实际用于随机输入 | Dev；随 BUG-002 一并补齐：增加 expand（stride 0）/narrow/permute/unsqueeze、rhs 高 rank 广播、非连续+广播、混合 dtype 广播、左侧 add/mul（Scalar 与算术模板）、NaN/±Inf/0/0/负零/溢出用例；修正生成脚本死代码；更新 notes 覆盖声明（不得声称未覆盖的项） |
| BUG-004 | 轻微（文档/契约） | AR-OP-01 | `docs/notes/i1-ops-semantics.md:17`/交付说明未明确整数 true division 除零行为；SDD §3.1 写“整数除法/取模除零应抛异常（按 PyTorch 实测）”，但 PyTorch 2.16 AR-OP-01 的 true division 返回 IEEE F32 Inf/NaN 不抛异常（`torch.div(int32[1,0,-1], int32[0,0,0]) -> [inf,nan,-inf]`）；实现已对齐 PyTorch 但说明需明确 | Dev；notes/交付说明明确“true division 整数输入输出 F32，除零按 IEEE 产生 ±Inf/NaN 不抛异常”（与 SDD §3.1 的整数取模/整除余留条款区分）；补 `0/0 -> NaN` 测试 |
| SUGG-02 | 建议 | — | `Views.ResolveShapeEmptyExtremeExtents` 位于 `tests/ops/test_elementwise.cpp`（属 Tensor 测试）；建议移 `tests/tensor/test_views.cpp` 并补非空 `view({INT64_MAX,INT64_MAX})` 仍报溢出与中间 0 维 `{INT64_MAX,0,INT64_MAX}` 用例；`tests/ops` 跨模块 include `../tensor/tolerance.hpp`（SDD 建议集中 `tests/tolerance.hpp` 或文档说明）；oracle 测试仅断言 `>=100` 未断言精确/类别覆盖；`elementwise.hpp` 算术标量模板接受 `uint64_t`/`long double` 等宽度超出 `Scalar` 的类型（`make_scalar` 截断；PyTorch 对部分 uint 类型直接报错） | 后续整理/随 BUG-002 修复；不阻塞 |
| OBS-I1-06 | 轻微（文档） | — | 交付说明原 §3.3 写“CI 结果待补充”，§1 行状态“待 SE 验收”；README/architecture 的模块/target/文档索引尚未同步 operations 进展；交付说明未记录实现 commit 与 CI 运行链接（SE 已在 PR #7 复核记录补充，Dev 下一版交付说明同步） | Dev 在修复交付时同步更新交付说明 commit/CI/覆盖率声明、README/architecture 必要处；不阻塞 |

## 4. 已验证通过项与未覆盖区域

- 已验证（实现/OBS 修复）：广播右对齐与 0/1 维处理；输出新建连续 Tensor；空张量早退不访问数据；非连续/广播视图保留 storage_offset 与逻辑遍历；标量左右顺序；Bool add/mul 逻辑 OR/AND、Bool sub 抛 `DTypeError`；除法提升至 F32；整数 add/sub/mul 无符号回绕 + `std::bit_cast` 无 UB；OBS-I1-04 `resolve_shape`/`compute_numel` 零维早判与 `-1` 歧义保持；CI 两 job success；ASan/UBSan 通过。
- 未覆盖/待验证：真实 0 维 oracle/标量重载/特殊值（BUG-002/003 修复后复验）；safetensors/其他 ops 属后续阶段。

## 5. 需求与 RTM 更新

- 状态变更（RTM）：
  - AR-OP-01：保持/回退 **开发**（阶段 1 不通过，BUG-002）；
  - AR-INF-07：保持 **开发**（接入清单待 AR-OP-01 复审后复核关闭）；
  - SR-SYS-05、IR-09 保持 **开发**；SR-OP-01 保持 **分析**（AR-OP-02 未交付）；其余状态不变。
- 新 BUG：BUG-002（严重，oracle 0 维证据缺陷）、BUG-003（一般，覆盖缺口）、BUG-004（轻微，文档/契约说明）。
- 下一步：Dev 修复 BUG-002～004 并重新生成 `# backend=torch` 夹具（保留来源头强校验）后提交复审；SE 复验通过后再关闭 AR-OP-01/AR-INF-07 并更新 RTM/TRACE。后续阶段 2（AR-OP-02/03）可在修复同期按 `WO-I1` 推进，但阶段 1 结论以修复复审为准。
