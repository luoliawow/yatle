# I1 Tensor 阶段复验报告（PR #2，BUG-001～007 关闭复验）

> **基线状态更正（2026-12-27）**：RDS v1.0 基线暂缓（原 BR-001 未经项目所有者本人签署，见 [BR-001-correction.md](BR-001-correction.md)）；暂停 I1 及后续开发/验收推进，不再新增基线与工作令。本复验报告中的“通过/完成/RTM 更新”仅为基线暂缓前的 SE 历史自检记录，**不构成生效验收结论**；代码与夹具作为历史实施保留，待项目所有者本人评审基线后决定是否确认或重审。

- 复验对象（commit/tag、交付说明）：PR #2（`fix/i1-tensor-review` → `main`）merge `4d9cabb`；提交 `ce21832`（fix(tensor): resolve SE review findings with PyTorch oracle）、`d462d48`/`c552a65`（交付/CI 记录）；首轮对象见 `AR-I1-tensor.md`（PR #1 merge `0632666`）；交付记录见 `docs/requirements/deliveries/I1-tensor-delivery.md` §5（待 Dev 最终署名）
- 复验日期 / 复验人（SE）：2026-12-27 / Yatle SE
- 复验依据：RDS v1.0、`SDD-yatle-v1.0-I1-tensor.md` v1.0、`AR-I1-tensor.md`（BUG-001～007）、`WO-I1.md` v1.0 阶段 0
- 复验范围：I1 Tensor 模块（AR-TEN-01～06）首轮不通过项与遗留项；I1 其余 ops/io/bench 不在本次复验范围

## 1. 独立复跑与证据核对

- 干净副本：`/tmp/se-pr2` 由 `git archive HEAD`（`main` = `4d9cabb`）生成，复跑：
  - `dev-debug`、`dev-release`、`ci`、`asan` 四预设配置/构建/`ctest`：均 **79/79 通过**（`asan` 预设含 `ASAN_OPTIONS`/`UBSAN_OPTIONS`）；构建日志零 warning/error。
  - `./build/dev-debug/yatle_probe` 退出码 0；`./build/dev-debug/yatle_bench_smoke --benchmark_min_time=0.01s` 退出码 0。
  - 编译/链接配置、`-std=c++26 -Wall -Wextra -Wpedantic -Werror`、无 `-ffast-math`、实验开关全关基线与首轮一致；无 `using namespace std;`/公共头引用内部头/反向依赖。
- Oracle 证据：
  - `tests/tensor/fixtures/tensor_oracle_v1.txt` 文件头为 `# backend=torch`，`[case]` 90 个（51 → 90），覆盖 empty/rand/randn/from_blob/from_vector/item、0 维/空视图组合、F64→F32 溢出、I64→I32 回绕、空张量非零 start narrow/slice 等。
  - 在干净副本中用独立 venv `/tmp/opencode/oracle-venv/bin/python`（torch `2.16.0+cpu`，仓库外、不在 CI）运行 `tools/oracle/gen_tensor_fixtures.py`：退出 0，输出 `using torch backend`；生成文件与仓库入库夹具 **逐字节一致**（`diff -q` 无差异）。
  - `tests/tensor/test_oracle.cpp` 强制要求 `# backend=torch` 头，遇到 `reference-fallback` 或缺失来源头会抛错拒绝；`rand/randn/empty` 只校验元数据并跳过逐值比较，其余按容差比较。
  - 系统 Python 不安装 torch；CI workflow 仍未安装/依赖 PyTorch。
- 缺陷复现用例（在干净副本编译运行）：空张量 `zeros({2,0,3}).narrow(0,1,1)`、`slice(0,1,2)` 均成功且 `data_ptr()==nullptr`；`from_vector<double>({1e300,-1e300,DBL_MAX},{3},F32)` 输出 `[inf,-inf,inf]`，NaN/Inf 保留；`promote(DType(99), F32)` 抛 `DTypeError`（op=promote，含数值 99）；`zeros({0,INT64_MAX,INT64_MAX})` 构造成功且 strides `{INT64_MAX,INT64_MAX,1}`；`slice(..., step=INT64_MAX)` 单元素结果成功；`Storage::allocate(16, DType(99))` 消息含 `Unknown(99)`。
- 远端 CI（GitHub Actions 运行页核对）：
  - PR #2 run `52129173118`：Linux GCC16 Debug/Release + probe、Linux GCC16 ASan+UBSan 两个 job 均 completed/success。
  - merge commit `4d9cabb` push run `52129626184`：两个 job 均 completed/success。
  - 链接：<https://github.com/luoliawow/yatle/actions/runs/52129173118>、<https://github.com/luoliawow/yatle/actions/runs/52129626184>（SE 核对运行页结论与 workflow 配置，未下载 artifact 逐字节核验）。
- 文档同步核对：`README.md`、`docs/environment.md`、`docs/architecture.md`、`docs/notes/dtype-promotion.md`、`docs/notes/i1-tensor-semantics.md`、`docs/notes/devlog-0001.md`/`devlog-0002.md` 已更新至 Tensor 修复后状态；`i1-tensor-semantics.md` §3 记录浮点→整数边界值与 PyTorch 的已知偏差并由单测固定，§7 记录 `backend=torch` 90 cases 与覆盖；无虚假 CI/oracle 声明。

## 2. BUG / 观察项关闭核对

| 编号 | 首轮问题 | 复验结论 | 核对依据 |
|---|---|---|---|
| BUG-001 | oracle 夹具为 `reference-fallback`，无真实 PyTorch 对拍 | **关闭** | 文件头 `# backend=torch`、90 cases；独立 venv 重生成逐字节一致；`test_oracle.cpp` 强制校验来源头 |
| BUG-002 | 空张量非零 start 的 `narrow`/`slice` 被错误拒绝 | **关闭** | `validate_impl` 对 `numel==0` 允许任意非负 offset；`data_ptr()` 空张量返回 `nullptr`；复现用例与新增单测/oracle 通过 |
| BUG-003 | 浮点→更窄浮点越界转换 UB 风险 | **关闭** | `convert_scalar` 显式处理 NaN/±Inf/有限越界为 ±Inf，不再越界 `static_cast`；单测、oracle（F64→F32 溢出/NaN/Inf）与 ASan/UBSan 通过 |
| BUG-004 | oracle/测试覆盖缺口（empty/rand/randn/from_blob/from_vector/item、0 维/空视图） | **关闭** | 夹具 51→90；新增上述工厂/item/视图/转换/空视图用例；`i1-tensor-semantics.md` §7 覆盖声明与夹具一致 |
| BUG-005 | `promote` 对非法 dtype 静默 | **关闭** | `promote` 对非法枚举抛 `DTypeError`（op=`promote`，含数值），core/tensor 单测通过 |
| BUG-006 | 空/单元素 stride 溢出误拒 | **关闭（主场景）** | `zeros({0,INT64_MAX,INT64_MAX})`、极端 step 单元素 slice、空结果 narrow/slice 均成功；残余边界见 OBS-I1-04 |
| BUG-007 | 部分错误消息上下文不足 | **关闭** | Storage 非法 dtype 输出 `Unknown(99)`；`convert_scalar_to_dtype` 带 shape/device/op；新增错误上下文断言通过 |
| OBS-I1-01 | 交付说明/README/environment/devlog 过时 | **关闭** | 文档已同步；`deliveries` 仍保留“待 Dev 最终确认/署名”的流程状态 |
| OBS-I1-02 | `test_oracle.cpp` 未校验夹具 backend 头 | **关闭** | 加载时强制 `# backend=torch`，否则拒绝 |

### 新发现（非阻塞遗留）

| 编号 | 级别 | 关联 AR | 现象与复现 | 建议与期限 |
|---|---|---|---|---|
| OBS-I1-04 | 一般（边界缺陷，非阻塞） | AR-TEN-03、AR-TEN-04 | `resolve_shape` 对含 0 维的请求形状仍对非零维做乘积溢出检查：`ytl::zeros({0, INT64_MAX, INT64_MAX}).view({0, INT64_MAX, INT64_MAX})` 与 `.reshape({0, INT64_MAX, INT64_MAX})` 抛 `ShapeError`（`shape product overflow`），尽管 `numel==0` 且张量已可构造 | 建议 `resolve_shape` 在 `has_zero_dim && numel==0` 时不因非零维乘积溢出拒绝（保持 `-1` 歧义规则），并补 `view/reshape` 边界单测；责任 Dev，期限：I1 下一交付（AR-OP-01/02 批次）前，不阻塞 Tensor 阶段验收 |
| OBS-I1-05 | 轻微（文档） | — | `README.md` 当前进度仍写“等待 SE 复验”；`docs/requirements/README.md`/`deliveries` 部分状态由 SE 本次更新 | Dev 在下一轮同步 README 为“复验通过”；SE 已更新需求索引与交付记录 |

## 3. 逐 AR 复验结论

| AR 编号 | 首轮结论 | 复验结论 | 证据核对 | 遗留 |
|---|---|---|---|---|
| AR-TEN-01 | 不通过 | **通过** | DType/分发/提升/转换规则单测、`promote` 非法输入拒绝、F64→F32 UB 修复、错误上下文断言、PyTorch 转换 oracle 通过；ASan/UBSan 通过 | OBS-I1-04 归 AR-TEN-03/04 |
| AR-TEN-02 | 通过 | **通过（维持）** | Storage 生命周期/对齐/deleter/storage_offset 测试与错误上下文断言通过；ASan/UBSan 通过 | 无 |
| AR-TEN-03 | 不通过 | **通过** | 元数据/工厂测试与真实 PyTorch oracle（含 empty/rand/randn/from_blob/from_vector/0 维/空）通过；空 shape 构造与饱和 strides 通过 | OBS-I1-04（view/reshape 边界） |
| AR-TEN-04 | 不通过 | **通过** | 视图单测（含空张量非零 start、非零 offset、转置后空视图、极端 stride/singleton slice）与 PyTorch oracle 通过；ASan/UBSan 通过 | OBS-I1-04（view/reshape 边界） |
| AR-TEN-05 | 不通过 | **通过** | to/item/copy_/fill_/clone 单测与 PyTorch 转换/item oracle（含回绕、F64→F32、0 维）通过；已知浮点→整数边界偏差已记录并由单测固定；ASan/UBSan 通过 | 无 |
| AR-TEN-06 | 通过 | **通过（维持）** | repr 单测与 ASan/UBSan 回归通过；无变更 | 无 |

**阶段结论：I1 Tensor 模块 AR-TEN-01～AR-TEN-06 全部通过，Tensor 阶段验收关闭。** 本结论不构成 I1 迭代整体验收（剩余 AR-OP-01/02/03[relu,sigmoid,tanh]/05/06、AR-IO-01/02/03、AR-PERF-01、AR-INF-07 待交付）。

## 4. 需求与 RTM 更新

- 状态变更（RTM）：
  - AR-TEN-01、AR-TEN-03、AR-TEN-04、AR-TEN-05 → **完成**（AR-TEN-02、AR-TEN-06 保持“完成”）；
  - 父项按卷积更新：SR-TEN-01、SR-TEN-02、SR-TEN-03 → **完成**；IR-02 仍为“分析”（其下其他 SR 仍在分析/开发）。
- BUG 关闭：BUG-001～BUG-007 全部关闭；新增 OBS-I1-04（非阻塞边界遗留）、OBS-I1-05（文档遗留）；OBS-I1-01/I1-02 关闭。
- 交付记录确认：`deliveries/I1-tensor-delivery.md` §6 增加 SE 复验确认；`deliveries/I0-delivery.md` §6 增加 OBS-I0-01 关闭与复验确认；两者“Dev 最终确认/署名”仍保留待项目所有者确认。
- 下一步：按 `WO-I1.md` v1.1 阶段 1～3 推进 I1 剩余范围（ops/io/oracle/benchmark 与 AR-INF-07 接入清单复核）；SE 已签发 `docs/design/SDD-yatle-v1.0-I1-ops-io.md` v1.0 作为 ops/io/bench 设计基线。
