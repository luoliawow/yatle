# I1 Tensor 阶段验收报告（AR-TEN-01～06）

> **基线状态更正（2026-12-27）**：RDS v1.0 基线暂缓（原 BR-001 未经项目所有者本人签署，见 [BR-001-correction.md](BR-001-correction.md)）；暂停 I1 及后续开发/验收推进。本报告及复验记录仅为基线暂缓前的 SE 历史自检/工作记录，不构成生效验收结论；待项目所有者本人评审基线后决定是否确认或重审。

> 复验进展（2026-12-27）：BUG-001～007 已由 PR #2（commit `ce21832`，merge `4d9cabb`）修复；SE 独立复验通过，AR-TEN-01/03/04/05 已改为“通过”。复验记录见 [`AR-I1-tensor-recheck.md`](AR-I1-tensor-recheck.md)；本报告保留首轮验收历史。

- 验收对象（commit/tag、交付说明）：PR #1（`dev/i1-tensor` → `main`）merge `0632666ec17deb43ed785bcb2136eada61e4abb2`；PR head `37e57d5`；提交 `62ef9e7`（feat(tensor) AR-TEN-01..06）、`37e57d5`（fix(tensor) extreme strides/copy_ aliasing/UBSan）；交付记录见 `docs/requirements/deliveries/I1-tensor-delivery.md`（SE 补登记，原正式交付说明缺失）
- 验收日期 / 验收人（SE）：2026-12-27 / Yatle SE
- 验收依据：RDS v1.0（SR-TEN-01～04、SR-SYS-03/05、AR-TEN-01～06、SR-IO-02）、`SDD-yatle-v1.0-I1-tensor.md` v1.0、`docs/notes/i1-tensor-semantics.md`、`docs/architecture.md`
- 验收范围说明：本报告仅覆盖迭代 I1 的 Tensor 模块（AR-TEN-01～06），不是 I1 迭代整体验收；I1 其余 AR 见 `WO-I1.md`。

## 1. 独立复跑结果

- 干净副本（`/tmp` 下 `git archive HEAD`，取自 `main` `0632666`）：
  - `dev-debug` / `dev-release` / `ci` / `asan` 四预设配置、构建、`ctest` 均 **73/73 通过**（asan 预设含 leak/halt_on_error 环境变量）；重复 3 次无抖动。
  - `yatle_probe` 退出码 0；四个实验开关分别 ON/全 ON 构建与测试均通过。
  - 编译命令抽查：`-std=c++26 -Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`；无 `using namespace std;`；公共头无内部头引用；`include/ytl/core` 无反向包含 tensor/ops/autograd/nn。
  - 远端 CI：PR #1 run `52117553959` 两个 job（Debug/Release + probe；ASan+UBSan）completed/success（<https://github.com/luoliawow/yatle/actions/runs/52117553959>），未安装 PyTorch。
- 证据核对发现：
  - `tests/tensor/fixtures/tensor_oracle_v1.txt` 文件头第 3 行为 `# backend=reference-fallback`；共 51 个 case。
  - 环境未安装 PyTorch（`python -c 'import torch'` 失败；`.venv` 中无 torch）；`tools/oracle/gen_tensor_fixtures.py` 的 `backend=torch` 分支从未执行。
  - 生成脚本在无 torch 时使用纯 Python `RefTensor` 参考实现（`--allow-reference-fallback`）；其 `convert_value` 与 C++ `convert_scalar` 采用同一套自行约定规则（如 NaN→0、浮点越界饱和、整数按位宽取模），`compute_view_strides` 等也按同一算法实现——夹具与实现同源，**不构成独立的 PyTorch oracle 对拍**。
  - `docs/notes/i1-tensor-semantics.md` §7 已如实说明本轮夹具由 reference-fallback 生成并待 PyTorch 复核，但该证据不满足 SDD-I1-Tensor §5 与 RDS SR-IO-02/SR-TEN-* 对 PyTorch oracle 的验收要求。
- 只读代码审计：见 §3（SE 侧只读审计子 agent 意见与 SE 复核）。

## 2. 逐 AR 结论

| AR 编号 | 结论（通过/有条件通过/不通过） | 证据核对 | 遗留项/BUG |
|---|---|---|---|
| AR-TEN-01 | **不通过**（回退“开发”） | DType 属性/`visit_dtype`/`cpp_type_t`/提升表/转换规则单测通过；提升表文档存在；但显式转换“以 PyTorch oracle 确认并固定”的证据为 reference-fallback，非 PyTorch 生成；`promote` 对非法 dtype 静默提升；浮点→窄浮点越界 UB 风险；部分错误消息缺数值上下文 | BUG-001、BUG-003、BUG-005、BUG-007 |
| AR-TEN-02 | **通过** | Storage 共享引用/64B 对齐/allocator 统计/`from_blob`+deleter/storage_offset 视图生命周期测试通过（`StorageTensor.*`）；ASan+UBSan 通过 | 无（错误消息上下文细化归 BUG-007，不改变本 AR 结论） |
| AR-TEN-03 | **不通过**（回退“开发”） | TensorImpl 元数据/0 维/空张量/负维度/numel 溢出/工厂单测通过；各工厂 oracle 为 reference-fallback 生成，无真实 PyTorch 对比；oracle 覆盖缺 empty/rand/randn/from_blob/from_vector 等；空 shape `{0,INT64_MAX,INT64_MAX}` 被 stride 溢出错误拒绝 | BUG-001、BUG-004、BUG-006 |
| AR-TEN-04 | **不通过**（回退“开发”） | view/reshape/transpose/permute/squeeze/unsqueeze/expand/narrow/slice/contiguous/clone 单测与 ASan 通过；视图 oracle 为 reference-fallback，且缺空/0 维视图用例；空张量非零 start 的 `narrow`/`slice` 被错误拒绝（BUG-002）；size≤1 结果 stride 溢出误拒（BUG-006） | BUG-001、BUG-002、BUG-004、BUG-006 |
| AR-TEN-05 | **不通过**（回退“开发”） | to/item/item<T>/copy_/fill_/clone 单测（含广播、别名、重叠视图、极端 stride）通过；跨 dtype 转换 oracle 为 reference-fallback，NaN/Inf/越界规则与 PyTorch 一致性未经实测；F64→F32 越界转换 UB 风险；item oracle 缺失 | BUG-001、BUG-003、BUG-004、BUG-007 |
| AR-TEN-06 | **通过** | repr 小/大/0 维/空/非连续输出单测通过；ASan/UBSan 下无越界/未初始化读取；入口 `repr()/to_string()/operator<<` 可用 | 无（高 rank 递归为改进建议 SUGG-01） |

> 结论汇总：AR-TEN-02、AR-TEN-06 通过（RTM 置“完成”）；AR-TEN-01/03/04/05 不通过（RTM 回退“开发”，BUG-001）。父项 SR-TEN-01/02/03 按最短板块卷积保持“开发”，IR-02 保持“分析”。

## 3. 缺陷与发现清单

| 编号 | 严重级别（阻塞/严重/一般/轻微） | 关联 AR | 现象与复现步骤 | 责任人与期限 |
|---|---|---|---|---|
| BUG-001 | **阻塞**（验收证据） | AR-TEN-01/03/04/05 | oracle 夹具由纯 Python reference-fallback 生成，不是 PyTorch；复现：`head -3 tests/tensor/fixtures/tensor_oracle_v1.txt` → `# backend=reference-fallback`；`python -c 'import torch'` 失败；`grep -n "allow-reference-fallback\|HAS_TORCH" tools/oracle/gen_tensor_fixtures.py`；`sed -n '26,83p' docs/notes/i1-tensor-semantics.md` | Dev；立即（下一轮交付前）。修复：独立离线 oracle venv 安装 PyTorch → 运行 `python tools/oracle/gen_tensor_fixtures.py`（不得带 fallback 参数）→ 夹具头 `backend=torch` → 逐项复核转换/视图/工厂期望值，若有语义差异修实现或记录偏差并说明 → 重跑全量测试与 ASan/UBSan → 提交复验申请 |
| OBS-I1-01 | 一般（交付/文档） | 全部 | 正式 I1 Tensor 交付说明缺失；`README.md` 仍将 SDD-I1-Tensor 标为“v0.1 评审稿”、未列 Tensor 目录；`docs/environment.md` 写 CI 未运行、21/21；`devlog-0001` 测试数 21 | Dev；下一轮交付前更新 |
| OBS-I1-02 | 轻微（测试有效性） | AR-IO-03 相关 | `tests/tensor/test_oracle.cpp` 读取夹具时未校验文件头 backend 是否为 `torch`，reference-fallback 夹具可直接“通过”而无人警觉 | Dev；修复 BUG-001 时增加夹具来源断言/校验，避免再次误用 |
| BUG-002 | **严重** | AR-TEN-04 | 空张量（`numel==0`）的 `narrow`/`slice` 在非零 start 时被错误拒绝：`validate_impl` 对零元素视图要求 `storage_offset <= storage.numel()`（0），但 `narrow`/`slice` 仍把 `start*stride`/`begin*stride` 加到 offset。复现：`ytl::zeros({2,0,3}, DType::F32).narrow(0,1,1)`、同张量 `.slice(0,1,2)`、`zeros({0,3}).slice(1,1,2)`、`zeros({0,3}).narrow(1,1,1)`、`zeros({3,0}).narrow(0,2,1)`、非空存储上的空视图 `from_vector<int>(...{2,3}).narrow(1,2,0).slice(0,2,3)` 均抛 `ShapeError`（`zero-element view offset exceeds storage bounds`）。现有单测只覆盖 start=0 的空视图（`test_views.cpp:243,331-352`） | Dev；修复 `validate_impl`/空视图 offset 语义使合法空视图通过且不产生越界 `data_ptr()`（空张量返回 `nullptr` 或安全值）；补非零 start、0 尺寸维、transpose 后空视图的单测与 PyTorch oracle——下一轮交付前 |
| BUG-003 | **严重** | AR-TEN-01、AR-TEN-05 | `convert_scalar` 在浮点→更窄浮点（F64→F32 等）越界时走 `static_cast<To>(value)`；按 C++ 标准越界转换是 UB（UBSan 默认不报告）。复现：`from_vector(vector<double>{1e300,-1e300,DBL_MAX}, {3}, DType::F32)` 本机输出 `[inf,-inf,inf]`，但标准层面无定义；`item<float>()` 也走该路径；`docs/notes/i1-tensor-semantics.md:35` 仅写“其余按 static_cast”。现有测试只覆盖扩宽（`test_dtype_dispatch.cpp:118-120`） | Dev；在 `convert_scalar` 显式处理有限越界/NaN/±Inf 的浮点→浮点转换并文档化，补 F64→F32 越界/NaN/Inf 单测与 PyTorch oracle 对照——下一轮交付前 |
| BUG-004 | **一般**（覆盖缺口） | AR-TEN-03、AR-TEN-04、AR-IO-03 | oracle/测试覆盖未达到 SDD §5 清单：夹具无 `empty`、`rand`、`randn`、`from_blob`、`from_vector`、`item` 等 oracle；缺少 0 维/空张量的 transpose/permute/squeeze/unsqueeze/expand/narrow/slice 组合 oracle（`docs/notes/i1-tensor-semantics.md:47` 声称均有覆盖但夹具实际只有少量零维/空用例）；BUG-002 正因缺此类用例未暴露。`test_oracle.cpp` 也未校验夹具头 `backend=torch` | Dev；随 BUG-001 一并补齐 PyTorch oracle 用例与 backend 头断言，更新 note 覆盖声明——下一轮交付前 |
| BUG-005 | **一般** | AR-TEN-01 | `promote()` 对非法 `DType` 枚举值静默提升：`promote(static_cast<DType>(99), F32)` 返回 F32，`promote(99,99)` 返回 99；与 `docs/notes/dtype-promotion.md:32` “未列出组合不得静默提升，应抛 DTypeError”不符；函数为 `noexcept` 无法抛异常。复现：调用上述表达式；`tests/core/test_dtype.cpp` 未覆盖非法值 | Dev；`promote` 增加合法性校验并抛 `DTypeError`（或提供校验入口并更新文档），补非法 dtype 单测——下一轮交付前 |
| BUG-006 | **一般** | AR-TEN-03、AR-TEN-04 | 空张量/结果 size≤1 的切片仍对无关 stride 做溢出检查导致合法操作被拒：`ytl::zeros({0, INT64_MAX, INT64_MAX})` 因 `compute_contiguous_strides` 对非零维乘积溢出抛 `ShapeError`（numel 实际为 0）；`slice(...).slice(1,0,1,INT64_MAX)` 结果本应 shape(2,1) 却在 `stride*step` 溢出抛错 | Dev；明确空张量 stride 约定避免不必要溢出拒绝；`slice`/`narrow` 在结果 size≤1 时避免对无关 stride/offset 做溢出计算；补边界测试——下一轮交付前 |
| BUG-007 | **轻微** | AR-TEN-01、AR-TEN-02、AR-TEN-05 | 部分错误消息上下文不足：`Storage::allocate/from_blob` 非法 dtype 输出 `dtype=Unknown` 丢失数值（对比 `visit_dtype` 输出 `dtype=99`）；`convert_scalar_to_dtype` 非法目标 `DTypeError` 无 shape/device；多数错误用例只断言异常类型未断言 op/shape/dtype/device 上下文 | Dev；统一用 `dtype_text` 等生成上下文并在错误矩阵补断言——下一轮交付前 |
| SUGG-01 | 建议 | — | 公共头 `tensor.hpp` 暴露 `ytl::internal` 前向声明与 `shared_ptr<TensorImpl>` 成员（未包含内部头，符合硬性规则但泄漏实现名）；`docs/architecture.md:35` 仍写 `ytl.h` 只包含 core 头，需同步 I1；模板 `full/fill_/arange` 接受宽于 int64/double 的算术类型并静默截断（如 `18446744073709551615ULL` → `-1`）；`repr` 递归深度等于 rank 且 API 无 rank 上限 | Dev；更新架构文档；后续迭代评估 pimpl/类型约束/rank 上限——不阻塞本轮，记录为改进项 |

## 4. 已验证通过项（摘要）

- 只读审计子 agent（独立会话）结论为“不通过（非约束性）”：确认 F1 oracle 缺失、F2 空张量视图缺陷、F3 转换 UB，另列覆盖缺口与次要/建议项；SE 已独立复现 F2/F3/F5/F6 的核心用例（见 §3）并复核代码位置。
- 代码结构遵循 `core → tensor` 分层；公共头位于 `include/ytl/`，内部 `src/internal/tensor_impl.hpp` 未被公共头包含；无第三方依赖。
- 元数据/视图/转换/工厂/copy_ 重叠别名/极端 size=1 stride 等有针对性单测；最近的 `37e57d5` 对 UBSan 门禁（`-fno-sanitize-recover=undefined,address`）与别名/极端 stride 做了加固，ASan+UBSan 复跑通过。
- 主要语义规则集中记录于 `docs/notes/i1-tensor-semantics.md`；`copy_` 重叠视图使用临时连续拷贝；`rand/randn` 复用 `ytl::rng::default_generator()`。
- 独立审计确认：`compute_numel`/`checked_mul`/`checked_add` 防溢出与 `validate_impl` 元数据校验、`for_each_logical_index`/`for_each_offset_pair` 跳过 size≤1 维度、Storage 引用计数/对齐/deleter 生命周期、`copy_` 广播/别名临时拷贝均实现正确；`test_views/test_conversion/test_factory/test_tensor_meta/test_repr/test_dtype_dispatch` 手工期望值有实际验证力（除 oracle 夹具自身非独立）。
- CI 两个 job 在 Arch GCC16 容器成功，未安装/依赖 PyTorch。

## 5. 未覆盖 / 待确认

- 真实 PyTorch 语义一致性（全部 oracle 项）待 BUG-001 关闭后确认；特别关注：浮点→整数 NaN/±Inf/越界、整数→整数窄化、空/0 维/expand/squeeze/unsqueeze/permute/clone 的 stride 与 offset、`arange` 浮点长度、`copy_` 广播与别名。
- I1 Tensor 阶段不要求 gradcheck、性能基准与 safetensors（属 I1 其余 AR）。
- SE 未下载 GitHub Actions artifact 日志内容，仅核对运行页状态与 workflow 配置。

## 6. 需求与 RTM 更新

- 状态变更（RTM）：
  - AR-TEN-02、AR-TEN-06 → **完成**；
  - AR-TEN-01、AR-TEN-03、AR-TEN-04、AR-TEN-05 → **开发**（不通过，回退开发；BUG-001）；
  - 父项按卷积更新：SR-TEN-01/02/03 → **开发**；IR-02 → **分析**（其下仍有其他“分析”SR）。
- 新 BUG：BUG-001（阻塞，oracle 证据）、BUG-002（严重，空张量视图）、BUG-003（严重，浮点转换 UB）、BUG-004（一般，oracle 覆盖缺口）、BUG-005（一般，`promote` 非法输入）、BUG-006（一般，空/单元素 stride 溢出误拒）、BUG-007（轻微，错误上下文）；SUGG-01 为改进建议。
- 下一步：见 `WO-I1.md` 阶段 0（BUG-001～007 修复 + 文档同步 + 复审），随后推进 I1 剩余 AR。
