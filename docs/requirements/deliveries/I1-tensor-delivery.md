# I1 Tensor 交付记录（SE 补登记）

> **基线状态更正（2026-12-27）**：RDS v1.0 基线暂缓（原 BR-001 未经项目所有者本人签署，见 [../reviews/BR-001-correction.md](../reviews/BR-001-correction.md)）；本交付记录及 SE 复验确认仅为历史工作记录，不构成生效验收结论；暂停 I1 及后续开发/验收，待项目所有者本人评审基线后决定是否确认。

- 提交范围（commit/tag）：PR #1（`dev/i1-tensor` → `main`）merge commit `0632666ec17deb43ed785bcb2136eada61e4abb2`；PR head `37e57d555df2a17428770f1b2bd8ac61bbde2391`；实现提交 `62ef9e7`（AR-TEN-01..06）、`37e57d5`（极端 stride/copy_ 别名/UBSan 门禁加固）
- 迭代目标与承诺 AR：迭代 I1 的 Tensor 模块 AR-TEN-01～AR-TEN-06（SDD `YATLE-SDD-I1-TEN-001` v1.0）
- 环境（实测）：WSL2 Arch Linux x86_64；`g++ 16.2.1 20260810`；CMake `4.5.2`；Ninja `1.13.2`；Python `3.14.10`；Git `2.98.0`；CI 未安装 PyTorch；本地独立 oracle venv（仓库外 `/tmp/opencode/oracle-venv`）安装 `torch 2.16.0+cpu`
- CI：PR #1 run `52117553959` 两个 job 均 completed/success：<https://github.com/luoliawow/yatle/actions/runs/52117553959>；2026-12-27 检视修复后的提交/CI 记录见 §5
- 登记说明：本文件由 SE 依据 Dev（Yatle Dev Assoc.）2026-12-27 交接与仓库/CI 实测证据补登记；原正式交付说明未在合并前提交。Dev Assoc. 已校对并按 `AR-I1-tensor.md` 补充 §5 修复记录（提交 `ce21832`），**最终待 Dev 确认/署名**。

## 1. 逐 AR 交付情况

| AR 编号 | 状态 | 实现摘要 | 证据（命令、日志、报告路径） | 偏差/遗留 |
|---|---|---|---|---|
| AR-TEN-01 | 完成（复验通过） | DType 扩展：`cpp_type_t`、`visit_dtype`、`convert_scalar`；提升表与转换规则文档 | `include/ytl/core/dtype.hpp`、`docs/notes/dtype-promotion.md`、`docs/notes/i1-tensor-semantics.md`、`tests/tensor/test_dtype_dispatch.cpp` | BUG-001（oracle 非 PyTorch）、BUG-003（浮点→窄浮点越界 UB）、BUG-005（非法 dtype 提升）、BUG-007（错误上下文） |
| AR-TEN-02 | 完成 | Storage 共享/对齐/统计/`from_blob`+deleter 与 `storage_offset` 视图生命周期 | `include/ytl/core/storage.hpp`、`src/core/storage.cpp`、`tests/tensor/test_storage_offset.cpp` | 无（BUG-007 轻微错误上下文另记） |
| AR-TEN-03 | 完成（复验通过） | `TensorImpl` 元数据/不变量、`Device`、`Tensor` 工厂 zeros/ones/full/empty/arange/rand/randn/from_blob/from_vector/eye | `include/ytl/tensor.hpp`、`src/internal/tensor_impl.hpp`、`src/tensor/tensor.cpp`、`src/tensor/factory.cpp`、`tests/tensor/test_tensor_meta.cpp`、`test_factory.cpp` | BUG-001（oracle 非 PyTorch）、BUG-004（oracle 缺 empty/rand/randn/from_blob/from_vector 等）、BUG-006（空 shape stride 溢出误拒） |
| AR-TEN-04 | 完成（复验通过） | view/reshape/transpose/permute/squeeze/unsqueeze/expand/narrow/slice/contiguous/clone | `src/tensor/views.cpp`、`tests/tensor/test_views.cpp` | BUG-001（oracle 非 PyTorch）、BUG-002（空张量非零 start 的 narrow/slice 被拒）、BUG-004（缺空/0 维视图用例）、BUG-006（size≤1 stride 溢出误拒） |
| AR-TEN-05 | 完成（复验通过） | to/item/item<T>/copy_/fill_/clone；标量转换规则；copy_ 别名与广播安全 | `src/tensor/conversion.cpp`、`tests/tensor/test_conversion.cpp` | BUG-001（oracle 非 PyTorch）、BUG-003（F64→F32 越界转换 UB）、BUG-004（item oracle 缺失）、BUG-007（错误上下文） |
| AR-TEN-06 | 完成 | repr 入口 `repr()/to_string()/operator<<`，小/大/0 维/空/非连续打印 | `src/tensor/repr.cpp`、`tests/tensor/test_repr.cpp` | 无 |

## 2. 测试与对拍结果摘要

- 单元测试：SE 在干净副本执行 `dev-debug`/`dev-release`/`ci`/`asan` 四预设，均 73/73 通过（含 `tests/core/*` 与 `tests/tensor/*`）；重复运行无抖动。（以上为首轮记录；2026-12-27 检视修复后四预设 79/79，见 §5）
- Oracle：`tests/tensor/fixtures/tensor_oracle_v1.txt` 共 51 个 case，文件头 `# backend=reference-fallback`；`tools/oracle/gen_tensor_fixtures.py` 在无 torch 时以纯 Python `RefTensor` 参考实现生成期望值；**未安装 PyTorch，未执行 `backend=torch` 路径**。按 RDS/SR-IO-02/SR-TEN-* 要求，oracle 必须由 PyTorch 离线生成；当前证据不满足（BUG-001）。（以上为首轮记录；修复后在独立 venv 重生成 `backend=torch` 90 cases，见 §5）
- Gradcheck：I1 Tensor 不涉及可微算子，未要求。
- Sanitizer：ASan+UBSan 73/73 通过。
- 基准：I1 Tensor 不含 matmul 基线（属 AR-PERF-01，I1 剩余范围）。
- 其他：`git archive HEAD` 干净副本构建；`-std=c++26 -Wall -Wextra -Wpedantic -Werror` 零警告；无 `-ffast-math`；实验开关全关/全开均可构建测试。

## 3. 设计说明与偏差

- 关键设计取舍记录在 `docs/notes/i1-tensor-semantics.md`：`Shape` 为 `std::vector<int64_t>`；`Tensor` 为共享 `TensorImpl` 的值语义句柄；`to` 同 dtype 共享句柄，跨 dtype 保留 dense 非重叠布局 strides；`copy_` 对 Storage 字节区间重叠采用临时连续拷贝；`slice` 仅支持正 step；repr 阈值 64、`{:.6g}`。
- 偏差：`docs/notes/i1-tensor-semantics.md` §7 首轮记录为 reference-fallback，已登记 BUG-001；修复后 §7 更新为 `backend=torch` 90 cases，浮点→整数边界值与 PyTorch 的已知偏差见 §3/§5。

## 4. 问题、风险与需要 SE 决策的事项

- BUG-001（阻塞 AR-TEN-01/03/04/05 验收）：无真实 PyTorch oracle 对拍；reference-fallback 只是同语义参考实现，且其转换规则与 C++ 规则同源（如 NaN→0、饱和、整数取模），存在自证循环。修复：在独立离线 oracle 环境安装 PyTorch（不进入 CI），以固定 seed 运行 `python tools/oracle/gen_tensor_fixtures.py` 生成 `backend=torch` 夹具，逐项复核转换/边界语义并记录偏差；提交复验。
- BUG-002/003（严重）：空张量非零 start 的 `narrow`/`slice` 被错误拒绝；浮点→更窄浮点越界转换 UB 风险；BUG-004～007 见 `docs/requirements/reviews/AR-I1-tensor.md` §3。
- OBS-I0-01：README/environment/devlog 等文档未同步 Tensor 交付与 CI 成功状态。
- 流程：I1 Tensor 实现前未签发 WO-I1；SDD-I1-Tensor 已按 v1.0 基线执行。SE 已补发 `WO-I1.md` 覆盖 I1 全量与剩余范围。
- 未完成项：I1 其余 AR（AR-INF-07、AR-OP-01/02/03[relu/sigmoid/tanh]/05/06、AR-IO-01/02/03、AR-PERF-01）尚未交付。

## 5. 2026-12-27 SE 检视修复记录（提交 `ce21832` / 记录 `d462d48`，待 SE 复验）

- 修复范围：`AR-I1-tensor.md` 中 BUG-001～007 与 OBS-I1-01/OBS-I1-02（未改动 RDS/RTM/TRACE/SDD/AR 评审记录；AR-TEN-01/03/04/05 状态仍待 SE 复验后更新）。
- BUG-001/004（oracle）：在仓库外独立 venv 安装 CPU `torch 2.16.0+cpu`，运行 `tools/oracle/gen_tensor_fixtures.py` 重生成 `tests/tensor/fixtures/tensor_oracle_v1.txt`，文件头 `# backend=torch`，case 51→90；新增 empty/rand/randn/from_blob/from_vector/item、0 维/空视图组合、F64→F32 溢出、I64→I32 回绕等 oracle；`test_oracle.cpp` 强制校验 `backend=torch` 来源头，拒绝 reference-fallback。
- BUG-002（空张量视图）：`validate_impl` 允许空张量视图任意非负 `storage_offset`；`data_ptr()` 对空张量返回 `nullptr`；`narrow`/`slice` 空结果 offset 饱和；补非零 start/offset、转置后空视图单测与 oracle。
- BUG-003（浮点转换 UB）：`convert_scalar` 对浮点→窄浮点显式处理 NaN/±Inf/有限越界（映射 ±Inf，可表示范围才 `static_cast`），补 `test_dtype_dispatch.cpp`/`test_conversion.cpp`/oracle。
- BUG-005（promote）：`promote` 对非法 DType 抛 `DTypeError`（op=`promote`，含数值），补 core/tensor 单测。
- BUG-006（stride 溢出）：空张量连续 strides 饱和到 `INT64_MAX`（`{0,INT64_MAX,INT64_MAX}`→`{INT64_MAX,INT64_MAX,1}`），`slice` 结果 size≤1/`narrow` 空结果/`unsqueeze` 空张量使用饱和算术；补边界单测。
- BUG-007（错误上下文）：Storage 非法 dtype 输出 `Unknown(<数值>)`；`convert_scalar_to_dtype` 增加 shape/device/op 上下文；补 Storage/views/conversion 错误矩阵断言。
- 已知偏差：浮点→整数 NaN/±Inf/有限越界，本机 PyTorch 返回目标最小值（平台相关），yatle 保留确定性截断/饱和/NaN→0；已记录于 `docs/notes/i1-tensor-semantics.md` §3，且不放入 PyTorch oracle，由单测固定。
- 本地验证：`dev-debug`/`dev-release`/`ci`/`asan` 四预设均 **79/79 通过**（ASan+UBSan 含新增溢出转换用例）；`yatle_probe` 退出码 0；基准冒烟退出码 0；oracle 脚本在无 torch 的默认 Python 下拒绝生成（退出码 2），独立 venv 下生成 `backend=torch`。
- 文档同步：README/environment/architecture/dtype-promotion/i1-tensor-semantics/devlog-0001（历史说明）+ devlog-0002 已更新。
- CI：`main` 提交 `d462d48`（含修复提交 `ce21832`）run `52127658146` 两个 job 均 completed/success（Linux GCC16 Debug/Release + probe；Linux GCC16 ASan+UBSan）：<https://github.com/luoliawow/yatle/actions/runs/52127658146>；工作流仍未安装/依赖 PyTorch。
- 遗留（非阻塞，SUGG-01）：`tensor.hpp` 暴露 `internal::TensorImpl` 前向声明/shared_ptr、`full/fill_/arange` 宽类型静默截断、`repr` 高 rank 递归；已在 `docs/architecture.md` 记录，后续迭代评估。

## 6. SE 复验确认（2026-12-27，PR #2 merge `4d9cabb`）

- 复验报告：`docs/requirements/reviews/AR-I1-tensor-recheck.md`；首轮报告：`reviews/AR-I1-tensor.md`（保留历史）。
- SE 独立复跑结果：干净副本 `dev-debug`/`dev-release`/`ci`/`asan` 四预设 **79/79 通过**；探针与基准冒烟退出 0；独立 oracle venv 重生成夹具与入库文件逐字节一致（`backend=torch`，90 cases）；CI run `52129173118`（PR）与 `52129626184`（merge push）两个 job 均 success；CI 无 PyTorch。
- 缺陷关闭：BUG-001～BUG-007 全部关闭；OBS-I1-01/OBS-I1-02 关闭；新增 OBS-I1-04（`resolve_shape` 对 `{0, INT64_MAX, INT64_MAX}` 的 `view`/`reshape` 仍因非零维乘积溢出误拒，非阻塞边界遗留，Dev 在 I1 下一交付前修复并补测试）、OBS-I1-05（README 仍写“等待 SE 复验”，Dev 下一轮同步）。
- 验收结论：AR-TEN-01～AR-TEN-06 全部 **通过**，RTM 置“完成”；I1 Tensor 阶段验收关闭（I1 迭代整体验收待剩余 ops/io/bench AR 交付）。
- 流程状态：本交付记录由 SE 补登记 + Dev Assoc. 校对，**仍待项目所有者（Dev）最终确认/署名**。
