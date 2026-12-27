# I1 Tensor 交付记录（SE 补登记）

- 提交范围（commit/tag）：PR #1（`dev/i1-tensor` → `main`）merge commit `0632666ec17deb43ed785bcb2136eada61e4abb2`；PR head `37e57d555df2a17428770f1b2bd8ac61bbde2391`；实现提交 `62ef9e7`（AR-TEN-01..06）、`37e57d5`（极端 stride/copy_ 别名/UBSan 门禁加固）
- 迭代目标与承诺 AR：迭代 I1 的 Tensor 模块 AR-TEN-01～AR-TEN-06（SDD `YATLE-SDD-I1-TEN-001` v1.0）
- 环境（实测）：WSL2 Arch Linux x86_64；`g++ 16.2.1 20260810`；CMake `4.5.2`；Ninja `1.13.2`；Python `3.14.10`；Git `2.98.0`；PyTorch **未安装**（oracle venv 未建立）
- CI：PR #1 run `52117553959` 两个 job 均 completed/success：<https://github.com/luoliawow/yatle/actions/runs/52117553959>
- 登记说明：本文件由 SE 依据 Dev（Yatle Dev Assoc.）2026-12-27 交接与仓库/CI 实测证据补登记；原正式交付说明未在合并前提交。**待 Dev 确认/更正**。

## 1. 逐 AR 交付情况

| AR 编号 | 状态 | 实现摘要 | 证据（命令、日志、报告路径） | 偏差/遗留 |
|---|---|---|---|---|
| AR-TEN-01 | 已交付，不通过（回退开发） | DType 扩展：`cpp_type_t`、`visit_dtype`、`convert_scalar`；提升表与转换规则文档 | `include/ytl/core/dtype.hpp`、`docs/notes/dtype-promotion.md`、`docs/notes/i1-tensor-semantics.md`、`tests/tensor/test_dtype_dispatch.cpp` | BUG-001（oracle 非 PyTorch）、BUG-003（浮点→窄浮点越界 UB）、BUG-005（非法 dtype 提升）、BUG-007（错误上下文） |
| AR-TEN-02 | 已交付 | Storage 共享/对齐/统计/`from_blob`+deleter 与 `storage_offset` 视图生命周期 | `include/ytl/core/storage.hpp`、`src/core/storage.cpp`、`tests/tensor/test_storage_offset.cpp` | 无（BUG-007 轻微错误上下文另记） |
| AR-TEN-03 | 已交付，不通过（回退开发） | `TensorImpl` 元数据/不变量、`Device`、`Tensor` 工厂 zeros/ones/full/empty/arange/rand/randn/from_blob/from_vector/eye | `include/ytl/tensor.hpp`、`src/internal/tensor_impl.hpp`、`src/tensor/tensor.cpp`、`src/tensor/factory.cpp`、`tests/tensor/test_tensor_meta.cpp`、`test_factory.cpp` | BUG-001（oracle 非 PyTorch）、BUG-004（oracle 缺 empty/rand/randn/from_blob/from_vector 等）、BUG-006（空 shape stride 溢出误拒） |
| AR-TEN-04 | 已交付，不通过（回退开发） | view/reshape/transpose/permute/squeeze/unsqueeze/expand/narrow/slice/contiguous/clone | `src/tensor/views.cpp`、`tests/tensor/test_views.cpp` | BUG-001（oracle 非 PyTorch）、BUG-002（空张量非零 start 的 narrow/slice 被拒）、BUG-004（缺空/0 维视图用例）、BUG-006（size≤1 stride 溢出误拒） |
| AR-TEN-05 | 已交付，不通过（回退开发） | to/item/item<T>/copy_/fill_/clone；标量转换规则；copy_ 别名与广播安全 | `src/tensor/conversion.cpp`、`tests/tensor/test_conversion.cpp` | BUG-001（oracle 非 PyTorch）、BUG-003（F64→F32 越界转换 UB）、BUG-004（item oracle 缺失）、BUG-007（错误上下文） |
| AR-TEN-06 | 已交付 | repr 入口 `repr()/to_string()/operator<<`，小/大/0 维/空/非连续打印 | `src/tensor/repr.cpp`、`tests/tensor/test_repr.cpp` | 无 |

## 2. 测试与对拍结果摘要

- 单元测试：SE 在干净副本执行 `dev-debug`/`dev-release`/`ci`/`asan` 四预设，均 73/73 通过（含 `tests/core/*` 与 `tests/tensor/*`）；重复运行无抖动。
- Oracle：`tests/tensor/fixtures/tensor_oracle_v1.txt` 共 51 个 case，文件头 `# backend=reference-fallback`；`tools/oracle/gen_tensor_fixtures.py` 在无 torch 时以纯 Python `RefTensor` 参考实现生成期望值；**未安装 PyTorch，未执行 `backend=torch` 路径**。按 RDS/SR-IO-02/SR-TEN-* 要求，oracle 必须由 PyTorch 离线生成；当前证据不满足（BUG-001）。
- Gradcheck：I1 Tensor 不涉及可微算子，未要求。
- Sanitizer：ASan+UBSan 73/73 通过。
- 基准：I1 Tensor 不含 matmul 基线（属 AR-PERF-01，I1 剩余范围）。
- 其他：`git archive HEAD` 干净副本构建；`-std=c++26 -Wall -Wextra -Wpedantic -Werror` 零警告；无 `-ffast-math`；实验开关全关/全开均可构建测试。

## 3. 设计说明与偏差

- 关键设计取舍记录在 `docs/notes/i1-tensor-semantics.md`：`Shape` 为 `std::vector<int64_t>`；`Tensor` 为共享 `TensorImpl` 的值语义句柄；`to` 同 dtype 共享句柄，跨 dtype 保留 dense 非重叠布局 strides；`copy_` 对 Storage 字节区间重叠采用临时连续拷贝；`slice` 仅支持正 step；repr 阈值 64、`{:.6g}`。
- 偏差：`docs/notes/i1-tensor-semantics.md` §7 明确本轮夹具由 reference-fallback 生成、待 PyTorch 复核，但该证据不能满足 AR 验收准则，已登记 BUG-001。

## 4. 问题、风险与需要 SE 决策的事项

- BUG-001（阻塞 AR-TEN-01/03/04/05 验收）：无真实 PyTorch oracle 对拍；reference-fallback 只是同语义参考实现，且其转换规则与 C++ 规则同源（如 NaN→0、饱和、整数取模），存在自证循环。修复：在独立离线 oracle 环境安装 PyTorch（不进入 CI），以固定 seed 运行 `python tools/oracle/gen_tensor_fixtures.py` 生成 `backend=torch` 夹具，逐项复核转换/边界语义并记录偏差；提交复验。
- BUG-002/003（严重）：空张量非零 start 的 `narrow`/`slice` 被错误拒绝；浮点→更窄浮点越界转换 UB 风险；BUG-004～007 见 `docs/requirements/reviews/AR-I1-tensor.md` §3。
- OBS-I0-01：README/environment/devlog 等文档未同步 Tensor 交付与 CI 成功状态。
- 流程：I1 Tensor 实现前未签发 WO-I1；SDD-I1-Tensor 已按 v1.0 基线执行。SE 已补发 `WO-I1.md` 覆盖 I1 全量与剩余范围。
- 未完成项：I1 其余 AR（AR-INF-07、AR-OP-01/02/03[relu/sigmoid/tanh]/05/06、AR-IO-01/02/03、AR-PERF-01）尚未交付。
