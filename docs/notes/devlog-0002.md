# Devlog #2 — I1 Tensor 检视修复、真实 PyTorch Oracle 与文档同步

> **基线状态更正（2026-12-27）**：RDS v1.0 基线暂缓（原 BR-001 未经项目所有者本人签署，见 [../requirements/reviews/BR-001-correction.md](../requirements/reviews/BR-001-correction.md)）；本文为历史开发记录，暂停 I1 及后续开发/验收推进，待项目所有者本人评审基线后决定是否继续。

- 日期：2026-12-27
- 范围：关闭 `AR-I1-tensor.md` 阶段验收报告中的 BUG-001～007 与 OBS-I0-01/OBS-I1-01/OBS-I1-02；不修改 RDS/RTM/TRACE/SDD/AR 评审记录
- 关联依据：`WO-I1.md` v1.0 阶段 0、`AR-I1-tensor.md`、`AR-I0.md`、`WO-I1.md` 阶段 0 第 2 步
- 相关路径：`include/ytl/core/dtype.hpp`、`src/internal/tensor_impl.hpp`、`src/tensor/tensor.cpp`、`src/tensor/views.cpp`、`src/core/storage.cpp`、`tools/oracle/gen_tensor_fixtures.py`、`tests/tensor/*`、`tests/core/*`、`tests/tensor/fixtures/tensor_oracle_v1.txt`

## 1. BUG-001 / BUG-004（阻塞/一般）：真实 PyTorch Oracle 与覆盖补齐

- 建立仓库外独立 oracle venv（本次 `/tmp/opencode/oracle-venv`，Python 3.14.10），安装 CPU `torch 2.16.0+cpu`（`uv pip install --index-url https://download.pytorch.org/whl/cpu torch`）；未改动系统 Python，未在 CI 安装 torch。
- 扩展 `tools/oracle/gen_tensor_fixtures.py` 并重新生成夹具：文件头变为 `# backend=torch`，case 从 51 增至 **90**。新增覆盖：
  - 工厂：`empty`、`rand`、`randn`（元数据比对，逐值跳过）、`from_blob`、`from_vector`（含显式 dtype 转换）；
  - `item`：0 维 I32/F64/Bool 与切片视图（非零 offset）；
  - 0 维/空张量视图：unsqueeze/squeeze/permute/expand/clone、transpose、narrow/slice（含非零 start 空视图、非零 offset 空视图、转置后空视图、空 reshape）；
  - 转换：F64→F32 溢出/NaN/±Inf、I64→I32 回绕、0 维转换。
- `tests/tensor/test_oracle.cpp` 增加 `# backend=torch` 来源头强制校验（拒绝 `reference-fallback` 或缺失来源头），并支持新 op 的消费；`empty/rand/randn` 只校验元数据，不比较未初始化/RNG 值。
- 复核结果：本机 PyTorch 仅对浮点→整数越界/NaN/Inf 返回目标最小值（平台相关），yatle 按既定确定性约定饱和/NaN→0；该偏差不放入 oracle，由单测固定并记录于 `docs/notes/i1-tensor-semantics.md` §3。其余新旧 90 个 case 全部与 PyTorch 一致。

## 2. BUG-002（严重）：空张量非零 start 的 narrow/slice

- `validate_impl` 对 `numel==0` 视图允许任意非负 `storage_offset`（不再要求 ≤ storage 元素数），与 PyTorch 一致；`Tensor::data_ptr()`/const 版本对空张量统一返回 `nullptr`，避免越界指针算术。
- `narrow`/`slice` 在结果为空时对 offset 计算采用饱和算术，避免已有极端 stride 空视图误拒；补非零 start、非零 offset 空存储、转置后空视图单测与 oracle case（`test_views.cpp`、`test_oracle.cpp`、fixture）。

## 3. BUG-003（严重）：浮点→更窄浮点越界 UB

- `convert_scalar<To>(From)` 对浮点→浮点（max_exponent 收窄）显式处理：NaN→NaN、±Inf 保留、有限越界映射 ±Inf、可表示范围才执行 `static_cast`，避免越界转换 UB。
- 补 F64→F32 溢出/±Inf/NaN/可表示最大值单测与 oracle（`test_dtype_dispatch.cpp`、`test_conversion.cpp`、fixture）；`item<float>()` 同路径覆盖。

## 4. BUG-005（一般）：非法 dtype 的 promote

- `promote(lhs, rhs)` 移除 `noexcept`/`constexpr`，对 `!is_valid(lhs) || !is_valid(rhs)` 抛 `DTypeError`（op=`promote`，消息含 `lhs=<数值>`/`rhs=<数值>`），不再静默提升；新增 core 与 tensor 单测。
- 同步更新 `docs/notes/dtype-promotion.md`。

## 5. BUG-006（一般）：空/单元素 stride 溢出误拒

- `compute_contiguous_strides` 对含 0 维的空张量采用饱和乘法：`zeros({0, INT64_MAX, INT64_MAX})` 现在可构造，strides 为 `{INT64_MAX, INT64_MAX, 1}`；非空张量仍严格检查溢出。
- `slice` 结果维度 size≤1 时新 stride 使用饱和乘法，结果 shape `(3,1)` 在旧 stride=3/step=`INT64_MAX` 下不再溢出误拒；`narrow`/`slice` 空结果 offset 饱和；`unsqueeze` 空张量插入 stride 饱和。
- 新增空张量 stride 饱和、单元素 slice 极端 step、空视图 offset 饱和单测。

## 6. BUG-007（轻微）：错误消息上下文

- `Storage::allocate`/`from_blob` 非法 dtype 改用 `Unknown(<数值>)`（如 `Unknown(99)`），保留数值上下文。
- `convert_scalar_to_dtype` 增加 `shape`/`device`/`op` 上下文参数，统一经 `raise_dtype` 抛错；新增 Storage 非法 dtype 数值断言、views/conversion 错误矩阵对 `op/shape/dtype/device` 的断言。

## 7. 文档与交付记录同步（OBS-I0-01/OBS-I1-01）

- 更新 `README.md`（当前进度、SDD-I1 基线状态、Tensor 目录与文档索引、oracle 本地步骤、约束范围）、`docs/environment.md`（I1 状态、79 tests、oracle venv/torch、CI run 链接）、`docs/architecture.md`（I1 Tensor 目录/头文件边界/SUGG-01 说明）、`docs/notes/dtype-promotion.md`、`docs/notes/i1-tensor-semantics.md`。
- `docs/notes/devlog-0001.md` 顶部加 I0 历史快照说明并链接本文件。

## 8. 本地验证（2026-12-27）

- `dev-debug` / `dev-release` / `ci` / `asan` 四预设配置、构建、`ctest`：均 **79/79 通过**（asan 预设带 leak/halt 环境变量；UBSan 下新增 F64→F32 越界转换用例通过）。
- `./build/dev-debug/yatle_probe`：退出码 0。
- `./build/dev-release/yatle_bench_smoke --benchmark_min_time=0.01s`：退出码 0（仅冒烟）。
- Oracle 重生成：`/tmp/opencode/oracle-venv/bin/python tools/oracle/gen_tensor_fixtures.py` → `wrote ... using torch backend`，90 cases，文件头 `# backend=torch`。
- CI：`main` 提交 `d462d48`（含修复提交 `ce21832`）run `52127658146` 两个 job 均 completed/success：<https://github.com/luoliawow/yatle/actions/runs/52127658146>；后续复验申请与 SE 验收状态见 `deliveries/I1-tensor-delivery.md` 与 `reviews/AR-I1-tensor.md`（待 SE 更新 RTM/复审）。
