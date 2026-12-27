# I0 迭代验收报告

> **基线状态更正（2026-12-27）**：项目所有者本人指出 RDS 尚未经其评审确认、原 BR-001 未经本人签署；按 [BR-001-correction.md](BR-001-correction.md)，v1.0 需求基线暂缓，暂停 I1 及后续开发/验收推进，不再新增基线或下发工作令。本验收报告及其中“通过/完成/RTM 更新”仅为基线暂缓前的 SE 历史自检/工作记录，**不构成生效验收结论**；已合并代码保留为历史，待项目所有者本人评审基线后决定是否确认或重审。原报告内容保留作历史留档。

- 验收对象（commit/tag、交付说明）：I0 提交 `002ea5a`、`a758ce7`（经 PR #1 合并至 `main` `0632666`）；交付记录见 `docs/requirements/deliveries/I0-delivery.md`（SE 补登记，原 Dev 交付说明缺失）
- 验收日期 / 验收人（SE）：2026-12-27 / Yatle SE
- 验收依据：`WO-I0.md` v1.0、`SDD-yatle-v1.0-I0.md` v1.0、`SDD-yatle-v1.0-basic-feature.md` v1.0、`docs/architecture.md`、RDS v1.0 对应 SR/AR
- 复跑命令与结果摘要：
  - 在 `/tmp` 从 `git archive HEAD` 生成干净副本（`main` = `0632666`），执行 `dev-debug`、`dev-release`、`ci`、`asan` 四预设配置/构建/`ctest`：均 **73/73 通过**（ASan/UBSan 预设带 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`、`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`）；重复运行 3 次无抖动。
  - `./build/dev-debug/yatle_probe` 退出码 0，输出 15 项特性与 `docs/cpp26-support.md` 一致；`compile_commands.json` 实测 `-std=c++26 -Wall -Wextra -Wpedantic -Werror`，无 `-ffast-math`。
  - 四个实验开关分别 ON 与全部同时 ON：配置/构建/`ctest` 均通过（73/73）；默认四开关全关配置通过。
  - 依赖检查：`include/ytl` 无内部头引用、无 `using namespace std`、`include/ytl/core` 无反向包含 tensor/ops/autograd/nn、构建配置无 `-ffast-math`。
  - 远端 CI：PR #1 的 GitHub Actions run `52117553959` 两个 job（Linux GCC16 Debug/Release + probe；Linux GCC16 ASan+UBSan）均 completed/success，运行页 <https://github.com/luoliawow/yatle/actions/runs/52117553959>；工作流未安装/依赖 PyTorch。SE 未下载 artifact 逐字节核验（仅核对运行页与工作流配置）。

## 逐 AR 结论

| AR 编号 | 结论（通过/有条件通过/不通过） | 证据核对 | 遗留项/BUG |
|---|---|---|---|
| AR-INF-01 | 通过 | 干净副本四预设配置/构建通过，`ctest` 73/73；编译命令含约定警告且无 `-ffast-math`；README 构建命令可复制执行；CI 在 Arch GCC16 容器构建成功 | 无（文档状态更新见 OBS-I0-01） |
| AR-INF-02 | 通过 | 探针退出 0、15 项输出与 `docs/cpp26-support.md` 一致；四开关默认 OFF 且分别/同时开启均构建测试通过；ADR-0001/0002 入库且含回退策略 | 无（`std::execution::just` 不可用已如实记录） |
| AR-INF-03 | 通过 | 本地 GTest/CTest 73 tests 全部通过；Google Benchmark 冒烟 target 存在；CI run 52117553959 两个 job success；工作流无 torch 安装/依赖；日志上传 artifact 已配置 | 无；artifact 内容未下载（残余核验限制，不构成失败） |
| AR-INF-04 | 通过 | `tests/core/test_error.cpp` 覆盖异常层级/可捕获性/上下文/`parse_u64` `std::expected` 路径/内部宏；ASan/UBSan 通过 | 无 |
| AR-INF-05 | 通过 | `tests/core/test_log.cpp` 覆盖四级格式与 Release debug 关闭；无第三方日志库；ASan/UBSan 通过 | 无 |
| AR-INF-06 | 通过 | `tests/core/test_rng.cpp` 覆盖同种子/异种子/状态恢复/非法状态/分布；Tensor `rand/randn` 已接入默认生成器并有测试；ADR-0002 记录不逐位对齐 PyTorch | 无 |
| AR-INF-07 | 有条件通过（跨 I0–I1 分段，未完成） | 架构文档、头边界约定、接入清单、依赖检查命令存在且检查通过；接入清单尚未在首个算子（AR-OP-01）交付中使用复核 | 遗留：AR-OP-01 交付时按清单复核并在交付说明登记；RTM 保持“开发” |
| AR-INF-08 | 通过 | README、docs/adr、docs/notes、5 类协作模板入库；BR-001 实际使用评审模板；ADR-0001/0002 与 devlog #1 存在；文档可检索 | 无阻塞；OBS-I0-01（README/environment/devlog 状态文字过时）与 OBS-I0-02（交付说明缺失）为遗留整理项 |

## 缺陷清单

| BUG 编号 | 严重级别（阻塞/严重/一般/轻微） | 关联 AR | 现象与复现步骤 | 责任人与期限 |
|---|---|---|---|---|
| OBS-I0-01 | 轻微（文档） | AR-INF-01/03/08 | `README.md` 仍写“I0 进行中”、SDD-I1 标为“v0.1 评审稿”、目录未列 Tensor；`docs/environment.md` 写“CI 尚未实际运行”“21/21”；`devlog-0001.md` 测试数 21。复现：`grep -n "评审稿\|21/21\|尚未实际运行" README.md docs/environment.md docs/notes/devlog-0001.md` | Dev；下一轮交付前更新（不阻塞 I0 结论） |
| OBS-I0-02 | 一般（流程） | AR-INF-08 | I0 交付说明 `docs/requirements/deliveries/I0-delivery.md` 未按 WO-I0/SDD-I0 在交付时提交；SE 已补登记并标明来源待 Dev 确认 | Dev；本轮确认 |
| OBS-I0-03 | 提示 | AR-INF-03 | SE 仅核对 CI 运行页结论与 workflow 配置，未下载 artifact 日志逐字节比对 | Dev/SE；后续如需可在 GitHub 下载并归档 |

> 未被列为 BUG 的过程项（历史记录）：`WO-I1` 未在 I1 Tensor 实现前签发（当时原记录称 SDD-I1-Tensor 已基线；现设计基线随需求基线暂缓）；`CR-001`（basic-feature 范围确认）未正式出文但范围未变更；由 SE 在 I1 工作中补正（现因基线暂缓暂停）。

## 需求与 RTM 更新

- 状态变更（RTM，按最短板块卷积）：
  - AR-INF-01～06、AR-INF-08：**完成**；AR-INF-07：保持 **开发**（跨 I0–I1，未完成）。
  - 父项按卷积自动更新：SR-SYS-01、SR-SYS-02、SR-SYS-03 由“开发/分析”汇总为 **完成**（其子 AR 全部完成）；SR-SYS-04、SR-SYS-07、SR-SYS-05 仍因未完成的 AR 保持“分析/开发”；IR-05 汇总为 **完成**（SR-SYS-01/02 均完成），IR-06、IR-07、IR-09 保持“分析/开发”。
- 新 CR/候选需求：无范围/验收/优先级/迭代变更；不需要 CR。
- 下一迭代建议与门禁：
  1. **I1 剩余范围**按 `WO-I1.md` 执行；AR-INF-07 在 AR-OP-01 接入时复核关闭。
  2. 立即关闭 OBS-I0-01/OBS-I0-02（更新 README/environment/devlog 状态、确认 I0 交付记录）。
  3. I1 Tensor 验收结论见 `AR-I1-tensor.md`（AR-TEN-01/03/04/05 不通过，优先关闭 BUG-001～007 并复审）。
  4. I1 Gate 仍按 RDS §9.1：Tensor/OP/IO 前向 oracle、safetensors 互操作、naive matmul 基线、ASan/UBSan 全通过；CI 不安装 torch。
