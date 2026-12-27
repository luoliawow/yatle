# 工作令 WO-I0：迭代 0（准备与工具链）

> **状态更正（2026-12-27）**：按 `docs/requirements/reviews/BR-001-correction.md`，原 BR-001 未经项目所有者本人签署、不生效，RDS v1.0 基线暂缓；本工作令**不作为当前有效指令**，仅作历史执行记录保留。暂停 I1 及后续开发/验收推进，不再新增或下发工作令；待项目所有者本人评审确认基线后由所有者决定是否恢复/重发。

| 项 | 内容 |
|---|---|
| 工作令编号 | WO-I0 |
| 版本/状态 | **历史记录（原 v1.0；基线暂缓，暂停执行/不作为生效指令）** |
| 日期 | 2026-12-27 |
| 依据 | RDS v1.0-RC3 评审稿（待项目所有者评审；基线暂缓）第 3、5、6、9 节；BR-001（历史未生效）；`docs/design/SDD-yatle-v1.0-I0.md`（评审稿）；AR-INF-01～AR-INF-08（待评审提案） |
| 发出人（SE） | SE |
| 执行人（Dev） | 项目所有者 |
| 目标周期 | 迭代 I0 ≈ 1.5 周（2026-12-28～2027-01-07，约 15–18 h；Q-BR-06 A 确认，8 个 AR 全量交付） |
| 目标 | 在 WSL2 Arch Linux 上建立可复现的 C++26 工程底座、质量门禁与协作基础设施，为 I1 Tensor 迭代提供可依赖的构建、测试、CI、错误/日志/RNG 与文档骨架 |

## 1. 交付范围（本轮承诺 AR）

本工作令只包含以下 8 个 AR；**不包含** Tensor/算子/autograd 的功能实现、PyTorch oracle 夹具生成或 torch 环境安装（AR-IO-03 在 I1 全面交付，I0 只需 README/目录占位）。

| AR | 分配对象 | 交付物（建议路径） | 验收证据（SE 复核项） |
|---|---|---|---|
| AR-INF-01 | build | `CMakeLists.txt`、`CMakePresets.json`（`dev-debug`、`dev-release`、`asan`、`ci`）、目录骨架、README 构建章节 | 干净环境执行预设命令构建成功；`ctest` 通过；README 的安装/构建/测试命令可复制执行；`-Werror` 干净且未启用 `-ffast-math` |
| AR-INF-02 | tools/probe、docs | `tools/probe/yatle_probe.cpp`（独立 target）、`docs/cpp26-support.md`、`docs/adr/ADR-0001-toolchain.md`、`docs/adr/ADR-0002-cpp26-features.md`、实验特性编译开关 | 探针输出覆盖 `std::expected`、`std::print`、`std::span`、`std::mdspan`/`std::submdspan`、`std::inplace_vector`、`std::function_ref`/`std::copyable_function`、`std::simd`、`std::philox_engine`、`std::execution`、反射、契约、展开语句；每个实验特性有独立开关且可全部关闭；关闭配置构建与测试通过；ADR 记录证据与回退策略 |
| AR-INF-03 | tests、CI | GoogleTest/CTest 接入、Google Benchmark 冒烟接入、`.github/workflows/ci.yml`（或等价 CI 配置） | 本地 `ctest` 发现并通过示例测试；CI 在 Linux GCC16 容器完成 Debug/Release 构建与测试；ASan+UBSan 任务通过；CI 不安装 torch |
| AR-INF-04 | core/error | `include/ytl/core/error.hpp`、实现与单测 | 异常层级可用（至少 Error、ShapeError、DTypeError、DeviceError、IOError、IndexError）；错误消息包含 op/shape/dtype 上下文；内部检查宏可用；I/O `std::expected` 风格示例/单测通过 |
| AR-INF-05 | core/log | `include/ytl/core/log.hpp` 与单测/示例 | 分级日志（error/warn/info/debug）可编译与输出；Release 下 debug 级别可关闭；不引入第三方日志库 |
| AR-INF-06 | core/rng | `include/ytl/core/rng.hpp` 与单测 | `manual_seed`、均匀/正态采样、状态保存/恢复；同种子同序列、异种子不同序列、恢复后续序列一致；ADR 说明不与 PyTorch RNG 逐位对齐 |
| AR-INF-07 | docs/architecture | `docs/architecture.md`、公共/内部头约定、`docs/notes/adding-an-op-checklist.md`（新增算子接入清单） | 分层与依赖方向文档清晰；接入清单覆盖 shape 校验、前向 kernel、反向节点、单测、oracle、gradcheck、性能记录；除文档检查外，至少在骨架中体现 include/src 分层与无环依赖（可用简单依赖检查命令/脚本） |
| AR-INF-08 | docs、process | README 骨架、`docs/notes/devlog-0001.md`、协作模板（BR/CR/交付说明/验收报告/澄清问题单，可直接引用 RDS 附录 A） | 模板已实际用于本轮 BR-001 与交付说明；ADR-0001/0002 与 devlog #1 入库；文档索引可检索 |

## 2. 环境执行清单（Dev 在 WSL2 Arch Linux 内完成）

```bash
# 1) 基础工具（包名/版本以本机 pacman 仓库为准；不要安装 Linux NVIDIA 驱动到 WSL 内）
sudo pacman -Syu
sudo pacman -S --needed base-devel gcc cmake ninja git python python-pip

# 2) 记录环境（填入交付说明，同时写入 README 或 docs/environment.md）
uname -a
g++ --version        # 期望 GCC 16.x；若不是 16.x，请勿擅自降级标准，提交澄清问题
cmake --version      # 需支持 CXX_STANDARD 26，必要时在 target 上显式加 -std=c++26
ninja --version
python --version
git --version
# 可选：nvidia-smi（仅记录，本迭代不使用 GPU）

# 3) 仓库建议放在 WSL 原生文件系统（如 ~/projects/yatle），不要直接在 /mnt/c 上编译
# 4) I0 不要求安装 PyTorch；I1 开始前再建 oracle 环境（RDS 3.2）
```

**说明**
- 已确认环境（2026-12-27 BR-001）：WSL2 Arch Linux，`g++ 16.2.1 20260810`，Python 3.14.10，Git 2.98.0；`cmake`、`ninja` 尚未安装，作为步骤 1 安装项并记录实测版本；可选 GPU RTX 5070 Ti 仅记录、不在 I0 使用。
- 编译器版本以实测为准：Arch 官方仓库当前处于 GCC 16.x 系列；`yatle_probe` 结果才是特性可用性的最终依据（尤其是反射需 `-freflection`，契约/`std::simd`/展开语句的开关方式以本机 GCC 文档与实际编译为准）。
- SE 对 ADR-0002 的倾向：反射、契约、`std::simd`、展开语句在核心/CI 默认配置中关闭，另设实验 target/开关验证；Dev 可在 ADR 中提出不同方案并说明理由。
- 若 WSL/网络/软件包导致阻塞，按 RDS 8.5 提澄清问题（`Q-I0-nn`），不要静默更换工具链标准（例如改用 C++20 或 MSVC）。

## 3. 建议执行顺序（Dev 可调整，但需在交付说明写明实际顺序）

| 步骤 | 内容 | 关联 AR | 建议产出 |
|---|---|---|---|
| 1 | 环境安装、版本记录、创建仓库与目录骨架 | INF-01、INF-08 | 环境确认表、git 初始提交 |
| 2 | CMake 预设 + 警告选项 + GoogleTest/CTest 接线，跑通示例测试 | INF-01、INF-03 | 本地构建/测试绿灯 |
| 3 | `yatle_probe` 与实验开关、撰写 ADR-0001/0002、`docs/cpp26-support.md` | INF-02 | 特性矩阵与 ADR |
| 4 | `core/error`、`core/log`、`core/rng` 及单测 | INF-04、INF-05、INF-06 | 单测通过 |
| 5 | 架构文档、接入清单、协作模板、devlog #1、README 骨架 | INF-07、INF-08 | 文档评审 |
| 6 | CI 工作流（含 ASan+UBSan）并确认远端/本地运行结果 | INF-03 | CI 绿灯记录 |
| 7 | 整理交付说明，逐 AR 附证据，申请 SE 验收 | 全部 | `docs/requirements/deliveries/I0-delivery.md`（模板见 RDS 附录 A.3） |

**I0 明确不做**：TEN/OP/AG/NN 等任何功能实现；oracle 夹具正式交付；benchmark 基线采集；PyTorch 环境安装；CUDA；额外的架构抽象（例如反射自动注册、模块化）。

## 4. SE 验收方式（预告）

SE 收到交付说明后，将至少复核：
1. 按 README/预设命令在干净构建目录重新配置、构建、运行 `ctest`；检查 `-Werror`、关闭实验开关的配置。
2. 检查 `yatle_probe` 输出与平台文档是否一致、是否实测而非抄写；检查 ADR-0001/0002 的取舍依据与回退策略。
3. 检查 CI 配置是否确实运行了 Debug/Release 与 ASan+UBSan，且未安装/依赖 torch；检查日志链接或运行记录。
4. 抽查错误/日志/RNG 的单测，确认验收证据与 RTM 一致；确认模板、架构文档、接入清单、devlog 已落地。
5. 逐 AR 给出 `通过 / 有条件通过 / 不通过`；不通过项登记 BUG 并回退“开发”；通过项在 RTM 中置为“完成”，随后发出 WO-I1（并同步更新设计基线）。

## 5. 本轮（I0）交付要求

- ~~BR-001 已通过，I0 设计基线见 `docs/design/SDD-yatle-v1.0-I0.md`；Dev 按本工作令与 SDD-I0 执行。~~（2026-12-27 更正：BR-001 未经项目所有者本人签署、不生效；RDS 与 SDD 暂缓；本工作令暂停，不再作为当前指令）
- 交付时提交《交付说明》`docs/requirements/deliveries/I0-delivery.md`（模板见 RDS 附录 A.3），逐 AR 附提交哈希、可复现命令、测试/CI/探针日志与文档路径。
- 澄清问题按 `Q-I0-nn` 格式成批提交（RDS 附录 A.5）；阻塞问题先做不依赖该问题的 AR，不得静默偏离设计基线或降低验收标准。
- 本轮请标注“【交付】I0 交付说明”；SE 将派生只读审计子 agent 核查证据与追溯后出具验收报告 `docs/requirements/reviews/AR-I0.md`。
