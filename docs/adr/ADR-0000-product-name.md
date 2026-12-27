# ADR-0000：产品名称与命名空间

| 项 | 内容 |
|---|---|
| 状态 | **已接受（Accepted）**——2026-12-27 项目所有者选定第二轮首选 `yatle` / `ytl` |
| 日期 | 2026-12-27 |
| 提案人 | SE |
| 决策人 | 项目所有者（Dev/Sponsor），SE 记录 |
| 决定 | 产品名 **`yatle`**（YATLE — Yet Another Tensor Learning Engine）；C++ 命名空间 **`ytl`** |
| 影响 | 产品名、C++ 命名空间、头文件根、工具/宏前缀、文档编号与文件名；不改变任何功能需求（IR/SR/AR）的编号、内容与迭代分配 |
| 备选记录 | 第一轮 `till` / `tact` / `tad` 未采纳；第二轮 `nyala` / `tadix` 未入选（详见第 3–4 节） |

## 1. 背景与目标

`ct` 只是占位名（过于通用、与 CT 医学影像/C++ 模板等缩写冲突，也缺少辨识度）。项目需要一个新的产品名，参考 **GNU / YAML 风格**：小写、短、可发音、易输入；有“自指/回溯”缩写（GNU's Not Unix、YAML Ain't Markup Language）或“Yet Another ...”式扩展；并且工程标识符要短。

命名约束：
- **产品名**：小写英文或缩写，优先 3–5 个字母，可发音、易记、易输入；契合“从零实现的学习型自动微分/深度学习框架”的气质；不直接包含 PyTorch/Torch 商标，不使用 `notorch` 这类否定式命名。
- **命名空间**：2–3 个小写字母，可读、尽量避开已广泛占用的名字（如 `std`、`tl`、`til`）。
- **可检索性**：在 C++/深度学习/自动微分/Arch Linux 包生态中没有同名的主流框架、库或命令；完全无重名不现实，但需避开直接冲突。
- **可演进**：命名时 RDS 尚未基线、尚无产品代码；改名成本应尽量低。

## 2. 决策：yatle / ytl

**采用 `yatle` 作为产品名，`ytl` 作为 C++ 命名空间。**

- 全称 / 回溯扩展：**YATLE — Yet Another Tensor Learning Engine**。
- 自指读法：**YATLE's a Tensor Learning Engine**（YATLE's → Y、a → A、Tensor → T、Learning → L、Engine → E，逐字母对应 YATLE）。它同时具备 YAML 的 “Yet Another ...” 句式与 GNU 的逐字母自指。
- 气质：5 字母、小写、可发音（读作“YAT-lee”或“YAY-tel”均可，团队内统一即可）；直接点明 Tensor、Learning、Engine。
- 命名空间 `ytl`（3 字母，取 YATLE 的关键字母）：简短且未发现主流同名 C++ 库；不采用 `yat`（已有 theplu::yat 等使用）。

**执行与使用约定**
- 品牌在代码、仓库名与命令前缀中用 **`yatle`**；作为缩写标题时可全部大写 **YATLE**。
- 代码标识：`namespace ytl`；头文件根 `include/ytl/`、聚合头 `<ytl/ytl.h>`；类型如 `ytl::Tensor`、`ytl::nn::Linear`。
- 工具/探针：`yatle_probe`（源码 `tools/probe/yatle_probe.cpp`）；后续 CLI 统一用 `yatle_*` 或 `yatle-*` 前缀，暂不使用裸 `yatle` 命令。
- CMake：项目/包名 `yatle`，`find_package(yatle)`；导出 target 建议 `yatle::yatle`（最终由 AR-INF-01 定稿）。
- 构建开关：`YATLE_ENABLE_*`（如 `YATLE_ENABLE_REFLECTION`）；代码内断言/校验宏：`YTL_*`（如 `YTL_ASSERT`），最终在 ADR-0001/0002 定稿。
- 文档编号与文件名：`YATLE-RDS-001`；`RDS-yatle-v1.0.md`、`RTM-yatle-v1.0.csv`、`TRACE-yatle-v1.0.md`；`WO-I0.md` 不含旧名，保持。
- 候选扩展格式（候选池 C-04，尚未纳入 v1.0）：`.yatle`。
- 命名风险与提醒：公开/正式发布前，在 GitHub、PyPI、crates.io、AUR、Arch 官方仓库与域名注册商处复查；README 中说明本项目与 “Yatel”（Python 图数据框架）、PyPI `ytl`（货运装载工具）以及 YATL 家族小工具无关联；不使用裸 `yatle`/`ytl` 作为全局命令，避免与已有工具混淆。

**已执行的改名范围（均于 2026-12-27 完成）**

| 项 | 改名前（占位） | 现用值 / 结果 |
|---|---|---|
| 产品名 | `ct` | `yatle`（标题/缩写写作 YATLE） |
| C++ 命名空间 | `ct` | `ytl` |
| 头文件根 / 聚合头 | `include/ct/`、`<ct/ct.h>` | `include/ytl/`、`<ytl/ytl.h>` |
| 特性探针 | `ct_probe` | `yatle_probe` |
| 构建开关/宏 | `CT_*`（如占位约定） | 构建选项 `YATLE_ENABLE_*`；代码内宏 `YTL_*`（最终以 ADR-0001/0002 为准） |
| 文档编号 | `CT-RDS-001` | `YATLE-RDS-001` |
| 需求文档文件名 | `RDS-ct-v1.0.md`、`RTM-ct-v1.0.csv`、`TRACE-ct-v1.0.md` | `RDS-yatle-v1.0.md`、`RTM-yatle-v1.0.csv`、`TRACE-yatle-v1.0.md` |
| 方案目录 | `cpp-torch/`（中性占位） | `yatle/`（WSL 实际仓库建议 `~/projects/yatle`，由 Dev 创建） |
| 历史路线图 | [cpp26-torch-roadmap.md](../../../cpp26-torch-roadmap.md) | 作为历史背景保留，文中 `ct` 占位不改；RDS 已声明以 RDS 为准 |

- RDS 修订记录新增 v1.0-RC2（产品命名替换），IR/SR/AR 编号、需求内容与迭代分配均未改变。
- `generate_rtm.py` 已更新文件名并重新运行：10 IR / 38 SR / 69 AR，追溯校验通过；RTM 与 TRACE 已按新文件名重新生成。
- 需求基线 BR-001 仍在等待 Dev 评审；命名替换不改变任何验收准则。

## 3. 第一轮候选（未采纳，仅存档）

| 候选（品牌） | 全称 / 自指式扩展 | 命名空间 | 结论 | 未采纳的主要原因（公开网页快速筛查） |
|---|---|---|---|---|
| `till` | TILL: Tensor Inference & Learning Library；*TILL's Inference & Learning Library* | `tll` | 第一轮推荐，未采纳 | PyPI 已有 `till-core`（提供 `till` 命令）与 `till-ac`/till.ac 等同名产品；另有 Till 支付品牌 |
| `tact` | TACT: Tensor Autograd & C++ Toolkit；*TACT's a C++ Tensor Toolkit* | `tct` | 第一轮备选，未采纳 | TON 的 Tact 智能合约语言（`tact` 编译器）；AUR `tact-bin`；TACT 作为 ML 论文方法名多次出现 |
| `tad` | TAD: Tensors And Derivatives；*TAD's Automatic Differentiation* | `tad` | 第一轮备选，未采纳 | TADLib（Tiny Automatic Differentiation Library）、tad-mctc 等自动微分近名；AUR `tad` / `tmux-tad`；TAD 被专利用作 Tensor Automatic Differentiation |

## 4. 第二轮候选与评估（2026-12-27 公开网页快速筛查，非法律/商标检索）

| 候选（品牌） | 全称 / 自指式扩展 | 命名空间 | 已发现的同名/近名情况 | 结论 |
|---|---|---|---|---|
| **yatle** | **YATLE: Yet Another Tensor Learning Engine**；*YATLE's a Tensor Learning Engine*（YATLE's=Y，a=A，Tensor=T，Learning=L，Engine=E） | **ytl** | 精确检索未见同名软件或包；“Yatel”（Python 图数据框架，yatel.readthedocs.io）是字母换位近名；YATL 家族有一批无关小工具（待办、模板、Haxe 补间、转换语言专利）；PyPI `ytl` 是货运装载工具（非 C++/ML）；Arch 官方仓库未检索到 yatle 包 | **已采纳** |
| `nyala` | NYALA's Your Autodiff & Learning Architecture（“Nyala is your ...”）；NYALA 为非洲羚羊名 | `nyl`（不建议 `nya`） | AUR `nyala-bin` 是终端浏览器（0.3.0，2026-12 更新，Conflicts: nyala）；`nya` 已被小型 C++ 项目 NyaEditCore/libnya 使用；未见同名 ML 框架 | 未入选，留作未来参考 |
| `tadix` | TADIX: Tensor Autodiff, Differentiation, Inference & eXecution；*TADIX's a Differentiable Inference eXecutor* | `tdx`（备选 `tdi`） | 仅见旧军用缩写 TADIXS，无软件/ML 框架撞名；`tdx` 与 Intel TDX、Delphi TDx 库存在缩写关联 | 未入选，留作未来参考 |

### 4.1 已考察并排除的其他名字（摘要）

| 名字 | 排除原因（摘要） |
|---|---|
| `yatl` | AUR `yatl`（Yet Another Task List）、PyPI/npm `yatl`（模板语言）、专利 YATL（Yet Another Transformation Language）、Haxe YATL 补间库、AHK 待办工具；AUR `tad` 等 |
| `tilt` | Tilt（Kubernetes 开发工具 tilt.dev）；Arch Extra `ruby-tilt` 提供 `/usr/bin/tilt`；NVIDIA TLT（Transfer Learning Toolkit）与 `tltorch` |
| `tern` | Tern 编程语言（ternlang.dev）、TernJS、AUR `tern`（PostgreSQL 迁移 CLI）、R 包 `tern`、TernGrad；`trn` 被 TRN 地形导航库等使用 |
| `yad` / `yadl` / `yadll` / `yaad` | Arch Extra 已有 `yad`；PyPI/GitHub 有多个 YADLL 风格深度学习教学库；YAAD.jl（Julia）直接撞名 |
| `yare` / `yagl` / `yate` / `yarn` / `yard` | YARE RISC-V 模拟器/HTTP 回显服务/正则格式；YAGL 图语言/游戏启动器；Yate 电话引擎；Yarn 包管理器；YARD 文档工具 |
| `tame` / `tale` / `tide` / `tile` / `tint` / `tent` | TAME、TALE、TIDE（检测工具箱/NCCL TIDE）、TileDB/TileLang（`tle`）、Tint（WebGPU/Dawn 着色器编译器）等已有较多同名工具或 ML 方法 |
| `tilde` / `talc` | Tilde AI（TildeOpen LLM）、PyPI `tilde`（材料信息学 ML 库）、TILDE 论文方法；TALC 生信 C++ 工具、Talc 编程语言、PyPI `talc`、TALC 音频模型；`tde`/`tlc` 也被使用 |
| `yacle` / `yarle` / `yadle` | otiai10/yacle（Yet Another CWL Engine）；Yarle（Evernote 转 Markdown 工具，1.8k stars）；Yadle File Intelligence 平台 |
| `yatr` / `tacit` | crates.io/Go 的 yatr 任务运行器；Arch 系 Tacit OS、C++23 的 `tacit` 库、2025 年 Tacit 学习方法 |
| `anode` / `diode` / `axle` / `tadle` | Neural ODE 方法 ANODE、TDengine Anode；DIODE 模型窃取框架；Axle 语言/构建系统/AXLE Lean 云服务/`namespace axl`；2026 年电价预测论文 TADLE、AUR `tdl` |

> 以上为公开网络快速筛查，不是穷尽的商标、域名或包仓库检索。公开/正式发布前仍需复查；最终发布名以项目所有者决定为准。

## 5. 参考链接（命名冲突核查）

- PyPI `till-core`（Till 配置密钥 CLI）：<https://pypi.org/project/till-core/>；`till-ac`/till.ac：<https://pypi.org/project/till-ac/>
- TON Tact 语言文档：<https://docs.tact-lang.org/>；AUR `tact-bin`：<https://aur.archlinux.org/packages/tact-bin>
- TADLib（Tiny Automatic Differentiation Library）：<https://github.com/autonull/tadlib>；tad-mctc：<https://github.com/tad-mctc/tad-mctc>；AUR `tad`：<https://aur.archlinux.org/packages/tad>
- Tilt：<https://tilt.dev/>；Arch `ruby-tilt`：<https://archlinux.org/packages/extra/any/ruby-tilt/>；TensorLy-Torch（`tltorch`）：<https://tensorly.org/torch/stable/>
- AUR `yatl`（Yet Another Task List）：<https://aur.archlinux.org/packages/yatl>；PyPI `yatl`：<https://pypi.org/project/yatl/>；YATL 专利：<https://patents.google.com/patent/US8813047B2/en>
- Tern 语言：<https://ternlang.dev/>；Microsoft Terminal 的 TIL（`namespace til`）：<https://github.com/microsoft/terminal>
- Yatel（Python 图数据框架）：<https://yatel.readthedocs.io/>
- AUR `nyala-bin`（终端浏览器）：<https://aur.archlinux.org/packages/nyala-bin>
- Arch Linux 官方仓库检索：<https://archlinux.org/packages/>（2026-12-27 对 `till`、`tact`、`tll`、`tad`、`yatl` 等的关键词检索）
