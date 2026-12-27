# YATLE 学习型深度学习框架 需求设计说明书（RDS）

> **基线状态更正（2026-12-27）**：按项目所有者决定，**v1.0 需求基线暂缓**，当前状态为 **“待项目所有者评审（基线暂缓）”**（本文档标记为 v1.0-RC3 评审稿）。原 BR-001 中“Dev 确认/Dev ✓”并非项目所有者本人签署，BR-001 不生效（纠正记录见 [reviews/BR-001-correction.md](reviews/BR-001-correction.md)；审阅指南见 [reviews/RDS-v1.0-review-guide.md](reviews/RDS-v1.0-review-guide.md)）。自即日起暂停 I1 及后续开发/验收推进，不再新增基线或下发工作令。本文中“已基线/基线锁定/变更须走 CR/工作令生效/设计基线已锁定”等表述在项目所有者本人书面确认前**不生效**，仅作为待评审提案与历史记录保留；范围内外与需求条目内容未改动（IR 10 / SR 38 / AR 69）。

> 产品名：**yatle**（YATLE — Yet Another Tensor Learning Engine；自指读法 *YATLE's a Tensor Learning Engine*）；C++ 命名空间：`ytl`。命名决策见 [ADR-0000](../adr/ADR-0000-product-name.md)。
> 本文档模拟 IPD/研发需求管理实践：原始输入（RR）经分析形成初始需求（IR），再分解为系统需求（SR）与分配需求（AR）；SE 负责需求基线与验收，开发负责实现并提交证据。概念参考华为 CodeArts Req 的研发需求分层与状态机，不冒充任何官方模板。

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 文档编号 | YATLE-RDS-001 |
| 文档名称 | YATLE 学习型深度学习框架需求设计说明书（RDS） |
| 版本 | v1.0-RC3（评审稿，待项目所有者评审；基线暂缓） |
| 日期 | 2026-12-27 |
| 角色 | SE：本会话中的需求设计者；项目所有者：评审、批准与最终范围决策（也是开发者） |
| 适用范围 | v1.0 需求提案（CPU、WSL2 Arch Linux、C++26、GCC 16.x） |
| 当前状态 | **待项目所有者评审（基线暂缓）**——原 BR-001 未经项目所有者本人评审/签署，不生效；暂停 I1 及后续开发/验收推进，不再新增基线或下发工作令；范围、验收准则、优先级、迭代分配均为待确认提案 |
| 权威性 | 本 RDS 是 v1.0 需求评审稿（非生效基线）；[cpp26-torch-roadmap.md](../../../cpp26-torch-roadmap.md) 为背景与计划参考，如有冲突以本 RDS 评审稿为准，但确认前不作为已锁定约束 |

### 1.1 修订记录

| 版本 | 日期 | 作者 | 修订说明 | 状态 |
|---|---|---|---|---|
| v1.0-RC1 | 2026-12-27 | SE | 将原始学习诉求与上一版路线图重构为 RR→IR→SR→AR 需求体系，定义协作模式与迭代 0 工作令 | 历史（已取代） |
| v1.0-RC2 | 2026-12-27 | SE | 产品命名替换：ct → yatle，命名空间 ct → ytl（依据 ADR-0000）；IR/SR/AR 编号、需求内容与迭代分配不变 | 历史（已取代） |
| v1.0 | 2026-12-27 | SE | 原记录：BR-001 基线评审通过并锁定 v1.0 基线；按 C-01 澄清 SR-SYS-01 的 PyTorch 依赖表述，按 C-02 统一 SR-OP-02 为“迭代 I4”；确认 I0 按约 1.5 周排期（Q-BR-06 A）。**更正：BR-001 未经项目所有者本人签署，本行基线锁定不生效，见 v1.0-RC3** | 历史（已暂缓） |
| v1.0-RC3 | 2026-12-27 | SE | 按项目所有者决定暂停 v1.0 基线：BR-001 未经所有者本人评审/签署，RDS 状态恢复为“待项目所有者评审（基线暂缓）”；新增审阅指南与纠正记录；暂停 I1 及后续开发/验收推进，不再新增基线或下发工作令。IR/SR/AR 条目内容与数量不变（10/38/69） | **待项目所有者评审（基线暂缓）** |

### 1.2 术语与缩略语

| 术语 | 说明 |
|---|---|
| RR（Raw Requirement） | 原始需求：来自客户/用户的原始问题或诉求，本项目仅作来源记录 |
| IR（Initial Requirement） | 初始需求：站在客户/市场角度、以完整背景和标准格式重新描述的价值需求 |
| SR（System Requirement） | 系统需求：站在研发视角，系统对外呈现的、可测试的功能与非功能需求 |
| AR（Assigned Requirement） | 分配需求：按组织/模块分工，由 SR 进一步分解分配到子系统/模块的可交付需求；AR 是最小研发需求单元，不再向下分解（开发内部的任务拆解不属于需求层级） |
| BR（Baseline Review） | 基线评审：评审通过后需求进入基线锁定 |
| CR（Change Review/Request） | 变更评审/变更请求：修改已基线需求的唯一通道 |
| CCB | 变更控制委员会：本项目由 SE 与 Dev 组成，SE 负责影响分析，双方确认后生效；最终范围决策权归项目所有者 |
| DFX | Design for X：可测试性、可维护性、可扩展性、可移植性、可靠性等非功能属性 |
| Oracle | 正确性基准：本项目中以 PyTorch 生成的期望输出/梯度作为对照 |
| Gradcheck | 梯度检验：float64 中心差分对比解析梯度 |
| DoR / DoD | Definition of Ready / Definition of Done：AR 进入开发的准入条件 / 完成的验收条件 |
| RTM | 需求跟踪矩阵（Requirement Traceability Matrix），本项目以 CSV 维护 |

### 1.3 参考文件

- 华为云 CodeArts Req 文档：IPD 系统设备类项目（RR、IR、SR、AR 的定义与追溯、基线、变更评审）：<https://support.huawei.com/enterprise/en/doc/EDOC1100452933/29318bbb/ipd-system-device-projects>
- 华为云 CodeArts Req 用户指南（研发需求生命周期：初始、分析、开发、测试、完成）：<https://support.huaweicloud.com/usermanual-projectman/codeartsreq-usermanual-pdf.pdf>
- GCC C++ 标准支持状态：<https://gcc.gnu.org/projects/cxx-status.html>
- GCC 16 系列变更：<https://gcc.gnu.org/gcc-16/changes.html>
- PyTorch 文档：<https://pytorch.org/docs/stable/>
- safetensors 文档：<https://huggingface.co/docs/safetensors/index>

---

## 2. 需求来源与分层规则

### 2.1 原始输入（RR，来源记录，不作为独立工作项管理）

| 编号 | 原始输入摘要 | SE 处理结果 |
|---|---|---|
| RR-01 | “我想用 cpp26 开发一个对标 torch 的 cpp 框架作为学习，帮我分解需求安排计划。” | 识别学习原理、语义对标、端到端训练、工程质量等价值诉求；形成 IR-01～IR-06、IR-10 及上一版路线图 |
| RR-02 | “我的工作将在 WSL Arch Linux 进行，请你仿照华为需求管理按 IR/SR/AR 进行需求拆解，你作为 SE 给出需求设计说明书由我作为开发完成，模拟我工作的模式。” | 固化运行环境诉求（IR-07）；明确协作与验收模式（IR-10）；确定 IR/SR/AR 分层、状态机、BR/CR 机制 |

> 说明：原始输入中没有显式提出的 IR-04、IR-05、IR-08、IR-09 由 SE 根据“对标 PyTorch 的学习型框架”推导而来，已在来源列标注“SE 分析”，需 Dev 在 BR-001 中确认。

### 2.2 分层定义与本项目裁剪

层级关系：**RR → IR → SR → AR**（参考华为研发需求 IR→SR→AR 的分解规则；AR 不可再分解为下一级需求）。本项目不单独建立 SF（系统特性）工作项；开发内部的编码任务（Task）由 Dev 在工作令下自行拆分，不计入需求基线。

| 层级 | 定义（参考华为） | 本项目视角 | 数量 |
|---|---|---|---|
| RR | 客户/用户的原始问题或诉求 | 上述 2 条来源记录 | 2（仅记录） |
| IR | 从内外部客户/市场角度重新准确描述的需求 | 学习价值与成果诉求（为什么做、带来什么价值） | 10 |
| SR | 站在研发视角，系统对外呈现的、可测试的功能与非功能需求 | 整个“yatle 框架”作为一个系统的黑盒行为与质量属性 | 38 |
| AR | 按基层分工，将 SR 分解到子系统/模块的可交付需求 | 分配到 core、tensor、ops、autograd、nn、optim、data、io、tests、bench、examples 等模块，含验收证据 | 69 |

### 2.3 需求属性、编号规则与状态机

**编号规则**：IR 为 `IR-nn`；SR 为 `SR-<类别>-nn`（SYS/TEN/OP/AG/NN/IO/PERF/EX）；AR 为 `AR-<模块>-nn`（INF/TEN/OP/AG/NN/OPT/DATA/TRAIN/IO/ORACLE/PERF/EX）。编号一经分配不再复用；需求废弃时状态置为“完成”并在 CR 中说明，或从基线移除并保留历史记录。

**属性**：
- 每个 IR/SR/AR 均具有唯一编号、陈述、来源/父项、优先级、目标迭代与验收口径；AR 额外标明分配对象与验收证据。
- 优先级：`高` = v1.0 必须；`中` = v1.x 候选；`低` = 暂不排期。本 RDS 第 4–6 节列出的条目均为 `高`（v1.0 必须）。
- 需求类型：功能、性能、可靠性、可测试性、可维护性、可扩展性、可移植性、约束（可组合标注）。

**研发需求生命周期（状态机）**：参考华为 CodeArts Req，采用 `初始 → 分析 → 开发 → 测试 → 完成` 五个状态。

| 状态 | 进入条件 | 责任角色 |
|---|---|---|
| 初始 | 需求新建，尚未分析与分解 | SE |
| 分析 | 需求被重新描述、分解并纳入 RDS 评审；当前所有 IR/SR/AR 处于此状态 | SE |
| 开发 | BR-001 通过、需求基线建立且对应工作令（WO）发出后，AR 进入开发；SR/IR 不单独流转，由子项汇总 | Dev |
| 测试 | Dev 提交交付说明与证据，SE 开始验收（需求验证） | SE（Dev 配合） |
| 完成 | SE 验收通过，证据归档，RTM 更新 | SE |

**状态汇总（卷积）规则**：按阶段顺序 `初始 < 分析 < 开发 < 测试 < 完成`，父项状态取其所有子项中的**最低阶段**（短板原则）：例如某 SR 下任一 AR 仍在“分析”，则该 SR 为“分析”；全部 AR 到达“测试/完成”且至少一个在“测试”，则 SR 为“测试”；全部 AR 为“完成”时 SR 为“完成”。IR 由 SR 状态按同一规则汇总。AR 是状态推进的最小单位。

**基线管理（基线暂缓）**：原 BR-001 记录（`reviews/BR-001.md`）未经项目所有者本人评审/签署，不生效（见 `reviews/BR-001-correction.md`）。第 4–6 节需求字段（范围、验收准则、优先级、迭代分配）**尚未进入基线锁定**，当前均为待项目所有者评审的提案；`RTM-yatle-v1.0.csv` 基线列统一为“待所有者评审（基线暂缓）”。项目所有者本人完成评审并签署新的 BR 后，SE 再发布基线版本并恢复 CR/工作令/验收流程；在此之前暂停 I1 及后续开发与验收推进。所有状态、基线与证据链接在 RTM 中维护，其中状态列保留的既有“完成/开发”等值仅为历史实施/自检记录，不构成生效验收结论。

### 2.4 v1.0 范围边界

**范围内（必须全部交付）**：第 4–6 节全部 IR/SR/AR；CPU 单设备；WSL2 Arch Linux 本地开发 + Linux GCC16 容器 CI；safetensors 互操作；MNIST MLP、MNIST CNN、字符级 tiny GPT 三个示例与发布文档。

**范围外（v1.0 不交付，详见 9.3 候选需求池）**：CUDA 后端、Python 绑定、图捕获/编译/融合、分布式训练、ONNX 导出、量化、混合精度训练（fp16/bf16）、稀疏张量、高级索引、einsum、BatchNorm/GroupNorm、学习率调度器、梯度裁剪、高阶自动微分、hooks、checkpoint 重计算、Windows 原生/MSVC/clang-cl 支持、C++ Modules 主线化、`std::execution` 依赖、加载 `torch.save` pickle。**任何范围外的实现都不作为 v1.0 验收项，且不得挤占基线 AR 的验收证据投入。**

---

## 3. 系统概述与设计约束（SE 方案基线）

### 3.1 产品定位与干系人

| 项 | 内容 |
|---|---|
| 产品 | `yatle`（YATLE — Yet Another Tensor Learning Engine；C++ 命名空间 `ytl`）：一个从零实现、CPU 优先、C++26 开发的深度学习学习型框架；命名决策见 [ADR-0000](../adr/ADR-0000-product-name.md) |
| 直接用户 | 项目所有者（既是 Dev，也是学习者和最终用户） |
| SE 角色 | 需求分析、分解、基线、接口/架构约束、工作令、验收与变更影响分析 |
| 成果受众 | 未来的自己、代码评审者、作品集/技术文章读者 |
| 成功是什么 | 能讲清并亲手实现 Tensor/Autograd/训练闭环；行为可被 PyTorch 对拍；有可复现示例、基准和文档 |

### 3.2 运行环境与工具链基线

| 项 | 基线 |
|---|---|
| 宿主 | Windows + WSL2；开发工作全部在 WSL2 Arch Linux 内完成 |
| 工作目录 | 建议将代码仓库放在 WSL 原生文件系统（如 `~/projects/yatle`），避免在 `/mnt/c` 上编译；本 RDS 所在目录可通过 `/mnt/c/...` 访问或复制到仓库 |
| 编译器 | Arch 官方仓库 `gcc`（期望 16.x，支持 `-std=c++26`）；以 `yatle_probe` 实测为准；若仓库版本不满足，使用 Linux GCC16 容器或暂缓等待更新，不降低标准 |
| 构建 | CMake 4.x（需支持 `CXX_STANDARD 26`，否则显式加 `-std=c++26`）、Ninja、Git |
| 运行时依赖 | 标准库 + 可选实验特性；不依赖 Eigen/OpenBLAS/PyTorch/任何自动微分库；CBLAS 仅可作默认关闭的性能对照后端 |
| 测试/基准依赖 | GoogleTest、Google Benchmark（FetchContent 或系统包）；CI 不需要 PyTorch |
| Oracle 对拍环境 | 独立 Python 虚拟环境，PyTorch CPU、numpy、safetensors；仅开发/验收工具链，不进入运行时 |
| GPU | 本机 RTX 5070 Ti 16GB 仅用于未来 CUDA 选修；v1.0 验收全部在 CPU 上完成 |
| CI | GitHub Actions（或等价）：Linux GCC16 容器构建 + 测试；独立 ASan+UBSan 任务；I4 起可加 TSan 任务；不安装 PyTorch |
| 实验特性 | 反射（`-freflection`）、契约、`std::simd`、展开语句分别用编译开关隔离；默认策略在 ADR-0002 定稿；全部关闭时核心与验收测试必须可构建 |

**WSL2 Arch Linux 基础安装（Dev 在迭代 0 执行并记录实测版本）**

```bash
# 在 WSL2 Arch Linux 内执行；包名与版本以本机 pacman 仓库为准
sudo pacman -Syu
sudo pacman -S --needed base-devel gcc cmake ninja git python python-pip
# 可选：clang（clang-format/clang-tidy）、uv；CUDA 仅阶段 8 选修需要，v1.0 不安装
g++ --version      # 期望 GCC 16.x
cmake --version    # 需支持 CXX_STANDARD 26
ninja --version
python --version
```

**Oracle Python 环境（阶段 1 使用，阶段 0 只需确认 python 可用）**

```bash
python -m venv .venv-oracle
source .venv-oracle/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch numpy safetensors
```

> 环境实测结果（内核、WSL 版本、各工具版本、CPU、可选 GPU）由 Dev 填入交付说明；CI 使用与本地同主版本的 GCC 16 容器，避免“只在我机器上能编”。

### 3.3 架构总览与模块划分

```
用户代码 examples/（训练循环、推理/采样脚本）
   │
nn · optim · data · training            模块树/层/损失、优化器、数据加载、断点续训
   │
autograd                                动态图 Node/Edge、反向引擎、no_grad、版本计数
   │
ops（前向 kernel + 形状推导）           elementwise / matmul / reduce / softmax / conv / loss / embedding
   │
tensor（TensorImpl / views / indexing）  sizes · strides · offset · storage · 广播 · repr
   │
core                                    dtype · device · allocator · storage · RNG · 错误/日志 · 线程池
并行旁路：io（safetensors / state_dict）、tests（unit / oracle / gradcheck）、bench、tools/oracle
```

| 模块/目录 | 职责 | 主要需求（AR 前缀） | 允许依赖 |
|---|---|---|---|
| core | dtype、device、allocator/storage、RNG、错误、日志、并行原语 | AR-INF、AR-TEN-01/02、AR-PERF-03 | 标准库 |
| tensor | TensorImpl、视图、索引、转换、repr | AR-TEN-03～07 | core |
| ops | 前向算子与形状推导 | AR-OP | core、tensor |
| autograd | 梯度元数据、引擎、各算子反向公式 | AR-AG | tensor、ops |
| nn | Module/Parameter、层、损失、初始化、训练辅助 | AR-NN、AR-TRAIN | ops、autograd、io |
| optim | SGD、Adam、AdamW 与优化器基类 | AR-OPT | tensor、autograd |
| data | Dataset/DataLoader、MNIST、文本数据集 | AR-DATA | tensor、core/rng、io |
| io | safetensors 读写、state_dict 键映射 | AR-IO（不含 oracle 流水线） | tensor |
| tests / tools / bench / examples / docs | 测试、oracle 夹具、基准、示例、文档 | AR-IO-03、AR-ORACLE-01、AR-PERF-01/04、AR-EX | 视用途可依赖全部公共 API |

**依赖规则**：只允许上层依赖下层，禁止反向依赖；禁止循环依赖；公共头位于 `include/ytl/`，实现细节与内部头不出现在公共 API。新增算子/数据类型/设备的接入清单由 AR-INF-07 定义，Dev 在实现前先读清单。模块划分与职责是 SE 约束，具体类/函数/文件组织在满足依赖方向与公共 API 的前提下由 Dev 自主设计。

### 3.4 核心设计决策与约束（DEC）

| 编号 | 决策/约束 | 理由 | 边界与后果 |
|---|---|---|---|
| DEC-01 | `Tensor` 是句柄，持有 `TensorImpl`；`TensorImpl` = dtype/device/sizes/strides/storage_offset + 共享 `Storage` + autograd 元数据；同一 Storage 的视图共享版本计数器 | 支持零拷贝视图并保持别名语义 | 视图/原地修改/反向保存之间的正确性由版本计数保障；不支持的别名场景必须报错而非静默 |
| DEC-02 | Autograd 采用 define-by-run；反向引擎使用**迭代式**拓扑执行 | 贴近 PyTorch 心智模型；避免深层图递归栈溢出 | v1.0 只做反向模式；高阶导、hooks、重计算不在基线 |
| DEC-03 | 错误分三类：用户输入错误抛异常（`ytl::Error` 派生，含 op/shape/dtype 上下文）；I/O 解析用 `std::expected` 返回；内部不变量用断言/契约（可关闭） | 既让错误可定位可恢复，又避免用异常处理控制流 | 契约违例默认终止进程，不用于校验外部输入 |
| DEC-04 | 设备/dtype 分发先用 `switch` 与显式模板/访问器，不提前建 dispatch 表 | 避免为不存在的 CUDA 需求过度设计 | 引入 CUDA 时再升级为 dispatch key 表；core/tensor/ops 的接口不得写死到无法扩展 |
| DEC-05 | `Module` 参数注册以显式 API 为准；反射自动注册仅作可开关实验 | 保证 GCC 反射实验性不影响基线 | 公共 API/ABI 不依赖反射；实验失败时功能不缺失 |
| DEC-06 | 主线采用头文件 + 源文件；不引入 C++ Modules；不依赖 `std::execution`；线程池自研 | GCC 16 的 modules 仍实验；libstdc++ 16 尚无 P2300 std::execution | 线程池基于 `std::jthread`；后续可用 `std::execution` 做对比实验但不阻塞基线 |
| DEC-07 | CPU 优先、单进程单设备；I/O 为 safetensors 互操作，不做 pickle 加载 | 聚焦核心闭环；安全且可与 PyTorch 互通 | CUDA/Python 绑定是候选扩展，需通过 CR 进入后续基线 |
| DEC-08 | 默认禁用 `-ffast-math`；并行按输出分片、避免原子浮点累加；基准记录环境 | 保证对拍与结果确定性 | 同输入重复运行结果一致；与 PyTorch 的差异按容差管理并在偏差清单登记 |
| DEC-09 | PyTorch 仅作为 oracle 工具；夹具入库、CI 不装 torch；随机数不要求与 PyTorch 逐位一致 | CI 稳定快速；RNG 序列属于实现细节 | 对拍使用固定输入/权重；初始化用公式、界限与统计检验；`Dropout` 用注入掩码/统计验证 |
| DEC-10 | 公共 API 使用 `namespace ytl`；常用操作用成员函数/运算符/自由函数；带可选参数的操作使用 options struct + 指定初始化器 | C++ 无关键字参数，保持调用点可读 | 语义、负维度、`keepdim`、默认值命名向 PyTorch 看齐；API 细节在对应 AR 中由 Dev 提案、SE 确认 |

### 3.5 目标 API 草图（非最终接口）

```cpp
#include <ytl/ytl.h>
using namespace ytl;

auto model = nn::Sequential{
    nn::Linear(784, 128),
    nn::GELU(),
    nn::Linear(128, 10),
};
auto opt = optim::Adam(model.parameters(), {.lr = 1e-3});
auto loader = data::DataLoader(train_set, {.batch_size = 128, .shuffle = true});

for (auto [x, y] : loader) {
    opt.zero_grad();
    auto logits = model(x);
    auto loss = nn::cross_entropy(logits, y);
    loss.backward();
    opt.step();
}
```

### 3.6 DFX 约束摘要

- **可靠性/安全性**：非法输入不得越界访问或静默产生错误结果；内存/生命周期问题由 ASan/UBSan 检查；被保存张量的就地修改必须检测并报错。
- **可测试性**：每个算子都有单元测试 + oracle 对拍 + gradcheck（若可微）；每个 SR 至少在 RTM 中对应一个 AR，每个 AR 都有可复现的验收证据。
- **可维护性/可扩展性**：单向依赖、公共/内部头分离、算子接入清单、ADR 记录关键取舍。
- **可移植性**：v1.0 只承诺 WSL2 Arch Linux 本地与 Linux GCC16 容器 CI；不承诺 MSVC/Clang。
- **可观测性**：错误信息含定位上下文；Tensor repr 与分级日志可用于调试；反向引擎/grad_fn 命名可读。
- **可复现性**：种子、环境、编译选项、线程数与夹具版本可追溯。

---

## 4. 初始需求清单（IR）

> 说明：IR 从客户/价值视角描述“为什么做、带来什么价值”，不规定实现。所有条目的优先级均为“高”（v1.0 必须，待项目所有者评审确认）；各条状态均为“分析”，待项目所有者评审并签署基线后锁定。来源中的 RR 见 2.1，“SE 分析”表示由 SE 从学习目标推导、需项目所有者评审确认。

| 编号 | 初始需求（IR，客户/价值视角） | 来源/背景 | 关键成功度量（示例，非穷尽） | 优先级 |
|---|---|---|---|---|
| IR-01 | 通过从零实现张量、自动微分、神经网络层与优化器，理解 PyTorch 的核心工作原理，而不是只会调用现成 API。 | RR-01 学习目标 | SR-AG-01、SR-AG-02、SR-AG-03、SR-SYS-06 | 高 |
| IR-02 | 常用 Tensor/autograd/nn/optimizer 行为与 PyTorch 保持一致，并能以 PyTorch 为基准自动验证正确性。 | RR-01 “对标 torch” | SR-TEN-01、SR-TEN-02、SR-OP-01、SR-OP-02、SR-AG-02、SR-NN-05、SR-IO-02 | 高 |
| IR-03 | 能独立完成 MNIST MLP、MNIST CNN、字符级 tiny GPT 的训练、评估、保存/加载与推理/生成。 | RR-01 学习目标 | SR-EX-01、SR-EX-02、SR-EX-03、SR-NN-01、SR-NN-07 | 高 |
| IR-04 | 能用基准与 profile 定位性能瓶颈，并在关键路径上取得可量化的加速，而不是凭感觉优化。 | SE 分析（上一版路线图） | SR-PERF-01、SR-PERF-02 | 高 |
| IR-05 | 在真实框架中学习和使用 C++26/现代 C++ 特性，对实验性特性有可控的采用与回退策略。 | RR-01 “用 cpp26 开发” | SR-SYS-01、SR-SYS-02 | 高 |
| IR-06 | 项目具备可靠的工程质量：测试、CI、sanitizer、清晰错误信息、文档与可维护的代码结构。 | SE 分析（学习项目要可信、可维护） | SR-SYS-03、SR-SYS-04、SR-SYS-05、SR-SYS-06 | 高 |
| IR-07 | 能在 WSL2 Arch Linux 上按文档从零复现构建、测试与运行，不依赖隐藏的手工步骤。 | RR-02 指定开发环境 | SR-SYS-01、SR-SYS-07 | 高 |
| IR-08 | 模型权重/state_dict 能与 PyTorch 生态互通（safetensors），便于加载参考权重、对拍与展示。 | SE 分析（互操作与验收需要） | SR-IO-01、SR-IO-02、SR-NN-01 | 高 |
| IR-09 | 架构为后续扩展（CUDA 后端、Python 绑定、高阶自动微分等）留出清晰路径，核心不因扩展推倒重来。 | SE 分析（上一版路线图） | SR-SYS-02、SR-SYS-05 | 高 |
| IR-10 | 按 SE 定义的可验收需求分迭代交付，过程、结果与决策可追踪，能沉淀为公开仓库、技术文章与作品集。 | RR-02 协作与工作模式 | SR-SYS-06、SR-EX-01、SR-EX-02、SR-EX-03 | 高 |

---

## 5. 系统需求清单（SR）

> SR 从研发视角描述系统对外呈现的、可测试的需求。全部为 v1.0 必须（优先级：高），当前状态均为“分析”。“主责迭代”给出需求主要被验收的迭代，跨迭代的持续项在 9.1 展开。

### 5.1 系统与工程（SYS）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-SYS-01 | 系统应能在 WSL2 Arch Linux 上以 GCC 16.x、CMake、Ninja 完成 Debug、Release、ASan 构建，并通过仓库预设与 README 从干净环境复现；PyTorch 仅作离线 oracle 工具链依赖，不进入运行时与 CI。 | 约束 | IR-05、IR-07 | 干净环境按 README 可构建且 ctest 通过；CI（Linux GCC16）通过；README 列出 Arch 安装与版本检查命令 | I0 |
| SR-SYS-02 | 核心库与 v1.0 验收测试只依赖 GCC 16 已验证的 C++26 能力；反射、契约、std::simd、展开语句须为独立可关闭的实验开关，全部关闭时核心库仍可构建并通过验收。 | 约束/可维护性 | IR-05、IR-09 | 全实验开关关闭配置构建并通过测试；特性探针矩阵与 ADR 入库；CI 覆盖默认配置 | I0–I1 |
| SR-SYS-03 | 对非法 shape、dtype、device、参数取值等用户错误，系统应抛出可区分的异常并给出包含算子与形状/dtype 上下文的可定位消息；I/O 解析错误应可恢复返回；不得静默越界或崩溃。 | 功能/可靠性 | IR-06 | 错误用例矩阵通过；消息含关键上下文；ASan/UBSan 无告警 | I0 起持续 |
| SR-SYS-04 | 所有已交付需求应有可自动运行的单元测试或验收测试并统一由 CTest 运行；CI 应覆盖 Linux GCC16 构建与测试以及 ASan+UBSan 任务，且 CI 不依赖 PyTorch。 | 可测试性 | IR-06 | CI 全部通过；AR 与测试/证据映射完整；ASan/UBSan 任务通过 | I0 起持续 |
| SR-SYS-05 | 代码应按 core→tensor→ops/autograd→nn/optim/data/io 的依赖方向组织，公共 API 与实现分离且无循环依赖；新增算子、数据类型、设备后端应有约定路径与接入清单。 | 可维护性/可扩展性 | IR-06、IR-09 | 架构评审通过；头文件依赖检查无环；接入清单文档存在并被至少一个算子实践 | I0–I1 |
| SR-SYS-06 | 项目应提供并维护 README、构建/使用说明、架构说明、算子清单、与 PyTorch 的已知偏差、ADR、devlog、benchmark 报告及至少 3 篇教程。 | 可维护性/可移植性 | IR-01、IR-06、IR-10 | 文档评审清单全部通过；教程含可运行片段；已知偏差有对应测试或说明 | I0 起持续，I7 完成 |
| SR-SYS-07 | 给定相同种子、构建与输入，CPU 上的随机序列、训练初始化与数据顺序应可复现；基准报告应记录编译器、编译选项、环境与线程配置。 | 可靠性 | IR-07 | 同种子重复运行结果一致；RNG 状态保存/恢复通过；基准报告含环境信息 | I0、I4 |

### 5.2 张量核心（TEN）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-TEN-01 | 系统应支持 F32、F64、I64、I32、Bool 五种 dtype 的张量创建、存储、显式转换与销毁；对未支持的 dtype 组合应给出明确错误；隐式提升规则应文档化并被测试覆盖。 | 功能 | IR-02 | 各 dtype 创建/转换/拷贝 oracle 通过；不支持组合抛 DTypeError；提升规则表入文档 | I1 |
| SR-TEN-02 | 系统应支持 0 维张量与任意 stride 视图（view/reshape、transpose/permute、squeeze/unsqueeze、expand、narrow/slice、contiguous/clone），视图别名与存储偏移语义应与 PyTorch 一致，生命周期与内存对齐安全。 | 功能/可靠性 | IR-02 | 视图类 oracle 通过（数值、别名、非连续、0 维）；非法 reshape/越界切片报错；ASan 无告警 | I1 |
| SR-TEN-03 | 系统应提供 zeros、ones、full、empty、arange、rand、randn、from_blob、from_vector 等创建接口以及 item、copy_、clone 等转换/拷贝接口，数值与 dtype 转换语义对齐 PyTorch。 | 功能 | IR-02 | 工厂与转换 oracle 通过；item 规则与错误场景测试通过 | I1 |
| SR-TEN-04 | 系统应支持 select、基本切片以及 index_select/gather，用于标签选择与嵌入查找；非法索引应报错而非越界访问。 | 功能 | IR-02、IR-03 | 合法索引/切片 oracle 通过；越界与错误 dtype 索引测试通过 | I1–I2 |

### 5.3 算子（OP）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-OP-01 | 系统应支持逐元素一元与二元运算（+、-、*、/、neg、pow、exp、log、sqrt、abs 等）及标量重载，并完整实现 PyTorch 广播规则，支持非连续与 0 维输入。 | 功能 | IR-02 | 前向 oracle 通过（随机 shape 含广播、非连续、0 维）；错误用例通过 | I1 |
| SR-OP-02 | 系统应实现与 PyTorch 语义一致的 matmul（1D、2D、批量广播），并在迭代 I4 优化后保持结果正确与确定性。 | 功能/性能 | IR-02、IR-04 | 各形态 oracle 通过；I4 优化后回归通过且相对基线 ≥5× | I1、I2、I4 |
| SR-OP-03 | 系统应支持 sum、mean、max、min（dim、keepdim、负维度）与 argmax，边界与空维度行为定义明确并匹配 PyTorch。 | 功能 | IR-02 | 归约 oracle 通过（含边界 shape 与 keepdim）；max/min 并列语义有测试 | I1 |
| SR-OP-04 | 系统应支持 cat、stack、split、chunk 等张量拼接与拆分操作，语义与 PyTorch 一致。 | 功能 | IR-03 | 前向 oracle 通过（不同 dim、非连续输入、不等分 split 规则） | I2 |
| SR-OP-05 | 系统应支持 relu、sigmoid、tanh、GELU（精确 erf 版本，匹配 PyTorch 默认）及数值稳定的 softmax/log_softmax，极大或极小 logits 不溢出为 NaN/Inf。 | 功能/可靠性 | IR-02、IR-03 | 前向 oracle 通过；极端输入稳定性测试通过；GELU 默认版本与 PyTorch 误差在容差内 | I1–I3 |
| SR-OP-06 | 系统应支持 gt、lt、eq 比较以及 where、masked_fill，布尔掩码可用于因果注意力与精度统计。 | 功能 | IR-03 | 前向 oracle 通过；掩码广播场景测试通过 | I3 |
| SR-OP-07 | 系统应实现 Conv2d（NCHW 输入、OIHW 权重，stride/padding/bias，dilation=1，groups=1）与 MaxPool2d 的前向，语义与 PyTorch 一致。 | 功能 | IR-03 | 前向 oracle 通过（不同 stride/padding/边界尺寸、非连续输入需明确处理） | I5 |
| SR-OP-08 | 系统应实现 embedding 查找以及 nll_loss/cross_entropy（logits 输入、mean/sum/none 归约），输出与数值稳定性对齐 PyTorch。 | 功能/可靠性 | IR-03 | 前向 oracle 通过；极端 logits 测试通过；非法类别索引或形状错误测试通过 | I3、I6 |

### 5.4 自动微分（AG）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-AG-01 | 系统应实现 define-by-run 的动态计算图与反向引擎：跟踪 requires_grad、按反向拓扑累积梯度、支持 retain_graph、标量默认梯度、非标量显式 grad_output、no_grad/detach/set_grad_enabled；深层图不得因递归导致栈溢出。 | 功能/可靠性 | IR-01、IR-02 | 引擎行为单测通过（菱形图累积、共享子图、保留图、非标量报错、no_grad、深层图）；PyTorch 梯度对拍通过 | I2 |
| SR-AG-02 | 所有 v1.0 可微算子应有解析反向实现，并在广播、非连续、0 维与 keepdim 等场景下与 PyTorch 梯度在容差内一致，且通过 float64 gradcheck。 | 功能 | IR-01、IR-02 | 反向 oracle 与 gradcheck 覆盖清单中每个可微算子全部通过，无遗漏项 | I2 起持续 |
| SR-AG-03 | 自动微分应与梯度累积、zero_grad、优化器更新正确配合：多次 backward 累积等价、更新后梯度清零、断点续训语义一致。 | 功能 | IR-01、IR-03 | 累积梯度测试与 PyTorch 一致；优化器轨迹测试通过；续训等价测试通过 | I2–I3 |
| SR-AG-04 | 系统应通过版本计数检测“反向前 saved tensor 被就地改写”，并对不安全 in-place 操作报错；安全的 in-place（不追踪梯度或 no_grad 下）应可用。 | 可靠性 | IR-02、IR-06 | 版本计数与就地修改检测测试通过；不安全 in-place 有明确错误；优化器更新可正常工作 | I2 |
| SR-AG-05 | 对于 ReLU/abs/max 非光滑点、NaN/Inf 传播、0 维、keepdim、非连续等边界语义，系统应有明确约定，并在已实现算子上与 PyTorch 一致或记录偏差。 | 可靠性 | IR-02 | 边界与特殊值测试集通过；已记录偏差有文档与理由 | I2 起持续 |

### 5.5 神经网络、优化器与数据（NN）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-NN-01 | 系统应提供 Module/Parameter 树：参数与 buffer 注册、parameters/named_parameters、train/eval 模式、zero_grad、state_dict/load_state_dict 与可读打印；嵌套模块名称与 PyTorch 一致。 | 功能 | IR-03、IR-08 | 嵌套模块/参数命名/state_dict 往返测试通过；与 PyTorch state_dict 键名对照通过 | I3 |
| SR-NN-02 | 系统应提供 Linear、Embedding、LayerNorm、Dropout、Conv2d、MaxPool2d、ReLU/GELU/Tanh/Sigmoid 模块、Flatten、Sequential、ModuleList，以及 MLP/CNN/Transformer 所需的模块组合能力。 | 功能 | IR-02、IR-03 | 固定 PyTorch 权重下各模块前向/反向 oracle 通过；train/eval 行为正确 | I3、I5、I6 |
| SR-NN-03 | 系统应提供 MSELoss、NLLLoss、CrossEntropyLoss，支持 mean/sum/none 归约，数值与 PyTorch 在容差内一致。 | 功能 | IR-02、IR-03 | 损失 oracle 与 gradcheck 通过；归约方式与非法输入测试通过 | I3 |
| SR-NN-04 | 系统应提供 uniform、normal、constant、zeros、ones、kaiming_uniform/normal、xavier_uniform/normal 初始化，模块默认初始化策略与 PyTorch 定义一致。 | 功能 | IR-02 | 初始化边界与统计测试通过；线性层等默认初始化公式核对通过；同种子可复现 | I3 |
| SR-NN-05 | 系统应提供 SGD（momentum、weight_decay）与 Adam/AdamW，参数更新公式、默认超参与状态（动量、一/二阶矩、step）对齐 PyTorch，并支持状态保存与恢复。 | 功能 | IR-02、IR-03 | 相同初始参数下 20 步参数轨迹与 PyTorch 在容差内一致；状态恢复后续训一致 | I3 |
| SR-NN-06 | 系统应提供 Dataset/TensorDataset、DataLoader（batch、shuffle、drop_last、确定性 shuffle）、MNIST IDX 读取与字符级文本数据集。 | 功能/可靠性 | IR-03、IR-07 | 批次划分/最后一批/确定性顺序测试通过；MNIST 解析与 Python 对照；文本编解码往返通过 | I3、I6 |
| SR-NN-07 | 系统应提供训练辅助能力：种子管理、准确率指标、checkpoint 保存与断点续训、推理/评估模式；断点续训结果应与连续训练在容差内一致。 | 功能 | IR-03 | 训练 2 步保存→恢复→继续训练与不中断训练参数一致；指标计算与手算/PyTorch 一致 | I3 |

### 5.6 序列化与互操作（IO）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-IO-01 | 系统应实现 safetensors 兼容的多张量读写（F32/F64/I64/I32/Bool、metadata、小端布局），严格校验头部、长度与偏移，拒绝截断或越界文件，并与 Python safetensors/PyTorch 双向互通。 | 功能/可靠性 | IR-02、IR-08 | 读写往返与损坏文件错误测试通过；C++ 写→Python 读、Python 写→C++ 读通过；state_dict 键映射测试通过 | I1、I3 |
| SR-IO-02 | 项目应提供可重复运行的 PyTorch oracle 夹具生成流水线：为每个算子、层、优化器生成输入、期望输出与期望梯度，C++ 测试读取夹具并按算子容差比较；夹具入库，CI 不安装 PyTorch 即可验证。 | 可测试性/功能 | IR-02、IR-06 | 生成脚本可一键重跑；所有夹具被测试引用；CI 无 torch 通过；容差配置集中管理 | I1 起持续 |

### 5.7 性能（PERF）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-PERF-01 | 项目应提供基准套件并记录初始基线：至少覆盖 1024³ F32 matmul、逐元素运算、softmax、MNIST MLP 训练 step/epoch，报告中记录环境、编译选项与线程配置。 | 性能 | IR-04 | 基线报告入库；benchmark 可由固定命令重跑；报告含环境信息 | I1、I3、I4 |
| SR-PERF-02 | 1024³ F32 matmul 相对初始 naive 基线（同编译器与编译选项）应至少加速 5×，且优化后全部正确性、oracle、gradcheck 回归通过；并行归约顺序应保证结果确定。 | 性能 | IR-04 | benchmark 对比 ≥5×；回归测试全部通过；同输入重复运行结果一致 | I4 |

### 5.8 端到端示例（EX）

| 编号 | 系统需求（SR） | 类型 | 来源 IR | 验收准则（摘要） | 主责迭代 |
|---|---|---|---|---|---|
| SR-EX-01 | 系统应提供 MNIST MLP 示例：可复现训练并在测试集达到 ≥97% 准确率；保存后在独立进程加载，准确率一致。 | 功能 | IR-03、IR-10 | 示例脚本运行成功；测试报告记录 ≥97%；独立进程加载准确率一致；训练耗时入库 | I3 |
| SR-EX-02 | 系统应提供 MNIST CNN 示例：测试集准确率 ≥99%，训练、评估、保存加载流程完整。 | 功能 | IR-03、IR-10 | 示例运行成功；测试报告 ≥99%；保存加载通过 | I5 |
| SR-EX-03 | 系统应提供字符级 tiny GPT 示例：Attention/TransformerBlock 可与 PyTorch 固定权重对拍；单个固定批次可过拟合；训练与验证 loss 曲线下降；可采样生成文本。 | 功能 | IR-03、IR-10 | logits/梯度对拍通过；过拟合阈值达成；曲线与样本入库；采样脚本可复现 | I6 |

---

## 6. 分配需求清单（AR）

> AR 是 SR 分配到具体模块/可交付单元的需求，也是 Dev 开发、SE 验收的最小单位。每条 AR 包含：父 SR、分配对象、分配需求（“应…”）、验收证据、目标迭代。全部 AR 为 v1.0 必须（优先级：高），当前状态均为“分析”。跨迭代交付的 AR 在“目标迭代”列明分段；状态在最后一段交付并验收后置为“完成”。实现方案（文件/类/内部接口）在不违反第 3 节约束的前提下由 Dev 决定。

### 6.1 工程基础（INF，分配对象：build / ci / core / docs / process）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-INF-01 | SR-SYS-01 | build | 构建系统应提供 CMake 工程与预设 dev-debug、dev-release、asan、ci，定义库、测试、示例、基准 target；启用 `-std=c++26` 与约定警告（`-Wall -Wextra -Wpedantic -Werror`），默认禁用 `-ffast-math`；提供一键构建与测试命令。 | WSL Arch 与 CI 均可从干净状态构建；`ctest` 通过；README 构建命令可复制执行并附实测环境版本 | I0 |
| AR-INF-02 | SR-SYS-01、SR-SYS-02 | tools/probe、docs | 应提供 C++26 特性探针 `yatle_probe`，实测并记录 expected/print/span/mdspan/submdspan/simd/inplace_vector/function_ref/copyable_function/philox_engine/反射/契约/展开语句/std::execution 的可用性；以独立编译开关隔离反射、契约、std::simd、展开语句，任一关闭均不影响核心构建。 | 探针结果写入 `docs/cpp26-support.md`；ADR-0001（工具链）与 ADR-0002（特性策略）入库；全实验开关关闭配置构建并通过测试 | I0 |
| AR-INF-03 | SR-SYS-04 | tests、CI | 应接入 GoogleTest、CTest 与 Google Benchmark，并配置 CI：Linux GCC16 容器执行 Debug/Release 构建与测试，独立任务执行 ASan+UBSan；CI 不安装 PyTorch。 | 本地 `ctest` 通过；CI 配置入库并成功运行；构建与测试日志可下载；示例单测可被 CTest 发现 | I0 |
| AR-INF-04 | SR-SYS-03 | core/error | `core/error` 应提供异常层级（Error、ShapeError、DTypeError、DeviceError、IOError、IndexError 等）、内部检查宏与统一格式化；可恢复的 I/O 解析错误使用 `std::expected` 返回。 | 错误类型与消息格式单测通过；非法输入不崩溃；异常消息包含算子与 shape/dtype 上下文；I/O 错误返回路径测试通过 | I0 |
| AR-INF-05 | SR-SYS-03 | core/log | `core/log` 应提供基于 `std::print`/`std::format` 的分级日志（error/warn/info/debug）并支持编译期关闭 debug，不引入重量级日志依赖。 | 日志示例/单测通过；Release 构建无调试输出；运行时无第三方依赖 | I0 |
| AR-INF-06 | SR-SYS-07、SR-NN-06 | core/rng | `core/rng` 应提供 `manual_seed`、全局生成器封装、均匀/正态采样与状态保存/恢复；Tensor rand/randn、初始化、dropout 与 DataLoader shuffle 统一使用它。 | 同种子同序列、异种子不同序列、状态恢复后续序列一致；ADR 记录“不要求与 PyTorch RNG 逐位一致” | I0 |
| AR-INF-07 | SR-SYS-05 | docs/architecture | 应明确仓库分层与依赖规则，提供架构文档、公共头/内部头边界约定与“新增算子接入清单”（shape 校验、前向 kernel、反向节点、单测、oracle、gradcheck、性能记录）。 | 依赖方向检查无环；目录/命名符合约定；接入清单在首个算子（AR-OP-01）交付时被实际使用并复核 | I0–I1 |
| AR-INF-08 | SR-SYS-06 | docs、process | 应建立文档骨架与协作模板：README、docs/adr、docs/notes，以及 BR 申请、CR、澄清问题单、交付说明、验收报告模板，并实际用于本项目。 | 模板入库；RDS 评审使用 BR-001 记录；迭代 0 产出 ADR-0001/0002 与 devlog #1；文档可检索 | I0 |

### 6.2 张量（TEN，分配对象：core / tensor）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-TEN-01 | SR-TEN-01 | core/dtype | 应实现 DType 枚举（F32、F64、I64、I32、Bool）、itemsize、名称、浮点/整数判定与基于 dtype 的访问器/分发；文档化隐式提升允许范围与显式转换规则。 | 各 dtype 属性/分发/不支持组合的错误测试通过；提升规则表入文档；`yatle_probe` 与 dtype 打印可选使用反射实验 | I1 |
| AR-TEN-02 | SR-TEN-02 | core/storage | 应实现共享引用计数 Storage、64 字节对齐分配、storage_offset、可注入 allocator（含分配统计）与 from_blob 外部内存（带 deleter）。 | 拷贝、销毁、视图共享的生命周期测试通过；ASan 无泄漏与越界；对齐断言通过；从外部内存构造/释放路径测试通过 | I1 |
| AR-TEN-03 | SR-TEN-02、SR-TEN-03 | tensor | 应实现 TensorImpl 元数据（sizes/strides/storage_offset/numel、0 维、is_contiguous、负维度处理）与工厂接口 zeros、ones、full、empty、arange、rand、randn、from_blob、from_vector、eye。 | 各工厂 oracle 与单测通过；numel 溢出与非法 shape 报错；0 维与空张量语义有测试 | I1 |
| AR-TEN-04 | SR-TEN-02 | tensor/views | 应实现 view/reshape、transpose/permute、squeeze/unsqueeze、expand、narrow/slice、contiguous/clone；视图共享 Storage，stride/offset 与别名语义对齐 PyTorch。 | 视图值、别名、非连续输入 oracle 通过；不可 view 的 reshape 按 PyTorch 语义处理；非法 reshape/切片报错 | I1 |
| AR-TEN-05 | SR-TEN-01、SR-TEN-03 | tensor | 应实现 to(DType/Device)、item()/item<T>()、copy_、fill_、clone 及标量提取规则。 | dtype 转换与标量提取 oracle/单测通过；多元素 item 与非法转换报错；copy_ 在 dtype 不同时的语义明确并有测试 | I1 |
| AR-TEN-06 | SR-TEN-03、SR-SYS-03 | tensor | 应实现 Tensor repr：显示 shape、dtype、device 与数值摘要（小张量完整打印、大张量摘要、0 维正确显示），并用于报错与调试。 | 打印格式单测通过；大/小/0 维张量输出正确；repr 不含未初始化内存读取（ASan 验证） | I1 |
| AR-TEN-07 | SR-TEN-04 | tensor/indexing | 应实现 select、index_select、gather 的语义与越界检查（基本切片由 AR-TEN-04 的视图能力提供）。 | 合法用例 oracle 通过（含负索引与多维）；越界、错误 dtype、错误 shape 抛出 IndexError/DTypeError；ASan 无越界 | I2 |

### 6.3 前向算子（OP，分配对象：ops）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-OP-01 | SR-OP-01 | ops/elementwise | 应实现 add、sub、mul、div（含标量重载）、广播 shape/stride 推导与逐元素 kernel，支持 0 维、非连续输入与空张量。 | 广播随机 shape oracle 通过（含不可广播报错）；非连续输入处理正确；shape 不兼容抛 ShapeError | I1 |
| AR-OP-02 | SR-OP-01 | ops/unary | 应实现 neg、pow、exp、log、sqrt、abs 等一元数学运算的前向 kernel（反向见 AG 分配）。 | 前向 oracle 通过（0 维、非连续、边界值）；log/sqrt 负输入行为与 PyTorch 约定一致或有文档记录 | I1 |
| AR-OP-03 | SR-OP-05 | ops/activations | 应实现 relu、sigmoid、tanh、GELU（精确 erf，匹配 PyTorch 默认）的前向。 | 前向 oracle 通过；GELU 默认版本与 PyTorch 误差在容差内；I1 交付 relu/sigmoid/tanh，I3 交付 GELU | I1、I3 |
| AR-OP-04 | SR-OP-05 | ops/softmax | 应实现数值稳定的 softmax/log_softmax（按 dim、减最大值），支持任意维度与浮点类型。 | 前向 oracle 通过；极端 logits 输入无 NaN/Inf 溢出；keepdim 与负维度行为正确 | I2 |
| AR-OP-05 | SR-OP-02 | ops/matmul | 应实现 matmul 前向：1D×1D、2D、批量广播与混合维度语义对齐 PyTorch，初版允许朴素三重循环。 | 多形态 oracle 通过（batched broadcast、非连续输入、奇数尺寸）；形状不匹配抛 ShapeError；初始基线耗时入库 | I1 |
| AR-OP-06 | SR-OP-03 | ops/reduce | 应实现 sum、mean、max、min（dim、keepdim、负维度、全维归约）与 argmax 前向。 | 归约 oracle 通过（含空维度、keepdim、多 dim）；max/min 并列约定有测试；输出 dtype 规则与 PyTorch 一致 | I1 |
| AR-OP-07 | SR-OP-04 | ops/shape | 应实现 cat、stack、split、chunk 前向，处理不同 dim 与非连续输入。 | 前向 oracle 通过；split/chunk 不等分规则与 PyTorch 一致；非法 dim 或尺寸报错 | I2 |
| AR-OP-08 | SR-OP-06 | ops/mask | 应实现 gt、lt、eq、where、masked_fill 前向与广播语义。 | 前向 oracle 通过（Bool mask 广播、标量/张量填充值）；输出 dtype 符合 PyTorch | I3 |
| AR-OP-09 | SR-OP-07 | ops/conv | 应实现 Conv2d 前向（NCHW×OIHW，stride/padding/bias，dilation=1，groups=1），允许 im2col+GEMM，需处理非连续输入。 | 前向 oracle 通过（不同 kernel/stride/padding、边界输出尺寸、有无 bias）；非法参数报错 | I5 |
| AR-OP-10 | SR-OP-07 | ops/pool | 应实现 MaxPool2d 前向（kernel、stride、padding 约定按 PyTorch），并保存 argmax 路由供反向使用。 | 前向 oracle 通过；并列最大值/边界填充行为与 PyTorch 一致；路由索引正确并有单测 | I5 |
| AR-OP-11 | SR-OP-08 | ops/loss | 应实现 nll_loss 与 cross_entropy 前向（logits 输入、mean/sum/none 归约，可用 log_softmax 组合），保证数值稳定。 | 前向 oracle 通过；极大 logits 稳定；目标越界或形状错误报错；三种 reduction 均覆盖 | I3 |
| AR-OP-12 | SR-OP-08 | ops/embedding | 应实现 embedding 前向查找（int64 索引、二维权重、边界检查）。 | 前向 oracle 通过；负索引/越界索引报错；非连续索引处理正确 | I6 |

### 6.4 自动微分（AG，分配对象：autograd / tests）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-AG-01 | SR-AG-01、SR-AG-04 | autograd/meta | 应实现 AutogradMeta、requires_grad_、is_leaf、detach、Node/Edge 与共享 VersionCounter；输出与视图正确挂接 grad_fn，saved tensor 记录版本。 | 元数据状态单测通过；视图共享版本计数；修改已保存张量后反向时能检测并报错 | I2 |
| AR-AG-02 | SR-AG-01 | autograd/engine | 应实现迭代式反向拓扑执行、梯度累积、retain_graph、标量默认 grad、非标量未传 grad_output 报错、no_grad/set_grad_enabled、非保留时释放 saved tensors，且深层图不溢出。 | 菱形图、共享子图、多输出、retain_graph、no_grad、深层图（如 1e5 节点链）单测通过；无递归栈溢出 | I2 |
| AR-AG-03 | SR-AG-02 | autograd | 应实现逐元素二元/一元运算、广播反传（sum-to-shape）与 matmul 的反向公式。 | 与 PyTorch 梯度 oracle 通过；float64 gradcheck 通过；覆盖广播与非连续输入 | I2 |
| AR-AG-04 | SR-AG-02 | autograd | 应实现 sum/mean/max/min、reshape/view、transpose/permute、squeeze/unsqueeze、expand、narrow/slice、contiguous/clone、cat/stack/split/chunk 的反向公式。 | 与 PyTorch 梯度 oracle 通过；gradcheck 通过；max/min 并列与 0 维、keepdim 场景测试通过 | I2 |
| AR-AG-05 | SR-AG-02 | autograd | 应实现 relu/sigmoid/tanh/GELU、softmax/log_softmax、where/masked_fill 的反向公式。 | 各算子梯度 oracle 与 gradcheck 通过；I2 覆盖 relu/sigmoid/tanh/softmax/log_softmax，I3 覆盖 GELU/where/masked_fill | I2–I3 |
| AR-AG-06 | SR-AG-02 | autograd | 应实现 Conv2d（输入、权重、bias）与 MaxPool2d 的反向公式，复用路由或 im2col 结构。 | 与 PyTorch 梯度 oracle 通过；gradcheck 通过；padding/stride 边界梯度正确 | I5 |
| AR-AG-07 | SR-AG-02 | autograd | 应实现 embedding（scatter-add）、nll_loss/cross_entropy、LayerNorm（输入、权重、bias）的反向公式。 | 与 PyTorch 梯度 oracle 通过；gradcheck 通过；I3 覆盖损失类，I6 覆盖 embedding/LayerNorm | I3、I6 |
| AR-AG-08 | SR-AG-02、SR-SYS-04 | tests/gradcheck | 应提供 float64 中心差分检验框架、可微算子注册表、避开非光滑点的随机输入生成与容差配置，并输出覆盖报告。 | 每个已交付可微算子登记且 gradcheck 通过；覆盖报告列出算子清单；报告进入 CI 日志 | I2 起持续 |
| AR-AG-09 | SR-AG-03 | autograd | 应提供梯度累积/清零语义的测试与用法文档：多步 backward 累积、zero_grad、与 retain_graph/图释放的组合、优化器更新后梯度复位。 | 累积结果与 PyTorch 对照通过；zero_grad 后梯度为零；与优化器 step 配合测试通过 | I2–I3 |
| AR-AG-10 | SR-AG-05 | autograd、ops | 应完成边界与特殊值对齐：ReLU/abs/max 非光滑点、NaN/Inf 传播、0 维、keepdim、非连续、同一张量作为多路输入时的梯度累加。 | 边界测试集通过；与 PyTorch 不一致处记录进已知偏差清单并说明理由 | I2 起持续 |
| AR-AG-11 | SR-AG-04 | tensor、ops | 应落实就地操作策略：仅允许在 no_grad 或不需要梯度的场景使用已支持的 in-place 接口；实现版本递增、saved tensor 校验与清晰报错。 | 不安全 in-place 报错测试通过；优化器在 no_grad 下可就地更新参数；ASan 无问题 | I2 |

### 6.5 神经网络（NN，分配对象：nn）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-NN-01 | SR-NN-01 | nn/module | 应实现 Module/Parameter 树：register_parameter、register_buffer、add_module、parameters/named_parameters/named_buffers、train/eval、zero_grad、state_dict/load_state_dict、可读 repr；嵌套键名与 PyTorch 一致。 | 注册、去重、命名、嵌套状态字典、模式切换单测通过；state_dict 往返通过；非法重名或未注册参数报错 | I3 |
| AR-NN-02 | SR-NN-02、SR-NN-04 | nn/linear | 应实现 Linear（weight [out,in]、bias [out]、y=xWᵀ+b），默认初始化采用 Kaiming uniform（a=√5）与 bias 均匀分布界限，与 PyTorch 定义一致。 | 固定 PyTorch 权重前向 oracle 通过；梯度对拍通过；初始化范围测试与公式核对通过 | I3 |
| AR-NN-03 | SR-NN-02 | nn/activation | 应实现 ReLU、GELU、Tanh、Sigmoid 激活模块与 Flatten（start_dim/end_dim 语义与 PyTorch 一致）。 | 固定输入/权重 oracle 通过；train/eval 下行为正确；非法维度报错 | I3 |
| AR-NN-04 | SR-NN-01、SR-NN-02 | nn/container | 应实现 Sequential 与 ModuleList：自动注册子模块、Sequential 顺序前向与索引访问、ModuleList 迭代/长度/索引。 | 嵌套容器参数命名与 PyTorch 一致；Sequential 前向与逐层调用一致；ModuleList 单测通过 | I3 |
| AR-NN-05 | SR-NN-02 | nn/dropout | 应实现 Dropout：训练模式按 p 生成掩码并按 1/(1-p) 缩放，p=0/1 与 eval 语义正确，使用统一 RNG 且可复现。 | eval 恒等；p=0 恒等；p=1 全零；缩放均值统计合理；同种子可复现；反向 oracle 与 gradcheck 通过 | I6 |
| AR-NN-06 | SR-NN-02 | nn/norm | 应实现 LayerNorm（可学习 weight/bias、eps、按最后一维归一化，支持任意前导维）前向接口并对接反向公式。 | 固定权重前向与梯度 oracle 通过；gradcheck 通过；0 维或非常见形状错误处理明确 | I6 |
| AR-NN-07 | SR-NN-02、SR-NN-04 | nn/conv | 应实现 Conv2d 与 MaxPool2d 模块（权重 OIHW、bias、默认初始化范围与 PyTorch 一致），复用已验收的底层算子。 | 固定 PyTorch 权重前向与梯度 oracle 通过；save/load 后结果一致 | I5 |
| AR-NN-08 | SR-NN-02、SR-NN-04 | nn/embedding | 应实现 Embedding（weight [num_embeddings, embedding_dim]、int64 索引、默认正态初始化），支持训练更新。 | 固定权重前向与梯度 oracle 通过；默认初始化统计校验通过；save/load 后结果一致 | I6 |
| AR-NN-09 | SR-NN-02、SR-EX-03 | nn/transformer | 应实现因果多头自注意力与 TransformerBlock（pre-LN、残差、MLP+GELU、输出投影、因果掩码、1/√d_k 缩放、Dropout）及可学习位置编码的使用接口。 | 固定 PyTorch 权重下整块 logits 与梯度 oracle 通过；单层与整块独立对拍通过；掩码后未来位置不泄漏 | I6 |
| AR-NN-10 | SR-NN-03 | nn/loss | 应实现 MSELoss、NLLLoss、CrossEntropyLoss 模块（reduction: mean/sum/none，logits 输入），复用底层损失算子前向并接入反向。 | oracle 与 gradcheck 通过；三种 reduction 与 PyTorch 一致；梯度累积场景测试通过 | I3 |
| AR-NN-11 | SR-NN-04 | nn/init | 应实现 uniform_、normal_、constant_、zeros_、ones_、kaiming_uniform_、kaiming_normal_、xavier_uniform_、xavier_normal_ 以及 fan_in/fan_out 计算（a、mode、nonlinearity 支持范围文档化）。 | 公式、界限与统计测试通过；同种子可复现；不要求与 PyTorch 随机序列逐位一致（用固定均匀输入或统计检验） | I3 |

### 6.6 优化器（OPT，分配对象：optim）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-OPT-01 | SR-NN-05 | optim/sgd | 应实现 SGD（momentum、weight_decay；nesterov 不在 v1.0），按 PyTorch 公式更新参数与动量缓冲，在 no_grad 下就地更新。 | 相同初值与数据下 20 步参数轨迹对拍通过（momentum=0/0.9，weight_decay=0/非零）；参数与缓冲状态正确 | I3 |
| AR-OPT-02 | SR-NN-05 | optim/adam | 应实现 Adam 与 AdamW（lr、betas、eps、weight_decay、偏差修正、step 计数；AdamW 解耦权重衰减），状态可保存与恢复。 | 相同初值下 20 步轨迹对拍通过（含 AdamW weight_decay=0.01）；状态恢复续训一致；默认值对齐 PyTorch | I3 |
| AR-OPT-03 | SR-NN-05、SR-NN-07、SR-AG-03 | optim/optimizer | 应实现优化器基类：参数列表保存、zero_grad、step、state_dict/load_state_dict 与学习率设置接口（调度器不在 v1.0）。 | 基类单测通过；SGD/Adam/AdamW 通过基类接入；zero_grad/step 与梯度累积语义测试通过；基类 state_dict 恢复续训一致 | I3 |

### 6.7 数据（DATA，分配对象：data）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-DATA-01 | SR-NN-06 | data/dataset | 应实现 Dataset/TensorDataset 与 DataLoader（batch_size、shuffle、drop_last、单线程迭代）；shuffle 使用统一 RNG，批次样本沿第 0 维堆叠。 | 批次数与最后一批处理正确；drop_last 正确；同种子顺序可复现；空数据集或非法 batch_size 行为明确；输出张量不带梯度 | I3 |
| AR-DATA-02 | SR-NN-06 | data/mnist | 应实现 MNIST IDX 解析（大端、magic 校验）与下载/解压脚本；图像归一化到 [0,1] 的 F32，标签为 I64。 | 解析结果与 Python 读取夹具逐值一致；损坏文件报 IOError；下载脚本在 WSL 可运行（镜像地址可配置），数据文件不提交仓库 | I3 |
| AR-DATA-03 | SR-NN-06 | data/text | 应实现字符级 tiny shakespeare 数据准备、词表编码/解码与连续窗口批采样（输入与目标错位 1 个字符）。 | 编解码往返一致；同一 RNG 序列批次可复现；越界窗口处理正确；数据文件由脚本下载/校验，不提交仓库 | I6 |

### 6.8 训练辅助（TRAIN，分配对象：training）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-TRAIN-01 | SR-NN-07 | training | 应提供准确率指标（argmax 对比）、checkpoint 管理器（保存模型、优化器、step 并加载恢复）与断点续训流程文档，供示例复用。 | 指标与手算/PyTorch 一致；训练 2 步保存→恢复→继续与连续训练参数一致（容差内）；checkpoint 损坏时报错清晰 | I3 |

### 6.9 序列化与 oracle（IO / ORACLE，分配对象：io / tests / tools）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-IO-01 | SR-IO-01 | io/safetensors | 应实现 safetensors 读取：解析头部 JSON、映射 dtype/shape/offset、按小端载入张量；校验 magic、头长度、偏移范围与文件大小，拒绝截断或越界。 | Python 生成的 F32/F64/I64/I32/Bool 夹具读取逐值一致；metadata 可读取；损坏、越界、未知 dtype 测试通过 | I1 |
| AR-IO-02 | SR-IO-01 | io/safetensors | 应实现 safetensors 写入：张量连续化、小端字节序、对齐与头部生成，支持多张量与 metadata；提供 state_dict 保存/加载便捷接口。 | C++ 写入文件可被 Python safetensors 正确读取（逐值一致）；C++ 自身往返一致；不支持 dtype 报错；I3 交付 state_dict 便捷接口 | I1、I3 |
| AR-IO-03 | SR-IO-02、SR-SYS-04 | tools/oracle、tests/oracle | 应实现夹具生成流水线：Python 脚本按固定种子生成输入、期望输出与期望梯度，共享用例命名与容差配置；夹具入库，CI 无需 torch。 | 一键重生成脚本可用；至少 AR-OP-01、matmul、softmax 首批夹具被 C++ 测试消费并通过；夹具命名与容差文档完整 | I1 起持续 |
| AR-IO-04 | SR-IO-01、SR-NN-01 | io、nn | 应实现 state_dict 的键名映射与严格加载：缺失键、多余键、形状不匹配报错，支持与 PyTorch 的 `module.state_dict()` 双向互通。 | C++ 模型 state_dict 写入 safetensors 后 PyTorch 可 load_state_dict；PyTorch 保存权重可由 C++ 加载并前向一致；键缺失/多余/形状错误测试通过 | I3 |
| AR-ORACLE-01 | SR-IO-02、SR-AG-02、SR-NN-02、SR-EX-03 | tests/oracle | 应实现层与模型级固定权重对拍：Linear、LayerNorm、Conv2d、MultiheadAttention/TransformerBlock、tiny GPT 全模型（加载 PyTorch 权重），比较 logits 与梯度。 | 每类层/模型至少一组对拍通过；梯度比较覆盖主要参数与输入；对拍报告列出用例、容差与结果 | I3、I5、I6 |

### 6.10 性能（PERF，分配对象：bench / ops / core / docs）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-PERF-01 | SR-PERF-01、SR-SYS-07 | bench | 应提供 Google Benchmark 套件与基线：1024³ F32 matmul、逐元素、softmax、MNIST MLP step/epoch；采集编译器版本、flags、CPU、线程数等环境信息，输出可重复的 JSON/Markdown 报告。 | 一段命令可运行全部基准；基线报告提交到 docs/benchmarks；报告含环境信息；重复运行波动范围有记录；I1 先交 matmul 基线，I3 补齐训练基线，I4 定稿报告 | I1、I3、I4 |
| AR-PERF-02 | SR-PERF-02 | ops/matmul | 应完成 matmul 优化：循环重排、分块（cache tiling）、多线程按输出分块并行、std::simd 或自动向量化微内核（实验开关失败时回退标量）；可选 CBLAS 仅作对照且默认关闭。 | 1024³ F32 相对 naive 基线 ≥5×（同机、同编译选项）；正确性、oracle、gradcheck 回归全部通过；同输入重复运行结果一致；优化前后基准报告入库 | I4 |
| AR-PERF-03 | SR-PERF-02、SR-SYS-07 | core/parallel | 应提供基于 std::jthread 的线程池与 parallel_for：按输出分片、无共享写冲突、支持嵌套调用保护与线程数配置；提供 TSan 验证。 | 线程池单测与并行 GEMM 正确性测试通过；TSan（CI 可选任务或本地）无数据竞争；线程数=1 与 >1 结果一致；不依赖 std::execution | I4 |
| AR-PERF-04 | SR-PERF-01、SR-PERF-02 | docs/benchmarks | 应交付性能剖析与优化报告：profile 证据（perf、VTune、Tracy 任一）、热点分析、每轮优化前后数据、最终结论与未达标项或后续建议。 | 报告评审通过；每个优化结论可追溯到基准数据与 profile 证据；≥5× 门限结果明确列出 | I4 |

### 6.11 示例与发布（EX，分配对象：examples / docs）

| 编号 | 父 SR | 分配对象 | 分配需求（AR） | 验收证据 | 目标迭代 |
|---|---|---|---|---|---|
| AR-EX-01 | SR-EX-01、SR-NN-07 | examples/mnist_mlp | 应实现数据加载、模型（Linear-ReLU-Linear）、训练/评估循环、Adam、checkpoint 保存/恢复与可复现运行脚本，展示测试集准确率与训练耗时。 | WSL 运行脚本测试集准确率 ≥97%；同种子可复现；独立进程加载 checkpoint 后准确率一致；训练日志与结果表入库 docs；README 含运行命令 | I3 |
| AR-EX-02 | SR-EX-02 | examples/mnist_cnn | 应实现 Conv2d+ReLU+MaxPool2d 两层特征提取加 Linear 分类的训练、评估、保存恢复脚本。 | 脚本测试集准确率 ≥99%；训练日志、配置、结果表入库；保存加载一致 | I5 |
| AR-EX-03 | SR-EX-03 | examples/tiny_gpt | 应实现字符级模型（Embedding、位置编码、2 层 TransformerBlock、最终 LayerNorm、LM Head）、训练/验证循环、采样脚本、单批过拟合验证与固定权重对拍入口。 | 固定 PyTorch 权重下整模型 logits 与梯度对拍通过；单批过拟合 loss 达到基线报告约定阈值；训练/验证 loss 曲线下降；采样脚本输出样本并入库 | I6 |
| AR-EX-04 | SR-SYS-06、SR-PERF-01 | docs/release | 应完成 v1.0 文档与发布物：README（快速开始、WSL Arch 步骤）、架构文档、算子清单、已知偏差、3 篇教程、benchmark 报告、release notes 与 v1.0 tag。 | 文档评审清单通过；教程含可运行代码片段；链接有效；release 说明列出 v1.0 范围、已知限制与后续候选需求 | I7 |

---

## 7. 需求追溯与验证

### 7.1 追溯机制

- **向上追溯**：每个 AR 的父 SR 见第 6 节“父 SR”列；每个 SR 的来源 IR 见第 5 节“来源 IR”列；IR 的来源见 2.1 的 RR 摘要。**IR 的“关键成功度量”只是示例**，权威的 IR→SR 映射由 SR 的来源列决定。
- **向下追溯**：由 `RTM-yatle-v1.0.csv` 与 `TRACE-yatle-v1.0.md` 自动汇总每个 IR/SR 的子项；AR→SR→IR 必须全程可达。
- **完整性规则**：每个 IR 至少被一个 SR 引用；每个 SR 至少被一个 AR 引用；每个 AR 至少有一个存在的父 SR；所有 ID 唯一。任一规则不满足则该版本 RDS 不得进入评审通过状态。
- 自动生成文件由 `generate_rtm.py` 从本 RDS 的需求表解析生成：`RTM-yatle-v1.0.csv` 是状态、基线、证据与责任人台账（Dev 在交付时补充证据链接，SE 在验收后更新状态）；`TRACE-yatle-v1.0.md` 给出 IR→SR、SR→AR 双向矩阵与覆盖统计。任何人不得手改生成文件中的父项关系；应修改 RDS 源表后重新生成。

### 7.2 验证方法

| 方法 | 适用需求 | 判定方式 |
|---|---|---|
| 单元测试 | 所有模块；SR-SYS-03/04、SR-TEN-*、SR-OP-* 等 | 手写期望值、异常与边界行为；CTest 统一运行 |
| Oracle 对拍 | 张量、算子、层、优化器、state_dict | PyTorch 生成输入/期望输出/期望梯度，C++ 比较；逐算子容差集中配置 |
| Gradcheck | 所有可微算子 | float64 中心差分对比解析梯度；避开非光滑点 |
| 轨迹测试 | 优化器、梯度累积、断点续训 | 相同初值/数据下与 PyTorch 或连续训练在容差内一致 |
| 模型级对拍 | Linear、LayerNorm、Conv2d、Transformer 块、tiny GPT | 加载 PyTorch 权重比较 logits 与梯度；AR-ORACLE-01 |
| 端到端验收 | MNIST MLP/CNN、tiny GPT | 准确率/过拟合/采样/可复现性门槛；独立进程加载验证 |
| Sanitizer 与构建检查 | 全部 C++ 代码 | ASan+UBSan 通过、`-Werror` 干净；I4 起线程代码通过 TSan（本地或 CI 可选任务） |
| 基准与 profile | SR-PERF-01/02、AR-PERF-* | 固定机器/编译选项；前后对比；profile 证据；≥5× 门限 |
| 文档/评审检查 | SR-SYS-05/06 等 | 文档评审清单、依赖检查、ADR 与模板落地情况 |

**容差原则**：容差按算子与规模设定并写入集中配置；禁用 `-ffast-math`；float32 前向一般从 `atol=1e-5, rtol=1e-4` 起步，累积型算子（归约、matmul）按规模放宽并说明依据；float64 梯度对拍使用更严阈值（中心差分步长约 1e-6，`atol≈1e-6, rtol≈1e-5` 量级）。具体数值在对应 AR 的 oracle/gradcheck 实现时由 Dev 提案、SE 在验收中确认，不得通过放宽容差掩盖实现缺陷。

### 7.3 验收规则

1. Dev 提交《交付说明》+ 证据（提交哈希、可复现命令、测试/对拍/gradcheck/基准输出、已知问题）；SE 以仓库当前提交独立复跑关键命令，不以 Dev 的口头结论作为验收依据。
2. 验收结论分为 `通过 / 有条件通过 / 不通过`。有条件通过必须列出遗留项、责任人与关闭期限；不通过项以 BUG 编号登记并回退到“开发”。
3. **验收标准与夹具期望值不得由 Dev 单方面修改**。语义未变的重生成夹具需在交付说明中解释；改变语义、范围或门槛的需求必须走 CR。
4. 测试出现不确定/抖动（flaky）不视为通过；须定位随机性来源或修正实现/测试后再验收。
5. 跨迭代 AR 在最后一段交付并整体验收后置为“完成”；前一段只验收已承诺的部分并在交付说明中登记。

---

## 8. 工作模式：SE 与开发的协作流程（模拟）

### 8.1 角色与职责（RACI）

| 活动 | SE（本会话） | Dev（项目所有者） | 说明 |
|---|---|---|---|
| IR/SR/AR 定义、分解、属性维护 | R/A | C | SE 提出，Dev 在 BR-001 评审确认 |
| 需求澄清与可行性评估 | C | R | Dev 提出澄清问题单；SE 答复并记录决定 |
| 架构约束、接口与设计基线 | R/A | C | SE 约束“做什么/边界/验收”，实现设计由 Dev 在 AR 内决定 |
| 迭代工作令（WO） | R/A | I | SE 按迭代发出 AR 清单与证据要求 |
| 开发设计、编码、单测、oracle 夹具、基准、文档初稿 | C | R/A | Dev 实现并对证据真实性负责 |
| 交付说明与验收申请 | I | R | Dev 提交 |
| 验收、缺陷登记、RTM 状态更新 | R/A | C | SE 执行；必要时要求返工 |
| 需求变更（CR）与基线维护 | R/A | C（提出） | Dev 可提 CR；SE 做影响分析；CCB（SE+Dev）确认后生效 |
| 迭代复盘与度量 | R | C | 双方参加；SE 汇总 |

（R=负责执行，A=最终问责，C=被咨询，I=被告知。）

### 8.2 过程与产出物

| 产出物 | 责任人 | 时点 | 存放位置 |
|---|---|---|---|
| RDS（本文件） | SE | 启动、变更时 | `docs/requirements/RDS-yatle-v1.0.md` |
| RTM / TRACE | SE 维护，工具生成/校验 | 基线与每次验收后 | `docs/requirements/RTM-yatle-v1.0.csv`、`TRACE-yatle-v1.0.md` |
| BR 评审记录 | SE 汇总、Dev 签署意见 | 基线前 | `docs/requirements/reviews/BR-001.md`（模板见附录 A.1） |
| 迭代工作令 WO | SE | 每个迭代开始 | `docs/requirements/work-orders/WO-Ix.md` |
| 设计说明书/设计基线（SDD） | SE | 每个迭代开始前 | `docs/design/SDD-yatle-v1.0-Ix.md` |
| 澄清问题单 | Dev 提出，SE 答复 | 迭代中随时，建议成批提交 | 交付说明或 `docs/notes/clarifications.md`（格式 `Q-Ix-nn`） |
| 开发设计说明（简短） | Dev | AR 进入开发后、写代码前；仅对复杂 AR（如引擎、Conv、Transformer） | 交付说明内或 `docs/design/` |
| 交付说明 Delivery Note | Dev | 每个迭代结束/申请验收时 | `docs/requirements/deliveries/Ix-delivery.md`（模板 A.3） |
| 验收报告 Acceptance Report | SE | 收到交付说明后 | `docs/requirements/reviews/AR-Ix.md`（模板 A.4） |
| CR（变更请求） | 任一角色提出，SE 记录决定 | 需要修改已基线需求时 | `docs/requirements/changes/CR-nnn.md`（模板 A.2） |
| ADR / devlog / 教程 | Dev 主写，SE 评审 | 迭代中与发布前 | `docs/adr/`、`docs/notes/` |
| 代码、测试、夹具、基准、示例 | Dev | 迭代中 | 仓库对应目录 |

> 本项目以 Git 仓库中的 Markdown/CSV 文件模拟工作项与流转，不引入 CodeArts Req 等实际工具；但分层、状态、基线与变更规则按同一逻辑执行。

### 8.3 迭代节奏（每轮交互的默认动作）

1. **SE 发工作令**：列出本轮 AR、验收证据、DoR 检查结果与截止顺序；标明哪些 AR 是“必须完成”、哪些跨迭代继续。
2. **Dev 反讲与估时**：Dev 用自己的话复述每个 AR 的目标与验收口径，给出粗略人时与风险、依赖，提交澄清问题；SE 确认理解一致或纠正。
3. **开发实现**：Dev 小步提交，按接入清单写代码、单元测试、oracle 夹具、gradcheck、必要基准；阻塞问题按 8.5 处理。
4. **Dev 交付**：提交《交付说明》，列出每个 AR 的完成状态、提交哈希、可复现命令、证据路径、与计划的偏差、已知问题与需要 SE 决策的事项。
5. **SE 验收**：复跑关键命令与测试，对照第 5–6 节验收准则逐条判定，输出《验收报告》与 BUG 清单，更新 RTM/TRACE；通过则 AR 状态“完成”，失败则回退“开发”并进入返工。
6. **迭代复盘**：30 分钟以内，记录完成率、一次验收通过率、CR 数、计划偏差与下一迭代改进；写 devlog。

**单轮交互约定（本对话中的模拟方式）**：每轮由 Dev 提交“交付说明/评审意见/问题单”，SE 回复“验收报告/澄清答复/工作令”。一轮可以只完成评审、澄清或某个 AR 的交付，不要求一轮完成整个迭代；SE 不直接修改产品代码，Dev 不单方面改变需求或验收口径。

### 8.4 AR 准入与完成条件（DoR / DoD）

**DoR（进入开发前必须满足）**
- 父 SR 明确且已追溯到 IR；AR 陈述与验收证据可测试、无歧义；
- 分配的模块、依赖、目标迭代明确；跨 AR 依赖已识别（如 softmax 依赖 op 与 autograd 两段）；
- 无未解决的阻塞性澄清问题；Dev 已完成反讲并确认理解一致；
- 所需环境可用（迭代 0 完成工具链与探针）。

**DoD（AR 验收完成必须满足）**
- 代码合入主干，公共接口符合第 3 节约束，无新增警告，无循环依赖；
- 单元测试、oracle 对拍、（若可微）gradcheck、（若涉及性能）基准按 AR 要求全部提供并通过；
- CI（含 ASan/UBSan；线程相关含 TSan 或本地等价验证）通过；
- 相关文档、算子清单、已知偏差、ADR 更新；
- 交付说明中证据可复现；SE 验收通过，RTM 状态与证据更新，BUG 清零或已登记遗留项；
- 没有“临时绕过后补测试”的例外；任何例外必须经 SE 同意并在 RTM 中登记为未完成项。

### 8.5 澄清、阻塞与升级规则

- **澄清问题（Q）**：Dev 对每条 AR 提出带编号的问题，附“我的理解/可选方案/建议/是否阻塞”。SE 在下一轮交互逐条答复。非阻塞问题可先按 Dev 的建议推进并在交付说明标注“待 SE 确认”；阻塞问题不得自行猜测开工，应先从本轮工作令选择不依赖该问题的其他 AR。
- **范围/需求冲突**：若发现 AR 不可行、自相矛盾或成本远超价值，Dev 提交 CR 或书面说明（含影响范围、替代方案、成本估计），SE 做影响分析并给出选项；CCB（SE+Dev）确认后变更基线或调整计划。Dev 可以质疑需求，但不得在代码中静默偏离或降低验收标准。
- **进度偏差**：若某迭代预计延期超过一个交互周期，Dev 在交付说明或提前说明中标注，SE 按第 9.1 节的降级顺序调整范围/排期，优先保护核心闭环与测试证据。
- **争议处理**：技术可行性争议以实验数据/探针/基准为准；范围争议由项目所有者（Dev/Sponsor）最终决定，SE 记录决定及对需求的影响。

### 8.6 过程度量（每迭代复盘时记录，不追求复杂工具）

| 指标 | 定义 | 用途 |
|---|---|---|
| AR 完成率 | 本轮验收通过的 AR 数 / 本轮承诺 AR 数 | 检查计划合理性 |
| 一次验收通过率 | 首次提交即通过的 AR 数 / 本轮提交验收的 AR 数 | 检查 DoD 执行与需求清晰度 |
| 需求变更数 | 累计通过的 CR 数 | 检查需求稳定性 |
| 缺陷与返工 | 验收发现的 BUG 数、返工轮次 | 定位需求/设计/实现薄弱点 |
| 证据覆盖 | 已有可复现证据的 AR 比例、oracle/gradcheck 覆盖清单 | 防止“只写代码不留证据” |
| 计划偏差 | 实际耗时与 Dev 估算/排期的差异 | 校准后续迭代估算 |

---

## 9. 迭代计划、首轮评审与候选需求

### 9.1 迭代计划（提案，待项目所有者评审；每周 10–12 小时；原 BR-001 提议 I0 按约 1.5 周、后续顺延约 0.5 周，可按项目所有者实际投入调整）

| 迭代 | 周次 | 目标与主要 AR | 迭代验收门槛（Gate） |
|---|---|---|---|
| I0 准备 | W1–W1.5（约 1.5 周，2026-12-28～2027-01-07） | AR-INF-01～08：工具链探针、CMake 预设、测试与 CI、错误/日志、RNG、文档与流程骨架 | RDS BR-001 通过并基线化；I0 交付验收通过；WSL Arch 实测环境入库；特性策略 ADR 定稿 |
| I1 Tensor | W2–W4 | AR-TEN-01～06；AR-OP-01、02、03（relu/sigmoid/tanh）、05、06；AR-IO-01、02（张量级）、03；AR-PERF-01（matmul 基线） | 张量/视图/广播/matmul/归约前向 oracle 全部通过；safetensors 读写与 Python 互操作通过；naive matmul 基线入库；ASan/UBSan 通过 |
| I2 Autograd | W5–W7 | AR-TEN-07；AR-OP-04、07；AR-AG-01～05（不含 I3 部分）、08、09（初段）、10、11；AR-IO-03 持续 | 所有已实现可微算子反向 oracle 与 gradcheck 通过；引擎行为单测（含深层图）通过；可手写参数在合成数据上训练收敛 |
| I3 nn + MLP | W8–W10 | AR-OP-03（GELU）、08、11；AR-AG-05（剩余）、07（损失部分）、09（完成）、10 持续；AR-NN-01～04、10、11；AR-OPT-01～03；AR-DATA-01、02；AR-TRAIN-01；AR-IO-02（state_dict）、04；AR-ORACLE-01（Linear）；AR-PERF-01（训练基线）；AR-EX-01 | MNIST MLP 测试集 ≥97%；独立进程加载 checkpoint 准确率一致；SGD/Adam/AdamW 轨迹、Linear/Loss 对拍通过；续训等价；训练基线入库 |
| I4 性能 | W11–W12 | AR-PERF-01（定稿）、02、03、04 | 1024³ F32 matmul 相对 I1 naive 基线 ≥5×；正确性/oracle/gradcheck 全回归通过；TSan/ASan 无问题；性能报告评审通过 |
| I5 CNN | W13–W15 | AR-OP-09、10；AR-AG-06；AR-NN-07；AR-ORACLE-01（Conv2d）；AR-EX-02 | Conv2d/MaxPool2d 前向/反向 oracle 与 gradcheck 通过；MNIST CNN 测试集 ≥99%；保存/加载一致 |
| I6 Transformer | W16–W18 | AR-OP-12；AR-AG-07（剩余）；AR-NN-05、06、08、09；AR-DATA-03；AR-ORACLE-01（LayerNorm/MHA/GPT）；AR-EX-03 | 固定 PyTorch 权重下整模型 logits/梯度对拍通过；单批过拟合达标；训练/验证 loss 曲线下降；采样可运行 |
| I7 发布 | W19–W20 | AR-EX-04；全部 SR/AR 回归与文档收口；未关闭项清零 | 全部 AR 状态为“完成”（除非 CR 批准的遗留项）；CI 全绿；文档评审通过；v1.0 tag 与 release notes 完成 |

> 持续类 AR（AR-IO-03 oracle 夹具、AR-AG-08 gradcheck、AR-AG-10 边界语义，以及 SR-SYS-03/04/06 的持续验证与文档）在后续迭代继续补充，不再在每行重复列出；各迭代具体交付内容以工作令 WO 为准。I1 的 AR 清单包含自 I0 跨入的 AR-INF-07，I4 的清单包含收口的 AR-PERF-01。

**进度落后时的降级顺序（由 SE 发起、Dev 确认，属排期调整不改变验收标准）**：① 候选池与任何范围外功能永不阻塞 v1.0；② 增强项/可选内容不做；③ 性能门槛之外不再追加优化；④ tiny GPT 整体顺延到 v1.1（需 CR，v1.0 范围同步缩减）；⑤ CNN 顺延（需 CR）。**永不裁剪**：oracle 对拍、gradcheck、单元测试、CI、保存/加载验证与证据可复现性。

### 9.2 BR-001 评审请求（待项目所有者本人评审；基线暂缓）

> **状态：待项目所有者评审（基线暂缓）。** 2026-12-27 项目所有者指出 RDS 尚未经其本人评审确认，原 BR-001 中“Dev 确认/Dev ✓”并非项目所有者本人签署，原“已完成/已锁定”记录不成立（见 [reviews/BR-001-correction.md](reviews/BR-001-correction.md)）。原评审请求继续有效，请项目所有者本人评审以下事项；审阅指南见 [reviews/RDS-v1.0-review-guide.md](reviews/RDS-v1.0-review-guide.md)。确认前不发布基线、不签发/执行新工作令，暂停 I1 及后续开发/验收。

当前 SE 提交 RDS v1.0-RC3 作为评审稿。请项目所有者本人作为评审人/最终决策者完成以下事项，SE 将据此修订并在所有者本人签署后发布新基线：

1. **评审结论与逐条意见**：`同意 / 有条件同意 / 不同意`；对 IR、SR、AR 的编号逐条给出“确认/需修改/需删除/需新增”，并说明理由（特别是 IR-04、IR-05、IR-08、IR-09 这些由 SE 推导的条目）。
2. **需求反讲（5–10 行）**：用你自己的话说明 I0 的目标、8 个 INF AR 的交付物，以及“什么算 I0 完成”。
3. **估算与风险**：给出 I0 与 I1 的粗略人时（按 AR 分组即可）、你认为最可能超时的 2–3 个点、外部依赖（WSL/Arch 包、网络等）。
4. **澄清问题单**：编号 `Q-BR-01` 起，格式：问题 → 可选方案 → 你的建议 → 是否阻塞。无问题则写“无”。
5. **环境确认表**（填充到交付说明或评审回复）：`uname -a`、`wsl.exe -l -v`（Windows 侧）、`g++ --version`、`cmake --version`、`ninja --version`、`python --version`、`git --version`，可选 `nvidia-smi`。若 Arch 仓库版本与基线不符（例如 GCC 不是 16.x），请明确说明并提出处理建议。
6. **基线确认**：确认是否同意“BR-001 通过后锁定 v1.0 基线；此后范围、验收准则、优先级、迭代分配变更必须走 CR”。

项目所有者本人完成评审并签署新的基线评审记录后，SE 才发布新的基线版本（更新修订记录与 RTM 基线字段），并由项目所有者决定是否恢复/重发工作令；在基线确认前暂停 I1 及后续开发/验收推进。若项目所有者提出修改，SE 修订后再次提交确认。

### 9.3 候选需求池（未基线，不参与 v1.0 验收；进入后续版本须经 CR/新 IR）

| 候选编号 | 方向 | 说明 | 目标版本（建议） | 优先级 |
|---|---|---|---|---|
| C-01 | 性能增强 | 逐元素/softmax/归约向量化、内存池与分配缓存复用、更多算子融合降临时拷贝 | v1.1 | 中 |
| C-02 | 训练增强 | 学习率调度器（StepLR、CosineAnnealingLR）、clip_grad_norm_、Nesterov、BatchNorm/GroupNorm、AvgPool、dilated/grouped Conv2d、SiLU、label smoothing、ignore_index | v1.1 | 中 |
| C-03 | 自动微分增强 | hooks、create_graph/高阶导、检查点、异常检测、计算图命名调试 | v1.1–v1.2 | 中 |
| C-04 | IO/数据增强 | 自有 `.yatle` 版本化格式、多 worker DataLoader 预取、高级索引、einsum | v1.1 | 低 |
| C-05 | 后端与绑定 | CUDA 后端（RTX 5070 Ti，WSL2 + CUDA Toolkit，12.8+）、Python 绑定（nanobind/pybind11）、图捕获/融合/简易编译 | v1.2 或独立项目 | 中 |
| C-06 | 编译器/平台扩展 | C++26 反射自动注册启用、契约强化、std::simd 深化、`std::execution` 对比实验、MSVC/Clang/Windows 原生支持 | 按兴趣 | 低 |

---

## 10. 附录：协作模板（Dev 可直接复制使用）

### A.1 BR 评审记录模板

```markdown
# BR-xxx 基线评审记录
- 评审对象：RDS vX.Y（文档编号、提交）
- 评审人：SE、Dev
- 日期：
- 评审结论：通过 / 有条件通过 / 不通过
- 逐条意见：
  | 需求编号 | 意见（确认/修改/新增/删除） | 理由 | 处理结果 | 关闭状态 |
- 遗留项与关闭期限：
- 评审后基线版本：vX.Y
- 签署：SE ______  Dev ______
```

### A.2 CR 变更请求模板

```markdown
# CR-nnn 变更请求
- 提出人 / 日期：
- 变更对象（IR/SR/AR 编号）：
- 变更类型：新增 / 修改 / 删除 / 延后
- 变更原因（问题或机会）：
- 变更内容（修改前 → 修改后）：
- 影响分析（SE 填写）：受影响需求、设计/接口、迭代与排期、测试与夹具、风险
- 可选方案与建议：
- CCB 决定（SE + Dev）：批准 / 拒绝 / 修改后批准；决定日期：
- 基线版本更新：vX.Y → vX.Z
- 需同步更新：RDS / RTM / TRACE / 工作令 / 测试 / 文档
```

### A.3 交付说明（Delivery Note）模板

```markdown
# Ix 迭代交付说明
- 提交范围（commit/tag）：
- 迭代目标与承诺 AR：
- 环境（由 Dev 实测填写）：OS/WSL 版本、g++、cmake、ninja、python、CPU/GPU、相关包版本
## 1. 逐 AR 交付情况
| AR 编号 | 状态（完成/部分/阻塞） | 实现摘要 | 证据（命令、日志、报告路径） | 偏差/遗留 |
## 2. 测试与对拍结果摘要
- 单元测试：命令 / 通过数
- Oracle：夹具数量 / 通过数 / 容差说明
- Gradcheck：覆盖算子 / 结果
- Sanitizer：命令 / 结果
- 基准（如有）：命令 / 数据 / 报告路径
## 3. 设计说明与偏差
- 关键设计选择（复杂 AR 必填）：
- 与 RDS/既有约定的偏差及理由：
## 4. 问题、风险与需要 SE 决策的事项
- 澄清问题（Q-Ix-nn）：
- 阻塞项：
- 未完成项与计划：
```

### A.4 验收报告（Acceptance Report）模板

```markdown
# Ix 迭代验收报告
- 验收对象（commit/tag、交付说明）：
- 验收日期 / 验收人（SE）：
- 复跑命令与结果摘要：
## 逐 AR 结论
| AR 编号 | 结论（通过/有条件通过/不通过） | 证据核对 | 遗留项/BUG |
## 缺陷清单
| BUG 编号 | 严重级别（阻塞/严重/一般/轻微） | 关联 AR | 现象与复现步骤 | 责任人与期限 |
## 需求与 RTM 更新
- 状态变更（RTM）：...
- 新 CR/候选需求：...
- 下一迭代建议与门禁：...
```

### A.5 澄清问题单格式

```markdown
## Q-Ix-nn
- 关联 AR：
- 问题描述：
- 我的理解/可选方案：
- 建议与理由：
- 是否阻塞：是/否
- SE 答复（SE 填写）：
- 决定记录位置（RDS/ADR/交付说明）：
```

---

## 11. 参考与依据

- 华为云 CodeArts Req：IPD 系统设备类项目（RR、IR、SR、AR；父项追溯；基线；CR/CCB）：<https://support.huawei.com/enterprise/en/doc/EDOC1100452933/29318bbb/ipd-system-device-projects>
- 华为云需求管理 CodeArts Req 用户指南（研发需求状态：初始、分析、开发、测试、完成；需求分解；状态卷积）：<https://support.huaweicloud.com/usermanual-projectman/codeartsreq-usermanual-pdf.pdf>
- 华为云 Stack 解决方案描述“基本概念”（IR、SR、AR 定义）：<https://support.huawei.com/carrier/docview!docview?nid=DOC1101346977&topicId=7fa7ae27>
- GCC C++ 状态与 GCC 16 Changes（工具链与 C++26 特性支持，以本机探针为准）：<https://gcc.gnu.org/projects/cxx-status.html>、<https://gcc.gnu.org/gcc-16/changes.html>
- PyTorch 文档（语义与默认值）：<https://pytorch.org/docs/stable/>
- safetensors 文档（文件格式）：<https://huggingface.co/docs/safetensors/index>
- Arch Linux 官方仓库（gcc、python-pytorch-cuda 等包版本以本机 `pacman` 查询为准）：<https://archlinux.org/packages/>
