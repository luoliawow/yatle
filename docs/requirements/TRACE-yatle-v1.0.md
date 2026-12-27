# YATLE v1.0 需求追溯矩阵（自动生成）

> 来源：`RDS-yatle-v1.0.md`（v1.0-RC3，待项目所有者评审；基线暂缓，2026-12-27）。本文件由 `generate_rtm.py` 从 RDS 需求表解析生成，请勿手改父项关系；修改 RDS 后重新运行脚本。状态与基线台账见 `RTM-yatle-v1.0.csv`。基线暂缓期间不得以本矩阵作为已锁定基线约束。

## 1. 覆盖与完整性统计

| 指标 | 结果 |
|---|---|
| IR 数量 | 10 |
| SR 数量 | 38 |
| AR 数量 | 69 |
| 有 SR 子项的 IR | 10/10 |
| 有 AR 子项的 SR | 38/38 |
| 父项有效且可上溯到 IR 的 AR | 69/69 |
| IR→SR→AR 孤儿项 | 0（校验通过） |
| 当前状态 | **待项目所有者评审（基线暂缓）**；原 BR-001 未经项目所有者本人签署，不生效；暂停 I1 及后续开发/验收推进，不再新增基线或工作令。原历史自检记录（AR-INF-01～06/08、AR-TEN-01～06“完成”；AR-INF-07“开发”）仅为实施记录，不构成生效验收结论（见 `reviews/BR-001-correction.md`） |

说明：SR 的“来源 IR”与 AR 的“父 SR”是追溯的权威字段；IR 表中的“关键成功度量”仅为示例，不构成完整映射。

## 2. IR → SR 追溯矩阵

| IR | 需求摘要 | 子 SR（数量） |
|---|---|---|
| IR-01 | 通过从零实现张量、自动微分、神经网络层与优化器，理解 PyTorch 的核心工作原理，而不是只会调用现成 API。 | SR-SYS-06、SR-AG-01、SR-AG-02、SR-AG-03（4） |
| IR-02 | 常用 Tensor/autograd/nn/optimizer 行为与 PyTorch 保持一致，并能以 PyTorch 为基准自动验证正确性。 | SR-TEN-01、SR-TEN-02、SR-TEN-03、SR-TEN-04、SR-OP-01、SR-OP-02、SR-OP-03、SR-OP-05、SR-AG-01、SR-AG-02、SR-AG-04、SR-AG-05、SR-NN-02、SR-NN-03、SR-NN-04、SR-NN-05、SR-IO-01、SR-IO-02（18） |
| IR-03 | 能独立完成 MNIST MLP、MNIST CNN、字符级 tiny GPT 的训练、评估、保存/加载与推理/生成。 | SR-TEN-04、SR-OP-04、SR-OP-05、SR-OP-06、SR-OP-07、SR-OP-08、SR-AG-03、SR-NN-01、SR-NN-02、SR-NN-03、SR-NN-05、SR-NN-06、SR-NN-07、SR-EX-01、SR-EX-02、SR-EX-03（16） |
| IR-04 | 能用基准与 profile 定位性能瓶颈，并在关键路径上取得可量化的加速，而不是凭感觉优化。 | SR-OP-02、SR-PERF-01、SR-PERF-02（3） |
| IR-05 | 在真实框架中学习和使用 C++26/现代 C++ 特性，对实验性特性有可控的采用与回退策略。 | SR-SYS-01、SR-SYS-02（2） |
| IR-06 | 项目具备可靠的工程质量：测试、CI、sanitizer、清晰错误信息、文档与可维护的代码结构。 | SR-SYS-03、SR-SYS-04、SR-SYS-05、SR-SYS-06、SR-AG-04、SR-IO-02（6） |
| IR-07 | 能在 WSL2 Arch Linux 上按文档从零复现构建、测试与运行，不依赖隐藏的手工步骤。 | SR-SYS-01、SR-SYS-07、SR-NN-06（3） |
| IR-08 | 模型权重/state_dict 能与 PyTorch 生态互通（safetensors），便于加载参考权重、对拍与展示。 | SR-NN-01、SR-IO-01（2） |
| IR-09 | 架构为后续扩展（CUDA 后端、Python 绑定、高阶自动微分等）留出清晰路径，核心不因扩展推倒重来。 | SR-SYS-02、SR-SYS-05（2） |
| IR-10 | 按 SE 定义的可验收需求分迭代交付，过程、结果与决策可追踪，能沉淀为公开仓库、技术文章与作品集。 | SR-SYS-06、SR-EX-01、SR-EX-02、SR-EX-03（4） |

## 3. SR → AR 追溯矩阵

| SR | 需求摘要 | 父 IR | 子 AR（数量） |
|---|---|---|---|
| SR-SYS-01 | 系统应能在 WSL2 Arch Linux 上以 GCC 16.x、CMake、Ninja 完成 Debug、Release、ASan 构建，并通过仓库预设与 README 从干净环境复现；PyTorch 仅作离线 oracle 工具链依赖，不进入运行时与 CI。 | IR-05、IR-07 | AR-INF-01、AR-INF-02（2） |
| SR-SYS-02 | 核心库与 v1.0 验收测试只依赖 GCC 16 已验证的 C++26 能力；反射、契约、std::simd、展开语句须为独立可关闭的实验开关，全部关闭时核心库仍可构建并通过验收。 | IR-05、IR-09 | AR-INF-02（1） |
| SR-SYS-03 | 对非法 shape、dtype、device、参数取值等用户错误，系统应抛出可区分的异常并给出包含算子与形状/dtype 上下文的可定位消息；I/O 解析错误应可恢复返回；不得静默越界或崩溃。 | IR-06 | AR-INF-04、AR-INF-05、AR-TEN-06（3） |
| SR-SYS-04 | 所有已交付需求应有可自动运行的单元测试或验收测试并统一由 CTest 运行；CI 应覆盖 Linux GCC16 构建与测试以及 ASan+UBSan 任务，且 CI 不依赖 PyTorch。 | IR-06 | AR-INF-03、AR-AG-08、AR-IO-03（3） |
| SR-SYS-05 | 代码应按 core→tensor→ops/autograd→nn/optim/data/io 的依赖方向组织，公共 API 与实现分离且无循环依赖；新增算子、数据类型、设备后端应有约定路径与接入清单。 | IR-06、IR-09 | AR-INF-07（1） |
| SR-SYS-06 | 项目应提供并维护 README、构建/使用说明、架构说明、算子清单、与 PyTorch 的已知偏差、ADR、devlog、benchmark 报告及至少 3 篇教程。 | IR-01、IR-06、IR-10 | AR-INF-08、AR-EX-04（2） |
| SR-SYS-07 | 给定相同种子、构建与输入，CPU 上的随机序列、训练初始化与数据顺序应可复现；基准报告应记录编译器、编译选项、环境与线程配置。 | IR-07 | AR-INF-06、AR-PERF-01、AR-PERF-03（3） |
| SR-TEN-01 | 系统应支持 F32、F64、I64、I32、Bool 五种 dtype 的张量创建、存储、显式转换与销毁；对未支持的 dtype 组合应给出明确错误；隐式提升规则应文档化并被测试覆盖。 | IR-02 | AR-TEN-01、AR-TEN-05（2） |
| SR-TEN-02 | 系统应支持 0 维张量与任意 stride 视图（view/reshape、transpose/permute、squeeze/unsqueeze、expand、narrow/slice、contiguous/clone），视图别名与存储偏移语义应与 PyTorch 一致，生命周期与内存对齐安全。 | IR-02 | AR-TEN-02、AR-TEN-03、AR-TEN-04（3） |
| SR-TEN-03 | 系统应提供 zeros、ones、full、empty、arange、rand、randn、from_blob、from_vector 等创建接口以及 item、copy_、clone 等转换/拷贝接口，数值与 dtype 转换语义对齐 PyTorch。 | IR-02 | AR-TEN-03、AR-TEN-05、AR-TEN-06（3） |
| SR-TEN-04 | 系统应支持 select、基本切片以及 index_select/gather，用于标签选择与嵌入查找；非法索引应报错而非越界访问。 | IR-02、IR-03 | AR-TEN-07（1） |
| SR-OP-01 | 系统应支持逐元素一元与二元运算（+、-、*、/、neg、pow、exp、log、sqrt、abs 等）及标量重载，并完整实现 PyTorch 广播规则，支持非连续与 0 维输入。 | IR-02 | AR-OP-01、AR-OP-02（2） |
| SR-OP-02 | 系统应实现与 PyTorch 语义一致的 matmul（1D、2D、批量广播），并在迭代 I4 优化后保持结果正确与确定性。 | IR-02、IR-04 | AR-OP-05（1） |
| SR-OP-03 | 系统应支持 sum、mean、max、min（dim、keepdim、负维度）与 argmax，边界与空维度行为定义明确并匹配 PyTorch。 | IR-02 | AR-OP-06（1） |
| SR-OP-04 | 系统应支持 cat、stack、split、chunk 等张量拼接与拆分操作，语义与 PyTorch 一致。 | IR-03 | AR-OP-07（1） |
| SR-OP-05 | 系统应支持 relu、sigmoid、tanh、GELU（精确 erf 版本，匹配 PyTorch 默认）及数值稳定的 softmax/log_softmax，极大或极小 logits 不溢出为 NaN/Inf。 | IR-02、IR-03 | AR-OP-03、AR-OP-04（2） |
| SR-OP-06 | 系统应支持 gt、lt、eq 比较以及 where、masked_fill，布尔掩码可用于因果注意力与精度统计。 | IR-03 | AR-OP-08（1） |
| SR-OP-07 | 系统应实现 Conv2d（NCHW 输入、OIHW 权重，stride/padding/bias，dilation=1，groups=1）与 MaxPool2d 的前向，语义与 PyTorch 一致。 | IR-03 | AR-OP-09、AR-OP-10（2） |
| SR-OP-08 | 系统应实现 embedding 查找以及 nll_loss/cross_entropy（logits 输入、mean/sum/none 归约），输出与数值稳定性对齐 PyTorch。 | IR-03 | AR-OP-11、AR-OP-12（2） |
| SR-AG-01 | 系统应实现 define-by-run 的动态计算图与反向引擎：跟踪 requires_grad、按反向拓扑累积梯度、支持 retain_graph、标量默认梯度、非标量显式 grad_output、no_grad/detach/set_grad_enabled；深层图不得因递归导致栈溢出。 | IR-01、IR-02 | AR-AG-01、AR-AG-02（2） |
| SR-AG-02 | 所有 v1.0 可微算子应有解析反向实现，并在广播、非连续、0 维与 keepdim 等场景下与 PyTorch 梯度在容差内一致，且通过 float64 gradcheck。 | IR-01、IR-02 | AR-AG-03、AR-AG-04、AR-AG-05、AR-AG-06、AR-AG-07、AR-AG-08、AR-ORACLE-01（7） |
| SR-AG-03 | 自动微分应与梯度累积、zero_grad、优化器更新正确配合：多次 backward 累积等价、更新后梯度清零、断点续训语义一致。 | IR-01、IR-03 | AR-AG-09、AR-OPT-03（2） |
| SR-AG-04 | 系统应通过版本计数检测“反向前 saved tensor 被就地改写”，并对不安全 in-place 操作报错；安全的 in-place（不追踪梯度或 no_grad 下）应可用。 | IR-02、IR-06 | AR-AG-01、AR-AG-11（2） |
| SR-AG-05 | 对于 ReLU/abs/max 非光滑点、NaN/Inf 传播、0 维、keepdim、非连续等边界语义，系统应有明确约定，并在已实现算子上与 PyTorch 一致或记录偏差。 | IR-02 | AR-AG-10（1） |
| SR-NN-01 | 系统应提供 Module/Parameter 树：参数与 buffer 注册、parameters/named_parameters、train/eval 模式、zero_grad、state_dict/load_state_dict 与可读打印；嵌套模块名称与 PyTorch 一致。 | IR-03、IR-08 | AR-NN-01、AR-NN-04、AR-IO-04（3） |
| SR-NN-02 | 系统应提供 Linear、Embedding、LayerNorm、Dropout、Conv2d、MaxPool2d、ReLU/GELU/Tanh/Sigmoid 模块、Flatten、Sequential、ModuleList，以及 MLP/CNN/Transformer 所需的模块组合能力。 | IR-02、IR-03 | AR-NN-02、AR-NN-03、AR-NN-04、AR-NN-05、AR-NN-06、AR-NN-07、AR-NN-08、AR-NN-09、AR-ORACLE-01（9） |
| SR-NN-03 | 系统应提供 MSELoss、NLLLoss、CrossEntropyLoss，支持 mean/sum/none 归约，数值与 PyTorch 在容差内一致。 | IR-02、IR-03 | AR-NN-10（1） |
| SR-NN-04 | 系统应提供 uniform、normal、constant、zeros、ones、kaiming_uniform/normal、xavier_uniform/normal 初始化，模块默认初始化策略与 PyTorch 定义一致。 | IR-02 | AR-NN-02、AR-NN-07、AR-NN-08、AR-NN-11（4） |
| SR-NN-05 | 系统应提供 SGD（momentum、weight_decay）与 Adam/AdamW，参数更新公式、默认超参与状态（动量、一/二阶矩、step）对齐 PyTorch，并支持状态保存与恢复。 | IR-02、IR-03 | AR-OPT-01、AR-OPT-02、AR-OPT-03（3） |
| SR-NN-06 | 系统应提供 Dataset/TensorDataset、DataLoader（batch、shuffle、drop_last、确定性 shuffle）、MNIST IDX 读取与字符级文本数据集。 | IR-03、IR-07 | AR-INF-06、AR-DATA-01、AR-DATA-02、AR-DATA-03（4） |
| SR-NN-07 | 系统应提供训练辅助能力：种子管理、准确率指标、checkpoint 保存与断点续训、推理/评估模式；断点续训结果应与连续训练在容差内一致。 | IR-03 | AR-OPT-03、AR-TRAIN-01、AR-EX-01（3） |
| SR-IO-01 | 系统应实现 safetensors 兼容的多张量读写（F32/F64/I64/I32/Bool、metadata、小端布局），严格校验头部、长度与偏移，拒绝截断或越界文件，并与 Python safetensors/PyTorch 双向互通。 | IR-02、IR-08 | AR-IO-01、AR-IO-02、AR-IO-04（3） |
| SR-IO-02 | 项目应提供可重复运行的 PyTorch oracle 夹具生成流水线：为每个算子、层、优化器生成输入、期望输出与期望梯度，C++ 测试读取夹具并按算子容差比较；夹具入库，CI 不安装 PyTorch 即可验证。 | IR-02、IR-06 | AR-IO-03、AR-ORACLE-01（2） |
| SR-PERF-01 | 项目应提供基准套件并记录初始基线：至少覆盖 1024³ F32 matmul、逐元素运算、softmax、MNIST MLP 训练 step/epoch，报告中记录环境、编译选项与线程配置。 | IR-04 | AR-PERF-01、AR-PERF-04、AR-EX-04（3） |
| SR-PERF-02 | 1024³ F32 matmul 相对初始 naive 基线（同编译器与编译选项）应至少加速 5×，且优化后全部正确性、oracle、gradcheck 回归通过；并行归约顺序应保证结果确定。 | IR-04 | AR-PERF-02、AR-PERF-03、AR-PERF-04（3） |
| SR-EX-01 | 系统应提供 MNIST MLP 示例：可复现训练并在测试集达到 ≥97% 准确率；保存后在独立进程加载，准确率一致。 | IR-03、IR-10 | AR-EX-01（1） |
| SR-EX-02 | 系统应提供 MNIST CNN 示例：测试集准确率 ≥99%，训练、评估、保存加载流程完整。 | IR-03、IR-10 | AR-EX-02（1） |
| SR-EX-03 | 系统应提供字符级 tiny GPT 示例：Attention/TransformerBlock 可与 PyTorch 固定权重对拍；单个固定批次可过拟合；训练与验证 loss 曲线下降；可采样生成文本。 | IR-03、IR-10 | AR-NN-09、AR-ORACLE-01、AR-EX-03（3） |

## 4. AR 按迭代分布（跨迭代 AR 会在每个涉及迭代中各计一次）

| 迭代 | AR 数量 | AR 列表 |
|---|---|---|
| I0 | 8 | AR-INF-01、AR-INF-02、AR-INF-03、AR-INF-04、AR-INF-05、AR-INF-06、AR-INF-07、AR-INF-08 |
| I1 | 16 | AR-INF-07、AR-TEN-01、AR-TEN-02、AR-TEN-03、AR-TEN-04、AR-TEN-05、AR-TEN-06、AR-OP-01、AR-OP-02、AR-OP-03、AR-OP-05、AR-OP-06、AR-IO-01、AR-IO-02、AR-IO-03、AR-PERF-01 |
| I2 | 12 | AR-TEN-07、AR-OP-04、AR-OP-07、AR-AG-01、AR-AG-02、AR-AG-03、AR-AG-04、AR-AG-05、AR-AG-08、AR-AG-09、AR-AG-10、AR-AG-11 |
| I3 | 23 | AR-OP-03、AR-OP-08、AR-OP-11、AR-AG-05、AR-AG-07、AR-AG-09、AR-NN-01、AR-NN-02、AR-NN-03、AR-NN-04、AR-NN-10、AR-NN-11、AR-OPT-01、AR-OPT-02、AR-OPT-03、AR-DATA-01、AR-DATA-02、AR-TRAIN-01、AR-IO-02、AR-IO-04、AR-ORACLE-01、AR-PERF-01、AR-EX-01 |
| I4 | 4 | AR-PERF-01、AR-PERF-02、AR-PERF-03、AR-PERF-04 |
| I5 | 6 | AR-OP-09、AR-OP-10、AR-AG-06、AR-NN-07、AR-ORACLE-01、AR-EX-02 |
| I6 | 9 | AR-OP-12、AR-AG-07、AR-NN-05、AR-NN-06、AR-NN-08、AR-NN-09、AR-DATA-03、AR-ORACLE-01、AR-EX-03 |
| I7 | 1 | AR-EX-04 |

## 5. 校验规则（generate_rtm.py 自动执行）

- 每个 IR 至少被一个 SR 引用；每个 SR 至少被一个 AR 引用；每个 AR 至少有一个有效父 SR，且能上溯到 IR。
- IR/SR/AR 编号唯一；IR 的关键成功度量与 SR/AR 的父项引用均必须指向已存在的需求。
- 所有 SR/AR 的目标迭代必须可解析且位于 I0–I7（I8 为选修，不在基线）。
