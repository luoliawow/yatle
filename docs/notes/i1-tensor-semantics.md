# I1 Tensor 语义与实现取舍记录

- 日期：2026-12-27
- 范围：AR-TEN-01～AR-TEN-06（`docs/design/SDD-yatle-v1.0-I1-tensor.md` v1.0）
- 相关路径：`include/ytl/core/dtype.hpp`、`include/ytl/device.hpp`、`include/ytl/tensor.hpp`、`src/internal/tensor_impl.hpp`、`src/tensor/*`、`tests/tensor/*`、`tools/oracle/gen_tensor_fixtures.py`、`tests/tensor/fixtures/tensor_oracle_v1.txt`

## 1. 公共 API 补充约定

- `Device` 定义在独立公共头 `include/ytl/device.hpp`（v1.0 仅 `CPU`），由 `tensor.hpp` 与聚合头 `ytl.h` 引入。
- `DType` 扩展：
  - `cpp_type_t<DType>` 与 `DType::F32..Bool` 的 C++ 存储类型一一对应；
  - `visit_dtype(dtype, visitor)` 对合法 dtype 以对应 C++ 值分发，非法/未知枚举值抛 `DTypeError`（op=`dtype::visit`，消息含数值）；
  - `convert_scalar<To>(From)` 为显式标量转换的单一实现来源。
- `Shape = std::vector<std::int64_t>`；工厂与视图可直接接受 `{2, 3}`、`Shape{...}` 或空 `{}`（0 维）。
- 工厂可选参数支持 SDD 中的位置参数形式（`dtype`、`device`），主要工厂另提供 `TensorOptions` 重载以符合 DEC-10。

## 2. 默认 dtype 与标量规则

- `zeros`、`ones`、`empty`、`rand`、`randn`、`eye` 默认 `F32`。
- `full(shape, value)` 未显式指定 dtype 时按标量类别推断：`bool -> Bool`、整数 -> `I64`、浮点 -> `F32`。
- `arange(start, end, step)` 未显式指定 dtype 时：全部参数为整数/Bool -> `I64`；含浮点参数 -> `F32`。`step == 0`、非有限参数与长度溢出抛 `ShapeError`。
- `rand`/`randn` 仅接受 `F32`/`F64`，使用 `ytl::rng::default_generator()`（同 seed 可复现，不要求与 PyTorch RNG 逐位一致）。
- `from_blob` 没有独立字节长度参数，按 `numel * itemsize(dtype)` 包装外部内存；调用方保证缓冲区足够。非零 `numel` 且空指针抛 `ShapeError`；零元素且空指针合法；deleter 在最后一个别名释放时至多调用一次。
- `from_vector` 提供 `float`/`double`/`std::int64_t`/`std::int32_t`/`bool` 向量重载；长度与 `numel` 不匹配抛 `ShapeError`；允许显式目标 dtype 的逐元素转换。

## 3. 显式转换规则（`to` / `copy_` / `fill_` / 工厂标量）

- 同 dtype `to(dtype)` 为无操作：返回共享同一 `TensorImpl/Storage` 的句柄（与 PyTorch 一致；单测固定该行为）。
- 跨 dtype `to(dtype)` 返回新存储的 Tensor，源不变；稠密非重叠布局保留 strides，其余布局退化为连续布局。
- `copy_` / `fill_` 的标量/张量转换使用同一规则：
  - 任意数值 -> `Bool`：非零为 `true`、零为 `false`（NaN 与 0 不等，结果为 `true`）；
  - `Bool` -> 数值：`false -> 0`、`true -> 1`；
  - 浮点 -> 整数：向零截断；NaN -> `0`；有限越界与 ±Inf 饱和到目标类型最小/最大值（确定性、无 UB）；
  - 整数 -> 整数：C++20 定义的二补码按位宽取模（如 `I64 -> I32` 保留低 32 位）；
  - 浮点 -> 更窄浮点（F64 -> F32）：NaN 保留为 NaN，±Inf 保留，有限越界显式映射为 ±Inf（不执行越界 `static_cast`，无 UB）；可表示范围内按 IEEE 舍入；
  - Bool <-> 浮点、整数 <-> 浮点按上述规则与 `static_cast` 完成。
- **与 PyTorch 的已记录偏差（浮点 -> 整数边界值）**：本机 PyTorch（2.16.0+cpu, x86_64）对 NaN/±Inf/有限越界浮点转整数返回目标类型最小值（例如 F64->I32 的 NaN/Inf/1e30 均为 `-2147483648`，F64->I64 越界为 `-9223372036854775808`，属于平台/编译器相关的 C++ 越界转换行为）；yatle 为满足“确定性、无 UB”保留上述截断+饱和+NaN->0 约定。该偏差在 oracle 中不生成越界浮点→整数夹具，而由单测固定；其余可表示范围转换与整数回绕、Bool 转换均与 PyTorch 对齐。`promote` 对非法 `DType` 抛 `DTypeError`，不静默提升。
- 非法 dtype 枚举值统一抛 `DTypeError`；非 CPU Device 抛 `DeviceError`。错误消息统一包含 `op`、`shape`、`dtype`、`device`（Storage 无 shape/device 时只携带 op/dtype，非法 dtype 保留 `Unknown(<数值>)`）。

## 4. 元数据、连续性与视图

- 0 维：`sizes={}`、`strides={}`、`numel=1`；工厂创建的 0 维张量 `storage_offset=0`，经 `narrow`/`slice`+`squeeze`（或 `reshape({})`）产生的 0 维视图可带非零 offset。
- 空张量：任一维为 0 时 `numel=0`；`is_contiguous()` 恒为 `true`；不读取数据指针，`data_ptr()` 返回 `nullptr`；空张量默认连续 strides 按 `stride[i] = max(size[i+1],1) * ...` 计算（0 大小维等价按 1 累计，避免无意义的 0 stride），非零维乘积溢出时饱和到 `INT64_MAX`（如 `{0, INT64_MAX, INT64_MAX}` → strides `{INT64_MAX, INT64_MAX, 1}`，不因无元素张量的无关 stride 拒绝构造）。
- 空张量视图（含非零 start 的 `narrow`/`slice`、转置后空视图）：`storage_offset` 可为任意非负值，允许超过存储元素数（与 PyTorch 一致），因为不会解引用数据；结果 `numel==0` 时偏移/无关 stride 的乘法加法采用饱和（`INT64_MAX`）避免误拒。`slice` 结果某维 size≤1 时新 stride 也采用饱和乘法（如旧 stride 为 3、step=`INT64_MAX` 时得到 `INT64_MAX`），不因无关 stride 溢出拒绝。
- `numel`、stride、`storage_offset + span` 计算对非空张量均做溢出检查；违反不变量抛 `ShapeError`。
- `is_contiguous()` 采用 PyTorch 规则：空张量为 true；从末维向前忽略 size=1 的维度，其余维度要求 stride 等于累计乘积。
- `size <= 1` 维度允许携带任意非负 stride（保持 PyTorch 视图元数据）；元素遍历跳过这些维度，不把其 stride 纳入加减或乘法，因此 `slice(..., step=INT64_MAX)` 等极端 stride 下的 `fill_`/`clone`/`copy_`/`repr` 不会发生有符号溢出 UB。
- `view` 使用 PyTorch `computeStride` 的块/尺寸 1 兼容算法；兼容则共享 Storage，不兼容抛 `ShapeError`。`reshape` 在 `view` 不兼容时先做逻辑顺序连续拷贝再 view。
- `view/reshape` 的 `-1` 规则：最多一个 `-1`；无 -1 时乘积必须等于 `numel`；有 -1 时已知维乘积必须整除 `numel`；`numel==0` 且已知维含 0 时无法推断，抛 `ShapeError`。
- 0 维与空张量的 view/reshape/transpose/permute/squeeze/unsqueeze/expand/narrow/slice 均有单测与 oracle 覆盖；空张量视图不触碰数据。
- 所有带 `dim` 的接口接受 `[-ndim, ndim-1]`；`unsqueeze` 接受 `[-ndim-1, ndim]`；越界与 0 维张量的带 `dim` 调用抛 `IndexError`。
- `expand` 允许新增前导维、保留 `-1`、将 size=1 维扩展为任意非负尺寸（结果为 stride 0）；不兼容或缩小抛 `ShapeError`。
- `narrow(dim, start, length)`：`length >= 0`；支持负 `start`（按 `+size` 归一化）；范围/溢出抛 `IndexError`/`ShapeError`。
- `slice(dim, start, stop, step)`：仅支持 `step > 0`（与 SDD 记录的策略一致）；负 `start`/`stop` 按 Python 正步长切片语义归一化并夹到 `[0,size]`；`step <= 0` 抛 `ShapeError`；越界读取不会发生。
- `contiguous()`：已连续时返回共享原存储的等价句柄；非连续时按逻辑顺序复制到新的 owned 连续存储。
- `clone()`：深拷贝且不与源共享存储；稠密非重叠布局保留 strides（如 transpose 视图），非稠密布局（expand、跨步 narrow 等）退化为连续布局；`storage_offset` 归零。
- `to(dtype)` 跨 dtype 的布局策略与 `clone` 相同。

## 5. 标量提取与原地拷贝

- `item()` 仅 `numel == 1` 可用，否则抛 `ShapeError`；返回 `Scalar = std::variant<float, double, int64_t, int32_t, bool>`，活跃类型与 tensor dtype 精确对应。
- `item<T>()` 支持 `float`、`double`、`std::int64_t`、`std::int32_t`、`bool`：先按 `item()` 规则校验单元素，再按显式转换规则转换；其他 C++ 类型（如 `unsigned long long`）抛 `DTypeError`。
- `copy_(src)`：
  - 支持把 `src` 广播到 `*this` 的 shape（右对齐，允许前导维缺失与 size=1 维），不兼容或源 rank 更大抛 `ShapeError`；
  - 支持 dtype 转换；
  - `&src == this` 或共享同一 `TensorImpl` 时直接返回 `*this`；
  - 别名检测按源/目标 `Storage` 字节区间 `[data, data+nbytes)` 的包围盒是否相交判定（使用无符号地址计算）：同一 Storage 的重叠视图、转置视图，以及来自不同 `from_blob` 包装但外部内存区间重叠的别名都会先将源按逻辑顺序复制到临时连续 Tensor，再写入目标，避免读写重叠污染；
  - 若两个外部 `from_blob` 区间实际不重叠但字节包围盒相交，会保守走临时拷贝（正确性优先）；调用方仍须保证外部 `from_blob` 内存有效且生命周期覆盖所有别名；
  - 返回 `*this`。
- `fill_(value)` 转换标量后按逻辑布局写入所有元素；非连续/0 维/空张量安全；返回 `*this`。

## 6. repr 格式

- 入口：`Tensor::repr()`、`ytl::repr(tensor)`、`ytl::to_string(tensor)`、`operator<<`。
- 固定格式：`tensor(shape=[...], dtype=..., device=..., data=...)`。
- `numel <= kReprFullLimit (64)`：按逻辑顺序完整打印并保留嵌套方括号；0 维打印为标量（无方括号，如 `data=3.5`）；空张量打印 `data=[]` 且 shape 明确。
- `numel > 64`：打印前 4 个与后 4 个逻辑元素，中间用 `..., ...` 省略标记（一维扁平列表）。
- 数值格式：Bool 为 `true`/`false`；整数为十进制；浮点为 `std::format("{:.6g}", value)`（6 位有效数字，自动科学计数法）。
- 非连续视图按逻辑顺序读取，不要求连续化；不越界读取。

## 7. Oracle 夹具

- 生成脚本：`tools/oracle/gen_tensor_fixtures.py`；独立 oracle venv 中使用 CPU PyTorch 后端生成（当前 `torch 2.16.0+cpu`，venv 位于仓库外且不入 CI）；离线夹具文件入库：`tests/tensor/fixtures/tensor_oracle_v1.txt`，文件头为 `# backend=torch`，共 90 个 case。
- C++ 消费测试：`tests/tensor/test_oracle.cpp`，仅读取文本夹具，不依赖 torch；加载时强制校验 `# backend=torch` 来源头，拒绝 `reference-fallback` 或缺失来源头的夹具；容差集中于 `tests/tensor/tolerance.hpp`（`F32: atol=1e-5, rtol=1e-4`；`F64: atol=1e-12, rtol=1e-12`；整数/Bool 精确）。
- 覆盖：工厂（zeros/ones/full/eye/arange/empty/rand/randn/from_blob/from_vector 含 0 维与空张量；rand/randn 只校验元数据并跳过逐值比较，其范围/复现性由单测覆盖）、item（0 维/切片视图/Bool/I32/F64）、跨 dtype 转换（含 F64→F32 溢出/NaN/Inf、整数回绕、Bool）、view/reshape（含非连续回退与空张量）、transpose/permute（含 0 维/空）、squeeze/unsqueeze（含 0 维/空）、expand（含 0 维/空）、narrow/slice（含负边界、空结果、非零 start 空视图与转换后空存储偏移）、contiguous/clone（含 0 维/空）、copy_（广播/dtype/非连续目标）、fill_。
- 已知偏差：浮点→整数的 NaN/±Inf/有限越界行为不放入 PyTorch oracle（PyTorch 在本机返回目标最小值，yatle 采用确定性饱和/NaN→0），由 `test_dtype_dispatch.cpp`、`test_conversion.cpp` 单测固定；详见 §3。
- 复现：在独立 oracle venv 执行 `python tools/oracle/gen_tensor_fixtures.py`（不带 `--allow-reference-fallback`），生成后运行四个预设 `ctest` 复核。CI 不安装 torch，C++ 测试只读夹具。
