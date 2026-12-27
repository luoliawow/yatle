# DType 与隐式提升规则（I0 基础框架）

- 对应头文件：`include/ytl/core/dtype.hpp`
- 支持类型：`F32`、`F64`、`I64`、`I32`、`Bool`

## 1. 属性

| DType | itemsize（字节） | 浮点 | 整数 | Bool |
|---|---:|---|---|---|
| `F32` | 4 | 是 | 否 | 否 |
| `F64` | 8 | 是 | 否 | 否 |
| `I64` | 8 | 否 | 是 | 否 |
| `I32` | 4 | 否 | 是 | 否 |
| `Bool` | 1 | 否 | 否 | 是 |

`name()` 返回 `"F32"` / `"F64"` / `"I64"` / `"I32"` / `"Bool"`；`is_valid()` 检查枚举值。

## 2. 隐式提升表（`ytl::promote(lhs, rhs)`）

| lhs \ rhs | F32 | F64 | I64 | I32 | Bool |
|---|---|---|---|---|---|
| **F32** | F32 | F64 | F32 | F32 | F32 |
| **F64** | F64 | F64 | F64 | F64 | F64 |
| **I64** | F32 | F64 | I64 | I64 | I64 |
| **I32** | F32 | F64 | I64 | I32 | I32 |
| **Bool** | F32 | F64 | I64 | I32 | Bool |

规则摘要：相同类型保持；任一侧 F64→F64；任一侧 F32→F32；整数侧优先 I64 再 I32；Bool 与数值类型混合取数值类型；Bool+Bool→Bool。

## 3. 说明与边界

- 本表是 v1.0 允许的隐式提升范围；`promote()` 对非法 `DType` 枚举值（或未列出的未来组合）抛 `DTypeError`（op=`promote`，消息含操作数数值），不会静默提升；新增 dtype 须先更新规则与测试。
- 显式转换（`Tensor::to`/`copy_`/`fill_`/工厂标量）由 `ytl::convert_scalar` 统一实现，规则见 [i1-tensor-semantics.md](i1-tensor-semantics.md) §3：浮点→整数截断/饱和、NaN→0；浮点→更窄浮点显式处理溢出为 ±Inf 并保留 NaN/Inf；整数→整数按位宽取模。
- C++ 类型映射：`dtype_of_v<float>=F32`、`double=F64`、`std::int64_t=I64`、`std::int32_t=I32`、`bool=Bool`。
- 单元测试见 `tests/core/test_dtype.cpp`、`tests/tensor/test_dtype_dispatch.cpp`。
