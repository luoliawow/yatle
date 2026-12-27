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

- 本表是 v1.0 允许的隐式提升范围；未列出的组合（未来新增 dtype）不得静默提升，应抛 `DTypeError` 或先更新规则与测试。
- 显式转换（`Tensor::to` 等）由后续 Tensor 迭代实现；涉及溢出/截断的规则在实现时文档化并测试。
- C++ 类型映射：`dtype_of_v<float>=F32`、`double=F64`、`std::int64_t=I64`、`std::int32_t=I32`、`bool=Bool`。
- 单元测试见 `tests/core/test_dtype.cpp`。
