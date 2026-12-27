#!/usr/bin/env python3
"""Generate offline PyTorch oracle fixtures for yatle I1 ops (AR-OP-01).

PyTorch is required only in an external oracle venv; CI and C++ tests consume
the committed text fixture without importing torch.
"""

from __future__ import annotations

import math
import random
import struct
import sys
from pathlib import Path

try:
    import torch
except Exception as exc:  # noqa: BLE001
    print(
        "PyTorch is required to generate op fixtures (install torch in an "
        "external venv; CI never installs torch).",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "tests" / "ops" / "fixtures" / "op_oracle_v1.txt"

DTYPES = {
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "Bool": torch.bool,
}
DTYPE_NAMES = {value: key for key, value in DTYPES.items()}


def flatten(value):
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(flatten(item))
        return result
    return [value]


def normalize_token(value, dtype_name: str) -> str:
    if dtype_name == "Bool":
        return "1" if bool(value) else "0"
    if dtype_name in ("I64", "I32"):
        return str(int(value))
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    if dtype_name == "F32":
        number = struct.unpack("<f", struct.pack("<f", number))[0]
        return format(number, ".9g")
    return format(number, ".17g")


def shape_token(shape) -> str:
    return ",".join(str(int(dim)) for dim in shape)


def values_token(tensor) -> str:
    dtype_name = DTYPE_NAMES[tensor.dtype]
    source = tensor.item() if tensor.ndim == 0 else tensor.tolist()
    return ",".join(normalize_token(item, dtype_name) for item in flatten(source))


def make_tensor(dtype_name: str, shape, values):
    dtype = DTYPES[dtype_name]
    tensor = torch.tensor(values, dtype=dtype)
    return tensor.reshape(tuple(shape))


def apply_via(tensor, via):
    if not via:
        return tensor
    parts = [int(part) for part in via.split(":")[1:]]
    name = via.split(":")[0]
    if name == "transpose":
        return tensor.transpose(parts[0], parts[1])
    if name == "permute":
        return tensor.permute(*parts)
    if name == "narrow":
        return tensor.narrow(parts[0], parts[1], parts[2])
    if name == "slice":
        index = [slice(None)] * tensor.ndim
        index[parts[0]] = slice(parts[1], parts[2], parts[3])
        return tensor[tuple(index)]
    if name == "expand":
        return tensor.expand(parts)
    if name == "unsqueeze":
        return tensor.unsqueeze(parts[0])
    raise ValueError(f"unknown via: {via}")


class Fixtures:
    def __init__(self):
        self.cases = []

    def tensor_case(self, name, op_name, op, lhs, rhs, lhs_via="", rhs_via=""):
        lhs_view = apply_via(lhs, lhs_via)
        rhs_view = apply_via(rhs, rhs_via)
        result = op(lhs_view, rhs_view)
        fields = {
            "name": name,
            "op": op_name,
            "lhs_dtype": DTYPE_NAMES[lhs.dtype],
            "lhs_shape": shape_token(lhs.shape),
            "lhs_values": values_token(lhs),
        }
        if lhs_via:
            fields["lhs_via"] = lhs_via
        fields.update(
            {
                "rhs_kind": "tensor",
                "rhs_dtype": DTYPE_NAMES[rhs.dtype],
                "rhs_shape": shape_token(rhs.shape),
                "rhs_values": values_token(rhs),
            }
        )
        if rhs_via:
            fields["rhs_via"] = rhs_via
        fields.update(
            {
                "result_dtype": DTYPE_NAMES[result.dtype],
                "result_shape": shape_token(result.shape),
                "result_values": values_token(result),
            }
        )
        self.cases.append(fields)

    def scalar_case(self, name, op_name, op, tensor, scalar, scalar_kind, left=False):
        result = op(scalar, tensor) if left else op(tensor, scalar)
        fields = {
            "name": name,
            "op": op_name,
            "lhs_dtype": DTYPE_NAMES[tensor.dtype],
            "lhs_shape": shape_token(tensor.shape),
            "lhs_values": values_token(tensor),
            "rhs_kind": "scalar",
            "rhs_scalar_kind": scalar_kind,
            "rhs_scalar_value": (
                ("1" if scalar else "0")
                if scalar_kind == "bool"
                else str(scalar)
            ),
            "scalar_side": "left" if left else "right",
            "result_dtype": DTYPE_NAMES[result.dtype],
            "result_shape": shape_token(result.shape),
            "result_values": values_token(result),
        }
        self.cases.append(fields)

    def render(self) -> str:
        lines = [
            "# backend=torch",
            "# generator=tools/oracle/gen_op_fixtures.py",
            "# torch_version=" + torch.__version__,
        ]
        for case in self.cases:
            lines.append("[case]")
            for key, value in case.items():
                lines.append(f"{key}={value}")
        lines.append("")
        return "\n".join(lines)


def base_values(dtype_name: str, shape, seed: int):
    if dtype_name == "Bool":
        rng = random.Random(seed)
        return [rng.choice([0, 1]) for _ in range(_product(shape))]
    if dtype_name in ("I64", "I32"):
        rng = random.Random(seed)
        limit = 9 if dtype_name == "I32" else 19
        return [rng.randint(-limit, limit) for _ in range(_product(shape))]
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(_product(shape), generator=generator).tolist()


def _product(shape) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def main() -> int:
    torch.manual_seed(20261227)
    fixtures = Fixtures()
    ops = {
        "add": torch.add,
        "sub": torch.sub,
        "mul": torch.mul,
        "div": torch.div,
    }

    # Dtype-pair matrix for all four binary ops (Bool subtraction excluded).
    for op_name, op in ops.items():
        for lhs_dtype in DTYPES:
            for rhs_dtype in DTYPES:
                if op_name == "sub" and (
                    lhs_dtype == "Bool" or rhs_dtype == "Bool"
                ):
                    continue
                lhs = make_tensor(
                    lhs_dtype, [2, 2], base_values(lhs_dtype, [2, 2], 11)
                )
                rhs = make_tensor(
                    rhs_dtype, [2, 2], base_values(rhs_dtype, [2, 2], 17)
                )
                fixtures.tensor_case(
                    f"op_{op_name}_{lhs_dtype}_{rhs_dtype}_matrix",
                    op_name,
                    op,
                    lhs,
                    rhs,
                )

    # Broadcast, non-contiguous, 0-D, empty, and random-shape cases.
    rng = random.Random(20261227)
    for index in range(12):
        op_name = ["add", "sub", "mul", "div"][index % 4]
        op = ops[op_name]
        dtype_name = ["F32", "F64", "I32", "I64"][index % 4]
        lhs_shape = [rng.randint(1, 4) for _ in range(rng.randint(1, 3))]
        rhs_shape = []
        for dim in lhs_shape:
            rhs_shape.append(1 if rng.random() < 0.35 else dim)
        rhs_shape = lhs_shape.copy()
        extras = rng.randint(0, 2)
        lhs_shape = [rng.randint(1, 3) for _ in range(extras)] + lhs_shape
        for position, dim in enumerate(rhs_shape):
            if rng.random() < 0.35:
                rhs_shape[position] = 1
        lhs = make_tensor(
            dtype_name, lhs_shape, base_values(dtype_name, lhs_shape, 100 + index)
        )
        rhs = make_tensor(
            dtype_name, rhs_shape, base_values(dtype_name, rhs_shape, 200 + index)
        )
        fixtures.tensor_case(
            f"op_{op_name}_{dtype_name}_broadcast_{index}",
            op_name,
            op,
            lhs,
            rhs,
        )

    for op_name in ["add", "sub", "mul", "div"]:
        op = ops[op_name]
        lhs = make_tensor("F32", [2, 3], base_values("F32", [2, 3], 31))
        rhs = make_tensor("F32", [2, 3], base_values("F32", [2, 3], 37))
        fixtures.tensor_case(
            f"op_{op_name}_F32_transpose",
            op_name,
            op,
            lhs,
            rhs,
            lhs_via="transpose:0:1",
            rhs_via="transpose:0:1",
        )
        lhs2 = make_tensor("I64", [4, 4], base_values("I64", [4, 4], 41))
        rhs2 = make_tensor("I32", [4, 2], base_values("I32", [4, 2], 43))
        fixtures.tensor_case(
            f"op_{op_name}_I64_I32_slice_transpose",
            op_name,
            op,
            lhs2,
            rhs2,
            lhs_via="slice:0:0:4:2",
            rhs_via="transpose:0:1",
        )
        scalar_lhs = make_tensor("F32", [], [2.5])
        scalar_rhs = make_tensor("F64", [], [4.0])
        fixtures.tensor_case(
            f"op_{op_name}_F32_F64_zero_dim",
            op_name,
            op,
            scalar_lhs,
            scalar_rhs,
        )
        empty_lhs = torch.zeros((0, 3), dtype=torch.float32)
        empty_rhs = torch.ones((1, 3), dtype=torch.float64)
        fixtures.tensor_case(
            f"op_{op_name}_empty_broadcast",
            op_name,
            op,
            empty_lhs,
            empty_rhs,
        )
        scalar_lhs_1d = make_tensor("F32", [], [2.5])
        rhs_1d = make_tensor("F32", [3], [1.0, -2.0, 4.0])
        fixtures.tensor_case(
            f"op_{op_name}_zero_dim_broadcast",
            op_name,
            op,
            scalar_lhs_1d,
            rhs_1d,
        )

    # Extended layout, rank, mixed-dtype broadcast, and special-value cases.
    for op_name in ["add", "sub", "mul", "div"]:
        op = ops[op_name]
        base_narrow = make_tensor("F32", [4, 4], base_values("F32", [4, 4], 51))
        rhs_narrow = make_tensor("F32", [2, 4], base_values("F32", [2, 4], 53))
        fixtures.tensor_case(
            f"op_{op_name}_F32_narrow",
            op_name,
            op,
            base_narrow,
            rhs_narrow,
            lhs_via="narrow:0:1:2",
        )
        base_expand = make_tensor("F32", [2, 1], [1.5, -2.0])
        rhs_expand = make_tensor("F32", [3], [2.0, 0.5, -1.0])
        fixtures.tensor_case(
            f"op_{op_name}_F32_expand_const",
            op_name,
            op,
            base_expand,
            rhs_expand,
            lhs_via="expand:2:3",
        )
        base_permute = make_tensor(
            "F32", [2, 3, 4], base_values("F32", [2, 3, 4], 55)
        )
        rhs_permute = make_tensor("F32", [2, 3], base_values("F32", [2, 3], 57))
        fixtures.tensor_case(
            f"op_{op_name}_F32_permute",
            op_name,
            op,
            base_permute,
            rhs_permute,
            lhs_via="permute:2:0:1",
        )
        base_unsqueeze = make_tensor("F32", [2, 3], base_values("F32", [2, 3], 59))
        rhs_unsqueeze = make_tensor("F32", [3], [1.0, -1.0, 2.0])
        fixtures.tensor_case(
            f"op_{op_name}_F32_unsqueeze",
            op_name,
            op,
            base_unsqueeze,
            rhs_unsqueeze,
            lhs_via="unsqueeze:1",
        )
        lhs_rank = make_tensor("F32", [3], [1.0, 2.0, 3.0])
        rhs_rank = make_tensor(
            "F32", [2, 3], [10.0, 20.0, 30.0, -1.0, -2.0, -3.0]
        )
        fixtures.tensor_case(
            f"op_{op_name}_F32_rhs_higher_rank",
            op_name,
            op,
            lhs_rank,
            rhs_rank,
        )
        lhs_mixed = make_tensor("F32", [2, 3], base_values("F32", [2, 3], 61))
        rhs_mixed = make_tensor("F64", [2], [1.5, -2.5])
        fixtures.tensor_case(
            f"op_{op_name}_F32_F64_noncontig_mixed_broadcast",
            op_name,
            op,
            lhs_mixed,
            rhs_mixed,
            lhs_via="transpose:0:1",
        )

        special_lhs = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), 0.0],
            dtype=torch.float32,
        )
        special_rhs = torch.tensor([1.0, 1.0, 1.0, float("inf")], dtype=torch.float32)
        fixtures.tensor_case(
            f"op_{op_name}_F32_special_values",
            op_name,
            op,
            special_lhs,
            special_rhs,
        )

    for dtype_name in ["I32", "I64"]:
        lhs_zero = make_tensor(dtype_name, [4], [1, 0, -1, 5])
        rhs_zero = make_tensor(dtype_name, [4], [0, 0, 0, 0])
        fixtures.tensor_case(
            f"op_div_{dtype_name}_true_division_by_zero",
            "div",
            torch.div,
            lhs_zero,
            rhs_zero,
        )

    # Scalar division by zero and NaN/Inf scalar behavior.
    scalar_zero_tensor = torch.tensor(
        [0.0, 1.0, -1.0, float("nan"), float("inf")], dtype=torch.float32
    )
    fixtures.scalar_case(
        "op_div_F32_float_0_right_special",
        "div",
        torch.div,
        scalar_zero_tensor,
        0.0,
        "float",
    )
    fixtures.scalar_case(
        "op_div_F32_float_0_left_special",
        "div",
        torch.div,
        scalar_zero_tensor,
        0.0,
        "float",
        left=True,
    )
    fixtures.scalar_case(
        "op_add_F32_nan_right_special",
        "add",
        torch.add,
        scalar_zero_tensor,
        float("nan"),
        "float",
    )

    # Scalar overloads (wrapped-scalar promotion rules).
    scalar_tensors = [
        ("Bool", make_tensor("Bool", [2, 2], base_values("Bool", [2, 2], 5))),
        ("I32", make_tensor("I32", [2, 2], base_values("I32", [2, 2], 6))),
        ("I64", make_tensor("I64", [2, 2], base_values("I64", [2, 2], 7))),
        ("F32", make_tensor("F32", [2, 2], base_values("F32", [2, 2], 8))),
        ("F64", make_tensor("F64", [2, 2], base_values("F64", [2, 2], 9))),
    ]
    for op_name, op in ops.items():
        for dtype_name, tensor in scalar_tensors:
            for scalar_kind, scalar in [("bool", True), ("int", 3), ("float", 1.5)]:
                if op_name == "sub" and (
                    dtype_name == "Bool" or scalar_kind == "bool"
                ):
                    continue
                fixtures.scalar_case(
                    f"op_{op_name}_{dtype_name}_{scalar_kind}_right",
                    op_name,
                    op,
                    tensor,
                    scalar,
                    scalar_kind,
                )
                fixtures.scalar_case(
                    f"op_{op_name}_{dtype_name}_{scalar_kind}_left",
                    op_name,
                    op,
                    tensor,
                    scalar,
                    scalar_kind,
                    left=True,
                )

    # Overflow/wrapping scalar boundary for integral tensors.
    int32_tensor = make_tensor("I32", [2, 2], [1, 2, 3, 4])
    fixtures.scalar_case(
        "op_add_I32_large_int_right",
        "add",
        torch.add,
        int32_tensor,
        1 << 40,
        "int",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fixtures.render(), encoding="utf-8")
    print(f"wrote {len(fixtures.cases)} cases to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
