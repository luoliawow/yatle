#!/usr/bin/env python3
"""Generate offline PyTorch oracle fixtures for yatle I1 matmul and reduce ops."""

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
OUTPUT = ROOT / "tests" / "ops" / "fixtures" / "matmul_reduce_oracle_v1.txt"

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


def random_values(dtype_name: str, shape, seed: int):
    count = 1
    for dim in shape:
        count *= dim
    if dtype_name == "Bool":
        rng = random.Random(seed)
        return [rng.choice([0, 1]) for _ in range(count)]
    if dtype_name in ("I64", "I32"):
        rng = random.Random(seed)
        return [rng.randint(-4, 4) for _ in range(count)]
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, generator=generator).tolist()


class Fixtures:
    def __init__(self):
        self.cases = []

    def matmul_case(self, name, lhs, rhs, lhs_via="", rhs_via=""):
        lhs_view = apply_via(lhs, lhs_via)
        rhs_view = apply_via(rhs, rhs_via)
        result = torch.matmul(lhs_view, rhs_view)
        fields = {
            "name": name,
            "op": "matmul",
            "lhs_dtype": DTYPE_NAMES[lhs.dtype],
            "lhs_shape": shape_token(lhs.shape),
            "lhs_values": values_token(lhs),
        }
        if lhs_via:
            fields["lhs_via"] = lhs_via
        fields.update(
            {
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

    def reduce_case(
        self,
        name,
        op_name,
        op,
        tensor,
        mode,
        via="",
        dim=None,
        dims=None,
        keepdim=False,
    ):
        view = apply_via(tensor, via)
        if mode == "all":
            result = op(view)
        elif mode == "dim":
            result = op(view, dim=dim, keepdim=keepdim)
        else:
            result = op(view, dim=tuple(dims), keepdim=keepdim)
        fields = {
            "name": name,
            "op": op_name,
            "input_dtype": DTYPE_NAMES[tensor.dtype],
            "input_shape": shape_token(tensor.shape),
            "input_values": values_token(tensor),
        }
        if via:
            fields["input_via"] = via
        fields["reduce_mode"] = mode
        if mode == "dim":
            fields["dim"] = str(dim)
        if mode == "dims":
            fields["dims"] = shape_token(dims)
        fields["keepdim"] = "1" if keepdim else "0"
        fields.update(
            {
                "result_dtype": DTYPE_NAMES[result.dtype],
                "result_shape": shape_token(result.shape),
                "result_values": values_token(result),
            }
        )
        self.cases.append(fields)

    def render(self) -> str:
        lines = [
            "# backend=torch",
            "# generator=tools/oracle/gen_matmul_reduce_fixtures.py",
            "# torch_version=" + torch.__version__,
        ]
        for case in self.cases:
            lines.append("[case]")
            for key, value in case.items():
                lines.append(f"{key}={value}")
        lines.append("")
        return "\n".join(lines)


def main() -> int:
    torch.manual_seed(20261227)
    fixtures = Fixtures()

    # ---- matmul ----
    for dtype_name in ["F32", "F64", "I32", "I64"]:
        lhs = make_tensor(dtype_name, [2, 3], random_values(dtype_name, [2, 3], 11))
        rhs = make_tensor(dtype_name, [3, 2], random_values(dtype_name, [3, 2], 13))
        fixtures.matmul_case(f"op_matmul_{dtype_name}_2d", lhs, rhs)
        lhs1 = make_tensor(dtype_name, [3], random_values(dtype_name, [3], 15))
        rhs1 = make_tensor(dtype_name, [3], random_values(dtype_name, [3], 17))
        fixtures.matmul_case(f"op_matmul_{dtype_name}_1d_1d", lhs1, rhs1)

    lhs = make_tensor("F32", [2, 3], random_values("F32", [2, 3], 21))
    rhs = make_tensor("F32", [3], random_values("F32", [3], 23))
    fixtures.matmul_case("op_matmul_F32_2d_1d", lhs, rhs)
    fixtures.matmul_case("op_matmul_F32_1d_2d", rhs, lhs.transpose(0, 1))
    fixtures.matmul_case(
        "op_matmul_F32_2d_transpose",
        lhs,
        make_tensor("F32", [3, 2], random_values("F32", [3, 2], 25)),
        lhs_via="transpose:0:1",
        rhs_via="transpose:0:1",
    )
    lhs3 = make_tensor(
        "F32", [2, 1, 2, 3], random_values("F32", [2, 1, 2, 3], 31)
    )
    rhs3 = make_tensor(
        "F32", [1, 4, 3, 2], random_values("F32", [1, 4, 3, 2], 33)
    )
    fixtures.matmul_case("op_matmul_F32_batched_broadcast", lhs3, rhs3)
    lhs_b = make_tensor(
        "F64", [2, 3, 4], random_values("F64", [2, 3, 4], 35)
    )
    rhs_b = make_tensor("F64", [4], random_values("F64", [4], 37))
    fixtures.matmul_case("op_matmul_F64_nd_1d", lhs_b, rhs_b)
    vec3_b = make_tensor("F64", [3], random_values("F64", [3], 39))
    fixtures.matmul_case("op_matmul_F64_1d_nd", vec3_b, lhs_b)
    fixtures.matmul_case(
        "op_matmul_F32_empty_inner",
        make_tensor("F32", [2, 0], []),
        make_tensor("F32", [0, 3], []),
    )
    fixtures.matmul_case(
        "op_matmul_F32_empty_1d_1d",
        make_tensor("F32", [0], []),
        make_tensor("F32", [0], []),
    )
    fixtures.matmul_case(
        "op_matmul_F32_empty_rows",
        make_tensor("F32", [0, 3], []),
        make_tensor("F32", [3, 4], random_values("F32", [3, 4], 41)),
    )
    fixtures.matmul_case(
        "op_matmul_I32_odd_batched",
        make_tensor("I32", [2, 3, 5], random_values("I32", [2, 3, 5], 43)),
        make_tensor("I32", [2, 5, 7], random_values("I32", [2, 5, 7], 45)),
    )
    fixtures.matmul_case(
        "op_matmul_I64_noncontig",
        make_tensor("I64", [3, 3], random_values("I64", [3, 3], 47)),
        make_tensor("I64", [3, 3], random_values("I64", [3, 3], 49)),
        lhs_via="transpose:0:1",
        rhs_via="transpose:0:1",
    )

    # ---- reduce ----
    reduce_ops = {
        "sum": (torch.sum, True, False),
        "mean": (torch.mean, False, False),
        "max": (torch.amax, True, True),
        "min": (torch.amin, True, True),
        "argmax": (torch.argmax, False, False),
    }
    for dtype_name, dtype in DTYPES.items():
        for op_name, (op, all_dtypes, bool_dtype_ok) in reduce_ops.items():
            if op_name == "mean" and dtype_name not in ("F32", "F64"):
                continue
            if op_name == "argmax" and dtype_name == "Bool":
                continue
            if op_name in ("max", "min") and dtype_name == "Bool":
                # amax/amin support bool; keep explicit coverage.
                pass
            base = make_tensor(
                dtype_name, [2, 3], random_values(dtype_name, [2, 3], 61)
            )
            fixtures.reduce_case(
                f"op_{op_name}_{dtype_name}_all", op_name, op, base, "all"
            )
            if op_name != "argmax":
                fixtures.reduce_case(
                    f"op_{op_name}_{dtype_name}_dim0",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=0,
                )
                fixtures.reduce_case(
                    f"op_{op_name}_{dtype_name}_dim1_keep",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=1,
                    keepdim=True,
                )
                fixtures.reduce_case(
                    f"op_{op_name}_{dtype_name}_negdim",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=-1,
                )
                fixtures.reduce_case(
                    f"op_{op_name}_{dtype_name}_multi_dims",
                    op_name,
                    op,
                    base,
                    "dims",
                    dims=[0, 1],
                )
                fixtures.reduce_case(
                    f"op_{op_name}_{dtype_name}_multi_dims_keep",
                    op_name,
                    op,
                    base,
                    "dims",
                    dims=[0, 1],
                    keepdim=True,
                )
            else:
                fixtures.reduce_case(
                    f"op_argmax_{dtype_name}_dim0",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=0,
                )
                fixtures.reduce_case(
                    f"op_argmax_{dtype_name}_dim1_keep",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=1,
                    keepdim=True,
                )
                fixtures.reduce_case(
                    f"op_argmax_{dtype_name}_negdim",
                    op_name,
                    op,
                    base,
                    "dim",
                    dim=-1,
                )

    base_f32 = torch.tensor([[1.0, 3.0, 3.0], [3.0, 3.0, 1.0]], dtype=torch.float32)
    for op_name in ["sum", "mean", "max", "min", "argmax"]:
        op = reduce_ops[op_name][0]
        fixtures.reduce_case(
            "op_" + op_name + "_F32_ties_dim1",
            op_name,
            op,
            base_f32,
            "dim",
            dim=1,
        )
    fixtures.reduce_case(
        "op_argmax_F32_all_ties", "argmax", torch.argmax, base_f32, "all"
    )
    fixtures.reduce_case(
        "op_sum_F32_transpose", "sum", torch.sum, base_f32, "all",
        via="transpose:0:1",
    )
    fixtures.reduce_case(
        "op_mean_F32_transpose_dim0", "mean", torch.mean, base_f32, "dim",
        via="transpose:0:1", dim=0,
    )
    fixtures.reduce_case(
        "op_max_F32_transpose_dim1", "max", torch.amax, base_f32, "dim",
        via="transpose:0:1", dim=1,
    )
    fixtures.reduce_case(
        "op_argmax_F32_transpose_dim0", "argmax", torch.argmax, base_f32,
        "dim", via="transpose:0:1", dim=0,
    )

    # Empty axes.
    for dtype_name in ["F32", "F64", "I32"]:
        empty_20 = make_tensor(dtype_name, [2, 0], [])
        empty_03 = make_tensor(dtype_name, [0, 3], [])
        fixtures.reduce_case(
            f"op_sum_{dtype_name}_empty_all", "sum", torch.sum, empty_20, "all"
        )
        fixtures.reduce_case(
            f"op_sum_{dtype_name}_empty_dim0", "sum", torch.sum, empty_03,
            "dim", dim=0,
        )
        if dtype_name in ("F32", "F64"):
            fixtures.reduce_case(
                f"op_mean_{dtype_name}_empty_all", "mean", torch.mean,
                empty_20, "all",
            )
            fixtures.reduce_case(
                f"op_mean_{dtype_name}_empty_dim0", "mean", torch.mean,
                empty_03, "dim", dim=0,
            )
        fixtures.reduce_case(
            f"op_max_{dtype_name}_empty_shape_dim0", "max", torch.amax,
            empty_20, "dim", dim=0,
        )
        fixtures.reduce_case(
            f"op_min_{dtype_name}_empty_shape_dim0", "min", torch.amin,
            empty_20, "dim", dim=0,
        )
        fixtures.reduce_case(
            f"op_argmax_{dtype_name}_empty_shape_dim0", "argmax",
            torch.argmax, empty_20, "dim", dim=0,
        )

    # 0-D reductions.
    for op_name in ["sum", "mean", "max", "min", "argmax"]:
        op = reduce_ops[op_name][0]
        scalar = make_tensor("F64", [], [3.5])
        fixtures.reduce_case(
            f"op_{op_name}_F64_zero_dim", op_name, op, scalar, "all"
        )
        fixtures.reduce_case(
            f"op_{op_name}_F64_zero_dim_dim0",
            op_name,
            op,
            scalar,
            "dim",
            dim=0,
        )

    # NaN max/min/argmax behavior.
    nan_tensor = torch.tensor([[1.0, float("nan"), 3.0], [2.0, 2.0, 1.0]])
    for op_name in ["max", "min", "argmax"]:
        op = reduce_ops[op_name][0]
        fixtures.reduce_case(
            f"op_{op_name}_F64_nan_all", op_name, op, nan_tensor.to(torch.float64),
            "all",
        )
        fixtures.reduce_case(
            f"op_{op_name}_F64_nan_dim1", op_name, op,
            nan_tensor.to(torch.float64), "dim", dim=1,
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fixtures.render(), encoding="utf-8")
    print(f"wrote {len(fixtures.cases)} cases to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
