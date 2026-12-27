#!/usr/bin/env python3
"""Generate offline PyTorch oracle fixtures for yatle I1 unary/activation ops."""

from __future__ import annotations

import math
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
OUTPUT = ROOT / "tests" / "ops" / "fixtures" / "unary_oracle_v1.txt"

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

    def unary_case(self, name, op_name, op, tensor, via=""):
        view = apply_via(tensor, via)
        result = op(view)
        fields = {
            "name": name,
            "op": op_name,
            "lhs_dtype": DTYPE_NAMES[tensor.dtype],
            "lhs_shape": shape_token(tensor.shape),
            "lhs_values": values_token(tensor),
        }
        if via:
            fields["lhs_via"] = via
        fields.update(
            {
                "result_dtype": DTYPE_NAMES[result.dtype],
                "result_shape": shape_token(result.shape),
                "result_values": values_token(result),
            }
        )
        self.cases.append(fields)

    def pow_tensor_case(
        self, name, base, exponent, base_via="", exponent_via=""
    ):
        base_view = apply_via(base, base_via)
        exponent_view = apply_via(exponent, exponent_via)
        result = torch.pow(base_view, exponent_view)
        fields = {
            "name": name,
            "op": "pow",
            "pow_kind": "tensor",
            "lhs_dtype": DTYPE_NAMES[base.dtype],
            "lhs_shape": shape_token(base.shape),
            "lhs_values": values_token(base),
        }
        if base_via:
            fields["lhs_via"] = base_via
        fields.update(
            {
                "rhs_dtype": DTYPE_NAMES[exponent.dtype],
                "rhs_shape": shape_token(exponent.shape),
                "rhs_values": values_token(exponent),
            }
        )
        if exponent_via:
            fields["rhs_via"] = exponent_via
        fields.update(
            {
                "result_dtype": DTYPE_NAMES[result.dtype],
                "result_shape": shape_token(result.shape),
                "result_values": values_token(result),
            }
        )
        self.cases.append(fields)

    def pow_scalar_case(self, name, base, scalar, scalar_kind):
        result = torch.pow(base, scalar)
        self.cases.append(
            {
                "name": name,
                "op": "pow",
                "pow_kind": "scalar",
                "lhs_dtype": DTYPE_NAMES[base.dtype],
                "lhs_shape": shape_token(base.shape),
                "lhs_values": values_token(base),
                "rhs_scalar_kind": scalar_kind,
                "rhs_scalar_value": (
                    ("1" if scalar else "0")
                    if scalar_kind == "bool"
                    else str(scalar)
                ),
                "result_dtype": DTYPE_NAMES[result.dtype],
                "result_shape": shape_token(result.shape),
                "result_values": values_token(result),
            }
        )

    def render(self) -> str:
        lines = [
            "# backend=torch",
            "# generator=tools/oracle/gen_unary_fixtures.py",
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

    unary_ops = {
        "neg": torch.neg,
        "abs": torch.abs,
        "exp": torch.exp,
        "log": torch.log,
        "sqrt": torch.sqrt,
        "relu": torch.relu,
        "sigmoid": torch.sigmoid,
        "tanh": torch.tanh,
    }
    bool_disallowed = {"neg", "abs", "relu"}

    for op_name, op in unary_ops.items():
        for dtype_name, dtype in DTYPES.items():
            if dtype_name == "Bool" and op_name in bool_disallowed:
                continue
            if dtype_name == "Bool":
                tensor = torch.tensor([True, False], dtype=dtype)
            elif dtype_name in ("I32", "I64"):
                tensor = torch.tensor([3, -2, 0, 1, -5], dtype=dtype)
            else:
                tensor = torch.tensor(
                    [3.5, -2.25, 0.0, 1.0, -0.5], dtype=dtype
                )
            fixtures.unary_case(
                f"op_{op_name}_{dtype_name}_basic", op_name, op, tensor
            )

        # Non-contiguous, 0-D and empty inputs (F32/F64) for every unary op.
        base = torch.tensor(
            [[1.5, -2.0, 0.25], [3.0, -0.5, 4.0]], dtype=torch.float32
        )
        fixtures.unary_case(
            f"op_{op_name}_F32_transpose",
            op_name,
            op,
            base,
            via="transpose:0:1",
        )
        base64 = torch.tensor(
            [[1.5, -2.0, 0.25], [3.0, -0.5, 4.0]], dtype=torch.float64
        )
        fixtures.unary_case(
            f"op_{op_name}_F64_slice",
            op_name,
            op,
            base64,
            via="slice:1:0:3:2",
        )
        scalar = torch.tensor([2.0], dtype=torch.float32).reshape(())
        fixtures.unary_case(f"op_{op_name}_F32_zero_dim", op_name, op, scalar)
        empty = torch.zeros((0, 3), dtype=torch.float64)
        fixtures.unary_case(f"op_{op_name}_F64_empty", op_name, op, empty)

    # Special values for log/sqrt/exp/activations.
    special_f32 = torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            1e38,
            -1e38,
            100.0,
            -100.0,
            -1.0,
            0.0,
        ],
        dtype=torch.float32,
    )
    special_f64 = special_f32.to(torch.float64)
    for op_name in ["exp", "log", "sqrt", "sigmoid", "tanh"]:
        op = unary_ops[op_name]
        fixtures.unary_case(
            f"op_{op_name}_F32_special", op_name, op, special_f32
        )
        fixtures.unary_case(
            f"op_{op_name}_F64_special", op_name, op, special_f64
        )
    fixtures.unary_case(
        "op_relu_F32_special",
        "relu",
        torch.relu,
        special_f32,
    )

    # pow tensor-tensor: dtype matrix (excluding Bool/Bool) and broadcasting.
    for lhs_dtype in DTYPES:
        for rhs_dtype in DTYPES:
            if lhs_dtype == "Bool" and rhs_dtype == "Bool":
                continue
            base = torch.tensor([2, 3, -2], dtype=DTYPES[lhs_dtype])
            exponent = torch.tensor([2, 1, 2], dtype=DTYPES[rhs_dtype])
            fixtures.pow_tensor_case(
                f"op_pow_{lhs_dtype}_{rhs_dtype}_matrix", base, exponent
            )
    base = torch.tensor([[2], [3]], dtype=torch.int32)
    exponent = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    fixtures.pow_tensor_case("op_pow_I32_broadcast", base, exponent)
    base_neg = torch.tensor([2, 3, -2, 1, -1, 0], dtype=torch.int64)
    exponent_neg = torch.tensor([-1, -2, -1, -3, -2, -2], dtype=torch.int64)
    fixtures.pow_tensor_case("op_pow_I64_negative_exponents", base_neg, exponent_neg)
    base_f = torch.tensor(
        [[1.5, 2.0], [0.5, 4.0], [3.0, 0.25]], dtype=torch.float32
    ).transpose(0, 1)
    exponent_f = torch.tensor([[-1.0, 0.5, 2.0]], dtype=torch.float32)
    fixtures.pow_tensor_case("op_pow_F32_broadcast", base_f, exponent_f)
    base_nc = torch.tensor([[1.5, 2.0], [0.5, 4.0], [3.0, 0.25]],
                           dtype=torch.float32)
    exponent_nc = torch.tensor([[2.0, 1.5], [0.5, 2.0], [-1.0, 0.5]],
                               dtype=torch.float32)
    fixtures.pow_tensor_case(
        "op_pow_F32_noncontig_transpose",
        base_nc,
        exponent_nc,
        base_via="transpose:0:1",
        exponent_via="transpose:0:1",
    )
    fixtures.pow_tensor_case(
        "op_pow_F64_empty",
        torch.zeros((0, 2), dtype=torch.float64),
        torch.ones((1, 2), dtype=torch.float64),
    )
    fixtures.pow_tensor_case(
        "op_pow_F32_zero_dim",
        torch.tensor(2.0, dtype=torch.float32),
        torch.tensor(3.0, dtype=torch.float32),
    )

    # pow scalar exponent overloads (valid combinations only).
    scalar_bases = [
        ("Bool", torch.tensor([True, False, True], dtype=torch.bool)),
        ("I32", torch.tensor([2, 3, -2], dtype=torch.int32)),
        ("I64", torch.tensor([2, 3, -2], dtype=torch.int64)),
        ("F32", torch.tensor([2.0, 3.5, -2.0], dtype=torch.float32)),
        ("F64", torch.tensor([2.0, 3.5, -2.0], dtype=torch.float64)),
    ]
    for dtype_name, base_tensor in scalar_bases:
        for scalar_kind, scalar in [
            ("bool", True),
            ("int", 2),
            ("int", 0),
            ("float", 2.0),
            ("float", 0.5),
            ("float", -1.0),
        ]:
            fixtures.pow_scalar_case(
                f"op_pow_{dtype_name}_{scalar_kind}_{str(scalar).replace('.', '_')}",
                base_tensor,
                scalar,
                scalar_kind,
            )
        if dtype_name in ("F32", "F64"):
            fixtures.pow_scalar_case(
                f"op_pow_{dtype_name}_neg_int",
                base_tensor,
                -1,
                "int",
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fixtures.render(), encoding="utf-8")
    print(f"wrote {len(fixtures.cases)} cases to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
