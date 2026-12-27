#!/usr/bin/env python3
"""Generate offline oracle fixtures for the yatle I1 Tensor module.

The canonical backend is PyTorch (CPU). CI and C++ tests never import torch;
they only read the committed fixture file. When torch is not installed, the
script can optionally emit the same fixture text with a small pure-Python
reference implementation (--allow-reference-fallback). That fallback is for
environments that cannot install torch; rerun with PyTorch before changing
expected values in the committed fixture.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "tests" / "tensor" / "fixtures" / "tensor_oracle_v1.txt"
FLOAT_RTOL = 1e-6

try:  # pragma: no cover - depends on local oracle environment
    import torch as _torch  # type: ignore

    HAS_TORCH = True
except Exception:  # noqa: BLE001
    _torch = None
    HAS_TORCH = False


def round_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def normalize_value(value, dtype: str):
    if dtype == "Bool":
        return bool(value)
    if dtype in ("I64", "I32"):
        return int(value)
    if dtype == "F32":
        return round_f32(float(value))
    if dtype == "F64":
        return float(value)
    raise ValueError(f"unknown dtype {dtype}")


def convert_value(value, src_dtype: str, dst_dtype: str):
    if dst_dtype == "Bool":
        if src_dtype == "Bool":
            return bool(value)
        return bool(value) if isinstance(value, bool) else (value != 0)
    if src_dtype == "Bool":
        numeric = 1 if value else 0
    else:
        numeric = value
    if dst_dtype in ("I64", "I32"):
        if isinstance(numeric, bool):
            numeric = 1 if numeric else 0
        if isinstance(numeric, float):
            if math.isnan(numeric):
                return 0
            lo, hi = ((-(1 << 63), (1 << 63) - 1) if dst_dtype == "I64"
                      else (-(1 << 31), (1 << 31) - 1))
            if numeric <= lo:
                return lo
            if numeric >= hi:
                return hi
            return int(math.trunc(numeric))
        width = 64 if dst_dtype == "I64" else 32
        mod = 1 << width
        result = int(numeric) % mod
        if result >= (1 << (width - 1)):
            result -= mod
        return result
    if dst_dtype in ("F32", "F64"):
        result = float(numeric)
        return round_f32(result) if dst_dtype == "F32" else result
    raise ValueError(f"unknown dtype {dst_dtype}")


class RefTensor:
    """Small pure-Python reference tensor for fixture fallback generation."""

    def __init__(self, dtype, shape, storage, strides=None, offset=0):
        self.dtype = dtype
        self.shape = [int(d) for d in shape]
        self.storage = storage
        if strides is None:
            self.stride = contiguous_strides(self.shape)
            self.offset = 0
        else:
            self.stride = [int(s) for s in strides]
            self.offset = int(offset)

    @property
    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def is_contiguous(self):
        if self.numel == 0:
            return True
        expected = 1
        for i in range(len(self.shape) - 1, -1, -1):
            if self.shape[i] == 1:
                continue
            if self.stride[i] != expected:
                return False
            expected *= self.shape[i]
        return True

    def is_dense(self):
        if self.numel == 0:
            return True
        dims = sorted((self.stride[i], self.shape[i])
                      for i in range(len(self.shape)) if self.shape[i] > 1)
        expected = 1
        for stride, size in dims:
            if stride != expected:
                return False
            expected *= size
        return expected == self.numel

    def offsets_logical(self):
        if self.numel == 0:
            return []
        if len(self.shape) == 0:
            return [self.offset]
        result = []
        index = [0] * len(self.shape)
        off = self.offset
        while True:
            result.append(off)
            d = len(self.shape) - 1
            while d >= 0:
                index[d] += 1
                off += self.stride[d]
                if index[d] < self.shape[d]:
                    break
                off -= index[d] * self.stride[d]
                index[d] = 0
                d -= 1
            if d < 0:
                break
        return result

    def flatten_values(self):
        return [normalize_value(self.storage[o], self.dtype)
                for o in self.offsets_logical()]

    def view(self, shape):
        resolved = resolve_shape(shape, self.numel)
        if self.numel == 0:
            strides = (self.stride if resolved == self.shape
                       else contiguous_strides(resolved))
        elif resolved == self.shape:
            strides = list(self.stride)
        elif len(self.shape) == 0:
            strides = [1] * len(resolved)
        elif self.is_contiguous():
            strides = contiguous_strides(resolved)
        else:
            strides = compute_view_strides(self.shape, self.stride, resolved)
            if strides is None:
                raise RuntimeError("view incompatible")
        return RefTensor(self.dtype, resolved, self.storage, strides,
                         self.offset)

    def reshape(self, shape):
        resolved = resolve_shape(shape, self.numel)
        try:
            return self.view(resolved)
        except RuntimeError:
            contiguous = self.contiguous()
            return RefTensor(self.dtype, resolved, contiguous.storage,
                             contiguous_strides(resolved), 0)

    def transpose(self, dim0, dim1):
        ndim = len(self.shape)
        if ndim == 0:
            raise IndexError("dim")
        dim0 = dim0 + ndim if dim0 < 0 else dim0
        dim1 = dim1 + ndim if dim1 < 0 else dim1
        if not (0 <= dim0 < ndim and 0 <= dim1 < ndim):
            raise IndexError("dim")
        shape = list(self.shape)
        stride = list(self.stride)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        stride[dim0], stride[dim1] = stride[dim1], stride[dim0]
        return RefTensor(self.dtype, shape, self.storage, stride, self.offset)

    def permute(self, dims):
        if len(dims) != len(self.shape):
            raise ValueError("permute rank")
        ndim = len(self.shape)
        norm = []
        for d in dims:
            d = d + ndim if d < 0 else d
            if not (0 <= d < ndim) or d in norm:
                raise IndexError("permute dim")
            norm.append(d)
        return RefTensor(self.dtype, [self.shape[d] for d in norm],
                         self.storage, [self.stride[d] for d in norm],
                         self.offset)

    def squeeze(self, dim=None):
        if dim is None:
            keep = [i for i, s in enumerate(self.shape) if s != 1]
        else:
            ndim = len(self.shape)
            if ndim == 0:
                raise IndexError("dim")
            d = dim + ndim if dim < 0 else dim
            if not (0 <= d < ndim):
                raise IndexError("dim")
            if self.shape[d] != 1:
                return RefTensor(self.dtype, self.shape, self.storage,
                                 self.stride, self.offset)
            keep = [i for i in range(ndim) if i != d]
        return RefTensor(self.dtype, [self.shape[i] for i in keep],
                         self.storage, [self.stride[i] for i in keep],
                         self.offset)

    def unsqueeze(self, dim):
        rank = len(self.shape)
        d = dim + rank + 1 if dim < 0 else dim
        if not (0 <= d <= rank):
            raise IndexError("dim")
        shape = list(self.shape)
        stride = list(self.stride)
        inserted = 1 if d == rank else self.shape[d] * self.stride[d]
        shape.insert(d, 1)
        stride.insert(d, inserted)
        return RefTensor(self.dtype, shape, self.storage, stride, self.offset)

    def expand(self, shape):
        old_rank = len(self.shape)
        if len(shape) < old_rank:
            raise ValueError("expand rank")
        new_shape = []
        new_stride = []
        for i, target in enumerate(shape):
            if i >= len(shape) - old_rank:
                j = i - (len(shape) - old_rank)
                old_size = self.shape[j]
                if target == -1:
                    target = old_size
                if target < 0:
                    raise ValueError("expand size")
                if target == old_size:
                    new_shape.append(old_size)
                    new_stride.append(self.stride[j])
                elif old_size == 1:
                    new_shape.append(target)
                    new_stride.append(0)
                else:
                    raise ValueError("expand incompatible")
            else:
                if target < 0:
                    raise ValueError("expand leading")
                new_shape.append(target)
                new_stride.append(0)
        return RefTensor(self.dtype, new_shape, self.storage, new_stride,
                         self.offset)

    def narrow(self, dim, start, length):
        ndim = len(self.shape)
        if ndim == 0:
            raise IndexError("dim")
        d = dim + ndim if dim < 0 else dim
        if not (0 <= d < ndim):
            raise IndexError("dim")
        if length < 0:
            raise ValueError("length")
        size = self.shape[d]
        if start < 0:
            if start < -size:
                raise IndexError("start")
            start += size
        if start < 0 or start > size or length > size - start:
            raise IndexError("narrow range")
        shape = list(self.shape)
        shape[d] = length
        return RefTensor(self.dtype, shape, self.storage, self.stride,
                         self.offset + start * self.stride[d])

    def slice(self, dim, start, stop, step=1):
        if step <= 0:
            raise ValueError("slice step")
        ndim = len(self.shape)
        if ndim == 0:
            raise IndexError("dim")
        d = dim + ndim if dim < 0 else dim
        if not (0 <= d < ndim):
            raise IndexError("dim")

        def norm_bound(value):
            if value < 0:
                if value < -self.shape[d]:
                    return 0
                value += self.shape[d]
            return max(0, min(value, self.shape[d]))

        begin = norm_bound(start)
        end = norm_bound(stop)
        count = 0 if end <= begin else (end - begin - 1) // step + 1
        shape = list(self.shape)
        shape[d] = count
        stride = list(self.stride)
        stride[d] *= step
        return RefTensor(self.dtype, shape, self.storage, stride,
                         self.offset + begin * self.stride[d])

    def _layout_copy(self, target_dtype, preserve_dense):
        values = [convert_value(v, self.dtype, target_dtype)
                  for v in self.flatten_values()]
        if preserve_dense and (self.numel == 0 or self.is_dense()):
            strides = list(self.stride)
            storage = [normalize_value(0, target_dtype)] * self.numel
            target_offsets = []
            if self.numel == 0:
                target_offsets = []
            elif len(self.shape) == 0:
                target_offsets = [0]
            else:
                index = [0] * len(self.shape)
                off = 0
                while True:
                    target_offsets.append(off)
                    d = len(self.shape) - 1
                    while d >= 0:
                        index[d] += 1
                        off += strides[d]
                        if index[d] < self.shape[d]:
                            break
                        off -= index[d] * strides[d]
                        index[d] = 0
                        d -= 1
                    if d < 0:
                        break
            for off, value in zip(target_offsets, values):
                storage[off] = normalize_value(value, target_dtype)
            return RefTensor(target_dtype, self.shape, storage, strides, 0)
        strides = contiguous_strides(self.shape)
        storage = [normalize_value(v, target_dtype) for v in values]
        return RefTensor(target_dtype, self.shape, storage, strides, 0)

    def contiguous(self):
        if self.is_contiguous():
            return self
        return self._layout_copy(self.dtype, preserve_dense=False)

    def clone(self):
        return self._layout_copy(self.dtype, preserve_dense=True)

    def to(self, target_dtype):
        if target_dtype == self.dtype:
            return self
        return self._layout_copy(target_dtype, preserve_dense=True)

    def copy_(self, other):
        dest_rank = len(self.shape)
        src_rank = len(other.shape)
        if src_rank > dest_rank:
            raise ValueError("copy rank")
        for d in range(dest_rank):
            sd = d - (dest_rank - src_rank)
            if sd < 0:
                continue
            if other.shape[sd] != self.shape[d] and other.shape[sd] != 1:
                raise ValueError("copy broadcast")
        if self.numel == 0:
            return self
        if self.storage is other.storage:
            other = RefTensor(other.dtype, other.shape, other.flatten_values())
        dest_offsets = self.offsets_logical()
        if len(dest_offsets) != self.numel:
            raise AssertionError("internal offset count")
        # Iterate destination multi-index for source broadcast mapping.
        aligned = dest_rank - src_rank
        index = [0] * dest_rank
        flat_index = 0
        while True:
            src_off = other.offset
            for d in range(aligned, dest_rank):
                sd = d - aligned
                if other.shape[sd] != 1:
                    src_off += index[d] * other.stride[sd]
            value = convert_value(other.storage[src_off], other.dtype,
                                  self.dtype)
            self.storage[dest_offsets[flat_index]] = normalize_value(
                value, self.dtype)
            flat_index += 1
            if flat_index >= self.numel:
                break
            d = dest_rank - 1
            while d >= 0:
                index[d] += 1
                if index[d] < self.shape[d]:
                    break
                index[d] = 0
                d -= 1
            if d < 0:
                break
        return self

    def copy_dest_offsets(self):
        return self.offsets_logical()

    def item(self):
        if self.numel != 1:
            raise ValueError("item requires exactly one element")
        return normalize_value(self.storage[self.offset], self.dtype)

    def fill_(self, value, value_type):
        converted = convert_value(value, value_type, self.dtype)
        normalized = normalize_value(converted, self.dtype)
        for off in self.offsets_logical():
            self.storage[off] = normalized
        return self


def contiguous_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= max(shape[i], 1)
    return strides


def resolve_shape(requested, numel):
    if any(d < -1 for d in requested):
        raise ValueError("invalid shape")
    if sum(1 for d in requested if d == -1) > 1:
        raise ValueError("multiple -1")
    has_zero = any(d == 0 for d in requested)
    known = 1
    for d in requested:
        if d > 0:
            known *= d
    if -1 not in requested:
        total = 0 if has_zero else known
        if total != numel:
            raise ValueError("shape mismatch")
        return list(requested)
    if has_zero:
        raise ValueError("ambiguous -1 with zero")
    if numel % known != 0:
        raise ValueError("shape mismatch")
    result = list(requested)
    result[result.index(-1)] = numel // known
    return result


def compute_view_strides(old_shape, old_stride, new_shape):
    if sum(1 for d in new_shape if d == 1) == len(new_shape) and sum(
            old_shape) == 0:
        pass
    new_stride = [0] * len(new_shape)
    view_d = len(new_shape) - 1
    chunk_base = old_stride[-1]
    tensor_numel = 1
    view_numel = 1
    for tensor_d in range(len(old_shape) - 1, -1, -1):
        tensor_numel *= old_shape[tensor_d]
        chunk_end = tensor_d == 0
        if not chunk_end:
            if old_shape[tensor_d - 1] != 1 and \
                    old_stride[tensor_d - 1] != tensor_numel * chunk_base:
                chunk_end = True
        if chunk_end:
            while view_d >= 0 and (view_numel < tensor_numel or
                                   new_shape[view_d] == 1):
                new_stride[view_d] = view_numel * chunk_base
                view_numel *= new_shape[view_d]
                view_d -= 1
            if view_numel != tensor_numel:
                return None
            if tensor_d > 0:
                chunk_base = old_stride[tensor_d - 1]
                tensor_numel = 1
                view_numel = 1
    if view_d != -1:
        return None
    return new_stride


class TorchTensor:
    DTYPE_TO_TORCH = {
        "F32": _torch.float32 if HAS_TORCH else None,
        "F64": _torch.float64 if HAS_TORCH else None,
        "I64": _torch.int64 if HAS_TORCH else None,
        "I32": _torch.int32 if HAS_TORCH else None,
        "Bool": _torch.bool if HAS_TORCH else None,
    }

    def __init__(self, tensor, dtype_name):
        self.t = tensor
        self.dtype = dtype_name

    @classmethod
    def from_values(cls, dtype, shape, values):
        normalized = [normalize_value(v, dtype) for v in values]
        t = _torch.tensor(normalized, dtype=cls.DTYPE_TO_TORCH[dtype])
        t = t.reshape(tuple(shape)) if len(shape) > 0 else t.reshape(())
        return cls(t, dtype)

    @property
    def shape(self):
        return list(self.t.shape)

    @property
    def stride(self):
        return list(self.t.stride())

    @property
    def offset(self):
        return int(self.t.storage_offset())

    @property
    def numel(self):
        return int(self.t.numel())

    def flatten_values(self):
        return [x.item() for x in self.t.reshape(-1)]

    def view(self, shape):
        return TorchTensor(self.t.view(tuple(shape)), self.dtype)

    def reshape(self, shape):
        return TorchTensor(self.t.reshape(tuple(shape)), self.dtype)

    def transpose(self, dim0, dim1):
        return TorchTensor(self.t.transpose(dim0, dim1), self.dtype)

    def permute(self, dims):
        result = self.t if len(dims) == 0 else self.t.permute(*dims)
        return TorchTensor(result, self.dtype)

    def squeeze(self, dim=None):
        result = self.t.squeeze() if dim is None else self.t.squeeze(dim)
        return TorchTensor(result, self.dtype)

    def unsqueeze(self, dim):
        return TorchTensor(self.t.unsqueeze(dim), self.dtype)

    def expand(self, shape):
        return TorchTensor(self.t.expand(tuple(shape)), self.dtype)

    def narrow(self, dim, start, length):
        return TorchTensor(self.t.narrow(dim, start, length), self.dtype)

    def slice(self, dim, start, stop, step=1):
        pieces = [slice(None)] * len(self.shape)
        pieces[dim] = slice(start, stop, step)
        return TorchTensor(self.t[tuple(pieces)], self.dtype)

    def contiguous(self):
        return TorchTensor(self.t.contiguous(), self.dtype)

    def item(self):
        return self.t.item()

    def clone(self):
        return TorchTensor(self.t.clone(), self.dtype)

    def to(self, target_dtype):
        result = self.t.to(dtype=self.DTYPE_TO_TORCH[target_dtype])
        return TorchTensor(result, target_dtype)

    def copy_(self, other):
        self.t.copy_(other.t)
        return self

    def fill_(self, value, value_type):
        src = _torch.tensor(value, dtype=self.DTYPE_TO_TORCH[value_type])
        converted = src.to(self.DTYPE_TO_TORCH[self.dtype]).item()
        self.t.fill_(converted)
        return self


def make_tensor(dtype, shape, values, backend):
    if backend == "torch":
        return TorchTensor.from_values(dtype, shape, values)
    return RefTensor(dtype, shape,
                     [normalize_value(v, dtype) for v in values])


def apply_via(tensor, via):
    if not via:
        return tensor
    parts = via.split(":")
    name = parts[0]
    nums = [int(p) for p in parts[1:]]
    if name == "transpose":
        return tensor.transpose(nums[0], nums[1])
    if name == "permute":
        return tensor.permute(nums)
    if name == "narrow":
        return tensor.narrow(nums[0], nums[1], nums[2])
    if name == "slice":
        return tensor.slice(nums[0], nums[1], nums[2], nums[3])
    if name == "unsqueeze":
        return tensor.unsqueeze(nums[0])
    if name == "expand":
        return tensor.expand(nums)
    if name == "squeeze":
        return tensor.squeeze()
    raise ValueError(f"unknown via {via}")


def parse_shape(text):
    if not text:
        return []
    return [int(p) for p in text.split(",")]


def parse_values(text, dtype):
    if not text:
        return []
    parts = text.split(",")
    result = []
    for part in parts:
        if dtype == "Bool":
            result.append(part in ("true", "True", "1"))
        elif dtype in ("I64", "I32"):
            result.append(int(part))
        else:
            result.append(float(part))
    return result


def format_values(values, dtype):
    pieces = []
    for value in values:
        if dtype == "Bool":
            pieces.append("true" if value else "false")
        elif dtype in ("I64", "I32"):
            pieces.append(str(int(value)))
        else:
            pieces.append(repr(float(value)))
    return ",".join(pieces)


def parse_scalar(text):
    kind, literal = text.split(":", 1)
    if kind == "bool":
        return (literal == "true"), kind
    if kind == "int":
        return int(literal), kind
    return float(literal), kind


def tensor_meta_fields(tensor):
    return {
        "expected_dtype": tensor.dtype,
        "expected_shape": ",".join(str(d) for d in tensor.shape),
        "expected_stride": ",".join(str(d) for d in tensor.stride),
        "expected_offset": str(tensor.offset),
    }


def tensor_to_fields(tensor):
    fields = tensor_meta_fields(tensor)
    fields["expected_values"] = format_values(tensor.flatten_values(),
                                              tensor.dtype)
    return fields


def build_input(case, prefix="input_"):
    dtype = case[f"{prefix}dtype"]
    shape = parse_shape(case[f"{prefix}shape"])
    values = parse_values(case[f"{prefix}values"], dtype)
    tensor = make_tensor(dtype, shape, values, case["_backend"])
    return apply_via(tensor, case.get(f"{prefix}via", ""))


def run_case(case, backend):
    case["_backend"] = backend
    op = case["op"]
    if op == "factory_zeros":
        shape = parse_shape(case["shape"])
        numel = 1
        for d in shape:
            numel *= d
        tensor = make_tensor(case["dtype"], shape, [0] * numel, backend)
    elif op == "factory_ones":
        shape = parse_shape(case["shape"])
        numel = 1
        for d in shape:
            numel *= d
        tensor = make_tensor(case["dtype"], shape, [1] * numel, backend)
    elif op == "factory_full":
        shape = parse_shape(case["shape"])
        scalar, kind = parse_scalar(case["scalar"])
        if backend == "torch":
            src_torch_dtype = {
                "bool": _torch.bool,
                "int": _torch.int64,
                "float": _torch.float64,
            }[kind]
            converted = _torch.tensor(scalar, dtype=src_torch_dtype).to(
                TorchTensor.DTYPE_TO_TORCH[case["dtype"]]).item()
            numel = 1
            for d in shape:
                numel *= d
            tensor = TorchTensor(
                _torch.full(tuple(shape), converted,
                            dtype=TorchTensor.DTYPE_TO_TORCH[case["dtype"]]),
                case["dtype"])
        else:
            src_type = {"bool": "Bool", "int": "I64",
                        "float": "F64"}[kind]
            converted = convert_value(scalar, src_type, case["dtype"])
            numel = 1
            for d in shape:
                numel *= d
            tensor = make_tensor(case["dtype"], shape,
                                 [converted] * numel, backend)
    elif op == "factory_eye":
        n = int(case["n"])
        m = int(case["m"])
        dtype = case["dtype"]
        if backend == "torch":
            tensor = TorchTensor(
                _torch.eye(n, m, dtype=TorchTensor.DTYPE_TO_TORCH[dtype]),
                dtype)
        else:
            values = [1 if i == j else 0
                      for i in range(n) for j in range(m)]
            tensor = make_tensor(dtype, [n, m], values, backend)
    elif op == "factory_empty":
        shape = parse_shape(case["shape"])
        dtype = case["dtype"]
        if backend == "torch":
            tensor = TorchTensor(
                _torch.empty(tuple(shape),
                             dtype=TorchTensor.DTYPE_TO_TORCH[dtype]),
                dtype)
        else:
            numel = 1
            for d in shape:
                numel *= d
            tensor = make_tensor(dtype, shape, [0] * numel, backend)
    elif op in ("factory_rand", "factory_randn"):
        shape = parse_shape(case["shape"])
        dtype = case["dtype"]
        if backend == "torch":
            fn = _torch.rand if op == "factory_rand" else _torch.randn
            tensor = TorchTensor(
                fn(tuple(shape), dtype=TorchTensor.DTYPE_TO_TORCH[dtype]),
                dtype)
        else:
            numel = 1
            for d in shape:
                numel *= d
            tensor = make_tensor(dtype, shape, [0.0] * numel, backend)
    elif op == "factory_arange":
        dtype = case["dtype"]
        kind = case["arange_kind"]
        if kind == "int":
            start, end, step = int(case["start"]), int(case["end"]), int(
                case["step"])
        else:
            start, end, step = float(case["start"]), float(case["end"]), float(
                case["step"])
        if backend == "torch":
            tensor = TorchTensor(
                _torch.arange(start, end, step,
                              dtype=TorchTensor.DTYPE_TO_TORCH[dtype]),
                dtype)
        else:
            values = []
            count = 0
            if step > 0 and start < end:
                if kind == "int":
                    diff = end - start
                    count = (diff - 1) // step + 1
                else:
                    count = math.ceil((end - start) / step)
            elif step < 0 and start > end:
                if kind == "int":
                    diff = start - end
                    count = (diff - 1) // (-step) + 1
                else:
                    count = math.ceil((start - end) / (-step))
            for i in range(count):
                value = start + i * step
                values.append(convert_value(value,
                                             "I64" if kind == "int" else "F64",
                                             dtype))
            tensor = make_tensor(dtype, [count], values, backend)
    elif op == "convert":
        tensor = build_input(case).to(case["target_dtype"])
    elif op == "from_vector":
        tensor = build_input(case)
        target_dtype = case.get("target_dtype")
        if target_dtype:
            tensor = tensor.to(target_dtype)
    elif op == "from_blob":
        tensor = build_input(case)
    elif op == "item":
        tensor = build_input(case).item()
    elif op == "view":
        tensor = build_input(case).view(parse_shape(case["args"]))
    elif op == "reshape":
        tensor = build_input(case).reshape(parse_shape(case["args"]))
    elif op == "transpose":
        args = parse_shape(case["args"])
        tensor = build_input(case).transpose(args[0], args[1])
    elif op == "permute":
        tensor = build_input(case).permute(parse_shape(case["args"]))
    elif op == "squeeze":
        tensor = build_input(case).squeeze()
    elif op == "squeeze_dim":
        tensor = build_input(case).squeeze(int(case["args"]))
    elif op == "unsqueeze":
        tensor = build_input(case).unsqueeze(int(case["args"]))
    elif op == "expand":
        tensor = build_input(case).expand(parse_shape(case["args"]))
    elif op == "narrow":
        args = parse_shape(case["args"])
        tensor = build_input(case).narrow(args[0], args[1], args[2])
    elif op == "slice":
        args = parse_shape(case["args"])
        tensor = build_input(case).slice(args[0], args[1], args[2], args[3])
    elif op == "contiguous":
        tensor = build_input(case).contiguous()
    elif op == "clone":
        tensor = build_input(case).clone()
    elif op == "copy_":
        dest = build_input(case)
        src = build_input(case, prefix="source_")
        tensor = dest.copy_(src)
    elif op == "fill_":
        dest = build_input(case)
        scalar, kind = parse_scalar(case["fill_scalar"])
        src_type = {"bool": "Bool", "int": "I64", "float": "F64"}[kind]
        tensor = dest.fill_(scalar, src_type)
    else:
        raise ValueError(f"unknown op {op}")
    return tensor


def build_cases():
    cases = []

    def add(**fields):
        cases.append(fields)

    add(name="zeros_f32_2x3", op="factory_zeros", dtype="F32", shape="2,3")
    add(name="ones_i32_2x2", op="factory_ones", dtype="I32", shape="2,2")
    add(name="ones_bool_3", op="factory_ones", dtype="Bool", shape="3")
    add(name="zeros_f32_0d", op="factory_zeros", dtype="F32", shape="")
    add(name="zeros_empty_f32", op="factory_zeros", dtype="F32", shape="0,3")
    add(name="full_i64_2x2", op="factory_full", dtype="I64", shape="2,2",
        scalar="int:7")
    add(name="full_i32_from_float", op="factory_full", dtype="I32",
        shape="2,2", scalar="float:3.9")
    add(name="full_bool_nonzero", op="factory_full", dtype="Bool", shape="2",
        scalar="int:-5")
    add(name="eye_f64_2x3", op="factory_eye", dtype="F64", n="2", m="3")
    add(name="eye_bool_2", op="factory_eye", dtype="Bool", n="2", m="2")
    add(name="arange_i64_step2", op="factory_arange", dtype="I64",
        arange_kind="int", start="0", end="6", step="2")
    add(name="arange_i64_negative", op="factory_arange", dtype="I64",
        arange_kind="int", start="5", end="-1", step="-2")
    add(name="arange_f32_quarter", op="factory_arange", dtype="F32",
        arange_kind="float", start="0.5", end="2.5", step="0.5")
    add(name="arange_f64_step", op="factory_arange", dtype="F64",
        arange_kind="float", start="0.0", end="1.0", step="0.25")
    add(name="zeros_i64_0x4", op="factory_zeros", dtype="I64", shape="0,4")
    add(name="empty_f32_2x0x3", op="factory_empty", dtype="F32",
        shape="2,0,3")
    add(name="empty_f64_0d", op="factory_empty", dtype="F64", shape="")
    add(name="rand_f32_2x3", op="factory_rand", dtype="F32", shape="2,3")
    add(name="rand_f64_0d", op="factory_rand", dtype="F64", shape="")
    add(name="randn_f32_2x2", op="factory_randn", dtype="F32", shape="2,2")
    add(name="randn_f64_0x3", op="factory_randn", dtype="F64", shape="0,3")

    add(name="from_vector_i32_2x3", op="from_vector", input_dtype="I32",
        input_shape="2,3", input_values="1,2,3,4,5,6")
    add(name="from_vector_f64_to_i32", op="from_vector", input_dtype="F64",
        input_shape="3", input_values="1.9,-2.9,3.0", target_dtype="I32")
    add(name="from_vector_bool_to_f32", op="from_vector", input_dtype="Bool",
        input_shape="2", input_values="true,false", target_dtype="F32")
    add(name="from_vector_i64_to_bool", op="from_vector", input_dtype="I64",
        input_shape="3", input_values="0,5,-2", target_dtype="Bool")
    add(name="from_blob_i32_2x3", op="from_blob", input_dtype="I32",
        input_shape="2,3", input_values="0,1,2,3,4,5")
    add(name="from_blob_f64_empty", op="from_blob", input_dtype="F64",
        input_shape="0,3", input_values="")

    add(name="convert_i64_to_i32", op="convert", input_dtype="I64",
        input_shape="3", input_values="-3,0,300", target_dtype="I32")
    add(name="convert_i64_to_i32_wrap", op="convert", input_dtype="I64",
        input_shape="4",
        input_values="4294967296,-1,2147483648,9223372036854775807",
        target_dtype="I32")
    add(name="convert_f64_to_i32", op="convert", input_dtype="F64",
        input_shape="3", input_values="3.9,-3.9,0.0", target_dtype="I32")
    add(name="convert_f64_to_f32_overflow", op="convert", input_dtype="F64",
        input_shape="7",
        input_values="1e300,-1e300,3.5e38,3.4028234663852886e38,nan,inf,-inf",
        target_dtype="F32")
    add(name="convert_f64_to_bool", op="convert", input_dtype="F64",
        input_shape="3", input_values="-2.0,0.0,1.0", target_dtype="Bool")
    add(name="convert_bool_to_i64", op="convert", input_dtype="Bool",
        input_shape="3", input_values="true,false,true", target_dtype="I64")
    add(name="convert_i32_to_f64", op="convert", input_dtype="I32",
        input_shape="2,2", input_values="1,2,-3,4", target_dtype="F64")
    add(name="convert_transpose_preserves_layout", op="convert",
        input_dtype="F32", input_shape="2,3",
        input_values="0,1,2,3,4,5", input_via="transpose:0:1",
        target_dtype="F64")
    add(name="convert_0d_f64_to_f32", op="convert", input_dtype="F64",
        input_shape="", input_values="1.5", target_dtype="F32")

    add(name="item_i32_0d", op="item", input_dtype="I32", input_shape="",
        input_values="-7")
    add(name="item_f64_1d", op="item", input_dtype="F64", input_shape="1",
        input_values="-2.25")
    add(name="item_bool_0d", op="item", input_dtype="Bool", input_shape="",
        input_values="true")
    add(name="item_i32_slice", op="item", input_dtype="I32", input_shape="3",
        input_values="10,20,30", input_via="slice:0:1:2:1")

    add(name="view_2x3_to_3x2", op="view", input_dtype="I32",
        input_shape="2,3", input_values="0,1,2,3,4,5", args="3,2")
    add(name="view_insert_singleton", op="view", input_dtype="I32",
        input_shape="2,3", input_values="0,1,2,3,4,5", args="2,1,3")
    add(name="view_transpose_same_shape", op="view", input_dtype="I32",
        input_shape="2,3", input_values="0,1,2,3,4,5",
        input_via="transpose:0:1", args="3,2")
    add(name="view_0d_to_1x1", op="view", input_dtype="F32",
        input_shape="", input_values="7.0", args="1,1")
    add(name="view_empty_infer", op="view", input_dtype="F32",
        input_shape="0,3", input_values="", args="-1")
    add(name="view_0d_unsqueeze_0", op="unsqueeze", input_dtype="F32",
        input_shape="", input_values="7.0", args="0")
    add(name="view_0d_unsqueeze_back", op="unsqueeze", input_dtype="F32",
        input_shape="", input_values="7.0", args="-1")
    add(name="view_0d_squeeze", op="squeeze", input_dtype="F32",
        input_shape="", input_values="7.0")
    add(name="view_0d_permute", op="permute", input_dtype="F32",
        input_shape="", input_values="7.0", args="")
    add(name="view_0d_expand", op="expand", input_dtype="F32",
        input_shape="", input_values="7.0", args="2,3")
    add(name="view_0d_clone", op="clone", input_dtype="F32",
        input_shape="", input_values="7.0")
    add(name="empty_transpose", op="transpose", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="0,2")
    add(name="empty_permute", op="permute", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="2,0,1")
    add(name="empty_unsqueeze", op="unsqueeze", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="1")
    add(name="empty_squeeze", op="squeeze", input_dtype="F32",
        input_shape="1,0,1,3", input_values="")
    add(name="empty_expand", op="expand", input_dtype="F32",
        input_shape="1,0,3", input_values="", args="2,0,3")
    add(name="empty_narrow_nonzero_start", op="narrow", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="0,1,1")
    add(name="empty_slice_nonzero_start", op="slice", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="0,1,2,1")
    add(name="empty_slice_other_dim", op="slice", input_dtype="F32",
        input_shape="0,3", input_values="", args="1,1,2,1")
    add(name="empty_narrow_other_dim", op="narrow", input_dtype="F32",
        input_shape="0,3", input_values="", args="1,1,1")
    add(name="empty_narrow_dim0", op="narrow", input_dtype="F32",
        input_shape="3,0", input_values="", args="0,2,1")
    add(name="empty_narrow_then_slice_empty_storage", op="slice",
        input_dtype="I32", input_shape="2,3",
        input_values="0,1,2,3,4,5", input_via="narrow:1:2:0",
        args="0,2,3,1")
    add(name="empty_transposed_narrow", op="narrow", input_dtype="F32",
        input_shape="0,3", input_values="", input_via="transpose:0:1",
        args="0,1,2")
    add(name="empty_reshape", op="reshape", input_dtype="F32",
        input_shape="2,0,3", input_values="", args="3,0,2")
    add(name="reshape_contiguous", op="reshape", input_dtype="F32",
        input_shape="2,3", input_values="1,2,3,4,5,6", args="3,2")
    add(name="reshape_transpose_fallback", op="reshape", input_dtype="F32",
        input_shape="2,3", input_values="0,1,2,3,4,5",
        input_via="transpose:0:1", args="6")
    add(name="transpose_3d", op="transpose", input_dtype="I32",
        input_shape="2,3,4",
        input_values=",".join(str(i) for i in range(24)), args="0,2")
    add(name="permute_3d", op="permute", input_dtype="I32",
        input_shape="2,3,4",
        input_values=",".join(str(i) for i in range(24)), args="2,0,1")
    add(name="squeeze_all", op="squeeze", input_dtype="I32",
        input_shape="1,2,1,3", input_values="1,2,3,4,5,6")
    add(name="squeeze_non_singleton_dim", op="squeeze_dim",
        input_dtype="I32", input_shape="2,3",
        input_values="1,2,3,4,5,6", args="1")
    add(name="unsqueeze_front", op="unsqueeze", input_dtype="I32",
        input_shape="2,3", input_values="1,2,3,4,5,6", args="0")
    add(name="unsqueeze_back", op="unsqueeze", input_dtype="I32",
        input_shape="2,3", input_values="1,2,3,4,5,6", args="2")
    add(name="expand_leading", op="expand", input_dtype="I32",
        input_shape="3", input_values="1,2,3", args="2,3")
    add(name="expand_minus_one", op="expand", input_dtype="I32",
        input_shape="2,1", input_values="1,2", args="2,-1")
    add(name="narrow_row_offset", op="narrow", input_dtype="I32",
        input_shape="3,4",
        input_values=",".join(str(i) for i in range(12)), args="0,1,2")
    add(name="narrow_columns_offset", op="narrow", input_dtype="I32",
        input_shape="3,4",
        input_values=",".join(str(i) for i in range(12)), args="1,1,2")
    add(name="slice_step", op="slice", input_dtype="I32",
        input_shape="6", input_values="0,1,2,3,4,5", args="0,1,6,2")
    add(name="slice_negative_bounds", op="slice", input_dtype="I32",
        input_shape="6", input_values="0,1,2,3,4,5", args="0,-4,-1,1")
    add(name="slice_empty", op="slice", input_dtype="I32",
        input_shape="6", input_values="0,1,2,3,4,5", args="0,4,2,1")
    add(name="contiguous_transpose", op="contiguous", input_dtype="F32",
        input_shape="2,3", input_values="0,1,2,3,4,5",
        input_via="transpose:0:1")
    add(name="clone_transpose", op="clone", input_dtype="F32",
        input_shape="2,3", input_values="0,1,2,3,4,5",
        input_via="transpose:0:1")
    add(name="clone_expanded", op="clone", input_dtype="I32",
        input_shape="1,3", input_values="1,2,3", input_via="expand:2:3")
    add(name="clone_narrow_nondense", op="clone", input_dtype="I32",
        input_shape="2,3", input_values="0,1,2,3,4,5",
        input_via="narrow:1:1:2")
    add(name="copy_broadcast_row", op="copy_", input_dtype="F32",
        input_shape="2,3", input_values="0,0,0,0,0,0",
        source_dtype="I32", source_shape="3", source_values="1,2,3")
    add(name="copy_dtype", op="copy_", input_dtype="I32",
        input_shape="3", input_values="0,0,0",
        source_dtype="F64", source_shape="3",
        source_values="1.9,-2.9,7.1")
    add(name="copy_scalar", op="copy_", input_dtype="F32",
        input_shape="2,3", input_values="0,0,0,0,0,0",
        source_dtype="F64", source_shape="", source_values="5.5")
    add(name="copy_noncontig_dest", op="copy_", input_dtype="F32",
        input_shape="2,3", input_values="0,0,0,0,0,0",
        input_via="transpose:0:1",
        source_dtype="I32", source_shape="3,2",
        source_values="1,2,3,4,5,6")
    add(name="fill_f32_scalar", op="fill_", input_dtype="F32",
        input_shape="2,3", input_values="0,0,0,0,0,0",
        fill_scalar="float:3.75")
    add(name="fill_bool_nonzero", op="fill_", input_dtype="Bool",
        input_shape="4", input_values="false,false,false,false",
        fill_scalar="int:-5")
    add(name="fill_i32_trunc", op="fill_", input_dtype="I32",
        input_shape="3", input_values="0,0,0",
        fill_scalar="float:-2.9")
    return cases


def generate(backend):
    lines = [
        "# yatle tensor oracle fixtures v1",
        "# Generated by tools/oracle/gen_tensor_fixtures.py",
        f"# backend={backend}",
    ]
    for case in build_cases():
        result = run_case(dict(case), backend)
        fields = dict(case)
        fields.pop("_backend", None)
        if case["op"] == "item":
            dtype = case["input_dtype"]
            fields.update({
                "expected_dtype": dtype,
                "expected_shape": "",
                "expected_stride": "",
                "expected_offset": "0",
                "expected_values": format_values([result], dtype),
            })
        elif case["op"] in ("factory_empty", "factory_rand", "factory_randn"):
            fields.update(tensor_meta_fields(result))
            fields["expected_values"] = ""
            fields["skip_values"] = "true"
        else:
            fields.update(tensor_to_fields(result))
        lines.append("")
        lines.append("[case]")
        for key, value in fields.items():
            lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


def main(argv):
    allow_fallback = "--allow-reference-fallback" in argv
    if HAS_TORCH:
        backend = "torch"
    else:
        if not allow_fallback:
            print(
                "PyTorch is not available. Install torch in an offline oracle "
                "venv (see RDS §3.2) or pass --allow-reference-fallback to "
                "generate fixtures with the pure-Python reference fallback.",
                file=sys.stderr,
            )
            return 2
        backend = "reference-fallback"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(generate(backend), encoding="utf-8")
    print(f"wrote {OUTPUT} using {backend} backend")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
