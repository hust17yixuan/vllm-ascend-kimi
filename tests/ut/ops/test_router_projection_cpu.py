# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the actual kernel body with NumPy primitives to audit indexing and tails.

Standalone: python tests/ut/ops/test_router_projection_cpu.py
This does NOT validate Triton compilation, device execution or performance.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Tensor(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype).view(Tensor)


class Pointer:
    def __init__(self, storage, offset=0, writes=None):
        self.storage = storage
        self.offset = offset
        self.writes = writes

    def __add__(self, offset):
        return Pointer(self.storage, self.offset + offset, self.writes)


class Language:
    float32 = np.float32
    constexpr = object

    def __init__(self):
        self.pid = (0, 0)

    def program_id(self, axis):
        return self.pid[axis]

    @staticmethod
    def arange(start, end):
        return np.arange(start, end).view(Tensor)

    @staticmethod
    def zeros(shape, dtype):
        return np.zeros(shape, dtype=dtype).view(Tensor)

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def sum(x, axis):
        return np.sum(x, axis=axis, dtype=np.float32).view(Tensor)

    @staticmethod
    def where(mask, a, b):
        return np.where(mask, a, b).view(Tensor)

    @staticmethod
    def load(ptr, mask, other):
        offsets, valid = np.broadcast_arrays(ptr.offset, mask)
        selected = offsets[valid]
        if np.any(selected < 0) or np.any(selected >= ptr.storage.size):
            raise AssertionError("unmasked out-of-bounds load")
        output = np.full(offsets.shape, other, dtype=ptr.storage.dtype)
        output[valid] = ptr.storage[selected]
        return output.view(Tensor)

    @staticmethod
    def store(ptr, value, mask):
        offsets, values, valid = np.broadcast_arrays(ptr.offset, value, mask)
        selected = offsets[valid]
        if np.any(selected < 0) or np.any(selected >= ptr.storage.size):
            raise AssertionError("unmasked out-of-bounds store")
        ptr.storage[selected] = values[valid]
        np.add.at(ptr.writes, selected, 1)


def bf16_values(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


class TestRouterKernelBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/router_projection.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_small_m_router_projection")
        fn.decorator_list = []
        cls.language = Language()
        namespace = {"tl": cls.language}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
        cls.kernel = staticmethod(namespace[fn.name])

    def run_case(self, m, n, k, padding=0, special=False):
        rng = np.random.default_rng(1031)
        xs, ws = k + padding, k + padding + 3
        # Poison gaps: incorrect strides or masks propagate NaNs into valid outputs.
        xb = np.full(m * xs, np.nan, np.float32)
        wb = np.full(n * ws, np.nan, np.float32)
        x = xb.reshape(m, xs)[:, :k]
        w = wb.reshape(n, ws)[:, :k]
        x[:] = bf16_values(rng.standard_normal((m, k)))
        w[:] = bf16_values(rng.standard_normal((n, k)))
        if special:
            x[0, 0] = np.inf
            x[1, 0] = np.nan
            w[0, 0] = 0
        xb_before, wb_before = xb.copy(), wb.copy()
        output = np.full(m * n + 2, 12345, np.float32)
        writes = np.zeros_like(output, dtype=np.int32)
        for mi in range((m + 3) // 4):
            for ni in range((n + 7) // 8):
                self.language.pid = (ni, mi)
                with np.errstate(invalid="ignore"):
                    self.kernel(Pointer(xb), Pointer(wb), Pointer(output, 1, writes), m, n, k, xs, ws, 4, 8, 256)
        actual = output[1:-1].reshape(m, n)
        with np.errstate(invalid="ignore"):
            expected = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-5, equal_nan=True)
        np.testing.assert_array_equal(writes[1:-1], 1)
        np.testing.assert_array_equal(output[[0, -1]], 12345)
        np.testing.assert_array_equal(writes[[0, -1]], 0)
        np.testing.assert_array_equal(xb, xb_before)
        np.testing.assert_array_equal(wb, wb_before)

    def test_shapes_and_strides(self):
        for m, n, k in [(0, 17, 257), (1, 1, 1), (3, 17, 257), (5, 129, 1025), (16, 31, 513)]:
            for padding in [0, 7]:
                with self.subTest(m=m, n=n, k=k, padding=padding):
                    self.run_case(m, n, k, padding)

    def test_profile_shape(self):
        self.run_case(3, 896, 7168)

    def test_nonfinite_tail(self):
        self.run_case(3, 9, 257, special=True)


class TestRouterDispatchMetadata(unittest.TestCase):
    """Exercise the production dispatch predicate without a device/runtime import."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe/gate_linear.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        gate = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGateLinear")
        fn = next(n for n in gate.body if isinstance(n, ast.FunctionDef) and n.name == "_can_use_small_m_router")
        namespace = {
            "torch": SimpleNamespace(Tensor=object, is_grad_enabled=lambda: False),
            "torch_npu": SimpleNamespace(get_npu_format=lambda x: x.format),
            "SMALL_M_ROUTER_MAX_TOKENS": 16,
            "PLAIN_STORAGE_FORMATS": (0, 2),
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
        cls.predicate = staticmethod(namespace[fn.name])

    @staticmethod
    def tensor(m, k, row_stride=None, inner_stride=1, fmt=2):
        return SimpleNamespace(
            device=SimpleNamespace(type="npu", index=0),
            ndim=2,
            shape=(m, k),
            stride=lambda axis: (k if row_stride is None else row_stride, inner_stride)[axis],
            requires_grad=False,
            format=fmt,
        )

    def test_rows_strides_formats_and_devices(self):
        owner = SimpleNamespace(_small_m_router_enabled=True, weight=self.tensor(896, 7168))
        for m in [0, 1, 3, 7, 16, 17, 128]:
            with self.subTest(m=m):
                self.assertEqual(self.predicate(owner, self.tensor(m, 7168)), m <= 16)
        self.assertTrue(self.predicate(owner, self.tensor(3, 7168, row_stride=7200)))
        for tensor in [
            self.tensor(3, 7168, row_stride=7000),
            self.tensor(3, 7168, inner_stride=2),
            self.tensor(3, 7168, fmt=29),
            self.tensor(3, 7167),
        ]:
            self.assertFalse(self.predicate(owner, tensor))
        owner.weight.format = 29
        self.assertFalse(self.predicate(owner, self.tensor(3, 7168)))
        owner.weight.format = 2
        owner.weight.device.index = 1
        self.assertFalse(self.predicate(owner, self.tensor(3, 7168)))
        owner._small_m_router_enabled = False
        self.assertFalse(self.predicate(owner, self.tensor(3, 7168)))


if __name__ == "__main__":
    unittest.main()
