# SPDX-License-Identifier: Apache-2.0
"""CPU arithmetic/adapter regressions; these do not compile or run Triton.

Execute the production kernel body with a bounds-checking NumPy tl model and
compare against independent enumeration of causal, owner-local token IDs.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_a3_qli_dcp_contract import load_function
from test_a3_qli_local_candidates import Tensor

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "vllm_ascend/ops/triton/sharded_indexer.py"


class Vector(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype).view(Vector)


def vector(value):
    return np.asarray(value).view(Vector)


class Pointer:
    def __init__(self, storage, offsets=0, reads=None):
        self.storage = storage
        self.offsets = np.asarray(offsets)
        self.reads = [] if reads is None else reads

    def __add__(self, offset):
        return Pointer(self.storage, self.offsets + offset, self.reads)


class Language:
    constexpr = int
    float32 = np.float32
    arange = staticmethod(lambda start, end: vector(np.arange(start, end)))
    minimum = staticmethod(lambda a, b: vector(np.minimum(a, b)))
    maximum = staticmethod(lambda a, b: vector(np.maximum(a, b)))
    where = staticmethod(lambda c, a, b: vector(np.where(c, a, b)))
    abs = staticmethod(lambda a: vector(np.abs(a)))

    def __init__(self):
        self.program = (0, 0)

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def load(ptr, mask=True, other=0):
        offsets, mask = np.broadcast_arrays(ptr.offsets, mask)
        used = offsets[mask]
        assert np.all((used >= 0) & (used < ptr.storage.size)), used
        ptr.reads.extend(used.tolist())
        result = np.full(offsets.shape, other, dtype=ptr.storage.dtype)
        result[mask] = ptr.storage[used]
        return vector(result)

    @staticmethod
    def store(ptr, values, mask=True):
        offsets, values, mask = np.broadcast_arrays(ptr.offsets, values, mask)
        used = offsets[mask]
        assert np.all((used >= 0) & (used < ptr.storage.size)), used
        ptr.storage[used] = values[mask]


def load_kernel(language):
    tree = ast.parse((ROOT / SOURCE).read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_bound_dcp_candidates")
    function.decorator_list = []
    namespace = {"tl": language}
    exec(compile(ast.Module(body=[function], type_ignores=[]), SOURCE, "exec"), namespace)
    return namespace[function.name]


def expected(indices, scores, starts, seqs, resident, world, rank, interleave, capacity):
    ids, values = indices.copy(), scores.copy()
    for row in range(len(indices)):
        request = next((r for r in range(len(seqs)) if starts[r] <= row < starts[r + 1]), None)
        limit = 0
        if request is not None:
            position = int(seqs[request]) - int(starts[request + 1] - starts[request]) + row - starts[request]
            # Enumerate global token ownership, independently of the kernel's
            # cycle/tail formula and binary search.
            causal_local = sum((token // interleave) % world == rank for token in range(max(position + 1, 0)))
            limit = min(causal_local, resident[request], capacity)
        keep = (ids[row] >= 0) & (ids[row] < limit) & np.isfinite(values[row])
        ids[row, ~keep], values[row, ~keep] = -1, -np.inf
    return ids, values


def run_kernel(indices, scores, starts, seqs, resident, world=8, rank=0, interleave=1, capacity=17536, stride=1):
    rows, topk = indices.shape
    index_storage = np.full((rows, topk * stride + 3), -777, dtype=np.int32)
    score_storage = np.full((rows, topk * stride + 5), 777, dtype=np.float32)
    index_storage[:, : topk * stride : stride] = indices
    score_storage[:, : topk * stride : stride] = scores
    ip, sp = Pointer(index_storage.ravel()), Pointer(score_storage.ravel())
    language = Language()
    kernel = load_kernel(language)
    for row in range(rows):
        for tile in range((topk + 255) // 256):
            language.program = (row, tile)
            kernel(
                ip,
                sp,
                Pointer(starts),
                Pointer(seqs),
                Pointer(resident),
                index_storage.shape[1],
                stride,
                score_storage.shape[1],
                stride,
                len(seqs),
                topk,
                world,
                rank,
                interleave,
                capacity,
                len(seqs).bit_length(),
                256,
            )
    # The guard must not read native output from padding rows.
    assert all(offset // index_storage.shape[1] < starts[-1] for offset in ip.reads)
    assert all(offset // score_storage.shape[1] < starts[-1] for offset in sp.reads)
    np.testing.assert_array_equal(index_storage[:, topk * stride :], -777)
    np.testing.assert_array_equal(score_storage[:, topk * stride :], 777)
    return index_storage[:, : topk * stride : stride], score_storage[:, : topk * stride : stride]


class TestCandidateBounds(unittest.TestCase):
    def test_wrapper_preserves_storage_and_checks_host_geometry(self):
        launches = []

        class Kernel:
            def __getitem__(self, grid):
                return lambda *args: launches.append((grid, args))

        class CandidateTensor:
            def __init__(self, shape, dtype):
                self.shape, self.dtype, self.ndim = shape, dtype, len(shape)

            def stride(self, dim):
                return self.shape[-1] if dim == 0 else 1

        wrapper = load_function(
            SOURCE,
            "bound_dcp_candidates",
            dict(
                torch=SimpleNamespace(int32="int32", bfloat16="bf16", float32="fp32"),
                triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
                _bound_dcp_candidates=Kernel(),
            ),
        )
        ids = CandidateTensor((120, 1, 2048), "int32")
        values = CandidateTensor(ids.shape, "bf16")
        starts, lengths = SimpleNamespace(numel=lambda: 31), SimpleNamespace(numel=lambda: 30)
        args = (ids, values, starts, lengths, lengths)
        geometry = dict(world_size=8, rank=3, interleave=1, table_token_capacity=17536)
        self.assertEqual(wrapper(*args, **geometry), (ids, values))
        self.assertEqual(launches[0][0], (120, 8))
        self.assertIs(launches[0][1][0], ids)
        self.assertIs(launches[0][1][1], values)
        for change in (dict(rank=8), dict(world_size=0), dict(interleave=0), dict(table_token_capacity=-1)):
            with self.assertRaises(ValueError):
                wrapper(*args, **(geometry | change))
        with self.assertRaises(ValueError):
            wrapper(ids, values, SimpleNamespace(numel=lambda: 3), lengths, lengths, **geometry)
        with self.assertRaises(TypeError):
            wrapper(ids, CandidateTensor(ids.shape, "fp16"), starts, lengths, lengths, **geometry)
        empty = CandidateTensor((0, 1, 2048), "int32")
        wrapper(empty, CandidateTensor(empty.shape, "bf16"), starts, lengths, lengths, **geometry)
        self.assertEqual(len(launches), 1)

    def check_case(self, ids, scores, starts, seqs, resident, **geometry):
        result = run_kernel(ids, scores, starts, seqs, resident, **geometry)
        ref_geometry = {"world": 8, "rank": 0, "interleave": 1, "capacity": 17536}
        ref_geometry.update({k: v for k, v in geometry.items() if k != "stride"})
        reference = expected(ids, scores, starts, seqs, resident, **ref_geometry)
        for actual, wanted in zip(result, reference):
            np.testing.assert_array_equal(actual, wanted)
        return result

    def test_positive_stale_ids_empty_requests_padding_and_nonfinite_scores(self):
        starts = np.array([0, 4, 4, 7, 7], dtype=np.int32)
        seqs = np.array([140000, 0, 9, 0], dtype=np.int32)
        resident = np.array([17500, 0, 2, 0], dtype=np.int32)
        ids = np.tile(np.array([-7, -1, 0, 1, 2, 17499, 17500, 2**31 - 1], dtype=np.int32), (10, 1))
        scores = np.ones(ids.shape, dtype=np.float32)
        scores[0, :3] = [np.nan, np.inf, -np.inf]
        result, _ = self.check_case(ids, scores, starts, seqs, resident, stride=2)
        self.assertTrue(np.all(result[:, -1] == -1))
        # The old finite/nonnegative predicate admits this illegal ID.
        self.assertTrue(ids[1, -1] >= 0 and np.isfinite(scores[1, -1]))

    def test_recompute_row_permutations_and_length_shrink_with_fixed_input_storage(self):
        rng = np.random.default_rng(1031)
        starts = np.zeros(33, dtype=np.int32)
        seqs = np.zeros(32, dtype=np.int32)
        resident = np.zeros(32, dtype=np.int32)
        pointers = (starts.ctypes.data, seqs.ctypes.data, resident.ctypes.data)
        ids = rng.integers(-2, 160, size=(128, 513), dtype=np.int32)
        scores = rng.standard_normal(ids.shape).astype(np.float32)
        for batch in (32, 30, 31, 30, 32):
            for interleave in (1, 128):
                lengths = rng.integers(4, 1000, size=batch, dtype=np.int32)
                lengths[0] = 4  # Same row changes from a long request to recompute.
                starts[:] = np.minimum(np.arange(33), batch) * 4
                seqs[:] = 0
                seqs[:batch] = lengths
                for rank in (0, 3, 7):
                    resident[:] = [sum((t // interleave) % 8 == rank for t in range(s)) for s in seqs]
                    self.check_case(ids, scores, starts, seqs, resident, rank=rank, interleave=interleave)
        self.assertEqual(pointers, (starts.ctypes.data, seqs.ctypes.data, resident.ctypes.data))

    def test_capacity_bound_and_valid_score_bits_are_preserved(self):
        ids = np.tile(np.arange(2048, dtype=np.int32), (4, 1))
        scores = np.ones_like(ids, dtype=np.float32)
        scores[:, 0] = -0.0
        result, values = self.check_case(
            ids,
            scores,
            np.array([0, 4]),
            np.array([20000]),
            np.array([2500]),
            capacity=128,
        )
        np.testing.assert_array_equal(result[:, :128], ids[:, :128])
        np.testing.assert_array_equal(values[:, :128].view(np.uint32), scores[:, :128].view(np.uint32))
        self.assertTrue(np.all(result[:, 128:] == -1))

    def test_no_requests_and_zero_local_shard(self):
        for starts, seqs, local in (([0], [], []), ([0, 2], [2], [0])):
            self.check_case(
                np.ones((3, 5), dtype=np.int32),
                np.ones((3, 5), dtype=np.float32),
                np.array(starts, dtype=np.int32),
                np.array(seqs, dtype=np.int32),
                np.array(local, dtype=np.int32),
                rank=7,
                interleave=128,
            )

    def test_a5_adaptor_bounds_native_outputs_before_returning(self):
        indices, scores = object(), object()
        events = []

        def native(*args, **kwargs):
            events.append("native")
            return indices, scores

        def guard(*args, **kwargs):
            events.append((args, kwargs))
            return indices, scores

        torch = SimpleNamespace(
            Tensor=Tensor,
            float32="float32",
            ops=SimpleNamespace(_C_ascend=SimpleNamespace(npu_quant_lightning_indexer_v2=native)),
        )
        call = load_function(
            "vllm_ascend/device/device_op.py", "indexer_select_dcp_candidates", {"torch": torch}, "A5DeviceAdaptor"
        )
        starts, local, seqs = Tensor((3,), "int32"), Tensor((2,), "int32"), Tensor((2,), "int32")
        with patch.dict(
            sys.modules, {"vllm_ascend.ops.triton.sharded_indexer": SimpleNamespace(bound_dcp_candidates=guard)}
        ):
            result = call(
                Tensor((8, 32, 128), "fp8"),
                Tensor((8, 32), "bf16"),
                Tensor((20, 128, 1, 128), "fp8"),
                Tensor((20, 128, 1), "float32"),
                Tensor((2, 137), "int32"),
                starts,
                local,
                Tensor((8, 32, 1), "float32"),
                global_seq_lens=seqs,
                cp_world=8,
                cp_rank=3,
                cp_interleave=1,
                qli_metadata=object(),
            )
        self.assertEqual(result, (indices, scores))
        self.assertEqual(events[0], "native")
        self.assertEqual(events[1][0], (indices, scores, starts, seqs, local))
        self.assertEqual(events[1][1], dict(world_size=8, rank=3, interleave=1, table_token_capacity=17536))


if __name__ == "__main__":
    unittest.main()
