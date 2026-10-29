# SPDX-License-Identifier: Apache-2.0
"""Check actual kernel arithmetic against NumPy, without importing an NPU runtime.

This executes the source bodies with array operations. It cannot establish
Triton-Ascend compilation, UB usage, scheduling, graph or HCCL correctness.
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


class Array(np.ndarray):
    def to(self, dtype, bitcast=False):
        return (self.view(dtype) if bitcast else self.astype(dtype)).view(Array)


def array(value, dtype=None):
    return np.asarray(value, dtype=dtype).view(Array)


class Pointer:
    def __init__(self, storage, offset=0):
        self.storage = storage.reshape(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.storage, self.offset + offset)


class ArrayLanguage(SimpleNamespace):
    """Only the array/address operations used by these kernels; no algorithm."""

    def __init__(self):
        super().__init__(
            constexpr=int,
            float32=np.float32,
            int32=np.int32,
            int64=np.int64,
            arange=lambda start, end: array(np.arange(start, end, dtype=np.int32)),
            static_range=range,
            range=lambda *args, **kwargs: range(*args),
            where=lambda *args: array(np.where(*args)),
            abs=np.abs,
            minimum=np.minimum,
            maximum=np.maximum,
            full=lambda shape, value, dtype: array(np.full(shape, value, dtype=dtype)),
            zeros=lambda shape, dtype: array(np.zeros(shape, dtype=dtype)),
            gather=lambda src, idx, axis: array(np.take_along_axis(src, idx, axis=axis)),
            max=lambda value, axis: array(np.max(value, axis=axis)),
            sum=lambda value, axis: array(np.sum(value, axis=axis)),
            exp=lambda value: array(np.exp(value)),
            exp2=lambda value: array(np.exp2(value)),
            trans=lambda value: value.T,
            join=lambda a, b: array(np.stack((a, b), axis=-1)),
            reshape=lambda value, shape: value.reshape(shape),
        )
        self.pid = (0,)
        self.grid = (1,)

    def program_id(self, axis):
        return self.pid[axis]

    def num_programs(self, axis):
        return self.grid[axis]

    @staticmethod
    def load(ptr, mask=True, other=0.0):
        offsets, mask = np.broadcast_arrays(ptr.offset, mask)
        # NumPy raises for any unmasked out-of-allocation address.
        selected = ptr.storage[np.where(mask, offsets, 0)]
        return array(np.where(mask, selected, np.asarray(other, dtype=ptr.storage.dtype)))

    @staticmethod
    def store(ptr, value, mask=True):
        offsets, value, mask = np.broadcast_arrays(ptr.offset, value, mask)
        ptr.storage[offsets[mask]] = value[mask]


def load_kernels(path, names):
    tl = ArrayLanguage()
    scope = {"tl": tl}
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    constants = [node for node in tree.body if isinstance(node, ast.Assign)]
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.Module(body=constants + functions, type_ignores=[]), str(ROOT / path), "exec"), scope)
    return tl, scope


@pytest.fixture
def indexer():
    return load_kernels(
        "vllm_ascend/ops/triton/sharded_indexer.py",
        ("_pack_candidates", "_sort_candidate_pairs"),
    )


def test_distributed_topk_selects_sorted_transport_without_chip_probe(monkeypatch):
    _, scope = load_kernels(
        "vllm_ascend/attention/context_parallel/sharded_indexer.py",
        ("gathered_candidate_row_tile", "distributed_topk"),
    )
    ops = ModuleType("vllm_ascend.ops.triton.sharded_indexer")
    ops.MAX_FUSED_TOPK = 2048
    ops.pack_local_candidates = Mock(return_value=SimpleNamespace(shape=(128, 2048, 2)))
    ops.merge_packed_candidates = Mock()
    probe = Mock(return_value=False)
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setitem(sys.modules, "vllm_ascend.device.device_config", SimpleNamespace(is_950=probe))
    output = MagicMock()
    scope["torch"] = SimpleNamespace(empty=Mock(return_value=output), int32=np.int32)
    indices = MagicMock(shape=(128, 1, 2048), device="npu")
    group = SimpleNamespace(world_size=8, rank_in_group=7, all_gather=Mock())

    assert scope["distributed_topk"](indices, MagicMock(), group, 2048, 768) is output
    assert ops.pack_local_candidates.call_args.kwargs["sort_candidates"] is True
    assert ops.merge_packed_candidates.call_args.kwargs["presorted"] is True
    group.all_gather.assert_called_once()
    probe.assert_not_called()


def test_supported_topk_uses_fused_merge_without_chip_probe():
    _, scope = load_kernels("vllm_ascend/ops/triton/sharded_indexer.py", ("merge_packed_candidates",))
    kernel = MagicMock()
    probe = Mock(return_value=False)
    scope.update(
        triton=SimpleNamespace(next_power_of_2=lambda value: 1 << (value - 1).bit_length()),
        init_device_properties_triton=Mock(),
        get_vectorcore_num=lambda: 64,
        _merge_candidates=kernel,
        is_950=probe,
    )
    packed = SimpleNamespace(shape=(1024, 2048, 2), device="npu")
    output = object()

    assert scope["merge_packed_candidates"](packed, 128, 8, 2048, out=output, presorted=True) is output
    kernel.__getitem__.assert_called_once_with((64,))
    kernel.__getitem__.return_value.assert_called_once()
    probe.assert_not_called()


@pytest.mark.parametrize(
    "a3,rows,world,topk,local_k,presorted,expected",
    [
        (True, 1, 16, 2048, 2048, True, "specialized"),
        (True, 64, 16, 2048, 2048, True, "specialized"),
        (True, 128, 16, 2048, 2048, True, "specialized"),
        (False, 64, 16, 2048, 2048, True, "fused"),
        (True, 129, 16, 2048, 2048, True, "fused"),
        (True, 256, 16, 2048, 2048, True, "fused"),
        (True, 64, 8, 2048, 2048, True, "fused"),
        (True, 64, 32, 2048, 2048, True, "fused"),
        (True, 64, 16, 2048, 2048, False, "fused"),
        (True, 64, 16, 2048, 1024, True, "fused"),
        (True, 64, 16, 1024, 1024, True, "unpack"),
        (True, 0, 16, 2048, 2048, True, None),
    ],
)
def test_a3_presorted_merge_dispatch_and_original_fallbacks(a3, rows, world, topk, local_k, presorted, expected):
    _, scope = load_kernels("vllm_ascend/ops/triton/sharded_indexer.py", ("merge_packed_candidates",))
    specialized, fused, unpack, select = (MagicMock() for _ in range(4))
    profile = object()
    probe = Mock(return_value=profile)
    native = Mock(return_value=a3)
    torch = MagicMock()
    torch.sort.return_value = (MagicMock(), MagicMock())
    scope.update(
        torch=torch,
        triton=SimpleNamespace(
            next_power_of_2=lambda value: 1 << (value - 1).bit_length(), cdiv=lambda a, b: -(-a // b)
        ),
        init_device_properties_triton=Mock(),
        get_vectorcore_num=lambda: 48,
        get_current_hardware_profile=probe,
        uses_native_int8_sparse_adaptor=native,
        _merge_presorted_candidates_static=specialized,
        _merge_candidates=fused,
        _unpack_candidates=unpack,
        _select_candidates=select,
    )
    packed = SimpleNamespace(shape=(world * rows, local_k, 2), device="npu")
    output = object()
    assert scope["merge_packed_candidates"](packed, rows, world, topk, out=output, presorted=presorted) is output
    for name, kernel in (("specialized", specialized), ("fused", fused), ("unpack", unpack)):
        assert kernel.__getitem__.call_count == int(name == expected)
    if expected == "specialized":
        specialized.__getitem__.assert_called_once_with((min(rows, 48),))
        args, kwargs = specialized.__getitem__.return_value.call_args
        assert args == (packed, output, rows, topk, world, -1, 1, 11)
        assert kwargs == {"multibuffer": False}
    if rows and world == 16 and topk == local_k == 2048 and presorted and rows <= 128:
        probe.assert_called_once_with()
        native.assert_called_once_with(profile)
    else:
        probe.assert_not_called()
        native.assert_not_called()


@pytest.mark.parametrize("topk", [32, 2048])
@pytest.mark.parametrize("local_rank", [None, 0, 15])
@pytest.mark.parametrize("case", ["empty", "ties", "duplicate_ids", "one_rank", "random", "extremes"])
def test_a3_presorted_merge_kernel_matches_independent_oracle(topk, local_rank, case):
    tl, kernels = load_kernels(
        "vllm_ascend/ops/triton/sharded_indexer.py", ("_merge_presorted_candidates_static", "_finalize_candidates")
    )
    kernels["_a5_sort"] = lambda value, descending=False: array(np.sort(value)[::-1] if descending else np.sort(value))
    rng = np.random.default_rng(20261030)
    world, rows, programs, interleave = 16, 3, 2, 768
    ids = rng.integers(0, (1 << 24) + 1, (world, rows, topk), dtype=np.int32)
    scores = rng.integers(-2, 3, ids.shape).astype(np.float32)
    if case == "empty":
        ids.fill(-1)
    elif case == "ties":
        scores.fill(1)
    elif case == "duplicate_ids":
        ids %= 32
    elif case == "one_rank":
        scores[-1] += 16
    elif case == "extremes":
        scores[...] = np.resize(
            np.array(
                [
                    np.nextafter(np.float32(1), np.float32(2)),
                    1,
                    -0.0,
                    0.0,
                    np.finfo(np.float32).max,
                    -np.finfo(np.float32).max,
                    np.finfo(np.float32).tiny,
                    np.nan,
                    np.inf,
                    -np.inf,
                ],
                dtype=np.float32,
            ),
            scores.shape,
        )
        ids[..., 0] = 1 << 24
    ids[0, :, 0] = -1
    scores[..., -3:] = [np.nan, np.inf, -np.inf]
    valid = (ids >= 0) & np.isfinite(scores)
    order = np.lexsort((np.where(valid, ids, np.inf), -np.where(valid, scores, -np.inf)), axis=-1)
    packed = np.take_along_axis(np.stack((ids, scores.view(np.int32)), -1), order[..., None], axis=2)
    # Exercise row striding and detect stores outside the supplied output slice.
    storage = np.full(rows * topk + 4, -123, dtype=np.int32)
    tl.grid = (programs,)
    with np.errstate(invalid="ignore"):
        for program in range(programs):
            tl.pid = (program,)
            kernels["_merge_presorted_candidates_static"](
                Pointer(packed),
                Pointer(storage, 2),
                rows,
                topk,
                world,
                -1 if local_rank is None else local_rank,
                interleave,
                topk.bit_length() - 1,
            )
    np.testing.assert_array_equal(storage[:2], -123)
    np.testing.assert_array_equal(storage[-2:], -123)
    output = storage[2:-2].reshape(rows, topk)
    for row in range(rows):
        keep = valid[:, row].reshape(-1)
        row_ids, row_scores = ids[:, row].reshape(-1)[keep], scores[:, row].reshape(-1)[keep]
        winners = row_ids[np.lexsort((row_ids, -row_scores))[:topk]]
        if local_rank is not None:
            winners = winners[(winners // interleave) % world == local_rank]
            winners = winners // (world * interleave) * interleave + winners % interleave
        expected = np.full(topk, -1, dtype=np.int32)
        expected[: len(winners)] = winners
        np.testing.assert_array_equal(output[row], expected)


@pytest.mark.parametrize("rows", [0, 1, 64, 65, 128, 256, 257, 2048, 2049])
def test_pr35_decode_ceiling_and_budget_boundaries(rows):
    _, scope = load_kernels(
        "vllm_ascend/attention/context_parallel/sharded_indexer.py", ("gathered_candidate_row_tile",)
    )
    tile = scope["gathered_candidate_row_tile"](rows, 8, 2048)
    assert tile == (2048 if rows else 0)
    if rows:
        assert len(range(0, rows, tile)) == (rows + 2047) // 2048
        scope["MAX_GATHERED_CANDIDATE_BYTES"] = 1
        assert scope["gathered_candidate_row_tile"](rows, 8, 2048) == 256


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_pack_casts_before_bit_transport_and_masks_tail(indexer, dtype):
    tl, kernels = indexer
    rows, k, world, rank, interleave = 9, 7, 8, 3, 768
    # Strided inputs and a final partial rows-per-program tile.
    ids = np.arange(rows * k * 2, dtype=np.int32).reshape(rows, k * 2)
    scores = np.linspace(-4, 4, rows * k * 2).astype(dtype).reshape(rows, k * 2)
    scores[:, :6:2] = [np.nan, np.inf, -np.inf]
    packed = np.full((rows, k, 2), 123, dtype=np.int32)
    tl.grid = (2, 1)
    for program in range(2):
        tl.pid = (program, 0)
        kernels["_pack_candidates"](
            Pointer(ids), Pointer(scores), Pointer(packed), rows, 2 * k, 2 * k, 2, 2, k, world, rank, interleave, 8, 8
        )
    local, values = ids[:, ::2], scores[:, ::2].astype(np.float32)
    valid = np.isfinite(values)
    global_ids = (local // interleave * world + rank) * interleave + local % interleave
    expected = np.stack((np.where(valid, global_ids, -1), np.where(valid, values, -np.inf).view(np.int32)), -1)
    np.testing.assert_array_equal(packed, expected)


@pytest.mark.parametrize("world", [1, 3, 8])
@pytest.mark.parametrize("rows,topk", [(3, 33), (128, 2048)])
def test_pack_can_establish_exact_order_before_collective(indexer, world, rows, topk):
    tl, kernels = indexer
    rng = np.random.default_rng(35)
    ids = rng.integers(0, 32768, (rows, topk), dtype=np.int32)
    scores = rng.integers(-2, 3, (rows, topk)).astype(np.float32)
    ids[0] = -1
    scores[:, :3] = [np.nan, np.inf, -np.inf]
    packed = np.empty((rows, topk, 2), dtype=np.int32)
    block = 1 << (topk - 1).bit_length()
    for row in range(rows):
        tl.pid = (row, 0)
        kernels["_pack_candidates"](
            Pointer(ids),
            Pointer(scores),
            Pointer(packed),
            rows,
            topk,
            topk,
            1,
            1,
            topk,
            world,
            0,
            768,
            block,
            1,
            block.bit_length() - 1,
        )
        valid = (ids[row] >= 0) & np.isfinite(scores[row])
        global_ids = ids[row] // 768 * (world * 768) + ids[row] % 768
        values = np.where(valid, scores[row], -np.inf)
        order = np.lexsort((np.where(valid, global_ids, np.inf), -values))
        np.testing.assert_array_equal(packed[row, :, 0], np.where(valid, global_ids, -1)[order])
        np.testing.assert_array_equal(packed[row, :, 1], values[order].view(np.int32))


@pytest.mark.parametrize("world", [1, 3, 8])
@pytest.mark.parametrize("local_rank", [None, 0, 2])
@pytest.mark.parametrize("local_k,topk", [(7, 1), (7, 3), (31, 16), (33, 31), (2048, 2048)])
@pytest.mark.parametrize("presorted", [False, True])
@pytest.mark.parametrize("one_owner_wins", [False, True])
def test_fused_merge_exact_order_and_program_owned_rows(world, local_rank, local_k, topk, presorted, one_owner_wins):
    tl, kernels = load_kernels(
        "vllm_ascend/ops/triton/sharded_indexer.py",
        ("_sort_candidate_pairs", "_merge_candidates", "_finalize_candidates"),
    )
    kernels["_a5_sort"] = lambda value, descending=False: array(np.sort(value)[::-1] if descending else np.sort(value))
    rng = np.random.default_rng(29)
    rows, programs, block = 3, 2, 1 << (topk - 1).bit_length()
    ids = rng.integers(0, 1 << 24, (world, rows, local_k), dtype=np.int32)
    scores = rng.integers(-2, 3, ids.shape).astype(np.float32)
    if one_owner_wins:
        scores[-1] += 16
    ids[:, 0] = -1
    scores[..., :3] = [np.nan, np.inf, -np.inf]
    ids[0, 1, -1] = 1 << 24
    scores[0, 1, -1] = np.nextafter(np.float32(2), np.float32(3))
    valid = (ids >= 0) & np.isfinite(scores)
    packed = np.stack((ids, scores.view(np.int32)), -1)
    if presorted:
        order = np.lexsort((np.where(valid, ids, np.inf), -np.where(valid, scores, -np.inf)), axis=-1)
        packed = np.take_along_axis(packed, order[..., None], axis=2)
    output = np.full((rows, topk), -123, dtype=np.int32)
    tl.grid = (programs,)
    for program in range(programs):
        tl.pid = (program,)
        kernels["_merge_candidates"](
            Pointer(packed),
            Pointer(output),
            rows,
            local_k,
            topk,
            world,
            -1 if local_rank is None else local_rank,
            768,
            block.bit_length() - 1,
            presorted,
        )
    for row in range(rows):
        row_ids, row_scores = ids[:, row].reshape(-1), scores[:, row].reshape(-1)
        keep = valid[:, row].reshape(-1)
        selected = np.lexsort((row_ids[keep], -row_scores[keep]))[:topk]
        winners = row_ids[keep][selected]
        if local_rank is not None:
            winners = winners[(winners // 768) % world == local_rank]
            winners = winners // (world * 768) * 768 + winners % 768
        expected = np.full(topk, -1, dtype=np.int32)
        expected[: len(winners)] = winners
        np.testing.assert_array_equal(output[row], expected)


@pytest.mark.parametrize("world", [1, 3, 8])
@pytest.mark.parametrize("has_local", [False, True])
@pytest.mark.parametrize("block_rows", [8, 16, 32])
@pytest.mark.parametrize("scale", [1.0, 2.0**-100, 2.0**100])
def test_lse_combine_invalid_ranks_and_strided_local(world, has_local, block_rows, scale):
    tl, kernels = load_kernels(
        "vllm_ascend/ops/triton/dcp/dcp_a2a_batched.py", ("_fused_dcp_lse_combine_batched_kernel",)
    )
    rng = np.random.default_rng(17)
    tokens, heads, dim = 17, 3, 32
    values = rng.normal(size=(world, heads, tokens, dim)).astype(np.float32)
    # Integer LSE values have an independently constructed exact four-field encoding.
    lses = rng.integers(-127, 128, (world, heads, tokens)).astype(np.float32)
    lses *= scale
    lses[:, 0, 0] = -np.inf
    values[:, 0, 0] = np.nan
    lses[0, 1, 0] = -np.inf
    values[0, 1, 0] = np.nan
    safe = np.where(np.isfinite(lses) & (lses != 0), np.abs(lses), 1)
    exponent = np.floor(np.log2(safe))
    mantissa = np.abs(np.where(np.isfinite(lses), lses, 0)) * np.exp2(23 - exponent)
    hi = np.floor(mantissa / 65536)
    mid = np.floor((mantissa - hi * 65536) / 256)
    lo = mantissa - hi * 65536 - mid * 256
    code = np.where(lses < 0, -(exponent + 128), exponent + 128)
    code = np.where(np.isfinite(lses), code, 0)
    recv = np.concatenate((values, np.stack((code, hi, mid, lo), -1)), -1).astype(np.float32)
    local = rng.normal(size=(tokens, heads, dim * 2)).astype(np.float32)
    local_lse = rng.normal(size=(tokens, heads, 2)).astype(np.float32)
    local_lse[0, 0, 0] = -np.inf
    local[0, 0] = np.nan
    output = np.full((tokens, heads, dim), np.nan, dtype=np.float32)
    strides = tuple(s // recv.itemsize for s in recv.strides)
    tl.grid = (2,)
    with np.errstate(invalid="ignore", over="ignore"):
        for program in range(2):
            tl.pid = (program,)
            kernels["_fused_dcp_lse_combine_batched_kernel"](
                Pointer(recv),
                Pointer(output),
                Pointer(local),
                Pointer(local_lse),
                heads * dim * 2,
                dim * 2,
                2,
                heads * 2,
                2,
                *strides,
                heads * dim,
                dim,
                1,
                dim,
                heads,
                tokens * heads,
                world,
                1 << (world - 1).bit_length(),
                dim,
                block_rows,
                has_local,
            )
    all_values = values.transpose(0, 2, 1, 3)
    all_lses = lses.transpose(0, 2, 1)
    if has_local:
        all_values = np.concatenate((all_values, local[None, ..., ::2]), 0)
        all_lses = np.concatenate((all_lses, local_lse[None, ..., 0]), 0)
    valid = np.isfinite(all_lses)
    maximum = np.max(np.where(valid, all_lses, -np.inf), axis=0)
    maximum = np.where(np.isfinite(maximum), maximum, 0)
    weights = np.where(valid, np.exp(np.where(valid, all_lses, -np.inf) - maximum), 0)
    total = weights.sum(axis=0)
    expected = (np.where(valid[..., None], all_values, 0) * weights[..., None]).sum(axis=0)
    expected /= np.where(total > 0, total, 1)[..., None]
    np.testing.assert_allclose(output, expected, atol=3e-6, rtol=3e-5)
