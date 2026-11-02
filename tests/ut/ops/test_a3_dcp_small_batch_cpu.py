# SPDX-License-Identifier: Apache-2.0
"""Source-body arithmetic and dispatch checks; not NPU compiler validation."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tests.ut.ops.test_dcp_kernels_cpu import Pointer, load_kernels


@pytest.mark.parametrize(
    "rows,world,cores,expected",
    [(16, 16, 48, 6), (16, 16, 40, 8), (16, 8, 48, 4), (32, 16, 48, 4), (48, 16, 48, 4), (0, 16, 48, 4)],
)
def test_group_selection_avoids_extra_tail_waves(rows, world, cores, expected):
    _, scope = load_kernels("vllm_ascend/ops/triton/sharded_indexer.py", ("_a3_merge_group_size",))
    assert scope["_a3_merge_group_size"](rows, world, cores) == expected


@pytest.mark.parametrize("a3", [True, False])
def test_grouped_dispatch_retains_owner_world_and_other_hardware_default(a3):
    _, scope = load_kernels(
        "vllm_ascend/ops/triton/sharded_indexer.py", ("_a3_merge_group_size", "merge_packed_candidates")
    )
    launch = MagicMock()
    partial = SimpleNamespace(shape=(48, 2048, 2), device="npu")
    scope.update(
        triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        torch=SimpleNamespace(empty=Mock(return_value=partial), int32=np.int32),
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: 48,
        uses_native_int8_sparse_adaptor=lambda profile: a3,
        get_current_hardware_profile=lambda: object(),
        _merge_candidates=launch,
    )
    if not a3:
        scope["_a3_merge_group_size"] = Mock(side_effect=AssertionError("A5/A2 must not enter A3 selection"))
    output = object()
    scope["merge_packed_candidates"](
        SimpleNamespace(shape=(256, 2048, 2), device="npu"),
        16,
        16,
        2048,
        out=output,
        presorted=True,
        local_rank=15,
    )
    first, final = launch.__getitem__.return_value.call_args_list
    assert first.kwargs["GROUP_SIZE"] == (6 if a3 else 4)
    assert final.args[5] == (3 if a3 else 4)
    assert final.args[6] == 15 and final.kwargs["OWNER_WORLD"] == 16


@pytest.mark.parametrize(
    "updates",
    [
        {"dtype": "fp32"},
        {"scatter_dim": 0},
        {"rows": 95},
        {"rows": 192},
        {"world": 1},
        {"world": 33},
        {"has_local": True},
        {"return_lse": True},
        {"head_dim": 1024},
    ],
)
def test_small_combine_keeps_unsupported_cases_on_existing_path(updates):
    _, scope = load_kernels("vllm_ascend/ops/triton/dcp/dcp_a2a.py", ("_a3_small_combine_rows",))
    scope["torch"] = SimpleNamespace(bfloat16="bf16")
    args = dict(
        dtype="bf16", scatter_dim=1, head_dim=512, rows=96, world=16, cores=48, has_local=False, return_lse=False
    )
    args.update(updates)
    assert scope["_a3_small_combine_rows"](**args) == 0


def test_small_combine_uses_all_48_programs_for_96_rows():
    _, scope = load_kernels("vllm_ascend/ops/triton/dcp/dcp_a2a.py", ("_a3_small_combine_rows",))
    scope["torch"] = SimpleNamespace(bfloat16="bf16")
    assert scope["_a3_small_combine_rows"]("bf16", 1, 512, 96, 16, 48, False, False) == 2


@pytest.mark.parametrize("a3", [True, False])
def test_combine_wrapper_only_launches_new_kernel_on_a3(a3):
    _, scope = load_kernels(
        "vllm_ascend/ops/triton/dcp/dcp_a2a.py", ("_lse_pack_dim", "_a3_small_combine_rows", "fused_dcp_lse_combine")
    )
    recv = SimpleNamespace(
        ndim=4,
        shape=(16, 6, 16, 516),
        dtype="bf16",
        device=SimpleNamespace(type="npu"),
        is_contiguous=lambda: True,
        stride=lambda: (49536, 8256, 516, 1),
    )
    output = SimpleNamespace(stride=lambda: (3072, 512, 1))
    old, new = MagicMock(), MagicMock()
    scope.update(
        torch=SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32", empty=lambda *a, **k: output),
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: 48,
        uses_native_int8_sparse_adaptor=lambda profile: a3,
        get_current_hardware_profile=lambda: object(),
        is_950=lambda: False,
        triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        _fused_dcp_lse_combine_kernel=old,
        _fused_dcp_lse_combine_a3_small_kernel=new,
    )
    assert scope["fused_dcp_lse_combine"](recv, 512, 1) is output
    if a3:
        new.__getitem__.assert_called_once_with((48,))
        old.__getitem__.assert_not_called()
    else:
        old.__getitem__.assert_called_once_with((48,))
        new.__getitem__.assert_not_called()


def test_a5_keeps_existing_batched_kernel_and_launch_parameters():
    _, scope = load_kernels("vllm_ascend/ops/triton/dcp/dcp_a2a.py", ("_lse_pack_dim", "fused_dcp_lse_combine"))
    recv = SimpleNamespace(
        ndim=4,
        shape=(8, 12, 128, 516),
        dtype="bf16",
        device=SimpleNamespace(type="npu"),
        is_contiguous=lambda: True,
        stride=lambda: (792576, 66048, 516, 1),
    )
    output = SimpleNamespace(stride=lambda: (6144, 512, 1))
    batch, new, old = MagicMock(), MagicMock(), MagicMock()
    scope.update(
        torch=SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32", empty=lambda *a, **k: output),
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: 64,
        uses_native_int8_sparse_adaptor=lambda profile: False,
        get_current_hardware_profile=lambda: object(),
        is_950=lambda: True,
        triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        _fused_dcp_lse_combine_kernel=old,
        _fused_dcp_lse_combine_a3_small_kernel=new,
        _fused_dcp_lse_combine_batched_kernel=batch,
        _a3_small_combine_rows=Mock(side_effect=AssertionError("A5 must not enter A3 policy")),
    )
    assert scope["fused_dcp_lse_combine"](recv, 512, 1) is output
    batch.__getitem__.assert_called_once_with((64,))
    kwargs = batch.__getitem__.return_value.call_args.kwargs
    assert kwargs["DCP_SIZE"] == 8 and kwargs["BLOCK_ROWS"] == 16 and kwargs["HAS_LOCAL"] is False
    new.__getitem__.assert_not_called()
    old.__getitem__.assert_not_called()


@pytest.mark.parametrize("world", [2, 16, 17, 32])
@pytest.mark.parametrize("dim", [32, 512])
@pytest.mark.parametrize("scale", [1.0, 2.0**-100, 2.0**100])
def test_small_combine_actual_arithmetic_with_invalid_rank_nan_and_tile_tail(world, dim, scale):
    tl, scope = load_kernels(
        "vllm_ascend/ops/triton/dcp/dcp_a2a_batched.py", ("_fused_dcp_lse_combine_a3_small_kernel",)
    )
    rng = np.random.default_rng(7755)
    tokens, heads = 3, 3
    values = rng.normal(size=(world, heads, tokens, dim)).astype(np.float32)
    lses = rng.integers(-127, 128, size=(world, heads, tokens)).astype(np.float32) * scale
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
    code = np.where(np.isfinite(lses), np.where(lses < 0, -(exponent + 128), exponent + 128), 0)
    recv = np.concatenate((values, np.stack((code, hi, mid, lo), -1)), -1).astype(np.float32)
    output = np.full((tokens, heads, dim), np.nan, dtype=np.float32)
    tl.grid = (2,)
    with np.errstate(invalid="ignore", over="ignore"):
        for pid in range(2):
            tl.pid = (pid,)
            scope["_fused_dcp_lse_combine_a3_small_kernel"](
                Pointer(recv),
                Pointer(output),
                *(s // recv.itemsize for s in recv.strides),
                heads * dim,
                dim,
                1,
                dim,
                heads,
                tokens * heads,
                world,
                1 << (world - 1).bit_length(),
                dim,
                2,
            )
        # Independent FP64 reference: the kernel uses FP32 rank-order accumulation.
        valid = np.isfinite(lses)
        maximum = np.max(np.where(valid, lses, -np.inf), 0)
        maximum = np.where(np.isfinite(maximum), maximum, 0)
        weights = np.exp(np.where(valid, lses, -np.inf).astype(np.float64) - maximum)
        numerator = (np.where(valid[..., None], values, 0).astype(np.float64) * weights[..., None]).sum(0)
        denominator = weights.sum(0)
        expected = (numerator / np.where(denominator > 0, denominator, 1)[..., None]).transpose(1, 0, 2)
    np.testing.assert_allclose(output, expected, atol=3e-6, rtol=3e-5)
    assert np.all(output[0, 0] == 0)
