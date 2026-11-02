# SPDX-License-Identifier: Apache-2.0
"""The A3 opt-in must not disable the existing A5 candidate algorithm."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tests.ut.ops.test_dcp_kernels_cpu import load_kernels


@pytest.mark.parametrize(
    "enabled,native_int8,want",
    [
        (False, True, False),
        (True, True, True),
        (False, False, True),
        (True, False, True),
    ],
)
def test_candidate_chain_switch_preserves_other_adaptor_dispatch(enabled, native_int8, want):
    _, scope = load_kernels(
        "vllm_ascend/attention/context_parallel/sharded_indexer.py",
        ("use_owner_prefix_candidates",),
    )
    assert scope["use_owner_prefix_candidates"](enabled, native_int8_sparse=native_int8) is want


@pytest.mark.parametrize(
    "enabled,rows,world,dtype,fused_expected",
    [
        (True, 32, 16, "fp32", True),
        (False, 32, 16, "fp32", False),
        (True, 31, 16, "fp32", False),
        (True, 32, 8, "fp32", False),
        (True, 32, 16, "bf16", False),
    ],
)
def test_opt_in_a3_fp32_preparation_shape_gate(enabled, rows, world, dtype, fused_expected):
    _, scope = load_kernels("vllm_ascend/ops/triton/sharded_indexer.py", ("pack_local_candidates",))
    ids, scores = MagicMock(), MagicMock()
    ids.shape, ids.device, scores.dtype = (rows, 1, 2048), "npu", dtype
    ids.stride.side_effect = scores.stride.side_effect = lambda axis: 2048 if axis == 0 else 1
    fused = MagicMock()
    native = MagicMock()
    output = object()
    scope.update(
        torch=SimpleNamespace(empty=Mock(return_value=output), int32=np.int32, bfloat16="bf16", float32="fp32"),
        init_device_properties_triton=Mock(),
        get_vectorcore_num=lambda: 48,
        _pack_sorted_candidates=fused,
        _pack_candidates=native,
        _sort_local_candidates=Mock(return_value=(ids, scores)),
        triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
    )
    assert (
        scope["pack_local_candidates"](
            ids, scores, world, world - 1, 768, sort_candidates=True, fuse_sort=True, prefer_fp32_radix=enabled
        )
        is output
    )
    assert fused.__getitem__.called is fused_expected
    assert native.__getitem__.called is not fused_expected
    if fused_expected:
        assert fused.__getitem__.return_value.call_args.kwargs["RADIX"] is True
