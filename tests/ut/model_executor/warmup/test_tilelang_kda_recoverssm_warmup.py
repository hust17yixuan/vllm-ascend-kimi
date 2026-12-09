# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi Verify registration domains and runtime specialization coverage."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


@pytest.fixture(autouse=True)
def cpu_worker(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device: SimpleNamespace(cube_core_num=4))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    yield
    workspace.reset_workspace_manager()


def make_owner(capacity=3, window=4):
    return verify.KDAParallelVerify(capacity, 3, window, torch.device("cpu"))


def test_bound_entry_preserves_tilelang_signature():
    signature = inspect.signature(verify.KDARecoverSSMVerify.__call__)
    parameters = list(signature.parameters.values())[1:]
    expected = [
        p for p in inspect.signature(verify.kda_recoverssm_verify).parameters.values() if p.name != "parallel_verify"
    ]
    assert [(p.name, p.kind, p.default) for p in parameters] == [(p.name, p.kind, p.default) for p in expected]


def test_cached_executor_rejects_a_different_current_device(monkeypatch):
    layout = verify.VerifyLayout(torch.device("npu", 0), 3, 4, 3 * 128, 4)
    kernel = verify.VerifyKernel(layout)
    key = verify.VerifyCompileKey(1, True, 1, 3 * 128, True, False)
    kernel._compiled_cache[key] = object()
    kernel._device_index = 0
    monkeypatch.setattr(torch.npu, "current_device", lambda: 1)
    with pytest.raises(RuntimeError, match="separate TileLang kernel wrapper"):
        kernel.executor(key)


def test_late_registration_shares_layout_across_page_counts_and_layer_bounds(monkeypatch):
    owners = (make_owner(3), make_owner(8))
    registry = JitWarmupRegistry(None)
    fallback = Mock(side_effect=AssertionError("TileLang warmup must not execute a fallback"))
    layers = {
        str(index): SimpleNamespace(
            _kda_verify=verify.KDARecoverSSMVerify(owner, fallback),
            kv_cache=(None, torch.empty(5 + index, 3, 128, 128)),
            gate_lower_bound=-5.0 if index == 0 else None,
        )
        for index, owner in enumerate(owners)
    }
    # An owner cannot leak registration into another runner's registry window.
    owners[0].bind(layers["0"].kv_cache[1], {})
    owners[0].register_warmup(True)
    assert len(registry) == 0
    kernels = {}
    with registry.activate():
        for layer in layers.values():
            layer._kda_verify.register_warmup(layer.kv_cache[1], layer.gate_lower_bound is not None, kernels)
    assert owners[0].kernel is owners[1].kernel
    compiled = []

    def compile_key(kernel, key):
        compiled.append(key)
        kernel._compiled_cache[key] = object()

    monkeypatch.setattr(verify.VerifyKernel, "compile", compile_key)
    registry.warmup()
    expected = {
        verify.VerifyCompileKey(batch, True, stride, 3 * 128, bounded, False)
        for capacity, bounded in ((3, True), (8, False))
        for batch in range(1, capacity + 1)
        for stride in (1, 4)
    }
    assert set(compiled) == expected
    assert len(compiled) == len(expected)
    fallback.assert_not_called()


@pytest.mark.parametrize("window,bounded", [(4, False), (4, True), (8, False), (8, True)])
def test_runtime_tokens_pages_values_and_addresses_reuse_warmed_keys(window, bounded, monkeypatch):
    owner = make_owner(window=window)
    owner.bind(torch.empty(4, 3, 128, 128), {})
    registry = JitWarmupRegistry(None)
    with registry.activate():
        owner.register_warmup(bounded)
    launches = []
    compiled = []

    def compile_key(kernel, key):
        compiled.append(key)
        kernel._compiled_cache[key] = lambda *args: launches.append((key, args[0].shape[1], args[7].shape[0]))

    monkeypatch.setattr(verify.VerifyKernel, "compile", compile_key)
    registry.warmup()
    warmed = set(owner.kernel._compiled_cache)
    assert len(compiled) == 2 * owner.capacity
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    for batch in range(1, owner.capacity + 1):
        for index_stride in (1, window):
            for ragged, pages in ((False, 4), (True, 7)):
                tokens = batch * window - int(ragged)
                projection = torch.randn(1, tokens, 9, 128, dtype=torch.bfloat16)
                q, k, v = projection.split(3, dim=2)
                shape = (owner.capacity, 3, window, 128)
                state = torch.empty(pages, 3, 128, 128)
                indices = torch.ones(batch, index_stride, dtype=torch.int32)[:, 0]
                starts = torch.arange(batch + 1, dtype=torch.int32) * window
                starts[-1] = tokens
                output = torch.empty_like(v)
                result = verify.kda_recoverssm_verify(
                    q,
                    k,
                    v,
                    torch.empty_like(q),
                    torch.randn(1, tokens, 3, dtype=q.dtype),
                    torch.randn(3),
                    torch.randn(3 * 128),
                    (-2.0 if ragged else -5.0) if bounded else None,
                    state,
                    torch.empty(shape),
                    torch.empty(*shape[:-1], 256, dtype=q.dtype),
                    starts,
                    indices,
                    window,
                    out=output,
                    decay_cache=torch.empty(shape, dtype=q.dtype),
                    normalized_key_cache=torch.empty(shape, dtype=q.dtype),
                    store_raw_gate=False,
                    parallel_verify=owner,
                )
                assert result is output
    assert set(owner.kernel._compiled_cache) == warmed
    assert len(compiled) == 2 * owner.capacity
    assert len(launches) == 4 * owner.capacity
