# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi TileLang Verify accuracy, records, warmup and ACLGraph replay."""

import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager, reset_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as kda_verify
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import KDAParallelVerify, kda_recoverssm_verify

pytestmark = [
    pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950"),
    pytest.mark.skip_global_cleanup,
]


def assert_accuracy(actual, expected, record_property, name):
    """Check both dtype-specific limits; retain per-output metrics in JUnit XML."""
    rtol, atol, fixed_limit = {
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[actual.dtype]
    assert actual.shape == expected.shape
    observed = actual.detach().to(device="cpu", dtype=torch.float64)
    golden = expected.detach().to(device="cpu", dtype=torch.float64)
    finite = bool(torch.isfinite(observed).all() and torch.isfinite(golden).all())
    error = (observed - golden).abs()
    elements = error.numel()
    matched = int((error <= atol + rtol * golden.abs()).sum())
    ratio = matched / elements if elements else 1.0
    maximum = float(error.max()) if elements and finite else 0.0 if finite else None
    limit = max(fixed_limit, 32 * torch.finfo(actual.dtype).eps)
    metrics = {
        "dtype": str(actual.dtype),
        "rtol": rtol,
        "atol": atol,
        "elements": elements,
        "matched": matched,
        "pass_ratio": ratio,
        "max_abs_error": maximum,
        "max_abs_error_limit": limit,
        "finite": finite,
    }
    record_property("accuracy/" + name, json.dumps(metrics, sort_keys=True))
    assert finite, f"{name}: non-finite result or reference: {metrics}"
    assert ratio >= 0.99, f"{name}: fewer than 99% of elements satisfy mixed tolerance: {metrics}"
    assert maximum <= limit, f"{name}: maximum absolute error exceeds its limit: {metrics}"


def reference(q, k, v, raw_g, raw_beta, a_log, bias, lower_bound, state, starts, blocks):
    """Independent FP64 recurrence for Verify output and every record tensor."""
    q, k, v, raw_g, raw_beta, a_log, bias, state = (
        tensor.detach().to(device="cpu", dtype=torch.float64)
        for tensor in (q, k, v, raw_g, raw_beta, a_log, bias, state)
    )
    output = torch.zeros_like(v)
    records = {}
    heads, _, key_dim = state.shape[1:]
    for row, block in enumerate(blocks):
        if block == 0:
            continue
        current = state[block].clone()
        corrections, decays, normalized_keys = [], [], []
        for token in range(starts[row], starts[row + 1]):
            key, query = k[0, token], q[0, token]
            key_norm = torch.linalg.vector_norm(key, dim=-1, keepdim=True)
            query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
            key = key / torch.where(key_norm == 0, 1.0, key_norm)
            query = query / torch.where(query_norm == 0, 1.0, query_norm) * key_dim**-0.5
            gate_input = raw_g[0, token] + bias.view(heads, key_dim)
            a = a_log.view(heads, 1).exp()
            if lower_bound is None:
                gate = -a * torch.nn.functional.softplus(gate_input)
            else:
                gate = lower_bound * torch.sigmoid(a * gate_input)
            decay = gate.exp()
            current = current * decay[:, None, :]
            correction = raw_beta[0, token].sigmoid()[:, None] * (v[0, token] - (current * key[:, None, :]).sum(-1))
            corrections.append(correction)
            decays.append(decay)
            normalized_keys.append(key)
            current = current + correction[:, :, None] * key[:, None, :]
            output[0, token] = (current * query[:, None, :]).sum(-1)
        if corrections:
            span = slice(starts[row], starts[row + 1])
            records[block] = (
                torch.stack(corrections, dim=1),
                torch.cat((k[0, span], raw_g[0, span]), dim=-1).transpose(0, 1),
                torch.stack(decays, dim=1),
                torch.stack(normalized_keys, dim=1),
            )
    return output, records


@pytest.fixture(autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield current_workspace_manager()
    torch.npu.synchronize()
    reset_workspace_manager()


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize(
    "batch,heads,window,lower,ragged,packed,store_raw,strided,scale",
    [
        (6, 96, 4, -5.0, False, True, False, False, 1.0),
        (8, 96, 4, -5.0, True, True, False, True, 1.0),
        (1, 3, 4, None, False, False, True, False, 1e-18),
        (4, 12, 8, None, True, True, True, True, 1e-3),
        (1, 1, 4, -5.0, False, False, False, False, 1.0),
        (1, 128, 8, -5.0, False, True, False, False, 1.0),
    ],
)
@torch.inference_mode()
def test_parallel_verify_outputs_and_records(
    batch, heads, window, lower, ragged, packed, store_raw, strided, scale, graph_mode, record_property
):
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    device, dim, capacity, sentinel = torch.device("npu", 0), 128, batch + 2, -31.0
    lengths = [window] * batch
    if ragged:
        lengths[-2:] = [0, 1]
        if batch == 4:
            lengths[1] = 3
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    blocks = list(range(1, batch + 1))
    if ragged:
        blocks[-2:] = [0, 0]
    offsets = torch.tensor(starts, dtype=torch.int32, device=device)
    index_storage = torch.zeros((batch, window if strided else 1), dtype=torch.int32, device=device)
    indices = index_storage[:, 0]
    indices.copy_(torch.tensor(blocks, device=device, dtype=torch.int32))
    if packed:
        projection = torch.randn(1, starts[-1], 3 * heads, dim, dtype=torch.bfloat16, device=device)
        q, k, v = projection.split(heads, dim=2)
    else:
        q, k, v = (torch.randn(1, starts[-1], heads, dim, dtype=torch.bfloat16, device=device) for _ in range(3))
    gate_storage = torch.randn(1, starts[-1], heads * (2 if strided else 1), dim, dtype=torch.bfloat16, device=device)
    gate = gate_storage[:, :, :heads]
    if lower is None:
        gate.mul_(12)
    q[:, 0].zero_()
    k[:, -1].zero_()
    q.mul_(scale)
    k.mul_(scale)
    beta = torch.randn(1, starts[-1], heads, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(heads, device=device) * 0.1
    bias = torch.randn(heads * dim, device=device) * 0.1
    row_stride = heads * dim * dim + (dim if strided else 0)
    storage = torch.randn(batch + 3, row_stride, device=device) * 0.05
    original_storage = storage.clone()
    state = storage.as_strided((batch + 3, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    initial_state = state.clone()
    correction = torch.full((capacity, heads, window, dim), sentinel, device=device)
    kg = torch.full((capacity, heads, window, 2 * dim), sentinel, dtype=q.dtype, device=device)
    decay = torch.full_like(kg[..., :dim].contiguous(), sentinel)
    normalized_key = torch.full_like(decay, sentinel)
    output = torch.full(v.shape, sentinel, dtype=q.dtype, device=device)
    owner = KDAParallelVerify(capacity, heads, window, device)

    def verify():
        return kda_recoverssm_verify(
            q,
            k,
            v,
            gate,
            beta,
            a_log,
            bias,
            lower,
            state,
            correction,
            kg,
            offsets,
            indices,
            window,
            out=output,
            decay_cache=decay,
            normalized_key_cache=normalized_key,
            store_raw_gate=store_raw,
            parallel_verify=owner,
        )

    assert verify() is output
    assert owner.kernel is not None and len(owner.kernel._compiled_cache) == 1
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            verify()
    for replay in range(2):
        if replay:
            q.mul_(-0.5)
            blocks = list(reversed(blocks))
            indices.copy_(torch.tensor(blocks, device=device, dtype=torch.int32))
        for buffer in (correction, kg, decay, normalized_key, output):
            buffer.fill_(sentinel)
        if graph is not None:
            graph.replay()
        else:
            verify()
        torch.npu.synchronize()
        golden, records = reference(q, k, v, gate, beta, a_log, bias, lower, initial_state, starts, blocks)
        assert_accuracy(output, golden, record_property, f"replay{replay}/output")
        torch.testing.assert_close(storage, original_storage, rtol=0, atol=0)
        for row, block in enumerate(blocks):
            length = lengths[row]
            if block > 0 and length:
                token_slice = slice(starts[row], starts[row + 1])
                assert_accuracy(
                    correction[row, :, :length],
                    records[block][0],
                    record_property,
                    f"replay{replay}/row{row}/correction",
                )
                assert_accuracy(
                    decay[row, :, :length], records[block][2], record_property, f"replay{replay}/row{row}/decay"
                )
                assert_accuracy(
                    normalized_key[row, :, :length],
                    records[block][3],
                    record_property,
                    f"replay{replay}/row{row}/normalized_key",
                )
                torch.testing.assert_close(kg[row, :, :length, :dim], k[0, token_slice].transpose(0, 1), rtol=0, atol=0)
                if store_raw:
                    torch.testing.assert_close(
                        kg[row, :, :length, dim:], gate[0, token_slice].transpose(0, 1), rtol=0, atol=0
                    )
            else:
                length = 0
            for buffer in (correction, kg, decay, normalized_key):
                assert torch.all(buffer[row, :, length:] == sentinel)
        for buffer in (correction, kg, decay, normalized_key):
            assert torch.all(buffer[batch:] == sentinel)
        if not store_raw:
            assert torch.all(kg[..., dim:] == sentinel)
    assert len(owner.kernel._compiled_cache) == 1

    # Reusing the same captured kernel with only null pages must not wait on a
    # missing producer or overwrite any of the request records.
    indices.zero_()
    for buffer in (correction, kg, decay, normalized_key):
        buffer.fill_(sentinel)
    if graph is not None:
        graph.replay()
    else:
        verify()
    torch.npu.synchronize()
    assert torch.count_nonzero(output) == 0
    for buffer in (correction, kg, decay, normalized_key):
        assert torch.all(buffer == sentinel)


@pytest.mark.parametrize("window", [4, 8])
@torch.inference_mode()
def test_multilayer_shared_workspace_graph_replay(window, worker_workspace, record_property):
    """Later layers may overwrite scratch, but never earlier layers' records."""
    torch.manual_seed(71942)
    device, batch, heads, dim, capacity = torch.device("npu", 0), 2, 96, 128, 4
    sentinel, lower = -31.0, -5.0
    starts = list(range(0, (batch + 1) * window, window))
    offsets = torch.tensor(starts, dtype=torch.int32, device=device)
    indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    calls, owners, inputs = [], [], []
    kernels = {}

    # Different checkpoints, inputs and persistent records share one scratch.
    for _ in range(3):
        packed = torch.randn(1, batch * window, 3 * heads, dim, dtype=torch.bfloat16, device=device)
        q, k, v = packed.split(heads, dim=2)
        gate = torch.randn_like(q)
        beta = torch.randn(1, batch * window, heads, dtype=q.dtype, device=device)
        a_log = torch.randn(heads, device=device) * 0.1
        bias = torch.randn(heads * dim, device=device) * 0.1
        state = torch.randn(batch + 3, heads, dim, dim, device=device) * 0.05
        initial = state.clone()
        shape = (capacity, heads, window, dim)
        correction = torch.empty(shape, device=device)
        kg = torch.empty(*shape[:-1], 2 * dim, dtype=q.dtype, device=device)
        decay = torch.empty(shape, dtype=q.dtype, device=device)
        normalized_key = torch.empty_like(decay)
        output = torch.empty_like(v)
        owner = KDAParallelVerify(capacity, heads, window, device)
        owner.bind(state, kernels)
        owners.append(owner)
        inputs.append((q, k, v, gate, beta, a_log, bias, initial))
        calls.append(
            dict(
                q=q,
                k=k,
                v=v,
                raw_g=gate,
                raw_beta=beta,
                A_log=a_log,
                dt_bias=bias,
                lower_bound=lower,
                checkpoint_state=state,
                correction_cache=correction,
                kg_cache=kg,
                query_start_loc=offsets,
                state_indices=indices,
                spec_query_len=window,
                out=output,
                decay_cache=decay,
                normalized_key_cache=normalized_key,
                store_raw_gate=False,
                parallel_verify=owner,
            )
        )
    assert len(kernels) == 1

    # All layers bind the same persistent buffers before graph capture.
    shared = owners[0]._workspace()
    pointers = tuple(t.data_ptr() for t in shared)
    for owner, call in zip(owners, calls):
        assert tuple(t.data_ptr() for t in owner._workspace()) == pointers
        kda_recoverssm_verify(**call)
    assert len(owners[0].kernel._compiled_cache) == 1
    worker_workspace.lock()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for call in calls:
            kda_recoverssm_verify(**call)

    # Replay with changed values/pages, including a null request. Poisoning the
    # shared scratch ensures no layer depends on another layer's old contents.
    for replay, blocks in enumerate(([1, 2], [0, 1], [2, 1])):
        indices.copy_(torch.tensor(blocks, dtype=torch.int32, device=device))
        for call, values in zip(calls, inputs):
            call["checkpoint_state"].copy_(values[-1])
            values[0].mul_(-0.5)
            values[4].add_(0.125)
            for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache", "out"):
                call[name].fill_(sentinel)
        for tensor in shared:
            tensor.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        for layer_id, (call, values) in enumerate(zip(calls, inputs)):
            q, k, v, gate, beta, a_log, bias, initial = values
            expected, records = reference(q, k, v, gate, beta, a_log, bias, lower, initial, starts, blocks)
            prefix = f"replay{replay}/layer{layer_id}"
            assert_accuracy(call["out"], expected, record_property, prefix + "/output")
            torch.testing.assert_close(call["checkpoint_state"], initial, rtol=0, atol=0)
            for row, block in enumerate(blocks):
                if block > 0:
                    assert_accuracy(
                        call["correction_cache"][row], records[block][0], record_property, prefix + "/correction"
                    )
                    for name, record in (
                        ("decay_cache", records[block][2]),
                        ("normalized_key_cache", records[block][3]),
                    ):
                        assert_accuracy(call[name][row], record, record_property, prefix + "/" + name)
                    torch.testing.assert_close(
                        call["kg_cache"][row, :, :, :dim],
                        k[0, starts[row] : starts[row + 1]].transpose(0, 1),
                        rtol=0,
                        atol=0,
                    )
                else:
                    for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache"):
                        assert torch.all(call[name][row] == sentinel)
            for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache"):
                assert torch.all(call[name][batch:] == sentinel)
            assert torch.all(call["kg_cache"][..., dim:] == sentinel)
        assert all(tuple(t.data_ptr() for t in owner._workspace()) == pointers for owner in owners)
        assert len(owners[0].kernel._compiled_cache) == 1
    graph.reset()


def _make_first_kda_step(heads):
    """Bind a real Kimi Verify hook without loading model weights."""
    device = torch.device("npu", 0)
    batch, window, dim = 3, 4, 128
    lengths = (4, 3, 1)
    tokens = sum(lengths)
    owner = kda_verify.KDAParallelVerify(batch, heads, window, device)

    def fallback(*_args, **_kwargs):
        pytest.fail("The first warmed KDA Verify step must not fall back")

    # A full extra row per checkpoint page exercises KV padding in the key.
    row_stride = heads * dim * dim + dim
    storage = torch.full((batch + 1, row_stride), -99.0, device=device)
    checkpoint = storage.as_strided((batch + 1, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    checkpoint.zero_()
    layer = SimpleNamespace(
        _kda_verify=kda_verify.KDARecoverSSMVerify(owner, fallback),
        kv_cache=(None, checkpoint),
        gate_lower_bound=-5.0,
    )
    layer.register_post_kv_init_warmup = AscendKimiK3DeltaAttention.register_post_kv_init_warmup.__get__(layer)
    registry = JitWarmupRegistry(None)
    packed = torch.zeros(1, tokens, 3 * heads, dim, dtype=torch.bfloat16, device=device)
    q, k, v = packed.split(heads, dim=2)
    q[..., 0] = k[..., 0] = 1
    values = (torch.arange(tokens * heads * dim).reshape(1, tokens, heads, dim) % 9).to(torch.bfloat16) / 16
    v.copy_(values)
    record_shape = (batch, heads, window, dim)
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)[:, None].expand(-1, window).contiguous()
    starts = torch.tensor([0, 4, 7, 8], dtype=torch.int32, device=device)
    args = (
        q,
        k,
        v,
        torch.zeros_like(q),
        torch.zeros(1, tokens, heads, dtype=q.dtype, device=device),
        torch.zeros(heads, device=device),
        torch.zeros(heads * dim, device=device),
        -5.0,
        checkpoint,
        torch.empty(record_shape, device=device),
        torch.empty(*record_shape[:-1], 2 * dim, dtype=q.dtype, device=device),
        starts,
        indices[:, 0],
        window,
    )
    kwargs = dict(
        decay_cache=torch.empty(record_shape, dtype=q.dtype, device=device),
        normalized_key_cache=torch.empty(record_shape, dtype=q.dtype, device=device),
        store_raw_gate=False,
    )
    # Q/K are unit vectors; the FP64 recurrence reduces to a vector per request.
    expected = torch.empty_like(values, dtype=torch.float64)
    offset = 0
    for length in lengths:
        state = torch.zeros(heads, dim, dtype=torch.float64)
        for token in range(offset, offset + length):
            state = 0.5 * math.exp(-2.5) * state + 0.5 * values[0, token].double()
            expected[0, token] = state / math.sqrt(dim)
        offset += length
    return registry, layer, args, kwargs, expected, storage


@pytest.mark.parametrize("heads", [3, 96])
def test_kda_first_spec_step_after_kv_init(heads, worker_workspace, monkeypatch, record_property):
    """Record actual SKU/key coverage on both 950PR and 950DT CI runners."""
    registry, layer, args, kwargs, expected, checkpoint_storage = _make_first_kda_step(heads)
    checkpoint_before = checkpoint_storage.clone()
    with registry.activate():
        layer.register_post_kv_init_warmup({})
    registry.warmup()
    owner = layer._kda_verify.owner
    warmed_keys = set(owner.kernel._compiled_cache)
    assert len(warmed_keys) == 2 * owner.capacity
    assert owner.kernel.layout.state_row_stride == heads * 128 + 1
    observed = []
    executor = owner.kernel.executor

    def observe(key):
        observed.append(key)
        assert key in warmed_keys, f"First-step key was not warmed: {key}"
        return executor(key)

    def unexpected_compile(*_args, **_kwargs):
        pytest.fail("First speculative step must reuse startup executors")

    monkeypatch.setattr(owner.kernel, "executor", observe)
    monkeypatch.setattr(owner.kernel, "compile", unexpected_compile)
    worker_workspace.lock()
    graph = torch.npu.NPUGraph()
    # The first operator launch is capture, after the production layer hook
    # and registry compilation; there is no eager launch to fill a missing key.
    with torch.npu.graph(graph):
        output = layer._kda_verify(*args, **kwargs)
    address = output.data_ptr()
    initial_values = args[2].clone()
    for scale in (1, -1):
        args[2].copy_(initial_values * scale)
        output.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        actual = output.cpu().double()
        error = (actual - expected * scale).abs()
        assert (error <= 2**-6 + 2**-6 * expected.abs()).double().mean() >= 0.99
        assert error.max() <= 1
        assert output.data_ptr() == address
        assert owner.output(args[2]).data_ptr() == address
        assert torch.equal(checkpoint_storage, checkpoint_before)
    assert observed == [kda_verify.VerifyCompileKey(3, True, 4, heads * 128, True, False)]
    assert set(owner.kernel._compiled_cache) == warmed_keys
    metadata = dict(
        device=torch.npu.get_device_properties(0).name,
        layout={**asdict(owner.kernel.layout), "device": str(owner.device)},
        runtime_keys=[asdict(key) for key in observed],
        warmed_keys=[asdict(key) for key in sorted(warmed_keys, key=lambda key: (key.batch, key.index_stride))],
        runtime_compilations=0,
        fallback_calls=0,
        output_address=address,
    )
    record_property("kda_first_spec_step", json.dumps(metadata))
    print(json.dumps(metadata), flush=True)
