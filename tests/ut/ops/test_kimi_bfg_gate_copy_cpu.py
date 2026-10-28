# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run production BFG submission/packing on CPU with NPU streams simulated.

This verifies placement and tensor lifetimes, not NPU concurrency or latency.
Run with --confcutdir=tests/ut/ops.
"""

import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def runtime(monkeypatch):
    events = []
    current = ["main"]

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            event = f"{self.name}:event:{len(events)}"
            events.append(event)
            return event

        def wait_event(self, event):
            events.append(f"{self.name}:wait:{event}")

    main, aux = Stream("main"), Stream("aux")

    @contextmanager
    def stream(selected):
        old = current[0]
        current[0] = selected.name
        yield
        current[0] = old

    contiguous = torch.Tensor.contiguous

    def copy_if_needed(tensor, *args, **kwargs):
        events.append(("contiguous", current[0], tensor.data_ptr(), tensor.is_contiguous(), tuple(tensor.shape)))
        return contiguous(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", copy_if_needed)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda tensor, selected: events.append(("record", tensor.data_ptr(), selected.name)),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: main), raising=False)
    scope = dict(torch=torch, rearrange=rearrange, npu_stream_switch=stream, _kda_bfg_stream=lambda: aux)
    tree = ast.parse((ROOT / "vllm_ascend/ops/kimi_kda.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendKimiK3DeltaAttention")
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_postprocess_bfg", "_run_overlapped_qkv_bfg", "_forward")
    ]
    for method in methods:
        method.decorator_list = []
    recurrent_tree = ast.parse((ROOT / "vllm_ascend/ops/kda.py").read_text())
    recurrent = next(n for n in recurrent_tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_recurrent_kda")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, *methods, recurrent], type_ignores=[])), "kda.py", "exec"
        ),
        scope,
    )
    model = SimpleNamespace(head_dim=128, _fused_bfg_output_sizes=(12, 1536, 1536), uses_mixed_projection=True)
    model._postprocess_bfg = lambda packed: scope["_postprocess_bfg"](model, packed)
    scope["recurrent_kda"] = lambda q, k, v, gate, *args, **kwargs: (gate, None)
    return SimpleNamespace(model=model, scope=scope, events=events)


def consume_gate(runtime, gate, beta):
    q = torch.empty_like(gate)
    return runtime.scope["run_recurrent_kda"](
        q,
        q,
        q,
        gate,
        beta,
        torch.empty(0),
        torch.empty(0),
        torch.empty(0),
        torch.zeros(12),
        torch.zeros(1536),
        lower_bound=-5.0,
    )


@pytest.mark.parametrize("tokens", [1, 4, 128])
def test_projection_keeps_strided_gate_until_runtime_metadata(runtime, tokens):
    model = runtime.model
    hidden = torch.randn(tokens, 8, dtype=torch.bfloat16)
    model._quantize_fused_qkv = lambda value: value
    model._matmul_fused_qkv = lambda value: runtime.events.append("qkv_matmul") or value
    packed = torch.randn(tokens, 3084, dtype=torch.bfloat16)
    model._project_bfg = lambda value: packed
    _, beta, gate, output_gate = runtime.scope["_run_overlapped_qkv_bfg"](model, hidden)
    torch.testing.assert_close(gate, packed[:, 12:1548].reshape(1, tokens, 12, 128), rtol=0, atol=0)
    torch.testing.assert_close(output_gate, packed[:, 1548:].reshape(tokens, 12, 128), rtol=0, atol=0)
    torch.testing.assert_close(beta, packed[:, :12].float().sigmoid().unsqueeze(0), rtol=0, atol=0)
    assert not any(isinstance(event, tuple) and event[0] == "contiguous" for event in runtime.events)
    assert ("record", gate.data_ptr(), "main") in runtime.events
    assert runtime.events[-1].startswith("main:wait:aux:event:")


def test_non_bfg_caller_keeps_recurrent_gate_materialization(runtime):
    packed = torch.randn(4, 3084, dtype=torch.bfloat16)
    gate = packed[:, 12:1548].reshape(1, 4, 12, 128)
    assert not gate.is_contiguous()
    result = consume_gate(runtime, gate, torch.zeros(1, 4, 12))
    assert result.is_contiguous() and result.data_ptr() != gate.data_ptr()
    torch.testing.assert_close(result, gate, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["spec", "decode", "mixed", "prefill", "idle"])
@pytest.mark.parametrize("live", [0, 1, 4])
@pytest.mark.parametrize("contiguous", [False, True])
def test_forward_only_packs_consumed_live_gate(runtime, mode, live, contiguous):
    exercise_forward(runtime, mode, live, contiguous)


def exercise_forward(runtime, mode, live, contiguous, *, fail_conv=False, mixed_projection=True):
    capacity, heads, dim = 8, 12, 128
    conv = SimpleNamespace(query_start_loc=None, cache_indices=None, num_accepted_tokens=None, initial_state_mode=None)
    spec = mode in ("spec", "mixed")
    metadata = SimpleNamespace(
        num_actual_tokens=live,
        num_prefills=int(mode == "prefill"),
        num_decodes=int(mode in ("decode", "mixed")),
        num_decode_tokens=live,
        spec_sequence_masks=torch.ones(1) if spec else None,
        spec_token_indx=torch.arange(0, live, 2),
        non_spec_token_indx=torch.arange(1, max(live, 1), 2),
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv),
        non_spec_decode_metadata=SimpleNamespace(causal_conv1d=conv),
        non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=None),
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        non_spec_query_start_loc=torch.zeros(2),
        non_spec_state_indices_tensor=torch.zeros(1),
        prefill_state_indices=torch.zeros(1),
        prefill_has_initial_state=torch.ones(1),
    )
    metadata.spec_query_start_loc = torch.zeros(2)
    metadata.spec_state_indices_tensor = torch.zeros(1)
    runtime.scope.update(
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"kda": metadata}),
        GDNAttentionMetadata=SimpleNamespace,
        wait_for_kv_layer_from_connector=lambda *a: None,
        record_attention_compute_start=lambda: None,
        maybe_save_kv_layer_to_connector=lambda *a: None,
        _prepare_beta=lambda beta, num_tokens, **kwargs: beta[:, :num_tokens],
        _PACKED_CONV_WEIGHT_NAME="conv",
    )
    packed = torch.randn(capacity, 3084, dtype=torch.bfloat16)
    gate = packed[:, 12:1548].reshape(1, capacity, heads, dim)
    if contiguous:
        gate = gate.contiguous()
    expected = gate[:, :live].clone()
    consumed = []

    def convolution(x, *args, **kwargs):
        runtime.events.append("conv")
        if fail_conv:
            raise RuntimeError("conv failed")
        return x

    def consumer(q, k, v, raw_gate, beta, *args, **kwargs):
        runtime.events.append("consumer")
        # Exercise the unchanged production consumer contiguous operation.
        result = consume_gate(runtime, raw_gate, beta)
        consumed.append(result)
        return torch.zeros_like(result)

    def norm(x, gate, *, out):
        out.zero_()

    model = SimpleNamespace(
        prefix="kda",
        head_dim=dim,
        num_spec=3,
        uses_mixed_projection=mixed_projection,
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        get_parameter=lambda name: torch.zeros(1),
        _run_causal_conv1d=convolution,
        _run_recurrent=consumer,
        _run_prefill=consumer,
        o_norm=SimpleNamespace(forward_oot=norm),
    )
    output = torch.full((1, capacity, heads, dim), float("nan"), dtype=torch.bfloat16)
    runtime.events.clear()
    args = (
        model,
        torch.zeros(capacity, 3 * heads * dim),
        gate,
        torch.zeros(capacity, heads, dim),
        torch.zeros(1, capacity, heads),
        output,
    )
    if fail_conv:
        with pytest.raises(RuntimeError, match="conv failed"):
            runtime.scope["_forward"](*args)
    else:
        runtime.scope["_forward"](*args)
        assert output.shape == (1, capacity, heads, dim)
        assert torch.equal(output, torch.zeros_like(output))
    copies = [
        (i, event)
        for i, event in enumerate(runtime.events)
        if isinstance(event, tuple) and event[0] == "contiguous" and not event[3]
    ]
    expected_copy = mixed_projection and not contiguous and live > 1 and mode not in ("mixed", "idle")
    aux_copies = [(i, event) for i, event in copies if event[1] == "aux"]
    assert len(aux_copies) == int(expected_copy)
    waits = [i for i, event in enumerate(runtime.events) if isinstance(event, str) and event.startswith("main:wait:")]
    assert len(waits) == int(expected_copy)
    if expected_copy:
        copy_index, copy_event = aux_copies[0]
        assert copy_event[4] == (1, live, heads, dim)
        assert copy_index < runtime.events.index("conv") < waits[0]
        assert ("record", gate.data_ptr(), "aux") in runtime.events
        if not fail_conv:
            assert waits[0] < runtime.events.index("consumer")
            assert ("record", consumed[0].data_ptr(), "main") in runtime.events
            assert len(copies) == 1
    elif mixed_projection:
        assert not any(isinstance(event, str) and ":event:" in event for event in runtime.events)
    if not fail_conv and consumed:
        if mode == "mixed":
            torch.testing.assert_close(consumed[0], expected.index_select(1, metadata.spec_token_indx))
            if live > 1:
                torch.testing.assert_close(consumed[1], expected.index_select(1, metadata.non_spec_token_indx))
            assert not copies
        else:
            torch.testing.assert_close(consumed[0], expected)


@pytest.mark.parametrize("mode", ["spec", "decode", "prefill"])
def test_forward_joins_gate_copy_if_conv_raises(runtime, mode):
    exercise_forward(runtime, mode, 4, False, fail_conv=True)


def test_forward_without_mixed_projection_keeps_consumer_fallback(runtime):
    exercise_forward(runtime, "decode", 4, False, mixed_projection=False)
