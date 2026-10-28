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
        events.append(("contiguous", current[0], tensor.data_ptr(), tensor.is_contiguous()))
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
        if isinstance(n, ast.FunctionDef) and n.name in ("_postprocess_bfg", "_run_overlapped_qkv_bfg")
    ]
    recurrent_tree = ast.parse((ROOT / "vllm_ascend/ops/kda.py").read_text())
    recurrent = next(n for n in recurrent_tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_recurrent_kda")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, *methods, recurrent], type_ignores=[])), "kda.py", "exec"
        ),
        scope,
    )
    model = SimpleNamespace(head_dim=128, _fused_bfg_output_sizes=(12, 1536, 1536))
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
def test_gate_materialization_precedes_aux_join_and_recurrent_reuses_storage(runtime, tokens):
    model = runtime.model
    hidden = torch.randn(tokens, 8, dtype=torch.bfloat16)
    model._quantize_fused_qkv = lambda value: value
    model._matmul_fused_qkv = lambda value: runtime.events.append("qkv_matmul") or value
    for iteration in range(2):
        packed = torch.randn(tokens, 3084, dtype=torch.bfloat16) + iteration
        model._project_bfg = lambda value, packed=packed: packed
        runtime.events.clear()
        _, beta, gate, output_gate = runtime.scope["_run_overlapped_qkv_bfg"](model, hidden)
        assert gate.is_contiguous()
        torch.testing.assert_close(gate, packed[:, 12:1548].reshape(1, tokens, 12, 128), rtol=0, atol=0)
        torch.testing.assert_close(output_gate, packed[:, 1548:].reshape(tokens, 12, 128), rtol=0, atol=0)
        torch.testing.assert_close(beta, packed[:, :12].float().sigmoid().unsqueeze(0), rtol=0, atol=0)
        copies = [i for i, event in enumerate(runtime.events) if isinstance(event, tuple) and event[0] == "contiguous"]
        assert len(copies) == 1
        assert runtime.events[copies[0]][1] == "aux"
        assert runtime.events[copies[0]][3] is (tokens == 1)
        assert runtime.events.index("qkv_matmul") < copies[0]
        assert ("record", gate.data_ptr(), "main") in runtime.events
        assert runtime.events[-1].startswith("main:wait:aux:event:")
        before = len(runtime.events)
        result = consume_gate(runtime, gate, beta)
        assert result.data_ptr() == gate.data_ptr()
        assert all(
            event[3] for event in runtime.events[before:] if isinstance(event, tuple) and event[0] == "contiguous"
        )


def test_non_bfg_caller_keeps_recurrent_gate_materialization(runtime):
    packed = torch.randn(4, 3084, dtype=torch.bfloat16)
    gate = packed[:, 12:1548].reshape(1, 4, 12, 128)
    assert not gate.is_contiguous()
    result = consume_gate(runtime, gate, torch.zeros(1, 4, 12))
    assert result.is_contiguous() and result.data_ptr() != gate.data_ptr()
    torch.testing.assert_close(result, gate, rtol=0, atol=0)
