# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensor and stream-order checks; these do not execute NPU kernels."""

import ast
import contextlib
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def load_methods(scope):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/sfa_v1.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendSFAImpl")
    owner.bases = []
    owner.body = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_prepare_output_gate", "forward"}
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, owner], type_ignores=[]))
    exec(compile(module, str(source), "exec"), scope)
    return scope["AscendSFAImpl"]()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [0, 3, 8])
def test_cpu_gate_preserves_projection_and_sigmoid(dtype, tokens):
    impl = load_methods({"torch": torch})
    hidden = torch.randn(tokens, 12, dtype=dtype)[:, ::2]
    original = hidden.clone()
    weight = torch.randn(4, 6, dtype=dtype)

    def project(x):
        assert x.is_contiguous()
        return x @ weight.T, None

    impl.g_proj = Mock(side_effect=project)
    gate, ready = impl._prepare_output_gate(hidden)
    torch.testing.assert_close(gate, torch.sigmoid(hidden @ weight.T))
    torch.testing.assert_close(hidden, original)
    assert ready is None
    impl.g_proj.assert_called_once()


def test_aux_gate_waits_for_input_and_tracks_cross_stream_lifetime_per_call():
    trace = []

    class Stream:
        def __init__(self, name):
            self.name = name
            self.counter = 0

        def record_event(self):
            self.counter += 1
            event = f"{self.name}:{self.counter}"
            trace.append(("record", event))
            return event

        def wait_event(self, event):
            trace.append(("wait", self.name, event))

    class Tensor:
        is_npu = True

        def __init__(self, name):
            self.name = name

        def contiguous(self):
            trace.append(("contiguous", self.name))
            return self

        def record_stream(self, stream):
            trace.append(("lifetime", self.name, stream.name))

    @contextlib.contextmanager
    def switch(stream):
        trace.append(("enter", stream.name))
        yield
        trace.append(("exit", stream.name))

    main, aux = Stream("main"), Stream("gate")

    def project(x):
        trace.append(("g_proj", x.name))
        return Tensor(f"logits:{x.name}"), None

    def sigmoid(x):
        trace.append(("sigmoid", x.name))
        return Tensor(f"sigmoid:{x.name}")

    impl = load_methods(
        {
            "torch": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: main), sigmoid=sigmoid),
            "attention_calculation_stream": lambda: aux,
            "npu_stream_switch": switch,
        }
    )
    impl.g_proj = project
    events = []
    for batch in (1, 2):
        hidden = Tensor(f"hidden:{batch}")
        gate, ready = impl._prepare_output_gate(hidden)
        events.append(ready)
        assert trace[-10:] == [
            ("record", f"main:{batch}"),
            ("lifetime", hidden.name, "gate"),
            ("enter", "gate"),
            ("wait", "gate", f"main:{batch}"),
            ("contiguous", hidden.name),
            ("g_proj", hidden.name),
            ("sigmoid", f"logits:{hidden.name}"),
            ("record", ready),
            ("exit", "gate"),
            ("lifetime", gate.name, "main"),
        ]
        assert ("wait", "main", ready) not in trace  # Forward joins only at the consumer.
    assert events == ["gate:1", "gate:2"]
    assert trace[:10] == [
        ("record", "main:1"),
        ("lifetime", "hidden:1", "gate"),
        ("enter", "gate"),
        ("wait", "gate", "main:1"),
        ("contiguous", "hidden:1"),
        ("g_proj", "hidden:1"),
        ("sigmoid", "logits:hidden:1"),
        ("record", "gate:1"),
        ("exit", "gate"),
        ("lifetime", "sigmoid:logits:hidden:1", "main"),
    ]


class PreprocessType(Enum):
    NATIVE = 0
    PROLOG_V3 = 1
    MLAPO = 2


@pytest.mark.parametrize("preprocess", list(PreprocessType))
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("gated,has_query", [(False, True), (True, True), (True, False)])
def test_forward_starts_gate_after_token_preparation_and_joins_after_attention(
    preprocess, sequence_parallel, gated, has_query
):
    trace = []
    main = SimpleNamespace(wait_event=lambda event: trace.append(("wait", event)))
    torch_api = SimpleNamespace(
        npu=SimpleNamespace(current_stream=lambda: main),
        sigmoid=torch.sigmoid,
        Tensor=torch.Tensor,
    )
    impl = load_methods(
        {
            "torch": torch_api,
            "PreprocessType": PreprocessType,
            "MLAPO_MAX_SUPPORTED_TOKENS": 1024,
            "wait_for_kv_layer_from_connector": lambda *_: trace.append("kv_wait"),
            "notify_kv_cache_written": lambda *_: trace.append("kv_notify"),
            "attention_transfer_window": contextlib.nullcontext,
            "maybe_save_kv_layer_to_connector": lambda *_: None,
            "_int64_kv_slots": lambda slots, _: slots.to(torch.int64),
        }
    )
    hidden = torch.randn(6, 4)
    n = 4
    prepared = hidden[:n] + 2
    gate_input = prepared if preprocess == PreprocessType.NATIVE else hidden[:n]
    projected_attention = torch.randn(n, 4)
    expected_attention = projected_attention.clone() if has_query else torch.zeros(n, 4)
    expected = expected_attention * torch.sigmoid(gate_input) if gated else expected_attention
    impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim = 2
    impl.q_lora_rank = impl.kv_lora_rank = 2
    impl.local_num_heads, impl.v_head_dim = 1, 4
    impl.preprocess_type = preprocess
    impl.g_proj = Mock() if gated else None
    impl.runtime_has_indexer, impl.skip_topk = False, True
    impl.layerwise_kv_cache_hook, impl.layer_name = None, "layer"
    impl._compose_sfa_kv_cache = lambda cache: cache
    slots = torch.arange(n)
    impl._get_sfa_kv_slot_mapping = lambda _: slots
    impl._get_indexer_attn_metadata = lambda: None
    impl._get_parallel_forward_context = lambda *_: SimpleNamespace(
        actual_seq_lengths_query=None,
        actual_seq_lengths_key=None,
        gather_full_o_proj=False,
        kv_slot_mapping=slots,
        topk_num_tokens=n,
    )
    impl._use_parallel_prolog_v3 = lambda: False

    def prepare(*_):
        trace.append("prepare_tokens")
        return prepared

    impl._prepare_sequence_parallel_hidden_states = impl._prepare_native_hidden_states = prepare

    def start_gate(x):
        trace.append("start_gate")
        torch.testing.assert_close(x, gate_input)
        return torch.sigmoid(x), "gate_ready"

    impl._prepare_output_gate = start_gate

    def native_project(x):
        trace.append("native_project")
        return torch.cat((x[:, :2], x), dim=-1), None

    impl.fused_qkv_a_proj, impl.q_a_layernorm = native_project, lambda x: x
    impl.exec_kv = lambda *_: (None, None)
    impl._prepare_kv_for_parallel = lambda *_: (None, [])
    impl._q_proj_and_k_up_proj = lambda _: (torch.ones(n, 1, 2), torch.ones(n, 1, 2))
    impl.rope_single = lambda x, *_: x
    impl._record_query_gather_context = lambda *_: None
    impl._store_parallel_kv = lambda *_: (None, None)

    def fused_project(**kwargs):
        trace.append("fused_project")
        return kwargs["hidden_states"], torch.ones(n, 1, 2), torch.ones(n, 1, 2), None

    impl._sfa_preprocess_prolog_v3 = impl._sfa_preprocess_mlapo = fused_project
    impl._get_indexcache_topk_indices = lambda _: torch.zeros(n, 1, dtype=torch.int32)
    impl._execute_sparse_flash_attention_process = lambda *_: torch.ones(n, 1, 2)

    def v_up(_):
        trace.append("v_up")
        return projected_attention.clone()

    impl._v_up_proj = v_up

    def o_proj(attention, output, *_):
        trace.append("o_proj")
        torch.testing.assert_close(attention, expected)
        output[:n].copy_(attention)

    impl._finalize_o_proj = impl._finalize_sequence_parallel_o_proj = o_proj
    metadata = SimpleNamespace(num_input_tokens=n, num_actual_tokens=n if has_query else 0, cos=None, sin=None)
    output = torch.zeros_like(hidden)
    impl.forward(
        "layer", hidden, (torch.empty(0),), metadata, output=output, input_is_sequence_parallel=sequence_parallel
    )
    torch.testing.assert_close(output[:n], expected)
    if gated:
        projection = "native_project" if preprocess == PreprocessType.NATIVE else "fused_project"
        assert trace.index("start_gate") < trace.index(projection)
        if preprocess == PreprocessType.NATIVE:
            assert trace.index("prepare_tokens") < trace.index("start_gate")
        if has_query:
            assert trace.index("v_up") < trace.index(("wait", "gate_ready"))
        assert trace.index(("wait", "gate_ready")) < trace.index("o_proj")
    else:
        assert "start_gate" not in trace
        assert not any(isinstance(event, tuple) and event[0] == "wait" for event in trace)
