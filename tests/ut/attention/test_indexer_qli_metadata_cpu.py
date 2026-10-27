# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU composition checks; these do not measure or execute NPU kernels."""

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
INDEXER = "vllm_ascend/attention/indexer.py"
DEVICE = "vllm_ascend/device/device_op.py"


def load_methods(path, owner, names, scope):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    cls.bases = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in cls.body} == set(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), path, "exec"), scope)
    return scope[owner]


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(context=SimpleNamespace())
    scope = {"torch": torch, "dataclass": dataclass, "get_forward_context": lambda: state.context}
    adaptor = load_methods(
        DEVICE, "A5DeviceAdaptor", ["build_indexer_local_metadata", "indexer_select_local_candidates"], scope
    )
    scope["DeviceOperator"] = adaptor
    backend = load_methods(INDEXER, "AscendSFAIndexerBackend", ["_get_local_qli_inputs"], scope)

    def metadata_kernel(*args, **kwargs):
        # Encode the input lengths so reuse of an old result is observable.
        return torch.cat((kwargs["cu_seqlens_q"].clone(), kwargs["seqused_k"].clone()))

    kernel = Mock(side_effect=metadata_kernel)
    candidates = Mock(return_value=(torch.empty(0), torch.empty(0)))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", kernel, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_local_candidates", candidates, raising=False)
    return SimpleNamespace(
        scope=scope, state=state, backend=backend, adaptor=adaptor, kernel=kernel, candidates=candidates
    )


def make_layer(runtime, name, heads=32, head_dim=128, topk=2048):
    layer = runtime.backend()
    layer.n_head, layer.head_dim, layer.topk_tokens = heads, head_dim, topk
    layer.k_cache = SimpleNamespace(prefix=name)
    return layer


def make_metadata(query_starts=(0, 2, 4), local_lengths=(31, 65), dtype=torch.int32):
    return SimpleNamespace(
        query_start_loc=torch.tensor(query_starts, dtype=dtype),
        actual_seq_lengths_key=torch.tensor(local_lengths, dtype=dtype),
    )


def test_24_layers_share_metadata_and_no_pad(runtime, monkeypatch):
    metadata = make_metadata()
    per_layer_metadata = {f"layer{i}": metadata for i in range(24)}
    pad = Mock(side_effect=AssertionError("query_start_loc already contains zero"))
    monkeypatch.setattr(torch.nn.functional, "pad", pad)
    outputs = [make_layer(runtime, name)._get_local_qli_inputs(per_layer_metadata[name]) for name in per_layer_metadata]
    runtime.kernel.assert_called_once()
    for query, seq, plan in outputs:
        assert query is metadata.query_start_loc and seq is metadata.actual_seq_lengths_key
        assert plan is outputs[0][2]
    assert runtime.kernel.call_args.args == (32, 1, 128, 2048, 1)
    assert runtime.kernel.call_args.kwargs | {} == {
        "cu_seqlens_q": metadata.query_start_loc,
        "seqused_k": metadata.actual_seq_lengths_key,
        "batch_size": 2,
        "max_seqlen_q": -1,
        "max_seqlen_k": -1,
        "layout_q": "TND",
        "layout_k": "PA_BBND",
        "mask_mode": 0,
        "cmp_ratio": 1,
    }
    pad.assert_not_called()


def test_warmup_then_capture_same_context_keeps_metadata_generation(runtime):
    metadata = make_metadata()
    first, second = make_layer(runtime, "first"), make_layer(runtime, "second")
    old = first._get_local_qli_inputs(metadata)[2]
    assert second._get_local_qli_inputs(metadata)[2] is old
    metadata.actual_seq_lengths_key.add_(8)
    new = first._get_local_qli_inputs(metadata)[2]
    assert second._get_local_qli_inputs(metadata)[2] is new
    assert runtime.kernel.call_count == 2 and new is not old
    torch.testing.assert_close(new[-2:], torch.tensor([39, 73], dtype=torch.int32))


def test_new_forward_skipping_previous_owner_does_not_reuse_stale_metadata(runtime):
    metadata = make_metadata()
    first, second = make_layer(runtime, "first"), make_layer(runtime, "second")
    old = first._get_local_qli_inputs(metadata)[2]
    runtime.state.context = SimpleNamespace()
    metadata.actual_seq_lengths_key.zero_()
    new = second._get_local_qli_inputs(metadata)[2]
    assert new is not old and runtime.kernel.call_count == 2
    torch.testing.assert_close(new[-2:], torch.zeros(2, dtype=torch.int32))


@pytest.mark.parametrize("change", ["heads", "head_dim", "topk", "query", "key", "draft"])
def test_distinct_contracts_do_not_share(runtime, change):
    metadata = make_metadata()
    first, second = make_layer(runtime, "first"), make_layer(runtime, "second")
    first._get_local_qli_inputs(metadata)
    if change == "heads":
        second.n_head = 64
    elif change == "head_dim":
        second.head_dim = 64
    elif change == "topk":
        second.topk_tokens = 1024
    elif change == "query":
        metadata.query_start_loc = torch.tensor([0, 1, 4], dtype=torch.int32)
    elif change == "key":
        metadata.actual_seq_lengths_key = torch.tensor([33, 0], dtype=torch.int32)
    else:
        # Same shapes and input storage, but a separate MTP metadata object.
        metadata = SimpleNamespace(**vars(metadata))
    second._get_local_qli_inputs(metadata)
    assert runtime.kernel.call_count == 2


@pytest.mark.parametrize("starts,lengths", [([0, 1, 2, 2], [31, 65, 0]), ([0, 2, 5], [128, 0]), ([0], [])])
def test_speculative_padding_and_empty_dcp_lengths(runtime, starts, lengths):
    metadata = make_metadata(starts, lengths, dtype=torch.int64)
    inputs = make_layer(runtime, "first")._get_local_qli_inputs(metadata)
    assert all(tensor.dtype == torch.int32 for tensor in inputs)
    torch.testing.assert_close(inputs[0], metadata.query_start_loc.to(torch.int32))
    torch.testing.assert_close(inputs[1], metadata.actual_seq_lengths_key.to(torch.int32))


def test_candidate_consumer_uses_shared_inputs_without_regeneration(runtime):
    metadata = make_metadata()
    query_starts, local_lengths, plan = make_layer(runtime, "first")._get_local_qli_inputs(metadata)
    visible = torch.tensor([[7], [8], [0], [2]], dtype=torch.int32)
    cache = torch.zeros(2, 128, 1, 128)
    blocks = torch.tensor([[0], [1]], dtype=torch.int32)
    runtime.adaptor.indexer_select_local_candidates(
        torch.zeros(4, 32, 128),
        torch.zeros(4, 32),
        cache,
        torch.zeros(2, 128, 1, 1),
        blocks,
        query_starts,
        local_lengths,
        torch.ones(4, 32),
        visible,
        qli_metadata=plan,
    )
    runtime.kernel.assert_called_once()
    args = runtime.candidates.call_args.args
    assert args[5] is query_starts and args[6] is local_lengths and args[7] is blocks and args[9] is plan
    torch.testing.assert_close(args[8], visible)


def test_dsa_cp_query_buffer_keeps_leading_zero_and_draft_storage(runtime):
    scope = runtime.scope
    scope.update(_round_up=lambda n, d: (n + d - 1) // d * d, get_tp_group=lambda: SimpleNamespace(rank_in_group=1))
    scope["get_cp_local_query_key_lens"] = lambda *args: (
        torch.tensor([0, 1, 2], dtype=torch.int32),
        torch.tensor([0, 9, 0], dtype=torch.int32),
    )
    builder_cls = load_methods(
        INDEXER,
        "AscendSFAIndexerMetadataBuilder",
        ["_get_dsa_cp_seq_buffers", "_build_dsa_cp_parallel_metadata"],
        scope,
    )
    builder = builder_cls()
    builder.dsa_cp_world_size, builder.dsa_cp_slot_capacity, builder.dsa_cp_seq_capacity = 2, 8, 4
    builder.device = torch.device("cpu")
    builder._dsa_cp_rope_buffers, builder._dsa_cp_seq_buffers = {}, {}
    common = SimpleNamespace(
        num_input_tokens=4, num_reqs=3, query_start_loc=torch.tensor([0, 1, 3, 4]), seq_lens=torch.tensor([5, 10, 0])
    )
    rope = torch.zeros(4, 1, 1, 2)
    _, _, ends, keys = builder._build_dsa_cp_parallel_metadata(common, rope, rope, "target")
    prefix = builder._get_dsa_cp_seq_buffers("target")[0]
    torch.testing.assert_close(prefix, torch.tensor([0, 0, 1, 2], dtype=torch.int32))
    assert ends.data_ptr() == prefix[1:].data_ptr()
    _, _, draft_ends, _ = builder._build_dsa_cp_parallel_metadata(common, rope, rope, "draft")
    assert draft_ends.data_ptr() != ends.data_ptr()
    torch.testing.assert_close(keys, torch.tensor([0, 9, 0], dtype=torch.int32))
