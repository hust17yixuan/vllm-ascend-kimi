# SPDX-License-Identifier: Apache-2.0
"""Run production host methods with CPU tensors; no NPU/runtime emulation."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[4]


def load_methods(path, class_name, names):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in methods} == set(names)
    for node in methods:
        node.decorator_list = []
    scope = dict(np=np, torch=torch, is_deepseek_v41=lambda config: False)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[]))
    exec(compile(module, path, "exec"), scope)
    return type(class_name, (), {name: scope[name] for name in names}), scope


def runner(*, a3=True, sync=True):
    cls, scope = load_methods(
        "vllm_ascend/worker/v2/model_runner.py",
        "NPUModelRunner",
        {"_init_a3_host_preparation", "_update_a3_seq_lens_cpu", "_update_seq_lens_cpu"},
    )
    scope.update(
        uses_native_int8_sparse_adaptor=lambda profile: a3,
        get_current_hardware_profile=lambda: object(),
        enable_sfa_dcp_sharded_indexer=lambda config: config.sharded,
    )
    obj = cls()
    obj.max_num_reqs = 8
    obj.vllm_config = SimpleNamespace(sharded=True, parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    obj._init_a3_host_preparation()
    # The torch and NumPy request-state views share authoritative host storage.
    host = np.array([100, 200, 300, 400, 500, 600, 700, 800], dtype=np.int32)
    obj.req_states = SimpleNamespace(
        num_computed_tokens_np=host,
        num_computed_tokens_cpu=torch.from_numpy(host),
        req_id_to_index={"a": 3, "b": 1, "c": 6, "new": 4},
    )
    obj.num_computed_tokens_cpu = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int32)
    obj.input_buffers = SimpleNamespace(seq_lens_cpu=torch.full((8,), -1, dtype=torch.int32))
    obj.input_buffers.seq_lens_np = obj.input_buffers.seq_lens_cpu.numpy()
    obj._skip_spec_cpu_length_sync = not sync
    obj.speculator, obj.sync_spec_pp_cpu_counts = object(), False
    obj.model_config = SimpleNamespace(hf_config=object())
    obj.num_computed_tokens_event = SimpleNamespace(synchronize=Mock())
    return obj


def scheduler(cached=("a", "b"), **scheduled):
    return SimpleNamespace(scheduled_cached_reqs=SimpleNamespace(req_ids=list(cached)), num_scheduled_tokens=scheduled)


@pytest.mark.parametrize("a3", [False, True])
@pytest.mark.parametrize("sync", [False, True])
def test_corrected_cached_counts_order_new_request_and_unscheduled_state(a3, sync):
    obj = runner(a3=a3, sync=sync)
    obj._update_seq_lens_cpu(scheduler(a=4, b=1, new=3), ["b", "new", "a"])
    assert obj.input_buffers.seq_lens_cpu.tolist() == (
        [23, 503, 48, -1, -1, -1, -1, -1] if sync else [201, 503, 404, -1, -1, -1, -1, -1]
    )
    assert obj.req_states.num_computed_tokens_np.tolist() == (
        [100, 22, 300, 44, 500, 600, 700, 800] if sync else [100, 200, 300, 400, 500, 600, 700, 800]
    )
    assert obj.num_computed_tokens_event.synchronize.call_count == int(sync)


def test_synchronize_failure_prevents_host_state_writes():
    obj = runner()
    obj.num_computed_tokens_event.synchronize.side_effect = RuntimeError("producer incomplete")
    with pytest.raises(RuntimeError, match="producer incomplete"):
        obj._update_seq_lens_cpu(scheduler(a=4), ["a"])
    assert obj.req_states.num_computed_tokens_np[3] == 400
    assert obj.input_buffers.seq_lens_cpu.tolist() == [-1] * 8


def test_reading_corrected_lengths_happens_after_event_completion():
    obj = runner()
    obj.num_computed_tokens_event.synchronize.side_effect = lambda: obj.num_computed_tokens_cpu.fill_(900)
    obj._update_seq_lens_cpu(scheduler(a=4, b=2), ["a", "b"])
    assert obj.input_buffers.seq_lens_cpu[:2].tolist() == [904, 902]


@pytest.mark.parametrize("a3", [False, True])
def test_empty_step_and_cached_only_update_preserve_active_tail(a3):
    obj = runner(a3=a3)
    obj._update_seq_lens_cpu(scheduler(cached=("c",)), [])
    assert obj.req_states.num_computed_tokens_np[6] == 77
    assert obj.input_buffers.seq_lens_cpu.tolist() == [-1] * 8
    obj._update_seq_lens_cpu(scheduler(cached=(), new=1), ["new"])
    assert obj.input_buffers.seq_lens_cpu[0] == 501


def test_scratch_buffers_are_reused_without_aliasing_public_state():
    obj = runner()
    buffers = (obj._a3_req_indices, obj._a3_computed_tokens, obj._a3_scheduled_tokens)
    obj._update_seq_lens_cpu(scheduler(a=4), ["a"])
    result = obj.input_buffers.seq_lens_cpu.clone()
    for buffer in buffers:
        buffer.fill(0)
    assert torch.equal(obj.input_buffers.seq_lens_cpu, result)
    obj._update_seq_lens_cpu(scheduler(b=3), ["b"])
    assert all(
        a is b for a, b in zip(buffers, (obj._a3_req_indices, obj._a3_computed_tokens, obj._a3_scheduled_tokens))
    )


class CountScalarOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.selects = 0
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.selects += str(func) == "aten.select.int"
        self.operations.append(str(func))
        return func(*args, **(kwargs or {}))


def test_batch_update_avoids_per_request_tensor_scalars_and_handles_reuse():
    obj = runner()
    with CountScalarOps() as ops:
        obj._update_seq_lens_cpu(scheduler(a=4, b=1), ["b", "a"])
        # Shrink, reorder and alter authoritative producer data on the next step.
        obj.num_computed_tokens_cpu[6] = 900
        obj._update_seq_lens_cpu(scheduler(cached=("c",), c=2), ["c"])
    assert ops.selects == 1  # Only this test's explicit producer scalar write.
    assert obj.input_buffers.seq_lens_cpu[:2].tolist() == [902, 48]
    assert obj.req_states.num_computed_tokens_np[6] == 900


@pytest.mark.parametrize("sharded,pcp", [(False, 1), (True, 2)])
def test_unsupported_runner_keeps_legacy_path(sharded, pcp):
    obj = runner()
    obj.vllm_config.sharded = sharded
    obj.vllm_config.parallel_config.prefill_context_parallel_size = pcp
    obj._init_a3_host_preparation()
    assert not obj._a3_host_preparation
    obj._update_a3_seq_lens_cpu = Mock(side_effect=AssertionError("A3 helper entered"))
    obj._update_seq_lens_cpu(scheduler(a=4), ["a"])
    assert obj.input_buffers.seq_lens_cpu[0] == 48


def test_a5_never_allocates_or_calls_a3_scratch_path():
    obj = runner(a3=False)
    assert not obj._a3_host_preparation and not hasattr(obj, "_a3_req_indices")
    obj._update_a3_seq_lens_cpu = Mock(side_effect=AssertionError("A5 entered A3 helper"))
    obj._update_seq_lens_cpu(scheduler(a=4), ["a"])
    assert obj.input_buffers.seq_lens_cpu[0] == 48


def draft(a3=True):
    cls, scope = load_methods(
        "vllm_ascend/worker/v2/spec_decode/dspark/speculator.py",
        "AscendDSparkSpeculator",
        {
            "_init_a3_host_metadata",
            "_prepare_draft_dcp_metadata_inputs",
            "_update_draft_attn_metadata",
            "_get_a3_draft_decode_mask",
        },
    )
    scope.update(uses_native_int8_sparse_adaptor=lambda profile: a3, get_current_hardware_profile=lambda: object())
    obj = cls()
    obj._init_a3_host_metadata()
    obj.max_num_reqs, obj.num_query_per_req = 8, 4
    obj.use_dcp, obj.attn_architecture, obj._draft_mla_uses_device_lengths = False, "MLA", False
    obj.input_buffers = SimpleNamespace(seq_lens=torch.tensor([15, 27, 99, 8, 7, 6, 5, 4], dtype=torch.int32))
    return obj


@pytest.mark.parametrize("a3", [False, True])
def test_draft_fresh_valid_lengths_zero_padding_and_retained_old_snapshot(a3):
    obj = draft(a3)
    first, flags = obj._prepare_draft_dcp_metadata_inputs(2, 4, 4)
    obj.input_buffers.seq_lens[:2] = torch.tensor([19, 28])
    second, second_flags = obj._prepare_draft_dcp_metadata_inputs(1, 4, 4)
    assert first.tolist() == [15, 27, 0, 0]
    assert second.tolist() == [19, 0, 0, 0]
    assert not flags.any() and not second_flags.any()
    assert first.data_ptr() != second.data_ptr()
    assert (flags.data_ptr() == second_flags.data_ptr()) is a3


@pytest.mark.parametrize("a3", [False, True])
def test_draft_static_query_lengths_follow_shape_width_and_skip_external_backend(a3):
    obj = draft(a3)
    metadata = {"a": SimpleNamespace(decode=SimpleNamespace()), "external": SimpleNamespace(external_flashmla=object())}
    obj._update_draft_attn_metadata(metadata, 4)
    first = metadata["a"].decode.actual_seq_lengths_q
    obj._update_draft_attn_metadata(metadata, 4)
    assert first == [4, 8, 12, 16]
    assert (first is metadata["a"].decode.actual_seq_lengths_q) is a3
    obj.num_query_per_req = 3
    obj._update_draft_attn_metadata(metadata, 2)
    assert metadata["a"].decode.actual_seq_lengths_q == [3, 6]
    assert first == [4, 8, 12, 16]
    assert not hasattr(metadata["external"], "decode")


def test_dcp_draft_keeps_original_manager_and_fresh_flags():
    obj = draft()
    obj.use_dcp = True
    obj.target_input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor([10, 20, 0, 0]))
    obj.max_model_len = 100
    obj._get_a3_draft_decode_mask = Mock(side_effect=AssertionError("DCP must retain original path"))
    obj.dcp_manager = SimpleNamespace(prepare_draft_dcp_metadata_inputs=Mock(return_value=("lengths", "flags")))
    assert obj._prepare_draft_dcp_metadata_inputs(2, 4, 4) == ("lengths", "flags")
    call = obj.dcp_manager.prepare_draft_dcp_metadata_inputs.call_args.kwargs
    assert call["target_seq_lens_cpu"] is obj.target_input_buffers.seq_lens_cpu
    assert call["step"] == 4 and call["num_reqs"] == 2 and not call["is_prefilling"].any()


def test_device_length_draft_keeps_cpu_lengths_absent_and_mask_padding_correct():
    obj = draft()
    obj._draft_mla_uses_device_lengths = True
    first, flags = obj._prepare_draft_dcp_metadata_inputs(2, 4, 4)
    second, smaller = obj._prepare_draft_dcp_metadata_inputs(1, 2, 4)
    assert first is second is None
    assert flags.shape == (4,) and smaller.shape == (2,)
    assert not flags.any() and not smaller.any()


def test_a5_draft_does_not_construct_a3_static_buffers():
    obj = draft(a3=False)
    assert not hasattr(obj, "_a3_draft_decode_mask")
    obj._get_a3_draft_decode_mask = Mock(side_effect=AssertionError("A5 entered A3 mask helper"))
    _, flags = obj._prepare_draft_dcp_metadata_inputs(1, 2, 4)
    assert flags.tolist() == [False, False]


def test_same_shape_draft_mask_reuse_needs_no_tensor_work():
    obj = draft()
    obj._draft_mla_uses_device_lengths = True
    _, first = obj._prepare_draft_dcp_metadata_inputs(2, 4, 4)
    with CountScalarOps() as ops:
        _, second = obj._prepare_draft_dcp_metadata_inputs(1, 4, 4)
    assert not ops.operations
    assert first is second
    _, smaller = obj._prepare_draft_dcp_metadata_inputs(1, 2, 4)
    assert smaller.tolist() == [False, False] and first.tolist() == [False] * 4


def test_draft_mask_preserves_original_invalid_shape_error_and_over_capacity_fallback():
    obj = draft()
    obj._draft_mla_uses_device_lengths = True
    with pytest.raises(RuntimeError):
        obj._prepare_draft_dcp_metadata_inputs(0, -1, 4)
    _, flags = obj._prepare_draft_dcp_metadata_inputs(2, 10, 4)
    assert flags.shape == (10,) and not flags.any()
