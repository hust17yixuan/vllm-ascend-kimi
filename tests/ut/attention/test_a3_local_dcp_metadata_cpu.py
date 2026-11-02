# SPDX-License-Identifier: Apache-2.0
"""Exercise the production metadata builder with real CPU tensors.

Unrelated NPU/backend initialization, NoPE state and rotary/mask providers are
substituted. Production view helpers, SFA metadata construction, decode splitting,
hardware selection and the DCP wrapper execute from their source definitions.
These tests do not establish NPU graph replay or performance.
"""

import ast
import sys
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[3]


def load_definitions(module, path, names):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, str(ROOT / path), "exec"), module.__dict__)


@pytest.fixture
def runtime():
    module = ModuleType("_a3_local_dcp_metadata_test_runtime")
    sys.modules[module.__name__] = module
    scope = module.__dict__
    scope.update(torch=torch, np=np, dataclass=dataclass, field=field, Enum=Enum, auto=auto)
    scope["cdiv"] = lambda x, y: (x + y - 1) // y
    load_definitions(module, "vllm_ascend/device/hardware.py", ["AscendDeviceType"])
    load_definitions(module, "vllm_ascend/device/device_config.py", ["uses_native_int8_sparse_adaptor"])
    load_definitions(module, "vllm_ascend/attention/attention_v1.py", ["AscendAttentionState"])
    load_definitions(module, "vllm_ascend/worker/v2/attn_utils.py", ["build_attn_state"])
    load_definitions(module, "vllm_ascend/attention/sfa_v1.py", ["AscendSFAMetadata"])
    load_definitions(module, "vllm_ascend/attention/context_parallel/sfa_cp.py", ["DCPContext", "AscendSFADCPMetadata"])
    load_definitions(module, "vllm_ascend/attention/context_parallel/common_cp.py", ["DCPMetadataBuilderMixin"])
    load_definitions(
        module,
        "vllm_ascend/attention/context_parallel/sfa_dcp_utils.py",
        [
            "get_sfa_dcp_max_local_block_table_cols",
            "get_sfa_dcp_local_block_table",
            "build_sfa_dcp_replicated_block_table",
            "build_sfa_dcp_replicated_slot_mapping",
        ],
    )
    load_definitions(
        module,
        "vllm_ascend/utils.py",
        [
            "model_uses_kpool_indexer",
            "model_uses_sfa_sparse",
            "enable_sfa_dcp_replicated_indexer",
            "enable_sfa_dcp_sharded_indexer",
        ],
    )
    load_definitions(module, "vllm_ascend/attention/utils.py", ["split_decodes_and_prefills"])
    scope["is_pd_decode_recompute_scheduler_enabled"] = lambda *args: False
    scope["enable_dcp"] = lambda: True
    scope["get_dcp_group"] = lambda: SimpleNamespace(world_size=2, rank_in_group=0, ranks=[0, 1])
    scope["get_cos_and_sin_mla"] = lambda positions, **kwargs: (positions.float().cos(), positions.float().sin())
    scope["enable_dsa_cp"] = lambda: scope["dsa_cp"]
    scope["get_current_hardware_profile"] = lambda: SimpleNamespace(_device_type=scope["device"])

    class BackendInitialization:
        def __init__(self, spec, layers, config, device, metadata_cls, supports_varlen):
            self.kv_cache_spec, self.vllm_config, self.device = spec, config, device
            self.metadata_cls = metadata_cls
            self.kernel_block_size = 4
            self.decode_threshold = 4
            self.nope = False
            self.use_pcp = config.parallel_config.prefill_context_parallel_size > 1
            self.model_config = SimpleNamespace(get_head_size=lambda: 576)
            self.use_rope = False
            self.attn_mask_builder = SimpleNamespace(get_attention_mask=lambda *args: None)

        def _prepare_parallel_metadata(self, common, cos, sin, slots, *args):
            return cos, sin, slots, {}

        def _prepare_nope_metadata(self, metadata, draft_index):
            # NoPE's external SparseMLA state is outside this layout-wrapper
            # test. Verify it is still handed the legacy replicated view.
            assert metadata.block_table.shape[1] == 8

    scope["AscendSFAMetadataBuilder"] = BackendInitialization
    source = ast.parse((ROOT / "vllm_ascend/attention/sfa_v1.py").read_text(encoding="utf-8"))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAMetadataBuilder")
    method_names = {"build", "build_for_drafting", "_build", "_update_parallel_slot_mapping"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in method_names]
    assert {n.name for n in methods} == method_names
    code = ast.fix_missing_locations(
        ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods],
            type_ignores=[],
        )
    )
    exec(compile(code, "sfa_v1.py", "exec"), scope)
    for name in method_names:
        setattr(BackendInitialization, name, scope.pop(name))
    load_definitions(module, "vllm_ascend/attention/context_parallel/sfa_cp.py", ["AscendSFADCPMetadataBuilder"])
    calls = []
    for name in ("build_sfa_dcp_replicated_block_table", "build_sfa_dcp_replicated_slot_mapping"):
        original = scope[name]

        def observe(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        scope[name] = observe
    yield SimpleNamespace(scope=scope, calls=calls)
    sys.modules.pop(module.__name__, None)


def make_builder(
    runtime,
    *,
    hardware="A3",
    pcp=1,
    dsa=False,
    sharded=True,
    dtype=torch.int8,
    nope=False,
    turboquant=False,
    offload=False,
):
    scope = runtime.scope
    scope["device"] = getattr(scope["AscendDeviceType"], hardware)
    scope["dsa_cp"] = dsa
    text = SimpleNamespace(index_topk=2048, model_type="kimi_k31" if sharded else "other_sparse_model")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=2, cp_kv_cache_interleave_size=4
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        model_config=SimpleNamespace(max_model_len=32, hf_text_config=text, hf_config=text),
    )
    spec = SimpleNamespace(
        block_size=8,
        block_table_block_size=None,
        dtype=dtype,
        cache_sparse_sfa_turboquant=turboquant,
        store_on_host=offload,
    )
    builder = scope["AscendSFADCPMetadataBuilder"](spec, [], config, torch.device("cpu"))
    # The real base initializer determines this model property before the DCP
    # initializer runs. Recreate that condition for the NoPE fallback case.
    builder.nope = nope
    builder.block_table_replicated_view_buf.fill_(-99)
    builder.slot_mapping_replicated_view_buf.fill_(-99)
    return builder


def make_common(runtime, *, state="SpecDecoding", prefilling=False):
    # Rank 0 owns positions 18 and 24 with interleave=4. The remaining query
    # positions belong to rank 1; graph padding must remain -1.
    return SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=5,
        num_input_tokens=8,
        max_query_len=4,
        max_seq_len=25,
        causal=True,
        attn_state=getattr(runtime.scope["AscendAttentionState"], state) if state is not None else None,
        context_parallel_metadata=None,
        query_start_loc=torch.tensor([0, 1, 5], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 5], dtype=torch.int32),
        is_prefilling=torch.tensor([False, prefilling]),
        positions=torch.tensor([18, 21, 22, 23, 24, 0, 0, 0], dtype=torch.int64),
        seq_lens=torch.tensor([19, 25], dtype=torch.int32),
        _seq_lens_cpu=torch.tensor([19, 25], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([19, 25], dtype=torch.int32),
        dcp_local_seq_lens=torch.tensor([11, 13], dtype=torch.int32),
        slot_mapping=torch.tensor([50, -1, -1, -1, 92, -1, -1, -1], dtype=torch.int64),
        block_table_tensor=torch.tensor(
            [[10, 11, 12, 13, 90, 91, 92, 93], [20, 21, 22, 23, 94, 95, 96, 97]], dtype=torch.int32
        ),
    )


def build(builder, common, **kwargs):
    return builder._build_with_metadata_view(common, lambda: builder._build(common), **kwargs)


@pytest.mark.parametrize("chunked_prefill", [False, True])
@pytest.mark.parametrize("uniform_queries", [False, True])
@pytest.mark.parametrize("entry", ["build", "graph_capture", "drafting"])
def test_v2_dspark_decode_skips_replicated_metadata(runtime, chunked_prefill, uniform_queries, entry):
    builder, common = make_builder(runtime), make_common(runtime)
    builder.vllm_config.model_config.runner_type = "generate"
    builder.vllm_config.scheduler_config.enable_chunked_prefill = chunked_prefill
    if uniform_queries:
        # Two requests, each with one valid token plus three draft tokens.
        common.query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
        common.query_start_loc_cpu = common.query_start_loc.clone()
        common.num_actual_tokens = 8
        common.positions = torch.tensor([15, 16, 17, 18, 21, 22, 23, 24])
        common.slot_mapping = torch.tensor([-1, 48, 49, 50, -1, -1, -1, 92])
    scheduled = np.diff(common.query_start_loc_cpu.numpy())
    # Match V2: scheduled tokens minus the per-request draft-token count.
    draft_tokens = np.array([3, 3] if uniform_queries else [0, 3], dtype=np.int32)
    valid = scheduled - draft_tokens
    common.attn_state = runtime.scope["build_attn_state"](
        builder.vllm_config, common.seq_lens_cpu.numpy(), common.num_reqs, scheduled, valid
    )
    assert common.attn_state == runtime.scope["AscendAttentionState"].ChunkedPrefill
    slots, blocks = common.slot_mapping, common.block_table_tensor
    if entry == "build":
        result = builder.build(0, common)
    elif entry == "graph_capture":
        result = builder.build_for_graph_capture(common, attn_state=runtime.scope["AscendAttentionState"].DecodeOnly)
    else:
        result = builder.build_for_drafting(common, draft_index=1)
    assert runtime.calls == [], "V2 pure DSpark decode must skip the replicated producers"
    torch.testing.assert_close(result.block_table, blocks[:, :4])
    torch.testing.assert_close(result.dcp_context.seq_lens, torch.tensor([11, 13], dtype=torch.int32))
    assert result.dcp_context.slot_mapping is slots
    assert (result.num_decodes, result.num_prefills, result.num_decode_tokens) == (2, 0, 8 if uniform_queries else 5)
    assert common.slot_mapping is slots and common.block_table_tensor is blocks


@pytest.mark.parametrize("batch", ["mixed_prefill", "short_prefill", "recompute", "no_flags", "long_query"])
def test_v2_chunked_prefill_keeps_replicated_metadata_without_pure_decode_evidence(runtime, batch):
    builder, common = make_builder(runtime), make_common(runtime)
    builder.vllm_config.model_config.runner_type = "generate"
    builder.vllm_config.scheduler_config.enable_chunked_prefill = True
    if batch == "mixed_prefill":
        common.is_prefilling[1] = True
    elif batch in {"short_prefill", "recompute"}:
        common.is_prefilling.fill_(True)
        if batch == "recompute":
            runtime.scope["is_pd_decode_recompute_scheduler_enabled"] = lambda *args: True
    elif batch == "no_flags":
        common.is_prefilling = None
        runtime.scope["is_pd_decode_recompute_scheduler_enabled"] = lambda *args: True
    else:
        common.max_query_len = 5
    scheduled = np.diff(common.query_start_loc_cpu.numpy())
    valid = np.ones(common.num_reqs, dtype=np.int32)
    if common.is_prefilling is not None:
        valid[common.is_prefilling.numpy()] = scheduled[common.is_prefilling.numpy()]
    common.attn_state = runtime.scope["build_attn_state"](
        builder.vllm_config,
        common.seq_lens.numpy(),
        common.num_reqs,
        scheduled,
        valid,
    )
    assert common.attn_state == runtime.scope["AscendAttentionState"].ChunkedPrefill
    result = build(builder, common)
    assert len(runtime.calls) == 2
    assert result.block_table.shape == (2, 8)


@pytest.mark.parametrize("state", ["DecodeOnly", "SpecDecoding"])
def test_a3_decode_uses_local_views_and_preserves_cache_inputs(runtime, state):
    builder, common = make_builder(runtime), make_common(runtime, state=state)
    slots, blocks = common.slot_mapping, common.block_table_tensor
    result = build(builder, common)
    assert runtime.calls == [], "eligible decode must not execute either replicated producer"
    assert torch.all(builder.block_table_replicated_view_buf == -99)
    assert torch.all(builder.slot_mapping_replicated_view_buf == -99)
    torch.testing.assert_close(
        result.block_table, torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32)
    )
    torch.testing.assert_close(result.slot_mapping, torch.tensor([50, -1, -1, -1, 92, -1, -1, -1]))
    torch.testing.assert_close(result.dcp_context.seq_lens, torch.tensor([11, 13], dtype=torch.int32))
    assert result.dcp_context.slot_mapping is slots
    assert (result.num_decodes, result.num_prefills, result.num_decode_tokens) == (2, 0, 5)
    assert common.slot_mapping is slots and common.block_table_tensor is blocks


@pytest.mark.parametrize(
    "options",
    [
        {"hardware": "A5"},
        {"hardware": "A2"},
        {"pcp": 2},
        {"dsa": True},
        {"sharded": False},
        {"dtype": torch.bfloat16},
        {"nope": True},
        {"turboquant": True},
        {"offload": True},
    ],
)
def test_other_hardware_and_layouts_keep_replicated_metadata(runtime, options):
    builder, common = make_builder(runtime, **options), make_common(runtime)
    slots, blocks = common.slot_mapping, common.block_table_tensor
    result = build(builder, common)
    assert len(runtime.calls) == 2
    torch.testing.assert_close(
        result.block_table, torch.tensor([list(range(20, 28)), list(range(40, 48))], dtype=torch.int32)
    )
    torch.testing.assert_close(
        result.slot_mapping, torch.tensor([98, 181, 182, 183, 184, -1, -1, -1], dtype=torch.int32)
    )
    assert result.dcp_context.slot_mapping is slots
    torch.testing.assert_close(result.dcp_context.block_table, blocks[:, :4])
    assert common.slot_mapping is slots and common.block_table_tensor is blocks


@pytest.mark.parametrize(
    "reason", ["prefill", "unknown_state", "short_prefill", "large_query", "global_view", "no_flags"]
)
def test_a3_non_decode_and_unknown_batches_fall_back(runtime, reason):
    builder, common = make_builder(runtime), make_common(runtime)
    kwargs = {}
    if reason == "prefill":
        common.attn_state = runtime.scope["AscendAttentionState"].PrefillNoCache
    elif reason == "unknown_state":
        common.attn_state = None
    elif reason == "short_prefill":
        common.is_prefilling[1] = True
    elif reason == "large_query":
        common.max_query_len = 5
    elif reason == "global_view":
        kwargs["global_dcp_block_table"] = common.block_table_tensor
    else:
        common.is_prefilling = None
    # A3 pure-decode eligibility is independent of the generic classifier's
    # permissive treatment of short prefill chunks.
    if common.is_prefilling is None:
        runtime.scope["is_pd_decode_recompute_scheduler_enabled"] = lambda *args: True
    result = build(builder, common, **kwargs)
    assert len(runtime.calls) == 2
    assert result.block_table.shape == (2, 8)


def test_repeated_build_refreshes_lengths_without_replacing_persistent_buffer(runtime):
    builder, common = make_builder(runtime), make_common(runtime)
    first = build(builder, common)
    pointer = first.dcp_context.seq_lens.data_ptr()
    common.dcp_local_seq_lens.copy_(torch.tensor([13, 11], dtype=torch.int32))
    common.slot_mapping.copy_(torch.tensor([92, -1, -1, -1, 50, -1, -1, -1]))
    common.block_table_tensor.copy_(common.block_table_tensor.flip(0))
    result = build(builder, common)
    assert runtime.calls == []
    assert result.dcp_context.seq_lens.data_ptr() == pointer
    torch.testing.assert_close(result.dcp_context.seq_lens, torch.tensor([13, 11], dtype=torch.int32))
    torch.testing.assert_close(
        result.block_table, torch.tensor([[20, 21, 22, 23], [10, 11, 12, 13]], dtype=torch.int32)
    )
    torch.testing.assert_close(result.dcp_context.slot_mapping, torch.tensor([92, -1, -1, -1, 50, -1, -1, -1]))


@pytest.mark.parametrize("hardware", ["A3", "A5"])
def test_common_views_are_restored_when_construction_raises(runtime, hardware):
    builder, common = make_builder(runtime, hardware=hardware), make_common(runtime)
    slots, blocks = common.slot_mapping, common.block_table_tensor

    def fail():
        raise RuntimeError("metadata construction failed")

    with pytest.raises(RuntimeError, match="metadata construction failed"):
        builder._build_with_metadata_view(common, fail)
    assert common.slot_mapping is slots and common.block_table_tensor is blocks


@pytest.mark.parametrize(
    "reason",
    [
        "no_requests",
        "no_tokens",
        "zero_query",
        "cp_query",
        "device_flags",
        "short_flags",
        "non_bool_flags",
        "non_vector_flags",
    ],
)
def test_incomplete_or_non_cpu_decode_evidence_disables_fast_path(runtime, reason):
    builder, common = make_builder(runtime), make_common(runtime)
    if reason == "no_requests":
        common.num_reqs = 0
    elif reason == "no_tokens":
        common.num_actual_tokens = 0
    elif reason == "zero_query":
        common.max_query_len = 0
    elif reason == "cp_query":
        common.context_parallel_metadata = SimpleNamespace(max_query_len=5)
    elif reason == "device_flags":
        # A meta tensor proves eligibility does not read a non-CPU tensor.
        common.is_prefilling = torch.empty(2, dtype=torch.bool, device="meta")
    elif reason == "short_flags":
        common.is_prefilling = torch.tensor([False])
    elif reason == "non_bool_flags":
        common.is_prefilling = torch.zeros(2, dtype=torch.int32)
    else:
        common.is_prefilling = torch.zeros((2, 1), dtype=torch.bool)
    assert not builder._can_use_local_decode_metadata(common)


def test_inactive_request_flags_do_not_disable_decode(runtime):
    builder, common = make_builder(runtime), make_common(runtime)
    common.is_prefilling = torch.tensor([False, False, True, True])
    result = build(builder, common)
    assert runtime.calls == []
    torch.testing.assert_close(result.dcp_context.block_table, common.block_table_tensor[:, :4])


@pytest.mark.parametrize("entry", ["build", "graph_capture", "drafting"])
def test_all_decode_builder_entries_keep_local_views(runtime, entry):
    builder, common = make_builder(runtime), make_common(runtime)
    slots, blocks = common.slot_mapping, common.block_table_tensor
    if entry == "build":
        result = builder.build(0, common)
    elif entry == "graph_capture":
        result = builder.build_for_graph_capture(common, attn_state=common.attn_state)
    else:
        result = builder.build_for_drafting(common, draft_index=1)
    assert runtime.calls == []
    assert result.dcp_context.slot_mapping is slots
    torch.testing.assert_close(result.block_table, blocks[:, :4])
    assert common.slot_mapping is slots and common.block_table_tensor is blocks


@pytest.mark.parametrize("state", ["SpecDecoding", "ChunkedPrefill"])
def test_optimized_and_legacy_builds_preserve_all_attention_inputs(runtime, state):
    builder, common = make_builder(runtime), make_common(runtime, state=state)
    optimized = build(builder, common)
    builder._use_local_decode_metadata = False
    legacy = build(builder, common)
    # Only the unused outer replicated views change. Global query/sequence
    # bounds, positions, rotary inputs, counts and the local DCP cache inputs
    # passed to the attention consumer retain their values and dtypes.
    changed_outer_views = {"block_table", "slot_mapping", "pcp_slot_mapping", "dcp_context"}
    for name, value in vars(optimized).items():
        if name in changed_outer_views:
            continue
        other = getattr(legacy, name)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, other)
        else:
            assert value == other, name
    for name, value in vars(optimized.dcp_context).items():
        other = getattr(legacy.dcp_context, name)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, other)
        else:
            assert value == other, name
    assert len(runtime.calls) == 2


@pytest.mark.parametrize("hardware", ["A5", "A2"])
@pytest.mark.parametrize("state", ["SpecDecoding", "ChunkedPrefill"])
def test_other_hardware_does_not_enter_a3_decode_predicate(runtime, monkeypatch, hardware, state):
    builder, common = make_builder(runtime, hardware=hardware), make_common(runtime, state=state)

    def forbidden(*args):
        raise AssertionError("non-A3 metadata must not enter the A3 decode predicate")

    monkeypatch.setattr(builder, "_can_use_local_decode_metadata", forbidden)
    result = build(builder, common)
    assert len(runtime.calls) == 2
    torch.testing.assert_close(
        result.block_table, torch.tensor([list(range(20, 28)), list(range(40, 48))], dtype=torch.int32)
    )


@pytest.mark.parametrize("state", ["DecodeOnly", "SpecDecoding"])
def test_proven_decode_does_not_repeat_tensor_based_classification(runtime, monkeypatch, state):
    builder, common = make_builder(runtime), make_common(runtime, state=state)
    original = runtime.scope["split_decodes_and_prefills"]
    calls = []

    def observe(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setitem(runtime.scope, "split_decodes_and_prefills", observe)
    result = build(builder, common)
    assert (result.num_decodes, result.num_prefills, result.num_decode_tokens) == (2, 0, 5)
    assert len(calls) == 1, "the DCP wrapper must reuse the already-proven pure-decode counts"


class RecordLengthConversions(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.temporary_lengths = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._to_copy.default and args[0].shape == (2,) and kwargs.get("dtype") == torch.int32:
            self.temporary_lengths.append(func)
        return func(*args, **kwargs)


@pytest.mark.parametrize("source_dtype", [torch.int32, torch.int64])
def test_a3_decode_copies_fresh_lengths_into_existing_int32_buffer(runtime, source_dtype):
    builder, common = make_builder(runtime), make_common(runtime)
    # A strided source also catches accidental assumptions about contiguity.
    common.dcp_local_seq_lens = torch.tensor([11, -99, 13, -99], dtype=source_dtype)[::2]
    pointer = builder.dcp_local_seq_lens_buf.data_ptr()
    with RecordLengthConversions() as recorded:
        first = build(builder, common)
        torch.testing.assert_close(first.dcp_context.seq_lens, torch.tensor([11, 13], dtype=torch.int32))
        common.dcp_local_seq_lens.copy_(torch.tensor([13, 11], dtype=source_dtype))
        common.num_reqs = 1
        common.num_actual_tokens = 1
        common.max_query_len = 1
        result = build(builder, common)
    assert result.dcp_context.seq_lens.data_ptr() == pointer
    torch.testing.assert_close(result.dcp_context.seq_lens, torch.tensor([13], dtype=torch.int32))
    assert (result.num_decodes, result.num_prefills, result.num_decode_tokens) == (1, 0, 1)
    assert recorded.temporary_lengths == [], "copy_ must convert directly into the persistent destination"
