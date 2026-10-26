# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU composition tests. CANN and collectives are emulated, not NPU evidence.

Load the production methods without importing the vLLM/NPU runtime, following
the existing FlashMLA CPU tests. Tensor ownership, bytes, MRO and forward
ordering are exercised; this does not validate PROLOG's numerical kernel.
"""

import ast
import contextlib
import enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SFA = "vllm_ascend/attention/sfa_v1.py"
CP = "vllm_ascend/attention/context_parallel/sfa_cp.py"
UTILS = "vllm_ascend/attention/utils.py"
WIDTH = 656
BLOCK = 128


def compile_nodes(path, names, scope, owner=None, bases=None):
    nodes = ast.parse((ROOT / path).read_text(encoding="utf-8")).body
    if owner:
        cls = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == owner)
        body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in body} == set(names)
        cls.body = body or [ast.Pass()]
        if bases is not None:
            cls.bases = [ast.Name(id=base, ctx=ast.Load()) for base in bases]
        nodes = [cls]
    else:
        nodes = [node for node in nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        assert {node.name for node in nodes} == set(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), path, "exec"), scope)


def payload(hidden):
    """Distinct per-row bytes, including the RoPE and scale parts of a page."""
    columns = torch.arange(WIDTH, dtype=torch.int64)
    return ((hidden[:, :1].to(torch.int64) * 13 + columns) % 251).to(torch.uint8)


@pytest.fixture
def runtime():
    scope = {
        "__name__": "sfa_parallel_cpu",
        "torch": torch,
        "nn": torch.nn,
        "enum": enum,
        "cdiv": lambda n, d: (n + d - 1) // d,
        "DeviceAdaptorFamily": SimpleNamespace(FP8_OPTIMIZED="a5"),
        "get_current_hardware_profile": Mock(return_value=SimpleNamespace(device_adaptor_family="a5")),
        "AscendW8A8MXFP8DynamicLinearMethod": type("MXFP8", (), {}),
        "AscendW8A8DynamicLinearMethod": type("INT8", (), {}),
        "AscendW8A8LinearMethod": type("STATIC_INT8", (), {}),
        "MLAAttentionImpl": type("MLAAttentionImpl", (), {}),
        "MLACommonMetadataBuilder": type("MLACommonMetadataBuilder", (), {}),
        "OProjWeightSwitchMixin": type("OProjWeightSwitchMixin", (), {}),
        "DCPImplMixin": type("DCPImplMixin", (), {}),
        "AscendAttentionState": SimpleNamespace(DecodeOnly="decode", SpecDecoding="spec", ChunkedPrefill="prefill"),
        "AscendSFADCPMetadata": SimpleNamespace,
        "get_pcp_num_replicated_tokens": lambda decode, sharded: 0 if sharded else decode,
        "_round_up": lambda n, d: ((n + d - 1) // d) * d,
        "get_tp_group": Mock(return_value=SimpleNamespace(world_size=2, rank_in_group=1)),
        "get_pcp_group": Mock(return_value=SimpleNamespace(world_size=2, rank_in_group=1)),
    }
    compile_nodes(UTILS, ["PreprocessType", "get_or_register_attention_buffer", "mark_fused_preprocess_weights"], scope)
    compile_nodes(SFA, ["needs_pcp_kv_gather", "_int64_kv_slots"], scope)
    compile_nodes(
        SFA,
        [
            "_get_layer_quant_method",
            "_fused_preprocess_type",
            "_supports_parallel_prolog_v3",
            "_use_parallel_prolog_v3",
            "_get_fused_type_unsupported_reasons",
            "_store_prolog_v3_kv",
            "_sfa_preprocess_prolog_v3",
            "_prepare_native_hidden_states",
            "forward",
        ],
        scope,
        "AscendSFAImpl",
    )
    compile_nodes(
        SFA, ["_prepare_prolog_v3_workspace"], scope, "AscendSFAMetadataBuilder", bases=["MLACommonMetadataBuilder"]
    )
    compile_nodes(CP, ["as_byte_view"], scope)
    for cls, methods in {
        "AscendSFAPCPImpl": ["_use_parallel_prolog_v3", "_store_prolog_v3_kv", "_sfa_preprocess_prolog_v3"],
        "AscendSFADSACPImpl": [
            "_use_parallel_prolog_v3",
            "_store_prolog_v3_kv",
            "_get_fused_type_unsupported_reasons",
            "_prepare_native_hidden_states",
            "_prepare_sequence_parallel_hidden_states",
        ],
        "AscendSFADCPImpl": ["_use_parallel_prolog_v3", "_store_prolog_v3_kv", "_get_sfa_kv_slot_mapping"],
        "AscendSFAPCPDCPImpl": [],
        "AscendSFADSADCPImpl": [],
    }.items():
        compile_nodes(CP, methods, scope, cls)
    events = []

    def scatter(cache, indices, updates):
        events.append("scatter")
        for row, slot in enumerate(indices.reshape(-1).tolist()):
            if slot >= 0:
                cache.view(torch.uint8)[slot].copy_(updates.view(torch.uint8)[row])

    def dynamic_quant(hidden, **kwargs):
        return hidden, torch.zeros(hidden.shape[0], 224, dtype=torch.uint8)

    def prolog(**kwargs):
        events.append("prolog")
        hidden = kwargs["token_x"]
        n = hidden.shape[0]
        indices = kwargs["cache_index"]
        assert indices.dtype == torch.int64
        torch.testing.assert_close(indices, torch.arange(n))
        cache = kwargs["kv_cache"].view(torch.uint8).view(-1, WIDTH)
        cache[:n].copy_(payload(hidden))
        heads = kwargs["weight_uk"].shape[0]
        q_nope = hidden[:, :1, None].expand(n, heads, 512).clone()
        q_rope = hidden[:, :1, None].expand(n, heads, 64).clone()
        q_norm = hidden[:, :1].expand(n, 1536).to(torch.float8_e4m3fn)
        scale = torch.zeros(n, 48, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return q_nope, q_rope, None, q_norm, scale

    scope["DeviceOperator"] = SimpleNamespace(scatter_cache=Mock(side_effect=scatter))
    scope["torch_npu"] = SimpleNamespace(
        float8_e8m0fnu=torch.float8_e8m0fnu,
        npu_dynamic_mx_quant=Mock(side_effect=dynamic_quant),
        npu_mla_prolog_v3=Mock(side_effect=prolog),
    )
    scope["events"] = events
    return scope


def make_impl(rt, cls="AscendSFADCPImpl"):
    impl = rt[cls]()
    impl.fused_qkv_a_proj = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=rt["AscendW8A8MXFP8DynamicLinearMethod"]())
    )
    impl.q_proj = SimpleNamespace(_chunk_size=0)
    impl.q_a_layernorm = SimpleNamespace(weight=SimpleNamespace(data=torch.ones(1536)), variance_epsilon=1e-6)
    impl.kv_a_layernorm = SimpleNamespace(weight=SimpleNamespace(data=torch.ones(512)), variance_epsilon=1e-6)
    impl.has_indexer = True
    impl.indexer = SimpleNamespace(wq_b=SimpleNamespace(weight_scale=torch.ones(1)))
    impl.is_kv_consumer = True
    impl.enable_mlapo = False
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl._quant_type = rt["AscendW8A8MXFP8DynamicLinearMethod"]
    impl.local_num_heads = 96 if "DSA" in cls else 12
    impl.tp_size = 2
    impl.enable_dsa_cp_full_o_proj = False
    impl._all_gather_o_proj_full_weight = Mock()
    impl.kv_lora_rank, impl.qk_rope_head_dim, impl.q_lora_rank = 512, 64, 1536
    impl.weight_dq = impl.weight_uq_qr = impl.weight_dkv_kr = torch.empty(0)
    impl.weight_dq_scale = impl.weight_uq_qr_scale = impl.weight_dkv_kr_scale = torch.empty(0, dtype=torch.uint8)
    impl.W_UK_T = torch.empty(impl.local_num_heads, 128, 512)
    impl.sfa_qsfa_tile_size = 128
    impl.sfa_qsfa_k_nope_clip_alpha = None
    impl.sfa_qsfa_kr_cache_dummy = torch.empty(0, dtype=torch.bfloat16)
    impl.is_pcp_decode_sharded = False
    if "DCP" in cls:
        impl.dcp_group = object()
        impl._sharded_indexer = True
        impl._record_dcp_kv_gather_context = Mock(side_effect=lambda *a: rt["events"].append("history_gather"))
    return impl


def metadata(slots, capacity=256, **kwargs):
    values = dict(
        num_actual_tokens=slots.numel(),
        num_input_tokens=slots.numel(),
        num_decode_tokens=slots.numel(),
        num_prefills=0,
        pcp_has_global_prefill=False,
        attn_state="decode",
        prolog_v3_workspace=(
            torch.empty((capacity + BLOCK - 1) // BLOCK, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn),
            torch.arange(capacity, dtype=torch.int64),
        ),
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def run_prolog(impl, hidden, cache, slots, meta):
    cos = torch.ones(hidden.shape[0], 64, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    return impl._sfa_preprocess_prolog_v3(hidden, (cache,), cos, sin, slots, attn_metadata=meta)


def test_kimi_nope_preserves_tail_and_identity_rope_inputs(runtime):
    # NoPE disables position rotation; it does not remove the learned 64-D tail.
    rope_scope = {
        "torch": torch,
        "_cos_mla": torch.ones(8, 1, 1, 64, dtype=torch.bfloat16),
        "_sin_mla": torch.zeros(8, 1, 1, 64, dtype=torch.bfloat16),
    }
    compile_nodes("vllm_ascend/ops/rotary_embedding.py", ["get_cos_and_sin_mla"], rope_scope)
    impl = make_impl(runtime)
    assert impl._fused_preprocess_type() == runtime["PreprocessType"].PROLOG_V3
    hidden = torch.arange(8, dtype=torch.bfloat16).view(8, 1).expand(8, 7168)
    cache = torch.zeros(2, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    slots = torch.full((8,), -1, dtype=torch.int32)
    meta = metadata(slots)
    for positions in (torch.arange(8), torch.arange(8) + 8192):
        cos, sin = rope_scope["get_cos_and_sin_mla"](positions, use_cache=True, use_rope=False)
        outputs = impl._sfa_preprocess_prolog_v3(hidden, (cache,), cos, sin, slots, attn_metadata=meta)
        args = runtime["torch_npu"].npu_mla_prolog_v3.call_args.kwargs
        assert args["rope_cos"].data_ptr() == rope_scope["_cos_mla"].data_ptr()
        assert args["rope_sin"].data_ptr() == rope_scope["_sin_mla"].data_ptr()
        torch.testing.assert_close(args["rope_cos"], torch.ones(8, 64, dtype=torch.bfloat16))
        torch.testing.assert_close(args["rope_sin"], torch.zeros(8, 64, dtype=torch.bfloat16))
        assert outputs[2].shape == (8, 12, 64)
        assert args["kv_cache"].shape[-1] == WIDTH


@pytest.mark.parametrize(
    "cls", ["AscendSFADCPImpl", "AscendSFADSACPImpl", "AscendSFAPCPDCPImpl", "AscendSFADSADCPImpl"]
)
@pytest.mark.parametrize("supported", [True, False])
def test_parallel_routing_marks_weights_before_loading(runtime, cls, supported):
    impl = make_impl(runtime, cls)
    if not supported:
        impl.fused_qkv_a_proj.quant_method.quant_method = runtime["AscendW8A8DynamicLinearMethod"]()
    expected = runtime["PreprocessType"].PROLOG_V3 if supported else None
    assert impl._fused_preprocess_type() == expected
    runtime["mark_fused_preprocess_weights"](impl)
    assert impl.fused_qkv_a_proj._fused_preprocess_managed is supported
    assert impl.q_proj._fused_preprocess_managed is supported


@pytest.mark.parametrize("bad_contract", ["hardware", "cache", "zero_tail", "indexer", "turboquant", "chunked"])
def test_unsupported_contract_stays_native(runtime, bad_contract):
    impl = make_impl(runtime)
    if bad_contract == "hardware":
        runtime["get_current_hardware_profile"].return_value.device_adaptor_family = "a3"
    elif bad_contract == "cache":
        impl.c8_cache_dtype = torch.int8
    elif bad_contract == "zero_tail":
        impl.qk_rope_head_dim = 0
    elif bad_contract == "indexer":
        impl.indexer.wq_b = SimpleNamespace()
    elif bad_contract == "turboquant":
        impl.enable_sparse_sfa_turboquant = True
    else:
        impl.q_proj._chunk_size = 4096
    assert impl._fused_preprocess_type() is None


def test_workspace_shared_owned_and_stable_across_builders(runtime):
    names = ["layer0", "layer1"]
    layers = {name: torch.nn.Module() for name in names}
    for layer in layers.values():
        layer.impl = make_impl(runtime)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers, cudagraph_capture_sizes=[512]),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=257),
    )
    builder = runtime["AscendSFAMetadataBuilder"]()
    builder.vllm_config, builder.device, builder.kernel_block_size = config, "cpu", BLOCK
    builder.kv_cache_spec = SimpleNamespace(num_kv_heads=1, head_size=WIDTH, dtype=torch.float8_e4m3fn)
    cache, slots = builder._prepare_prolog_v3_workspace(names)
    assert cache.shape == (4, BLOCK, 1, WIDTH)
    assert slots.shape == (512,)
    again = builder._prepare_prolog_v3_workspace(names)
    assert again[0] is cache and again[1] is slots
    for layer in layers.values():
        assert layer._sfa_prolog_v3_current_kv is cache
        assert layer._sfa_prolog_v3_current_slots is slots
        assert "_sfa_prolog_v3_current_slots" in dict(layer.named_buffers())
        assert not layer.state_dict()  # Sleep backup sees buffers; checkpoints do not.


def test_legacy_cache_does_not_allocate_parallel_workspace(runtime):
    builder = runtime["AscendSFAMetadataBuilder"]()
    builder.kv_cache_spec = SimpleNamespace(dtype=torch.bfloat16)
    assert builder._prepare_prolog_v3_workspace(["unused"]) is None


def test_empty_input_keeps_valid_cache_shape_without_history_writes(runtime):
    impl = make_impl(runtime)
    slots = torch.empty(0, dtype=torch.int32)
    meta = metadata(slots)
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    result = run_prolog(impl, torch.empty(0, 7168, dtype=torch.bfloat16), cache, slots, meta)
    assert result[1].shape == (0, 12, 512)
    assert runtime["torch_npu"].npu_mla_prolog_v3.call_args.kwargs["kv_cache"].shape[0] == 1
    runtime["DeviceOperator"].scatter_cache.assert_not_called()


@pytest.mark.parametrize("rank", range(8))
def test_masked_history_writes_keep_all_queries_and_replay_addresses(runtime, rank):
    impl = make_impl(runtime)
    hidden = torch.arange(1, 9, dtype=torch.bfloat16).reshape(8, 1).expand(8, 7168)
    slots = torch.full((8,), -1, dtype=torch.int32)
    slots[rank] = 127 if rank % 2 == 0 else 128
    meta = metadata(slots)
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    raw = cache.view(torch.uint8).view(-1, WIDTH)
    pointers = tuple(t.data_ptr() for t in meta.prolog_v3_workspace)
    for iteration in range(3):
        raw.fill_(253)
        if iteration == 1:
            slots.fill_(-1)  # No owner, but every query is still real.
        elif iteration == 2:
            slots[(rank + 1) % 8] = 256
        original_slots = slots.clone()
        result = run_prolog(impl, hidden, cache, slots, meta)
        expected = torch.full_like(raw, 253)
        for row, slot in enumerate(slots.tolist()):
            if slot >= 0:
                expected[slot] = payload(hidden)[row]
        torch.testing.assert_close(raw, expected)
        torch.testing.assert_close(slots, original_slots)
        torch.testing.assert_close(result[1][:, 0, 0], hidden[:, 0])
        assert result[1].shape == (8, 12, 512)
        assert result[2].shape == (8, 12, 64)
        assert result[0] is hidden
        assert isinstance(result[3], tuple) and result[3][0].shape == (8, 1536)
        assert result[3][1].shape == (8, 48)
        assert tuple(t.data_ptr() for t in meta.prolog_v3_workspace) == pointers
        assert runtime["torch_npu"].npu_mla_prolog_v3.call_args.kwargs["kv_cache"].data_ptr() == pointers[0]
        assert runtime["DeviceOperator"].scatter_cache.call_args.args[1].data_ptr() == slots.data_ptr()


@pytest.mark.parametrize("error", ["missing", "capacity", "layout"])
def test_workspace_contract_errors_are_actionable(runtime, error):
    impl = make_impl(runtime)
    hidden = torch.zeros(4, 7168, dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int32)
    meta = metadata(slots, capacity=2 if error == "capacity" else 256)
    if error == "missing":
        meta.prolog_v3_workspace = None
    elif error == "layout":
        meta.prolog_v3_workspace = (meta.prolog_v3_workspace[0].to(torch.bfloat16), meta.prolog_v3_workspace[1])
    with pytest.raises((RuntimeError, ValueError), match="workspace"):
        run_prolog(impl, hidden, torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn), slots, meta)
    runtime["torch_npu"].npu_mla_prolog_v3.assert_not_called()


@pytest.mark.parametrize(
    "cls", ["AscendSFAPCPImpl", "AscendSFAPCPDCPImpl", "AscendSFADSACPImpl", "AscendSFADSADCPImpl"]
)
@pytest.mark.parametrize("all_invalid", [False, True])
def test_parallel_exchange_uses_complete_current_rows_before_owner_mask(runtime, cls, all_invalid):
    impl = make_impl(runtime, cls)
    local_hidden = torch.tensor([[10], [11], [12]], dtype=torch.bfloat16).expand(3, 7168)
    remote_hidden = torch.tensor([[20], [21], [22]], dtype=torch.bfloat16).expand(3, 7168)
    all_rows = torch.cat((payload(remote_hidden), payload(local_hidden)))
    slots = torch.tensor([0, -1, 127, -1, 128, -1], dtype=torch.int32)
    if all_invalid:
        slots.fill_(-1)
    meta = metadata(slots, num_prefills=1, num_decode_tokens=0, num_actual_tokens=5, attn_state="prefill")
    if "DCP" in cls:
        impl._sharded_indexer = False
    if "PCP" in cls:

        def pcp_gather(tensors, mapping, replicated):
            runtime["events"].append("current_gather")
            torch.testing.assert_close(tensors[0], payload(local_hidden))
            assert tensors[0].dtype == torch.uint8 and mapping is slots and replicated == 0
            return (all_rows,), mapping

        runtime["_gather_prefill_cache_inputs"] = pcp_gather
        expected_rows, expected_slots = all_rows, slots
    else:

        def tp_gather(current, group, async_op):
            runtime["events"].append("current_gather")
            torch.testing.assert_close(current, payload(local_hidden))
            assert current.dtype == torch.uint8 and async_op is False
            return all_rows, None

        runtime["all_gather_async"] = tp_gather
        expected_rows, expected_slots = all_rows[:5], slots[:5]
        impl.enable_dsa_cp_full_o_proj = True
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    raw = cache.view(torch.uint8).view(-1, WIDTH)
    raw.fill_(253)
    result = run_prolog(impl, local_hidden, cache, slots, meta)
    expected = torch.full_like(raw, 253)
    for row, slot in enumerate(expected_slots.tolist()):
        if slot >= 0:
            expected[slot] = expected_rows[row]
    torch.testing.assert_close(raw, expected)
    assert result[1].shape[0] == 3  # Q was not all-gathered with KV.
    assert runtime["events"][:3] == ["prolog", "current_gather", "scatter"]
    if "DCP" in cls:
        assert runtime["events"][3] == "history_gather"
    if "DSA" in cls:
        impl._all_gather_o_proj_full_weight.assert_called_once()


@pytest.mark.parametrize("decode_tokens,sharded", [(1, False), (0, False), (2, True)])
def test_pcp_mixed_and_sharded_decode_preserve_gather_contract(runtime, decode_tokens, sharded):
    impl = make_impl(runtime, "AscendSFAPCPImpl")
    impl.is_pcp_decode_sharded = sharded
    current = torch.arange(3 * WIDTH, dtype=torch.int32).to(torch.uint8).view(3, WIDTH)
    slots = torch.tensor([0, -1, 128, -1, 129, -1], dtype=torch.int32)
    returned_slots = slots[:4]
    gathered = torch.cat((current, current[:1]))
    runtime["_gather_prefill_cache_inputs"] = Mock(return_value=((gathered,), returned_slots))
    meta = metadata(slots, num_decode_tokens=decode_tokens, num_prefills=0 if sharded else 1)
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    impl._store_prolog_v3_kv(current.view(torch.float8_e4m3fn), (cache,), slots, meta)
    args = runtime["_gather_prefill_cache_inputs"].call_args.args
    torch.testing.assert_close(args[0][0], current)
    assert args[1] is slots and args[2] == (0 if sharded else decode_tokens)
    assert runtime["DeviceOperator"].scatter_cache.call_args.args[1].data_ptr() == returned_slots.data_ptr()


def test_pcp_replicated_decode_skips_current_kv_exchange(runtime):
    impl = make_impl(runtime, "AscendSFAPCPImpl")
    hidden = torch.ones(4, 7168, dtype=torch.bfloat16)
    slots = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    runtime["_gather_prefill_cache_inputs"] = Mock(side_effect=AssertionError("decode must not gather"))
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    run_prolog(impl, hidden, cache, slots, metadata(slots, num_decode_tokens=2))
    runtime["_gather_prefill_cache_inputs"].assert_not_called()


@pytest.mark.parametrize("sharded,prefill,expected_rows", [(False, False, 2), (False, True, 4), (True, False, 4)])
def test_pcp_dcp_gather_keeps_full_receiver_slot_mapping(runtime, sharded, prefill, expected_rows):
    impl = make_impl(runtime, "AscendSFAPCPDCPImpl")
    impl.is_pcp_decode_sharded = sharded
    slots = torch.tensor([3200, -1, 3201, -1], dtype=torch.int32)
    meta = metadata(
        slots, num_input_tokens=2, num_prefills=int(prefill), dcp_context=SimpleNamespace(slot_mapping=slots)
    )
    actual = impl._get_sfa_kv_slot_mapping(meta)
    torch.testing.assert_close(actual, slots[:expected_rows])


def test_dsa_cp_prepares_local_tokens_for_fused_forward(runtime):
    impl = make_impl(runtime, "AscendSFADSACPImpl")
    hidden = torch.arange(5 * 4, dtype=torch.bfloat16).reshape(5, 4)
    context = SimpleNamespace(num_tokens=5, num_tokens_pad=6, local_start=3, local_end_with_pad=6)
    meta = SimpleNamespace(dsa_cp_context=context, num_input_tokens=5)
    expected = torch.cat((hidden[3:], hidden.new_zeros(1, 4)))
    torch.testing.assert_close(impl._prepare_native_hidden_states(hidden, meta), expected)
    shard = torch.cat((hidden[3:], hidden.new_full((1, 4), 19.0)))
    before = shard.clone()
    torch.testing.assert_close(impl._prepare_sequence_parallel_hidden_states(shard, meta), expected)
    torch.testing.assert_close(shard, before)


@pytest.mark.parametrize("sp", [False, True])
def test_fused_forward_prepares_tokens_and_starts_query_gather_before_indexer(runtime, sp):
    impl = make_impl(runtime)
    events = runtime["events"]
    n = 4
    hidden = torch.ones(n, 7168, dtype=torch.bfloat16)
    slots = torch.tensor([-1, 127, 128, -1], dtype=torch.int32)
    meta = metadata(slots, num_input_tokens=n, cos=torch.zeros(n, 64), sin=torch.zeros(n, 64))
    cache = torch.empty(3, BLOCK, 1, WIDTH, dtype=torch.float8_e4m3fn)
    impl.preprocess_type = runtime["PreprocessType"].PROLOG_V3
    impl.runtime_has_indexer, impl.skip_topk, impl.use_index_cache = True, False, False
    impl.g_proj, impl.layerwise_kv_cache_hook = None, None
    impl.layer_name = "layer0"
    impl._compose_sfa_kv_cache = lambda cache: cache
    impl._get_sfa_kv_slot_mapping = lambda metadata: slots
    impl._get_indexer_attn_metadata = lambda: object()
    impl._get_parallel_forward_context = lambda *args: SimpleNamespace(
        actual_seq_lengths_query=None, actual_seq_lengths_key=None, gather_full_o_proj=False
    )
    prepared = hidden + 1
    impl._prepare_native_hidden_states = Mock(side_effect=lambda *args: (events.append("prepare"), prepared)[1])
    impl._prepare_sequence_parallel_hidden_states = impl._prepare_native_hidden_states
    impl._record_query_gather_context = lambda *args: events.append("query_gather")
    impl._prepare_indexer_metadata = lambda *args: None
    impl._get_indexer_attn_q_gather_handle = lambda *args: None

    def indexer(x, q_c, k_hidden, metadata, **kwargs):
        events.append("indexer")
        assert x is prepared and k_hidden is prepared and isinstance(q_c, tuple)
        return torch.zeros(n, 1, 2048, dtype=torch.int32)

    impl.indexer = indexer
    # Routing has already happened; weights/indexer descriptors can be disposed.
    impl._use_parallel_prolog_v3 = lambda: True
    impl._execute_sparse_flash_attention_process = lambda *args: prepared
    impl._v_up_proj = lambda x: x
    impl._finalize_o_proj = lambda x, out, *args: out.copy_(x)
    impl._finalize_sequence_parallel_o_proj = lambda x, out, *args: out.copy_(x)
    runtime.update(
        wait_for_kv_layer_from_connector=lambda *args: events.append("wait"),
        notify_kv_cache_written=lambda *args: events.append("notify"),
        attention_transfer_window=contextlib.nullcontext,
        maybe_save_kv_layer_to_connector=lambda *args: None,
    )
    output = torch.empty_like(hidden)
    impl.forward("layer0", hidden, (cache,), meta, output=output, input_is_sequence_parallel=sp)
    assert events == ["prepare", "wait", "prolog", "scatter", "query_gather", "indexer", "notify"]
    torch.testing.assert_close(output, prepared)
