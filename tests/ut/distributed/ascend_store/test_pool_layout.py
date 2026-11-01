# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import copy
from types import SimpleNamespace

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layout import (
    get_native_pool_extra_config,
    resolve_native_pool_block_sizes,
    resolve_pool_layout,
    validate_native_pool_config,
)


def make_config(*, dcp=8, interleave=768, prefix_match_unit=None, extra=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(model="/weights/site-a/Kimi-K3.1", revision="revision-a", dtype=torch.float16),
        cache_config=SimpleNamespace(
            block_size=1536, prefix_match_unit=prefix_match_unit, cache_dtype="fp8", enable_prefix_caching=True
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"pool_layout": "native_v1", "backend": "memcache", **(extra or {})},
        ),
    )


def make_groups(*, wrapped=False):
    attention = FullAttentionSpec(block_size=1536, num_kv_heads=1, head_size=576, dtype=torch.int8)
    state = MambaSpec(block_size=1536, shapes=((96, 128, 128),), dtypes=(torch.float32,), mamba_cache_mode="align")
    specs = (attention, state)
    if wrapped:
        specs = tuple(
            UniformTypeKVCacheSpecs(block_size=1536, kv_cache_specs={f"layer.{i}": s}) for i, s in enumerate(specs)
        )
    return KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[f"layer.{i}"], kv_cache_spec=s) for i, s in enumerate(specs)],
    )


def make_manager(layout):
    return SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=size, enable_caching=True) for size in layout.grouped_block_sizes
            ],
            scheduler_block_size=layout.scheduler_block_size,
            block_pool=SimpleNamespace(hash_block_size=layout.hash_block_size),
        )
    )


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("interleave", [768, 1536])
def test_hybrid_native_units_preserve_recurrent_global_token_scale(wrapped, interleave):
    layout = resolve_pool_layout(make_config(interleave=interleave), make_groups(wrapped=wrapped))
    assert layout.original_block_sizes == (1536, 1536)
    assert layout.grouped_block_sizes == (12288, 1536)
    assert layout.scheduler_block_size == 12288
    assert layout.hash_block_size == 1536
    assert layout.state_group_ids == (1,)
    assert layout.key_namespace == f"native-v1:{layout.layout_id}"
    layout.validate_native_manager(make_manager(layout))


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
@pytest.mark.parametrize("unit", [None, 128, 768, 1536])
def test_hash_unit_is_global_tokens_even_without_local_prefix_cache(enable_prefix_caching, unit):
    config = make_config(prefix_match_unit=unit)
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    groups = make_groups()
    if not enable_prefix_caching:
        groups.kv_cache_groups = [groups.kv_cache_groups[0], copy.deepcopy(groups.kv_cache_groups[0])]
    expected_default = 1536 if enable_prefix_caching else 12288
    assert resolve_native_pool_block_sizes(config, groups) == (12288, unit or expected_default)


def test_recurrent_pooling_requires_native_prefix_checkpoint_export():
    config = make_config()
    config.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="recurrent-state pooling requires enable_prefix_caching=True"):
        resolve_pool_layout(config, make_groups())
    config.cache_config.enable_prefix_caching = True
    layout = resolve_pool_layout(config, make_groups())
    manager = make_manager(layout)
    manager.coordinator.single_type_managers[1].enable_caching = False
    with pytest.raises(ValueError, match="caching-enabled native state managers"):
        layout.validate_native_manager(manager)


def test_legacy_is_unchanged_and_multi_child_opt_in_is_found():
    config = make_config()
    extra = config.kv_transfer_config.kv_connector_extra_config
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {}},
                {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": extra},
            ]
        },
    )
    assert get_native_pool_extra_config(config) is extra
    assert resolve_pool_layout(config, make_groups()).hash_block_size == 1536
    del extra["pool_layout"]
    assert resolve_pool_layout(config, make_groups()) is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"backend": "mooncake"}, "backend"),
        ({"use_layerwise": True}, "use_layerwise"),
        ({"discard_partial_chunks": False}, "discard_partial_chunks"),
        ({"load_async": True}, "load_async"),
        ({"prefill_tp_size": 16}, "same peer layout"),
        ({"decode_pp_size": 2}, "same peer layout"),
        ({"prefill_dcp_size": 1}, "same peer layout"),
        ({"prefill_pp_layer_partition": "1,1"}, "layer_partition"),
    ],
)
def test_unsupported_profiles_fail_early(extra, message):
    with pytest.raises(ValueError, match=message):
        validate_native_pool_config(make_config(extra=extra))


def test_explicit_multi_child_extra_and_pcp_validation():
    config = make_config()
    child_extra = config.kv_transfer_config.kv_connector_extra_config
    config.kv_transfer_config = None
    validate_native_pool_config(config, child_extra)
    config.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError, match="prefill_context_parallel_size=1"):
        validate_native_pool_config(config, child_extra)


def test_invalid_interleave_hash_and_state_mode_fail():
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_pool_layout(make_config(interleave=1024), make_groups())
    with pytest.raises(ValueError, match="must divide"):
        resolve_pool_layout(make_config(prefix_match_unit=1024), make_groups())
    groups = make_groups()
    state = groups.kv_cache_groups[1].kv_cache_spec
    groups.kv_cache_groups[1].kv_cache_spec = state.copy_with_new_block_size(1536)
    # Specs are frozen dataclasses on vLLM and mutable doubles in CPU tests.
    object.__setattr__(groups.kv_cache_groups[1].kv_cache_spec, "mamba_cache_mode", "all")
    with pytest.raises(ValueError, match="mamba_cache_mode='align'"):
        resolve_pool_layout(make_config(), groups)


def test_unresolved_and_unknown_cache_specs_fail_with_explicit_diagnostics():
    with pytest.raises(ValueError, match="resolved KV cache groups"):
        resolve_pool_layout(make_config(), None)
    groups = make_groups()
    groups.kv_cache_groups[0].kv_cache_spec = SimpleNamespace(block_size=1536)
    with pytest.raises(ValueError, match="does not support cache spec"):
        resolve_pool_layout(make_config(), groups)


def test_single_attention_group_matches_unitary_native_hash_contract():
    config = make_config()
    groups = make_groups()
    groups.kv_cache_groups = groups.kv_cache_groups[:1]
    assert resolve_native_pool_block_sizes(config, groups) == (12288, 12288)
    config.cache_config.prefix_match_unit = 128
    with pytest.raises(ValueError, match="single-group"):
        resolve_native_pool_block_sizes(config, groups)


def test_uniform_group_cannot_mix_attention_and_recurrent_ownership():
    groups = make_groups()
    attention, state = (group.kv_cache_spec for group in groups.kv_cache_groups)
    groups.kv_cache_groups = [
        KVCacheGroupSpec(
            layer_names=["attention", "state"],
            kv_cache_spec=UniformTypeKVCacheSpecs(
                block_size=1536, kv_cache_specs={"attention": attention, "state": state}
            ),
        )
    ]
    with pytest.raises(ValueError, match="incompatible token ownership"):
        resolve_pool_layout(make_config(), groups)


def test_scheduler_unwrapped_specs_and_pp_local_layer_names_have_same_identity():
    wrapped = make_groups(wrapped=True)
    unwrapped = make_groups()
    for group in unwrapped.kv_cache_groups:
        group.layer_names = ["different.pp.local.layer"]
    assert (
        resolve_pool_layout(make_config(), wrapped).layout_id == resolve_pool_layout(make_config(), unwrapped).layout_id
    )


@pytest.mark.parametrize("change", ["path", "revision", "interleave", "dcp", "dtype", "speculative", "quantization"])
def test_layout_namespace_isolates_incompatible_objects(change):
    config = make_config()
    initial = resolve_pool_layout(config, make_groups()).layout_id
    if change == "path":
        config.model_config.model = "/weights/site-b/Kimi-K3.1"
    elif change == "revision":
        config.model_config.revision = "revision-b"
    elif change == "interleave":
        config.parallel_config.cp_kv_cache_interleave_size = 1536
    elif change == "dcp":
        config.parallel_config.decode_context_parallel_size = 4
    elif change == "dtype":
        config.cache_config.cache_dtype = "auto"
    elif change == "speculative":
        config.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=3)
    else:
        config.model_config.quantization = "different-format"
    assert resolve_pool_layout(config, make_groups()).layout_id != initial


def test_explicit_namespace_can_identify_identical_model_mounted_at_another_path():
    config = make_config(extra={"pool_namespace": "immutable-checkpoint-v1"})
    initial = resolve_pool_layout(config, make_groups()).layout_id
    config.model_config.model = "/different/mount/Kimi-K3.1"
    config.model_config.revision = "different-local-label"
    assert resolve_pool_layout(config, make_groups()).layout_id == initial


@pytest.mark.parametrize("mismatch", ["group", "hash", "scheduler", "missing"])
def test_native_binding_rejects_allocator_contract_mismatch(mismatch):
    layout = resolve_pool_layout(make_config(), make_groups())
    manager = make_manager(layout)
    if mismatch == "group":
        manager.coordinator.single_type_managers[1].block_size = 12288
    elif mismatch == "hash":
        manager.coordinator.block_pool.hash_block_size = 12288
    elif mismatch == "scheduler":
        manager.coordinator.scheduler_block_size = 1536
    else:
        manager = SimpleNamespace()
    with pytest.raises(ValueError, match="native_v1"):
        layout.validate_native_manager(manager)


def test_capacity_and_rank_do_not_change_layout_identity():
    config = make_config()
    groups = make_groups()
    initial = resolve_pool_layout(config, groups).layout_id
    groups.num_blocks *= 2
    config.parallel_config.rank = 7
    assert resolve_pool_layout(config, groups).layout_id == initial


def test_duplicate_native_stores_are_rejected():
    config = make_config()
    child = vars(copy.deepcopy(config.kv_transfer_config))
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [child, child]}
    )
    with pytest.raises(ValueError, match="exactly one"):
        resolve_pool_layout(config, make_groups())
