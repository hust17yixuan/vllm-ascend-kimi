# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi sliding drafts share the allocator without sharing target ownership."""

from dataclasses import dataclass, replace
from math import lcm
from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec, SlidingWindowSpec

from tests.ut.core.test_paired_sfa_cache import make_config, make_specs
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3 import paired_sfa_cache
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from tests.ut.kvpp_utils import make_layer_cache_configs


@dataclass(frozen=True, kw_only=True)
class DraftWindowSpec(SlidingWindowSpec):
    """Represent the spec-owned draft role on either cache API's layouts."""

    is_draft: bool = True


@dataclass(frozen=True)
class LayerCacheConfig:
    spec: KVCacheSpec
    is_draft: bool


def window_config(target_block=12288, *, dcp=1):
    config = make_config()
    config.model_config.max_model_len = 143360
    config.max_in_flight_tokens = 128
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp)
    target = {
        name: replace(spec, block_size=target_block, page_size_padded=target_block * 656)
        if isinstance(spec, MambaSpec)
        else replace(spec, block_size=target_block)
        for name, spec in make_specs().items()
    }
    return config, target


def window_spec(**overrides):
    kwargs = dict(
        block_size=128,
        num_kv_heads=16,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=2048,
        extra_retained_tokens=3,
        is_draft=True,
        dcp_sharded=False,
    )
    spec_type = SlidingWindowSpec if vllm_version_is("0.34.0") else DraftWindowSpec
    return spec_type(**(kwargs | overrides))


@pytest.mark.parametrize(
    ("target_block", "dtype"),
    [
        (1536, torch.bfloat16),
        (3072, torch.bfloat16),
        (12288, torch.bfloat16),
        (12288, torch.float32),
    ],
)
@pytest.mark.parametrize("draft_sharded", [False, True])
def test_window_owns_its_group_and_keeps_native_pages(target_block, dtype, draft_sharded):
    config, target = window_config(target_block)
    original = window_spec(dtype=dtype, dcp_sharded=draft_sharded)
    name = "model.layers.93.attn"
    inputs = target | {name: original}
    before = inputs.copy()
    target_groups = paired_sfa_cache_groups(config, target)

    groups = paired_sfa_cache_groups(config, inputs)

    assert groups[:-1] == target_groups
    assert inputs == before
    assert groups[-1].layer_names == [name]
    resized = groups[-1].kv_cache_spec.kv_cache_specs[name]
    assert isinstance(resized, SlidingWindowSpec)
    assert resized.block_size == original.block_size
    assert lcm(target_block, resized.block_size) == target_block
    assert resized.page_size_bytes <= target_block * 656
    assert resized.page_size_padded is None
    assert resized.sliding_window == original.sliding_window
    assert resized.extra_retained_tokens == original.extra_retained_tokens
    assert resized.dcp_sharded == original.dcp_sharded


@pytest.mark.parametrize("dcp", [1, 8])
def test_five_layer_window_uses_native_pages_and_one_shared_pool(dcp):
    config, target = window_config(dcp=dcp)
    draft = {f"model.layers.{layer}.attn": window_spec() for layer in range(93, 98)}
    groups = paired_sfa_cache_groups(config, target | draft)
    target_groups = paired_sfa_cache_groups(config, target)
    assert [len(group.layer_names) for group in groups] == [48, 23, 23, 23, 5]
    assert groups[:-1] == target_groups
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + sum(
        spec.page_size_bytes for spec in draft.values()
    )
    plan = paired_sfa_cache_config(config, groups, num_blocks=65)
    assert not getattr(plan, "independent_pool_ranges", {})
    assert {plan.num_blocks_of(tensor) for tensor in plan.kv_cache_tensors} == {65}
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {65 * paired_sfa_pool_bytes(groups)}
    for tensor in plan.kv_cache_tensors:
        assert tensor.offset + len(tensor.layers) * tensor.layer_stride <= tensor.size
    for original, resized in zip(draft.values(), groups[-1].kv_cache_spec.kv_cache_specs.values(), strict=True):
        assert original.block_size == 128
        assert resized.block_size == original.block_size
        assert lcm(12288 * dcp, resized.block_size) == 12288 * dcp


def test_window_keeps_native_peak_reservation():
    config, target = window_config()
    original = window_spec()
    groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs["model.layers.93.attn"]
    assert original.max_memory_usage_bytes(config) // original.page_size_bytes == 19
    assert resized.max_memory_usage_bytes(config) // resized.page_size_bytes == 19


def test_window_drops_inherited_target_padding_without_mutating_input():
    config, target = window_config()
    original = window_spec(page_size_padded=12288 * 656)
    groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs["model.layers.93.attn"]
    assert original.page_size_padded == 12288 * 656
    assert resized.block_size == 128
    assert resized.page_size_padded is None
    assert resized.page_size_bytes == window_spec().page_size_bytes


def test_different_window_geometry_keeps_separate_block_tables():
    config, target = window_config()
    draft = {
        "model.layers.93.attn": window_spec(),
        "model.layers.94.attn": window_spec(num_kv_heads=8),
        "model.layers.95.attn": window_spec(sliding_window=4096),
    }
    groups = paired_sfa_cache_groups(config, target | draft)
    assert [len(group.layer_names) for group in groups] == [48, 23, 23, 23, 2, 1]
    assert [group.kv_cache_spec.block_size for group in groups[4:]] == [128, 128]
    if not vllm_version_is("0.34.0"):
        layer_configs = make_layer_cache_configs(draft)
        for group in groups[4:]:
            native = kvi.KVCacheGroup.from_layers(
                {
                    name: replace(layer_configs[name], spec=spec)
                    for name, spec in group.kv_cache_spec.kv_cache_specs.items()
                }
            )
            assert native.layer_names == group.layer_names


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Native manager configs require vLLM main.")
@pytest.mark.parametrize("policy", [{"extra_retained_tokens": 7}, {"bounded_replay": True}])
def test_native_window_policies_keep_separate_block_tables(policy):
    config, target = window_config()
    draft = {"model.layers.93.attn": window_spec(), "model.layers.94.attn": window_spec(**policy)}
    groups = paired_sfa_cache_groups(config, target | draft)[4:]

    assert [group.layer_names for group in groups] == [[name] for name in draft]
    layer_configs = make_layer_cache_configs(draft)
    for group in groups:
        native = kvi.KVCacheGroup.from_layers(
            {name: replace(layer_configs[name], spec=spec) for name, spec in group.kv_cache_spec.kv_cache_specs.items()}
        )
        assert native.manager_config == layer_configs[group.layer_names[0]].manager_config


@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_window_and_full_history_drafts_follow_their_own_ownership(dcp_sharded):
    config, target = window_config()
    full_name, window_name = "model.layers.93.attn", "model.layers.94.attn"
    full = AscendMLAAttentionSpec(
        block_size=12288,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        is_draft=True,
        non_causal_multi_token_decode=True,
        dcp_sharded=dcp_sharded,
    )
    target_groups = paired_sfa_cache_groups(config, target)

    groups = paired_sfa_cache_groups(config, target | {full_name: full, window_name: window_spec()})

    window_group = next(group for group in groups if window_name in group.layer_names)
    assert window_group.layer_names == [window_name]
    assert window_group.kv_cache_spec.block_size == 128
    full_group = next(group for group in groups if full_name in group.layer_names)
    assert full_group.kv_cache_spec.kv_cache_specs[full_name] is full
    assert full_group.is_eagle_group
    if dcp_sharded == target_groups[0].kv_cache_spec.dcp_sharded:
        assert full_group is groups[0]
    else:
        assert full_group.layer_names == [full_name]
        assert groups[0] == target_groups[0]


@pytest.mark.parametrize("draft_kind", ["window", "separate_full", "shared_full"])
@pytest.mark.parametrize("use_layer_configs", [False, True])
def test_only_shared_drafts_require_matching_block_table_coverage(monkeypatch, draft_kind, use_layer_configs):
    config, target = window_config()
    target_groups = paired_sfa_cache_groups(config, target)
    name = "model.layers.93.attn"
    if draft_kind == "window":
        draft = window_spec()
    else:
        draft = AscendMLAAttentionSpec(
            block_size=12288,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_draft=True,
            non_causal_multi_token_decode=True,
            dcp_sharded=target_groups[0].kv_cache_spec.dcp_sharded != (draft_kind == "separate_full"),
        )
    specs = target | {name: draft}
    layer_configs = (
        {key: LayerCacheConfig(spec, key == name) for key, spec in specs.items()} if use_layer_configs else None
    )
    monkeypatch.setattr(AscendSFAIndexerCacheSpec, "max_num_blocks_per_req", lambda *args: 999)

    def native_group(layers):
        width = 999 if any("indexer" in key for key in layers) else 12
        return SimpleNamespace(max_num_blocks_per_req=lambda *args: width)

    monkeypatch.setattr(paired_sfa_cache, "KVCacheGroup", SimpleNamespace(from_layers=native_group), raising=False)
    if draft_kind == "shared_full":
        with pytest.raises(ValueError, match="identical block-table coverage"):
            paired_sfa_cache_groups(config, specs, layer_configs=layer_configs)
    else:
        groups = paired_sfa_cache_groups(config, specs, layer_configs=layer_configs)
        assert groups[:-1] == target_groups
        assert groups[-1].layer_names == [name]


@pytest.mark.parametrize(("kernel_block", "num_kv_heads"), [(128, 64), (2048, 1), (2048, 64)])
def test_native_block_exceeding_target_page_or_alignment_keeps_independent_storage(kernel_block, num_kv_heads):
    config, target = window_config(target_block=1536)
    name = "model.layers.93.attn"
    original = window_spec(block_size=kernel_block, num_kv_heads=num_kv_heads)
    groups = paired_sfa_cache_groups(config, target | {name: original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs[name]
    assert resized == original
    assert groups[0].kv_cache_spec.block_size == 1536
    target_groups = paired_sfa_cache_groups(config, target)
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + original.page_size_bytes
    plan = paired_sfa_cache_config(config, groups, num_blocks=7)
    tensor = next(tensor for tensor in plan.kv_cache_tensors if tensor.layers == [name])
    assert tensor.block_stride == original.page_size_bytes
    assert tensor.layer_stride == 7 * original.page_size_bytes
    assert tensor.offset + tensor.layer_stride == tensor.size


def test_layer_config_window_policy_is_not_rewritten():
    config, target = window_config()
    name = "model.layers.93.attn"
    original = window_spec()
    specs = target | {name: original}
    layer_configs = {key: LayerCacheConfig(spec, key == name) for key, spec in specs.items()}
    groups = paired_sfa_cache_groups(config, specs, layer_configs=layer_configs)

    assert groups[:-1] == paired_sfa_cache_groups(config, target)
    assert groups[-1].layer_names == [name]
    assert groups[-1].kv_cache_spec.kv_cache_specs[name] is original
    assert specs[name] is original
    assert original.block_size == 128
    assert layer_configs[name].spec is original
