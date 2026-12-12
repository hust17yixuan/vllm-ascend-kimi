# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _max_memory_usage_bytes_from_groups
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import validate_hisparse_pd_config
from vllm_ascend.hisparse.binding import _bind_dspark_views
from vllm_ascend.hisparse.dspark import plan_hisparse_draft_groups
from vllm_ascend.hisparse.layout import get_group_layer_layouts, get_hybrid_sfa_hisparse_groups


def runtime():
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32768, hf_config=SimpleNamespace(index_topk=2048)),
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=8192, eager_host_mirror=True)
        ),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            mamba_cache_mode="align",
        ),
        max_in_flight_tokens=4096,
    )


@pytest.mark.parametrize("with_draft", [False, True])
def test_hybrid_hisparse_preserves_native_indexer_and_target_groups(with_draft):
    config = runtime()
    if not with_draft:
        config.speculative_config = None
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        cache_role=SparseCacheRole.INDEXER,
        cache_sparse_li_c8=True,
        scale_dim=1,
        scale_dtype=torch.float16,
    )
    source = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        cache_role=SparseCacheRole.SPARSE,
        state_content_bytes=656,
        block_stride_alignment=128 * 656,
        is_index_group_leader=True,
    )
    state = MambaSpec(
        block_size=128,
        shapes=((32, 64), (16, 64, 64)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    specs = {"target.main": source, "target.indexer": indexer, "target.kda": state}
    drafts = (
        {
            f"draft.{i}": FullAttentionSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, is_draft=True
            )
            for i in range(3)
        }
        if with_draft
        else {}
    )
    groups = get_hybrid_sfa_hisparse_groups(config, {**specs, **drafts})
    assert groups is not None
    assert [group.layer_names for group in groups if group.host_resident] == [["target.main"]]
    placed = {
        name: spec
        for group in groups
        if not group.host_resident
        for name, spec in get_group_layer_layouts(group).items()
    }
    assert placed["target.indexer"].block_size == 128
    assert placed["target.kda"] == state
    assert isinstance(groups[-1].kv_cache_spec, MambaSpec)
    assert all(placed[name].is_draft for name in drafts)
    fixed = [group for group in groups if all(name not in drafts for name in group.layer_names)]
    baseline = plan_hisparse_draft_groups(config, fixed, drafts, optimize=False)
    builder = DefaultKVCacheConfigBuilder()
    assert _max_memory_usage_bytes_from_groups(builder, config, groups) <= _max_memory_usage_bytes_from_groups(
        builder, config, baseline
    )
    consumer = SimpleNamespace(is_kv_consumer=True)
    cache = KVCacheConfig(2, [], groups, hisparse_host_num_blocks=16)
    validate_hisparse_pd_config(consumer, cache)
    extra_target = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    cache.kv_cache_groups.append(KVCacheGroupSpec(["unclassified"], extra_target))
    with pytest.raises(ValueError, match="Only recurrent states and BF16 draft"):
        validate_hisparse_pd_config(consumer, cache)


def test_hisparse_draft_views_share_strided_storage_with_offsets():
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, is_draft=True)
    config = KVCacheConfig(2, [], [KVCacheGroupSpec(["draft"], spec)])
    storage = torch.zeros(2 * 10000, dtype=torch.bfloat16)
    cache = storage.as_strided((2, 1, 128, 32), (10000, 4096, 32, 1), storage_offset=256)
    backend = SimpleNamespace(
        uses_contiguous_cache_components=True,
        get_kv_cache_shape=lambda blocks, tokens, heads, width: (2, blocks, heads, tokens, width),
    )
    caches = {"draft": cache}
    _bind_dspark_views(config, caches, {"draft": SimpleNamespace(get_attn_backend=lambda: backend)})
    key, value = caches["draft"]
    assert key.stride(0) == value.stride(0) == 10000
    assert key.storage_offset() == 256
    assert value.storage_offset() == 256 + 128 * 16
    value[1].fill_(5)
    assert storage[10000 + value.storage_offset()].item() == 5
    assert key.count_nonzero().item() == 0
