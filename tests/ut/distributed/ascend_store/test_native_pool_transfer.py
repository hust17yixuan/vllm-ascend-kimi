# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU checks for exact recurrent checkpoints and native pool shard identity."""

import ctypes
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
import torch
from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


def _database():
    database = ChunkedTokenDatabase(
        [KeyMetadata("native-v1:layout", 0, 0, 0), KeyMetadata("native-v1:layout", 7, 7, 0)],
        [12288, 1536],
        None,
        hash_block_size=1536,
    )
    database.set_group_buffers({0: [1000], 1: [1000000]}, {0: [12288], 1: [256]}, {0: [12288], 1: [512]})
    return database


def _hashes(count=16):
    return [f"hash-{index}" for index in range(count)]


@pytest.mark.parametrize("interleave", [128, 768, 1536])
def test_complete_page_roundtrip_preserves_each_rank_interleave_layout(interleave):
    block_size, dcp_size = 1536, 8
    page_bytes = block_size * ctypes.sizeof(ctypes.c_uint32)
    for rank in range(dcp_size):
        source = (ctypes.c_uint32 * (3 * block_size))()
        restored = (ctypes.c_uint32 * (3 * block_size))()
        expected = [
            (offset // interleave * dcp_size + rank) * interleave + offset % interleave for offset in range(block_size)
        ]
        source[block_size : 2 * block_size] = expected
        databases = []
        for tensor in (source, restored):
            database = ChunkedTokenDatabase(
                [KeyMetadata("native-v1:layout", 0, rank, 0)],
                [block_size * dcp_size],
                None,
                hash_block_size=block_size,
            )
            database.set_group_buffers({0: [ctypes.addressof(tensor)]}, {0: [page_bytes]})
            databases.append(database)
        source_addresses, source_sizes, _ = databases[0].prepare_value(0, block_size * dcp_size, [1])
        destination_addresses, destination_sizes, _ = databases[1].prepare_value(0, block_size * dcp_size, [2])

        assert source_sizes == destination_sizes == [page_bytes]
        ctypes.memmove(destination_addresses[0], source_addresses[0], page_bytes)

        assert list(restored[2 * block_size :]) == expected
        assert list(restored[: 2 * block_size]) == [0] * (2 * block_size)


def test_state_offloads_use_exact_block_and_boundary_hash():
    database = _database()
    records = list(database.process_boundary_state_offloads(_hashes(), [(0, 8, 12288), (1, 71, 12288)], 1))

    assert len(records) == 1
    start, end, key, block_hash, block_id = records[0]
    assert (start, end, block_hash, block_id) == (10752, 12288, "hash-7", 71)
    assert key.endswith("@hash-7")
    assert "@dcp:7@head_or_tp_rank:7@" in key
    assert database.prepare_value(start, end, [], kv_cache_group_id=1, block_id=block_id) == (
        [1000000 + 71 * 512],
        [256],
        71,
    )


@pytest.mark.parametrize("offload", [(1, 0, 12288), (1, -1, 12288), (1, 7, 0), (1, 7, 12287), (1, 7, 36864)])
def test_state_offloads_reject_null_unaligned_or_unhashed_checkpoints(offload):
    with pytest.raises(ValueError):
        list(_database().process_boundary_state_offloads(_hashes(), [offload], 1))


@pytest.mark.parametrize("offloads", [[], [(1, 71, 12288)]])
@pytest.mark.parametrize("positional_state", [[], [0], [0, 0, 900, 901, 902]])
def test_state_send_does_not_fall_back_to_null_tail_or_speculative_scratch(offloads, positional_state):
    database = _database()
    database.store_mask = Mock(return_value=[[], []])
    database.process_token_key_strings_with_block_ids = Mock(side_effect=AssertionError("positional state lookup"))
    store = SimpleNamespace(put=Mock(return_value=True))
    sender = SimpleNamespace(
        token_database=database,
        group_uses_align_state=[False, True],
        _get_block_size=database.get_block_size,
        _skip_null_blocks=Mock(return_value=True),
        _get_missing_indices=lambda keys, **kwargs: list(range(len(keys))),
        _prepare_value=database.prepare_value,
        put_step=8,
        dcp_size=8,
        pcp_size=1,
        pcp_rank=0,
        tp_rank=7,
        enable_kv_event=False,
        kv_role="kv_producer",
        m_store=store,
    )
    request = ReqMeta(
        req_id="retained-state",
        token_len_chunk=24576,
        block_ids_by_group=[[], positional_state],
        block_hashes=_hashes(),
        can_save=True,
        kv_cache_group_ids=[1],
        boundary_state_offloads=offloads,
    )

    KVCacheStoreSendingThread._handle_stored_request(sender, request)

    database.process_token_key_strings_with_block_ids.assert_not_called()
    if offloads:
        keys, addresses, sizes = store.put.call_args.args
        assert keys[0].endswith("@hash-7")
        assert addresses == [[1000000 + 71 * 512]]
        assert sizes == [[256]]
    else:
        store.put.assert_not_called()


def _scheduler():
    scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
    scheduler.pool_layout = SimpleNamespace(layout_id="layout", state_group_ids=(1,))
    scheduler.original_block_size = [1536, 1536]
    scheduler.cache_transfer_granularity = 12288
    scheduler.hash_block_size = 1536
    scheduler._unfinished_requests = {
        "request": (SimpleNamespace(block_hashes=_hashes(), prompt_token_ids=[0] * 24577), None)
    }
    scheduler._block_pool = SimpleNamespace(blocks=list(range(1000)), touch=Mock(), free_blocks=Mock())
    scheduler.get_sending_event_id = Mock(return_value=42)
    scheduler.sending_events = {}
    scheduler.sending_blocks = {}
    scheduler._loading_req_ids = set()
    scheduler._expected_worker_count = 8
    return scheduler


@pytest.mark.parametrize("skip_save", [False, True])
def test_scheduler_pins_only_exact_state_offers_and_refreshes_worker_tables(skip_save):
    scheduler = _scheduler()
    meta = AscendConnectorMetadata(set())
    meta.add_request(ReqMeta(req_id="request", block_ids_by_group=[[111], [222]], can_save=True))
    current_tables = [[31, 32], [0, 900, 901, 902]]
    state = SimpleNamespace(
        resolve_block_ids=Mock(return_value=current_tables),
        boundary_state_offloads={
            "request": [(0, 81, 12288), (1, 0, 12288), (1, 71, 12288), (1, 72, 24576), (1, 73, 1536)]
        },
    )

    scheduler._prepare_native_metadata(meta, SimpleNamespace(kv_connector_block_state=state), skip_save)

    assert meta.pool_layout_id == "layout"
    assert meta.requests[0].block_ids_by_group == current_tables
    assert meta.requests[0].boundary_state_offloads == []
    if skip_save:
        assert len(meta.requests) == 1
        scheduler._block_pool.touch.assert_not_called()
        return
    assert len(meta.requests) == 2
    state_request = meta.requests[1]
    assert state_request.boundary_state_offloads == [(1, 71, 12288), (1, 72, 24576)]
    assert state_request.kv_cache_group_ids == [1]
    assert state_request.event_id == 42
    scheduler._block_pool.touch.assert_called_once_with([71, 72])
    assert scheduler.sending_blocks == {42: [71, 72]}

    scheduler.update_connector_output(
        SimpleNamespace(finished_recving=None, kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({42: 7}))
    )
    scheduler._block_pool.free_blocks.assert_not_called()
    scheduler.update_connector_output(
        SimpleNamespace(finished_recving=None, kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({42: 1}))
    )
    scheduler._block_pool.free_blocks.assert_called_once_with([71, 72])
    assert scheduler.sending_blocks == scheduler.sending_events == {}


def test_scheduler_requires_native_block_state_before_serializing_requests():
    scheduler = _scheduler()
    meta = AscendConnectorMetadata(set())
    meta.add_request(ReqMeta(req_id="request"))
    with pytest.raises(RuntimeError, match="KVConnectorBlockState"):
        scheduler._prepare_native_metadata(meta, SimpleNamespace(), False)


@pytest.mark.parametrize(
    "expected,received", [(None, None), ("layout", "layout"), (None, "layout"), ("layout", None), ("layout", "other")]
)
def test_worker_checks_scheduler_layout_before_transfer(expected, received):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pool_layout = SimpleNamespace(layout_id=expected) if expected else None
    meta = AscendConnectorMetadata(set())
    meta.pool_layout_id = received
    if expected == received:
        worker.validate_pool_metadata(meta)
    else:
        for transfer in (worker.start_load_kv, worker.wait_for_save):
            with pytest.raises(ValueError, match="different pool layouts"):
                transfer(meta)


@pytest.mark.parametrize("dcp_size", [1, 4, 8])
def test_native_state_lookup_requires_only_real_dcp_tp_pairs(dcp_size):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pool_layout = SimpleNamespace(layout_id="layout", state_group_ids=(1,))
    worker.pp_size, worker.tp_size, worker.dcp_size = 2, 8, dcp_size
    worker.use_kvpp = worker.tp_mismatch = worker.use_sparse = False
    worker.use_mla = True
    worker.put_step = 8
    worker.num_kv_head = 1
    worker.group_uses_align_state = [False, True]
    keys = [f"native-v1:layout@dcp:0@head_or_tp_rank:0@pp_rank:0@group:1@hash-{i}" for i in range(2)]

    actual = worker._expand_lookup_keys_by_rank(keys, 1)

    expected = {
        f"native-v1:layout@dcp:{tp % dcp_size}@head_or_tp_rank:{tp}@pp_rank:{pp}@group:1@hash-{i}"
        for pp in range(2)
        for tp in range(8)
        for i in range(2)
    }
    assert set(actual) == expected
    assert len(actual) == len(expected)
    # lookup_scheduler slices one contiguous result row per physical shard.
    assert all(
        actual[index].rsplit("@", 1)[0] == actual[index + 1].rsplit("@", 1)[0] for index in range(0, len(actual), 2)
    )
    attention = worker._expand_lookup_keys_by_rank([keys[0].replace("@group:1", "@group:0")], 0)
    assert len(attention) == 2 * dcp_size


def _geometry_worker(specs, caches, *, state=False, interleave=768):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pool_layout = SimpleNamespace(state_group_ids=(0,) if state else ())
    worker.num_blocks, worker.dcp_size = 3, 8
    worker.original_block_size = [1536]
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave))
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=UniformTypeKVCacheSpecs(block_size=1536, kv_cache_specs=specs))]
    )
    worker.use_layerwise = False
    worker.kv_caches = caches
    worker.hf_config = SimpleNamespace(num_hidden_layers=2)
    worker.num_layers = 2
    worker._global_to_local_layer = {}
    for name in (
        "group_kv_caches_base_addr",
        "group_block_len",
        "group_block_stride",
        "group_layer_cache_entry_offsets",
        "group_cache_entry_segments",
        "group_num_layers",
    ):
        setattr(worker, name, {})
    return worker


def _page_components(pages, shapes, dtypes, padding=16):
    byte_counts = [
        math.prod(shape) * torch.empty((), dtype=dtype).element_size() for shape, dtype in zip(shapes, dtypes)
    ]
    stride_bytes = sum(byte_counts) + padding
    raw = torch.full(((pages + 2) * stride_bytes,), 0xA5, dtype=torch.uint8)
    caches = []
    offset = stride_bytes
    for shape, dtype, size in zip(shapes, dtypes, byte_counts):
        element_size = torch.empty((), dtype=dtype).element_size()
        strides = (stride_bytes // element_size, *(math.prod(shape[i + 1 :]) for i in range(len(shape))))
        caches.append(
            torch.as_strided(raw.view(dtype), (pages, *shape), strides, storage_offset=offset // element_size)
        )
        offset += size
    return raw, tuple(caches)


@pytest.mark.parametrize("replication", [1, 8])
@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("quantized_indexer", [False, True])
def test_native_main_and_replicated_indexer_transfer_complete_manager_pages(replication, padding, quantized_indexer):
    main_name, indexer_name = "model.layers.0.self_attn.attn", "model.layers.0.self_attn.indexer.k_cache"
    specs = {
        main_name: AscendMLAAttentionSpec(block_size=1536, num_kv_heads=1, head_size=6, dtype=torch.uint8),
        indexer_name: AscendSFAIndexerCacheSpec(
            block_size=1536,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.uint8,
            scale_dim=1 if quantized_indexer else 0,
            scale_dtype=torch.float32,
            sfa_dcp_replicated_indexer_size=replication,
        ),
    }
    shapes = {main_name: [(128, 1, 4), (128, 1, 2)], indexer_name: [(128, 1, 4)]}
    dtypes = {main_name: [torch.uint8, torch.uint8], indexer_name: [torch.uint8]}
    if quantized_indexer:
        shapes[indexer_name].append((128, 1, 1))
        dtypes[indexer_name].append(torch.float32)
    scales = {main_name: 12, indexer_name: 12 * replication}
    allocations = [
        {name: _page_components(3 * scales[name], shapes[name], dtypes[name], padding) for name in specs}
        for _ in range(3)
    ]
    source, destination, expected = allocations
    for name, (_, caches) in source.items():
        for component, cache in enumerate(caches):
            cache.copy_(torch.arange(cache.numel()).reshape(cache.shape).remainder(97) + component * 100)
        for original, reference in zip(caches, expected[name][1]):
            reference[2 * scales[name] :].copy_(original[scales[name] : 2 * scales[name]])

    databases = []
    for allocation in (source, destination):
        worker = _geometry_worker(specs, {name: buffers[1] for name, buffers in allocation.items()})
        worker._infer_cache_group_metadata(0, list(specs))
        database = ChunkedTokenDatabase([], [12288], None)
        database.set_group_buffers(worker.group_kv_caches_base_addr, worker.group_block_len, worker.group_block_stride)
        databases.append(database)
    addresses, sizes, _ = databases[0].prepare_value(0, 12288, [1])
    restored_addresses, restored_sizes, _ = databases[1].prepare_value(0, 12288, [2])
    assert sizes == restored_sizes
    for source_address, target_address, size in zip(addresses, restored_addresses, sizes):
        ctypes.memmove(target_address, source_address, size)
    for name in specs:
        assert torch.equal(destination[name][0], expected[name][0]), name
    assert sum(sizes) == sum(
        cache[0].numel() * cache.element_size() * scales[name] for name in specs for cache in source[name][1]
    )


@pytest.mark.parametrize("failure", ["interleave", "extra_pages", "replication", "missing_scale", "wrong_scale_dtype"])
def test_native_replicated_indexer_rejects_invalid_physical_geometry(failure):
    name = "model.layers.0.self_attn.indexer.k_cache"
    replication = 4 if failure == "replication" else 8
    spec = AscendSFAIndexerCacheSpec(
        block_size=1536,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.uint8,
        scale_dim=1,
        scale_dtype=torch.float32,
        sfa_dcp_replicated_indexer_size=replication,
    )
    pages = 3 * 12 * replication * (2 if failure == "extra_pages" else 1)
    _, caches = _page_components(pages, [(128, 1, 4), (128, 1, 1)], [torch.uint8, torch.float32])
    if failure == "missing_scale":
        caches = caches[:1]
    elif failure == "wrong_scale_dtype":
        caches = (caches[0], caches[1].to(torch.uint8))
    worker = _geometry_worker({name: spec}, {name: caches}, interleave=16 if failure == "interleave" else 768)
    with pytest.raises(ValueError, match="kernel block_size=128" if failure == "interleave" else "native_v1"):
        worker._infer_cache_group_metadata(0, [name])


def test_native_state_page_transfer_preserves_components_padding_and_adjacent_pages():
    name = "model.layers.1.linear_attn"
    spec = MambaSpec(
        block_size=1536, shapes=((2, 4), (3, 4)), dtypes=(torch.float32, torch.float16), mamba_cache_mode="align"
    )
    allocations = [_page_components(3, spec.shapes, spec.dtypes) for _ in range(3)]
    source, destination, expected = allocations
    for component, (original, reference) in enumerate(zip(source[1], expected[1])):
        original.fill_(component + 1)
        reference[2].copy_(original[1])
    databases = []
    for _, caches in (source, destination):
        worker = _geometry_worker({name: spec}, {name: caches}, state=True)
        worker._infer_cache_group_metadata(0, [name])
        database = ChunkedTokenDatabase([], [1536], None)
        database.set_group_buffers(worker.group_kv_caches_base_addr, worker.group_block_len, worker.group_block_stride)
        databases.append(database)
    addresses, sizes, _ = databases[0].prepare_value(0, 1536, [1])
    target_addresses, target_sizes, _ = databases[1].prepare_value(0, 1536, [2])
    assert sizes == target_sizes == [32, 24]
    for source_address, target_address, size in zip(addresses, target_addresses, sizes):
        ctypes.memmove(target_address, source_address, size)
    assert torch.equal(destination[0], expected[0])


@pytest.mark.parametrize("failure", ["extra_pages", "missing_component", "wrong_dtype", "noncontiguous", "overlap"])
def test_native_state_rejects_incomplete_or_non_page_geometry(failure):
    name = "model.layers.1.linear_attn"
    spec = MambaSpec(
        block_size=1536, shapes=((2, 2), (2, 2)), dtypes=(torch.float32, torch.float32), mamba_cache_mode="align"
    )
    _, caches = _page_components(6 if failure == "extra_pages" else 3, spec.shapes, spec.dtypes)
    if failure == "missing_component":
        caches = caches[:1]
    elif failure == "wrong_dtype":
        caches = (caches[0].to(torch.float16), caches[1])
    elif failure == "noncontiguous":
        caches = (caches[0].transpose(1, 2), caches[1])
    elif failure == "overlap":
        caches = (torch.as_strided(caches[0], caches[0].shape, (3, 2, 1)), caches[1])
    worker = _geometry_worker({name: spec}, {name: caches}, state=True)
    with pytest.raises(ValueError, match="native_v1"):
        worker._infer_cache_group_metadata(0, [name])


@pytest.mark.parametrize("states", [None, [], [1] * 7, [1] * 9, [1] * 7 + [-1], [1] * 7 + [0], [1] * 8])
def test_native_lookup_requires_one_successful_response_for_every_shard(states):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pool_layout = SimpleNamespace(layout_id="layout")
    worker.num_kv_cache_groups = 1
    worker.token_database = SimpleNamespace(process_token_key_strings=Mock(return_value=[(0, 12288, "key", "hash")]))
    worker._expand_lookup_key_variants = Mock(return_value=[f"key-rank-{rank}" for rank in range(8)])
    worker.m_store = SimpleNamespace(exists=Mock(return_value=states))
    found = []

    def find_reachable(block_hashes, token_len, query, **kwargs):
        found.extend(query(0, ["hash"], None))
        return 12288 if found else 0

    worker.cache_coordinator = SimpleNamespace(
        group_effective_block_sizes=[12288], find_reachable_hit_tokens=find_reachable
    )
    result = worker._lookup_with_coordinator(12288, ["hash"], [0], False, True)
    assert result == (12288 if states == [1] * 8 else 0)
    assert found == (["hash"] if states == [1] * 8 else [])
    worker.m_store.exists.assert_called_once_with([f"key-rank-{rank}" for rank in range(8)])


def test_native_lookup_without_keys_does_not_query_backend():
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pool_layout = SimpleNamespace(layout_id="layout")
    worker.num_kv_cache_groups = 1
    worker.token_database = SimpleNamespace(process_token_key_strings=Mock(return_value=[]))
    worker.m_store = SimpleNamespace(exists=Mock())

    def find_reachable(block_hashes, token_len, query, **kwargs):
        assert query(0, [], None) == []
        return 0

    worker.cache_coordinator = SimpleNamespace(
        group_effective_block_sizes=[12288], find_reachable_hit_tokens=find_reachable
    )
    assert worker._lookup_with_coordinator(12288, ["hash"], [0], False, True) == 0
    worker.m_store.exists.assert_not_called()
