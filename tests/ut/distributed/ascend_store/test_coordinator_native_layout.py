# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests of native-layout hit reconciliation and recurrent replay.

The manager doubles implement dense KV and sparse endpoint-state lookup. They
exercise the external coordinator independently of NPU allocation and transport.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import get_block_hashes
# isort: on


class _DenseManager:
    def __init__(self, block_size):
        self.block_size = block_size

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        **kwargs,
    ):
        block_size = kv_cache_spec.block_size
        hashes = get_block_hashes(block_hashes, block_size, block_pool.hash_block_size)
        computed = tuple([] for _ in kv_cache_group_ids)
        for block_hash in hashes[: max_length // block_size]:
            cached = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if cached is None:
                break
            for blocks, block in zip(computed, cached):
                blocks.append(block)
        hit = len(computed[0]) * block_size
        if drop_eagle_block:
            hit = max(0, hit - block_size)
        hit = hit // alignment_tokens * alignment_tokens
        for blocks in computed:
            del blocks[hit // block_size :]
        return computed, hit

    @classmethod
    def reachable_block_mask(cls, **kwargs):
        return None


class _StateManager(_DenseManager):
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        **kwargs,
    ):
        block_size = kv_cache_spec.block_size
        hashes = get_block_hashes(block_hashes, block_size, block_pool.hash_block_size)
        for index in range(min(max_length // block_size, len(hashes)) - 1, -1, -1):
            hit = (index + 1) * block_size
            if hit % alignment_tokens:
                continue
            cached = block_pool.get_cached_block(hashes[index], kv_cache_group_ids)
            if cached is not None:
                return tuple([block_pool.null_block] * index + [block] for block in cached), hit
        return tuple([] for _ in kv_cache_group_ids), 0


class _RetainedDenseManager(_DenseManager):
    retains_longer_hit = True


def _hashes(count=16):
    return [bytes([index]) * 32 for index in range(count)]


def _full_spec(head_size=1, block_size=1536):
    return FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=head_size, dtype=torch.float32)


def _state_spec(block_size=1536):
    return MambaSpec(block_size=block_size, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align")


def _coordinator(*, draft=False, block_size=1536, lcm=12288, hash_size=1536, use_eagle=False):
    groups = [KVCacheGroupSpec(["target"], _full_spec(block_size=block_size))]
    sizes = [lcm]
    if draft:
        groups.append(KVCacheGroupSpec(["draft"], _full_spec(head_size=2, block_size=block_size)))
        sizes.append(lcm)
    groups.append(KVCacheGroupSpec(["state"], _state_spec(block_size)))
    sizes.append(block_size)
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._get_manager_class",
        side_effect=lambda spec, role=None: _StateManager if isinstance(spec, MambaSpec) else _DenseManager,
    ):
        return AscendStoreCoordinator(
            groups,
            scheduler_block_size=lcm,
            hash_block_size=hash_size,
            group_block_sizes=sizes,
            group_cache_families=["default"] * len(groups),
            full_blocks_only=True,
            use_eagle=use_eagle,
        )


def _native(coord, boundaries=(12287,), manager_classes=None):
    classes = manager_classes or [coord.group_manager_classes[i] for i in range(len(coord.kv_cache_groups))]
    return SimpleNamespace(
        single_type_managers=tuple(cls(size) for cls, size in zip(classes, coord.group_effective_block_sizes)),
        block_pool=SimpleNamespace(hash_block_size=coord.hash_block_size),
        eagle_group_ids=set(),
        get_replay_boundaries=Mock(return_value=boundaries),
    )


class TestNativeLayoutCoordinator(unittest.TestCase):
    def test_worker_load_mask_restores_exact_endpoint_without_eagle_drop(self):
        coord = _coordinator(use_eagle=True)
        self.assertIsNone(coord.native_coordinator)
        self.assertEqual(coord.load_mask(_hashes(), 12288), ([True], [False] * 7 + [True]))
        self.assertEqual(coord.load_mask(_hashes(), 24576), ([True, True], [False] * 15 + [True]))

    def test_full_mode_rejects_partial_lcm_hit(self):
        coord = _coordinator()
        queries = []

        def query(group, hashes, mask):
            queries.append((group, list(hashes)))
            return hashes

        self.assertEqual(coord.find_reachable_hit_tokens(_hashes(), 16384, query), 12288)
        self.assertEqual(len(queries[0][1]), 1)
        self.assertEqual(len(queries[1][1]), 8)

    def test_sub_lcm_prompt_does_not_query_pool(self):
        query = Mock()
        self.assertEqual(_coordinator().find_reachable_hit_tokens(_hashes(), 4096, query), 0)
        query.assert_not_called()

    def test_mixed_hbm_and_pool_requires_complete_attention_prefix(self):
        coord = _coordinator()
        hashes = _hashes()

        def query(group, group_hashes, mask):
            return [hashes[15]]

        self.assertEqual(coord.find_reachable_hit_tokens(hashes, 24576, query, hbm_hit_tokens=12288), 24576)
        self.assertEqual(coord.find_reachable_hit_tokens(hashes, 24576, query, hbm_hit_tokens=4096), 0)

    def test_missing_remote_state_cannot_extend_local_hbm_hit(self):
        coord = _coordinator()
        hashes = _hashes()

        def query(group, group_hashes, mask):
            return [hashes[15]] if group == 0 else []

        self.assertEqual(coord.find_reachable_hit_tokens(hashes, 24576, query, hbm_hit_tokens=12288), 12288)

    def test_recurrent_hit_trims_every_target_and_draft_full_group(self):
        coord = _coordinator(draft=True)
        hashes = _hashes()
        exists = {(group, hashes[index]) for group in (0, 1) for index in (7, 15)} | {(2, hashes[7])}
        masks, hit = coord.find_longest_cache_hit(hashes, 24576, ExternalCachedBlockPool(1536, exists))
        self.assertEqual(hit, 12288)
        self.assertEqual(masks, ([True], [True], [False] * 7 + [True]))

    def test_binding_keeps_role_manager_and_its_longer_hit_contract(self):
        coord = _coordinator(draft=True)
        coord.bind_native_coordinator(
            _native(coord, manager_classes=[_DenseManager, _RetainedDenseManager, _StateManager])
        )
        hashes = _hashes()
        exists = {(group, hashes[index]) for group in (0, 1) for index in (7, 15)} | {(2, hashes[7])}
        masks, hit = coord.find_longest_cache_hit(hashes, 24576, ExternalCachedBlockPool(1536, exists))
        self.assertEqual(hit, 12288)
        self.assertEqual(masks, ([True], [True, True], [False] * 7 + [True]))

    def test_binding_rejects_wrong_group_or_hash_geometry(self):
        for wrong_hash in (False, True):
            with self.subTest(wrong_hash=wrong_hash):
                coord = _coordinator()
                native = _native(coord)
                if wrong_hash:
                    native.block_pool.hash_block_size = 12288
                else:
                    native.single_type_managers[-1].block_size = 12288
                with self.assertRaisesRegex(ValueError, "geometry differs"):
                    coord.bind_native_coordinator(native)

    def test_replay_uses_native_resend_not_extension_checkpoint(self):
        coord = _coordinator()
        native = _native(coord, boundaries=(12288, 24576))
        coord.bind_native_coordinator(native)
        request = SimpleNamespace(num_tokens=36864)
        self.assertEqual(coord.get_max_replay_hit_tokens(request), 12288)
        native.get_replay_boundaries.assert_called_once_with(request)

    def test_replay_caps_last_token_before_rounding(self):
        coord = _coordinator()
        coord.bind_native_coordinator(_native(coord, boundaries=(24576,)))
        self.assertEqual(coord.get_max_replay_hit_tokens(SimpleNamespace(num_tokens=24576)), 12288)

    def test_native_replay_lookup_requires_scheduler_binding(self):
        with self.assertRaisesRegex(RuntimeError, "cache-manager binding"):
            _coordinator().get_max_replay_hit_tokens(SimpleNamespace(num_tokens=24576))

    def test_mamba_eagle_flag_cannot_grow_past_attention_hit(self):
        coord = _coordinator(block_size=16, lcm=16, hash_size=16)
        coord.eagle_attn_group_indices = {1}
        hashes = _hashes(2)
        masks, hit = coord.find_longest_cache_hit(
            hashes, 32, ExternalCachedBlockPool(16, {(0, hashes[0]), (1, hashes[1])})
        )
        self.assertEqual(hit, 0)
        self.assertEqual(masks, ([], []))


if __name__ == "__main__":
    unittest.main()
