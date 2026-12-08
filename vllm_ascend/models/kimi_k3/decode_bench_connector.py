# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Simulated decode KV for Kimi's block-indexed Ascend cache views."""

from itertools import groupby

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector as BaseDecodeBenchConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnectorMetadata,
)
from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs


def _zero_blocks(cache, block_ids, rows_per_block):
    # The FP8 cache may be exposed as a tensor whose zero kernel is unavailable.
    if cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        cache = cache.view(torch.uint8)
    for _, run in groupby(enumerate(sorted(block_ids)), lambda pair: pair[1] - pair[0]):
        rows = [block_id for _, block_id in run]
        cache[rows[0] * rows_per_block : (rows[-1] + 1) * rows_per_block].zero_()


class DecodeBenchConnector(BaseDecodeBenchConnector):
    """Reuse upstream admission and zero only the logical blocks being loaded."""

    def start_load_kv(self, forward_context, **kwargs):
        worker = self.connector_worker
        metadata = self._connector_metadata
        assert worker is not None and worker.kv_caches is not None
        assert isinstance(metadata, DecodeBenchConnectorMetadata)
        if not metadata.reqs_to_fill:
            return
        config = self._kv_cache_config
        for group_index, group in enumerate(config.kv_cache_groups):
            block_ids = {
                block_id
                for blocks_by_group, _ in metadata.reqs_to_fill.values()
                for block_id in blocks_by_group[group_index]
            }
            if not block_ids:
                continue
            if min(block_ids) < 0 or max(block_ids) >= config.num_blocks:
                raise ValueError(f"Invalid simulated KV block IDs in group {group_index}")
            for layer in group.layer_names:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[layer]
                view = worker.kv_caches[layer]
                for cache in (view,) if isinstance(view, torch.Tensor) else view:
                    if isinstance(spec, MambaSpec):
                        if cache.shape[0] < config.num_blocks:
                            raise ValueError(f"Invalid KDA cache shape for {layer}: {cache.shape}")
                        rows_per_block = 1
                    else:
                        rows_per_block, remainder = divmod(cache.shape[0], config.num_blocks)
                        if rows_per_block == 0 or remainder:
                            raise ValueError(f"Invalid attention cache shape for {layer}: {cache.shape}")
                    _zero_blocks(cache, block_ids, rows_per_block)
