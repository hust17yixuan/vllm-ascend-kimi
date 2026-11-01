# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The opt-in, global-token layout contract for bulk AscendStore objects.

Allocation pages and DCP token ownership are separate units. Attention pages
cover ``block_size * DCP`` logical tokens; a recurrent checkpoint still covers
``block_size`` logical tokens. Keep this contract shared by the scheduler,
worker and the native scheduler's hash-size resolver.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, UniformTypeKVCacheSpecs

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

NATIVE_POOL_LAYOUT = "native_v1"
_OBJECT_LAYOUT_VERSION = 1
_STORE_CONNECTORS = frozenset({"AscendStoreConnector"})
_MULTI_CONNECTORS = frozenset({"MultiConnector", "AscendMultiConnector"})


def _get(config: Any, name: str, default: Any = None) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def get_native_pool_extra_config(vllm_config: VllmConfig) -> Mapping[str, Any] | None:
    """Find the single opted-in store, including stores inside MultiConnector."""

    def find(transfer: Any) -> list[Mapping[str, Any]]:
        if transfer is None:
            return []
        extra = _get(transfer, "kv_connector_extra_config", {}) or {}
        connector = _get(transfer, "kv_connector")
        if connector in _MULTI_CONNECTORS:
            return [entry for child in extra.get("connectors", ()) for entry in find(child)]
        if connector in _STORE_CONNECTORS and extra.get("pool_layout") == NATIVE_POOL_LAYOUT:
            return [extra]
        return []

    matches = find(_get(vllm_config, "kv_transfer_config"))
    if len(matches) > 1:
        raise ValueError("native_v1 requires exactly one AscendStoreConnector in a connector tree")
    return matches[0] if matches else None


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"native_v1 requires a positive integer {name}, got {value!r}")
    return value


def validate_native_pool_config(vllm_config: VllmConfig, extra_config: Mapping[str, Any] | None = None) -> None:
    """Validate the profile before cache specs exist (also used by platform)."""
    extra = extra_config if extra_config is not None else get_native_pool_extra_config(vllm_config)
    if extra is None or extra.get("pool_layout") != NATIVE_POOL_LAYOUT:
        raise ValueError("native_v1 requires pool_layout='native_v1'")
    if str(extra.get("backend", "mooncake")).lower() != "memcache":
        raise ValueError("native_v1 requires backend='memcache'")
    if extra.get("use_layerwise", False) is not False:
        raise ValueError("native_v1 requires use_layerwise=False (bulk transfer)")
    if extra.get("discard_partial_chunks", True) is not True:
        raise ValueError("native_v1 requires discard_partial_chunks=True")
    if extra.get("load_async", False) is not False:
        raise ValueError("native_v1 requires load_async=False")
    parallel = vllm_config.parallel_config
    if _get(parallel, "prefill_context_parallel_size", 1) != 1:
        raise ValueError("native_v1 requires prefill_context_parallel_size=1")
    topology = {
        "tp": _positive_int(_get(parallel, "tensor_parallel_size", 1), "tensor_parallel_size"),
        "pp": _positive_int(_get(parallel, "pipeline_parallel_size", 1), "pipeline_parallel_size"),
        "dcp": _positive_int(_get(parallel, "decode_context_parallel_size", 1), "decode_context_parallel_size"),
        "pcp": 1,
    }
    for stage in ("prefill", "decode"):
        for axis, local_size in topology.items():
            key = f"{stage}_{axis}_size"
            if key in extra and _positive_int(extra[key], key) != local_size:
                raise ValueError(f"native_v1 requires the same peer layout: {key} must equal {local_size}")
    if "prefill_pp_layer_partition" in extra:
        raise ValueError("native_v1 does not support prefill_pp_layer_partition adaptation")


def _layer_specs(spec: Any) -> tuple[Any, ...]:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        specs = tuple(spec.kv_cache_specs.values())
        if not specs:
            raise ValueError("native_v1 does not support an empty UniformTypeKVCacheSpecs group")
        return specs
    return (spec,)


def _group_geometry(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> tuple[tuple[int, ...], tuple[int, ...]]:
    groups = _get(kv_cache_config, "kv_cache_groups")
    if not groups:
        raise ValueError("native_v1 requires resolved KV cache groups")
    dcp = _positive_int(_get(vllm_config.parallel_config, "decode_context_parallel_size", 1), "DCP size")
    interleave = _positive_int(
        _get(vllm_config.parallel_config, "cp_kv_cache_interleave_size", 1), "CP interleave size"
    )
    original_sizes: list[int] = []
    effective_sizes: list[int] = []
    for group_id, group in enumerate(groups):
        geometries = set()
        for spec in _layer_specs(group.kv_cache_spec):
            block_size = _positive_int(spec.block_size, f"group {group_id} block_size")
            if not _get(spec, "prefix_cacheable", True) or not _get(spec, "participates_in_prefix_caching", True):
                raise ValueError(f"native_v1 does not support private cache group {group_id}")
            if isinstance(spec, MambaSpec):
                if spec.mamba_cache_mode != "align":
                    raise ValueError(f"native_v1 requires mamba_cache_mode='align' in group {group_id}")
                if _get(vllm_config.cache_config, "enable_prefix_caching", False) is not True:
                    raise ValueError(
                        "native_v1 recurrent-state pooling requires enable_prefix_caching=True "
                        "(--enable-prefix-caching): vLLM exports exact boundary states only with prefix caching enabled"
                    )
                geometries.add((block_size, block_size, "state"))
            elif isinstance(spec, FullAttentionSpec):
                if dcp > 1 and block_size % interleave:
                    raise ValueError(
                        f"native_v1 group {group_id} block_size={block_size} must be divisible by "
                        f"cp_kv_cache_interleave_size={interleave}"
                    )
                geometries.add((block_size, block_size * dcp, "attention"))
            else:
                raise ValueError(
                    f"native_v1 does not support cache spec {type(spec).__name__} in group {group_id}; "
                    "only FullAttentionSpec and aligned MambaSpec ownership is implemented"
                )
        if len(geometries) != 1:
            raise ValueError(f"native_v1 group {group_id} has incompatible token ownership across its layers")
        original, effective, _ = geometries.pop()
        if group.kv_cache_spec.block_size != original:
            raise ValueError(f"native_v1 group {group_id} wrapper block_size disagrees with its layers")
        original_sizes.append(original)
        effective_sizes.append(effective)
    return tuple(original_sizes), tuple(effective_sizes)


def resolve_native_pool_block_sizes(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> tuple[int, int]:
    """Resolve native scheduler and Request hash units in global tokens.

    This is shared with the Ascend vLLM compatibility patch: the connector must
    not generate hashes using a different unit from Request.block_hashes.
    Attention-only connector hashing remains enabled when local prefix caching
    is disabled. Recurrent groups require native checkpoint retention/export.
    """
    validate_native_pool_config(vllm_config)
    _, effective_sizes = _group_geometry(vllm_config, kv_cache_config)
    scheduler_size = math.lcm(*effective_sizes)
    requested = _get(vllm_config.cache_config, "prefix_match_unit")
    hash_size = math.gcd(*effective_sizes) if requested is None else _positive_int(requested, "prefix_match_unit")
    if any(size % hash_size for size in effective_sizes):
        raise ValueError(
            f"native_v1 prefix_match_unit={hash_size} must divide every effective group block size {effective_sizes}"
        )
    if len(effective_sizes) == 1 and hash_size != effective_sizes[0]:
        # Both supported vLLM lanes select UnitaryKVCacheCoordinator here;
        # it requires a complete page hash, unlike the hybrid coordinator.
        raise ValueError("native_v1 single-group caches require prefix_match_unit to equal the effective block size")
    for group in kv_cache_config.kv_cache_groups:
        for spec in _layer_specs(group.kv_cache_spec):
            tokens_per_state = _get(spec, "tokens_per_state", 1)
            if isinstance(tokens_per_state, int) and hash_size % tokens_per_state:
                raise ValueError("native_v1 hash_block_size must align with every cache spec's tokens_per_state")
    return scheduler_size, hash_size


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Enum):
        return _canonical(value.value)
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if is_dataclass(value):
        return {field.name: _canonical(getattr(value, field.name)) for field in fields(value)}
    if type(value).__module__ == "torch" and type(value).__name__ == "dtype":
        return str(value)
    raise ValueError(f"native_v1 cannot fingerprint layout value of type {type(value).__name__}")


def _spec_identity(spec: Any) -> dict[str, Any]:
    # EngineCore unwraps UniformTypeKVCacheSpecs to the first inner spec when
    # making scheduler config. Canonicalize the same way on both endpoints.
    spec = _layer_specs(spec)[0]
    attributes = {field.name: getattr(spec, field.name) for field in fields(spec)} if is_dataclass(spec) else vars(spec)
    return {"type": f"{type(spec).__module__}.{type(spec).__qualname__}", "attributes": _canonical(attributes)}


def _model_format_identity(model: Any) -> dict[str, Any]:
    text_config = _get(model, "hf_text_config")
    hf_config = _get(model, "hf_config", text_config)
    return {
        "dtype": _get(model, "dtype"),
        "quantization": _get(model, "quantization"),
        "model_type": _get(text_config, "model_type"),
        "architectures": _get(hf_config, "architectures"),
        "quantization_config": _get(text_config, "quantization_config"),
        "commit_hash": _get(hf_config, "_commit_hash"),
    }


def _speculative_identity(config: Any) -> dict[str, Any] | None:
    if config is None:
        return None
    draft_model = _get(config, "draft_model_config")
    return {
        "method": _get(config, "method"),
        "num_speculative_tokens": _get(config, "num_speculative_tokens"),
        "model": _get(config, "model"),
        "revision": _get(config, "revision"),
        "quantization": _get(config, "quantization"),
        "draft_tensor_parallel_size": _get(config, "draft_tensor_parallel_size"),
        "draft_model": {
            "path": _get(draft_model, "model"),
            "revision": _get(draft_model, "revision"),
            "format": _model_format_identity(draft_model),
        },
    }


@dataclass(frozen=True)
class PoolLayout:
    original_block_sizes: tuple[int, ...]
    grouped_block_sizes: tuple[int, ...]
    hash_block_size: int
    scheduler_block_size: int
    layout_id: str
    state_group_ids: tuple[int, ...]

    @property
    def key_namespace(self) -> str:
        return f"native-v1:{self.layout_id}"

    def validate_native_manager(self, manager: Any) -> None:
        """Fail explicitly if the actual allocator disagrees with our prediction."""
        coordinator = _get(manager, "coordinator")
        managers = _get(coordinator, "single_type_managers")
        if coordinator is None or managers is None:
            raise ValueError("native_v1 requires a KVCacheManager exposing coordinator.single_type_managers")
        sizes = tuple(_get(group_manager, "block_size") for group_manager in managers)
        if sizes != self.grouped_block_sizes:
            raise ValueError(f"native_v1 manager block sizes {sizes} disagree with pool {self.grouped_block_sizes}")
        for group_id in self.state_group_ids:
            if _get(managers[group_id], "enable_caching", False) is not True:
                raise ValueError("native_v1 recurrent-state pooling requires caching-enabled native state managers")
        declared_sizes = _get(coordinator, "group_block_sizes", sizes)
        if tuple(declared_sizes) != sizes:
            raise ValueError("native_v1 coordinator.group_block_sizes disagrees with its managers")
        scheduler_size = _get(coordinator, "scheduler_block_size")
        if scheduler_size != self.scheduler_block_size:
            raise ValueError(
                f"native_v1 scheduler_block_size={scheduler_size} disagrees with pool {self.scheduler_block_size}"
            )
        block_pool = _get(coordinator, "block_pool")
        hash_size = _get(block_pool, "hash_block_size")
        if hash_size != self.hash_block_size or _get(coordinator, "hash_block_size", hash_size) != hash_size:
            raise ValueError(f"native_v1 native hash_block_size={hash_size} disagrees with pool {self.hash_block_size}")


def resolve_pool_layout(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> PoolLayout | None:
    """Return the opted-in contract; leave legacy connector behavior unchanged."""
    extra = get_native_pool_extra_config(vllm_config)
    if extra is None:
        return None
    scheduler_size, hash_size = resolve_native_pool_block_sizes(vllm_config, kv_cache_config)
    original_sizes, effective_sizes = _group_geometry(vllm_config, kv_cache_config)
    model = vllm_config.model_config
    namespace = extra.get("pool_namespace")
    if namespace is not None and (not isinstance(namespace, str) or not namespace.strip()):
        raise ValueError("native_v1 pool_namespace must be a non-empty string")
    model_name = _get(model, "model")
    if namespace is None and (not isinstance(model_name, str) or not model_name):
        raise ValueError("native_v1 requires a full model identity or an explicit pool_namespace")
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    identity = {
        "object_layout_version": _OBJECT_LAYOUT_VERSION,
        "model": (
            {"pool_namespace": namespace}
            if namespace is not None
            else {
                "path": model_name,
                "revision": _get(model, "revision"),
                "code_revision": _get(model, "code_revision"),
            }
        ),
        "model_format": _model_format_identity(model),
        "speculative": _speculative_identity(_get(vllm_config, "speculative_config")),
        "additional_config": _get(vllm_config, "additional_config", {}),
        "cache_dtype": _get(cache, "cache_dtype"),
        "mamba_cache_dtype": _get(cache, "mamba_cache_dtype"),
        "mamba_ssm_cache_dtype": _get(cache, "mamba_ssm_cache_dtype"),
        "parallel": {
            name: _get(parallel, name, 1)
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
                "cp_kv_cache_interleave_size",
            )
        },
        # PP workers have different layer names and EngineCore unwraps uniform
        # groups. Neither representation detail defines the object format.
        "groups": [_spec_identity(group.kv_cache_spec) for group in kv_cache_config.kv_cache_groups],
        "effective_block_sizes": effective_sizes,
        "scheduler_block_size": scheduler_size,
        "hash_block_size": hash_size,
    }
    serialized = json.dumps(_canonical(identity), sort_keys=True, separators=(",", ":"))
    layout_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    state_groups = tuple(
        index
        for index, group in enumerate(kv_cache_config.kv_cache_groups)
        if isinstance(_layer_specs(group.kv_cache_spec)[0], MambaSpec)
    )
    return PoolLayout(original_sizes, effective_sizes, hash_size, scheduler_size, layout_id, state_groups)
