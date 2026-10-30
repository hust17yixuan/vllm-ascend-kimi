# SPDX-License-Identifier: Apache-2.0
"""Refresh graph-external SFA/QLI inputs without rebinding captured outputs.

One instance belongs to one complete MRv2 batch descriptor. Graph-produced
query, TopK and QLI planning outputs must never enter this input registry.
"""

from dataclasses import dataclass
from typing import Any

_SFA_TENSORS = (
    "slot_mapping",
    "seq_lens",
    "cum_query_lens",
    "block_table",
    "sin",
    "cos",
    "positions",
    "query_start_loc",
    "dcp_context.slot_mapping",
    "dcp_context.block_table",
    "dcp_context.seq_lens",
)
_INDEXER_TENSORS = (
    "slot_mapping",
    "seq_lens",
    "cum_query_lens",
    "block_table",
    "sin",
    "cos",
    "actual_seq_lengths_query",
    "actual_seq_lengths_key",
    "query_start_loc",
    "local_visible_lengths",
    "qli_dcp_args.global_seq_lens",
)
_SFA_SCALARS = ("block_size", "num_input_tokens", "num_prefills", "pcp_has_global_prefill")
_INDEXER_SCALARS = (
    "block_size",
    "qli_metadata_group_id",
    "qli_dcp_args.cp_world",
    "qli_dcp_args.cp_rank",
    "qli_dcp_args.cp_interleave",
)


def supports_sfa_graph_input_updates(config, model_state, ascend_config, *, dsa_cp: bool) -> bool:
    """Only the audited MRv2 target A5 native FP8 DCP producer path opts in."""
    return (
        config.model_config.architecture == "KimiK31ForConditionalGeneration"
        and config.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
        and getattr(model_state, "device_metadata", None) is not None
        and config.attention_config.indexer_kv_dtype == "fp8"
        and config.parallel_config.decode_context_parallel_size > 1
        and config.parallel_config.prefill_context_parallel_size == 1
        and not getattr(config.parallel_config, "enable_dbo", False)
        and not dsa_cp
        and not ascend_config.sparse_kv_offload_config.enabled
        and ascend_config.enable_sparse_sfa_c8
        and not ascend_config.enable_sparse_sfa_turboquant
    )


def _get(metadata, path):
    value = metadata
    for name in path.split("."):
        value = value[name] if isinstance(value, dict) else getattr(value, name)
    return value


def _signature(tensor):
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)


def _storage(tensor):
    return (str(tensor.device), tensor.untyped_storage().data_ptr())


def _offset(tensor):
    return tensor.storage_offset() * tensor.element_size()


@dataclass(frozen=True)
class _Input:
    layer: str
    path: str
    tensor: Any
    signature: tuple | None
    pointer: int | None

    @classmethod
    def capture(cls, layer, path, tensor):
        return cls(
            layer,
            path,
            tensor,
            None if tensor is None else _signature(tensor),
            None if tensor is None else tensor.data_ptr(),
        )


class SFAReplayInputs:
    """Strongly own capture inputs and validate the whole plan before copying.

    Equal-address views are a zero-copy fast path. Replacement sources are all
    staged before the first destination write, so swapping or overlapping old
    buffers cannot destroy a source that another copy still needs.
    """

    @classmethod
    def capture(cls, metadata):
        # Runtime imports avoid the backend/compilation import cycle.
        from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
        from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata

        return cls(metadata, AscendSFAMetadata, AscendSFAIndexerMetadata)

    def __init__(self, metadata, sfa_type, indexer_type):
        self._types = (sfa_type, indexer_type)
        self._layers = {name: type(value) for name, value in metadata.items() if isinstance(value, self._types)}
        self._inputs: list[_Input] = []
        self._scalars: dict[tuple[str, str], Any] = {}
        self._capture_metadata = metadata
        self._groups: dict[str, list[str]] = {}
        representatives = {}
        for name in self._layers:
            representative = representatives.setdefault(id(metadata[name]), name)
            self._groups.setdefault(representative, []).append(name)
        if not any(isinstance(metadata[name], sfa_type) for name in self._layers) or not any(
            isinstance(metadata[name], indexer_type) for name in self._layers
        ):
            raise RuntimeError("SFA graph input updates require both SFA and indexer metadata")
        for name in self._groups:
            value = metadata[name]
            is_sfa = isinstance(value, sfa_type)
            if is_sfa:
                if value.dcp_context is None or getattr(value, "dsa_cp_context", None) is not None:
                    raise RuntimeError("SFA graph input updates require plain DCP metadata")
                if value.num_prefills or value.pcp_has_global_prefill:
                    raise RuntimeError("SFA graph input updates only support target decode graphs")
            else:
                if value.qli_dcp_args is None or value.qli_metadata_group_id is None or value.topk_selector is not None:
                    raise RuntimeError("SFA graph input updates require the native deferred DCP indexer")
                # The captured producer calls .to(int32). A conversion inside
                # capture would create a different input binding; disallow it.
                for path in ("query_start_loc", "actual_seq_lengths_key", "qli_dcp_args.global_seq_lens"):
                    if str(_get(value, path).dtype) != "torch.int32":
                        raise RuntimeError(f"SFA graph input {name}.{path} must already be int32")
            for path in _SFA_TENSORS if is_sfa else _INDEXER_TENSORS:
                self._inputs.append(_Input.capture(name, path, _get(value, path)))
            for path in _SFA_SCALARS if is_sfa else _INDEXER_SCALARS:
                self._scalars[name, path] = _get(value, path)

    def finish_capture(self):
        """Reject capture-time replacement of an external input by a producer."""
        self._plan(self._capture_metadata, require_same_address=True)
        self._capture_metadata = None

    def _plan(self, metadata, *, require_same_address=False):
        layers = {name: type(value) for name, value in metadata.items() if isinstance(value, self._types)}
        if layers != self._layers:
            raise RuntimeError("SFA graph layer bindings changed; recapture is required")
        for representative, names in self._groups.items():
            value = metadata[representative]
            if any(metadata[name] is not value for name in names):
                raise RuntimeError("SFA graph metadata sharing changed; recapture is required")
            if isinstance(value, self._types[0]):
                if value.dcp_context is None or getattr(value, "dsa_cp_context", None) is not None:
                    raise RuntimeError("SFA graph input updates require plain DCP metadata")
            elif value.qli_dcp_args is None or value.topk_selector is not None:
                raise RuntimeError("SFA graph input updates require the native deferred DCP indexer")
        for (layer, path), expected in self._scalars.items():
            if _get(metadata[layer], path) != expected:
                raise RuntimeError(f"SFA graph parameter {layer}.{path} changed; recapture is required")
        aliases = {}
        copies = {}
        for binding in self._inputs:
            dst = binding.tensor
            src = _get(metadata[binding.layer], binding.path)
            label = f"{binding.layer}.{binding.path}"
            if dst is None or src is None:
                if dst is not src:
                    raise RuntimeError(f"SFA graph optional input {label} changed; recapture is required")
                continue
            if _signature(dst) != binding.signature or dst.data_ptr() != binding.pointer:
                raise RuntimeError(f"SFA graph captured storage for {label} was modified")
            if _signature(src) != binding.signature:
                raise RuntimeError(f"SFA graph input {label} changed shape/stride/dtype/device; recapture is required")
            if not dst.numel():
                continue
            # Partial views such as starts[1:] must preserve the capture alias
            # relationships, including byte offsets, not merely tensor shapes.
            storage = _storage(dst)
            source_mapping = (_storage(src), _offset(src) - _offset(dst))
            previous = aliases.setdefault(storage, source_mapping)
            if previous != source_mapping:
                raise RuntimeError(f"SFA graph input {label} changed alias relationships; recapture is required")
            if src.data_ptr() == binding.pointer:
                continue
            if require_same_address:
                raise RuntimeError(f"SFA graph input {label} was rebound inside capture")
            # Shared metadata and exact aliases across layers need one copy.
            key = (storage, _offset(dst), binding.signature)
            copies.setdefault(key, (dst, src))
        return tuple(copies.values())

    def refresh(self, metadata):
        """Enqueue input refreshes on the current replay stream, before replay."""
        if self._capture_metadata is not None:
            raise RuntimeError("SFA graph capture has not been finalized")
        copies = self._plan(metadata)
        staged = [(dst, src.clone()) for dst, src in copies]
        for dst, src in staged:
            dst.copy_(src, non_blocking=True)
