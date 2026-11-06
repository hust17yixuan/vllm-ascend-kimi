# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Ascend dense MXFP8 adapter; no model policy or global cache."""

from collections.abc import Callable
from importlib import import_module

import torch


def pack_mx_scale(scale: torch.Tensor) -> torch.Tensor:
    """Reinterpret uint8 UE8M0 pairs as int16, then make MN-major.

    Input is [rows, K/64, 2], output [rows, K/64], stride (1, rows).
    This preserves every exponent byte; it does not quantize FP32 scales.
    Native weight scales transpose to this input layout without a copy.
    """
    if scale.dtype != torch.uint8 or scale.ndim != 3 or scale.shape[-1] != 2:
        raise ValueError("DeepGEMM requires uint8 MX32 scales shaped [rows, K/64, 2]")
    if scale.stride(-1) != 1 or scale.storage_offset() % 2 or any(s % 2 for s in scale.stride()[:-1]):
        scale = scale.clone(memory_format=torch.contiguous_format)
    packed = scale.view(torch.int16).squeeze(-1)
    required_stride = (1, packed.shape[0])
    if packed.stride() == required_stride:
        return packed
    # transpose().contiguous().transpose() does not normalize singleton strides.
    result = torch.empty_strided(packed.shape, required_stride, device=scale.device, dtype=torch.int16)
    return result.copy_(packed)


def is_pure_prefill(metadata: object) -> bool:
    """Require primary attention evidence and reject decode in every entry.

    Hybrid Kimi batches also contain cache-only indexer metadata. Those
    entries report token counts, not prefill/decode request counts, and cannot
    establish prefill by themselves. Read host scalars only; no tensor sync.
    """
    if not isinstance(metadata, dict) or not metadata:
        return False
    has_primary_prefill = False
    for item in metadata.values():
        if getattr(item, "spec_sequence_masks", None) is not None:
            return False
        prefills = getattr(item, "num_prefills", None)
        decodes = getattr(item, "num_decodes", None)
        if prefills is None and decodes is None:
            tokens = getattr(item, "num_actual_tokens", None)
            decode_tokens = getattr(item, "num_decode_tokens", None)
            if type(tokens) is not int or type(decode_tokens) is not int or tokens <= 0 or decode_tokens != 0:
                return False
        else:
            if type(prefills) is not int or type(decodes) is not int or prefills <= 0 or decodes != 0:
                return False
            has_primary_prefill = True
    return has_primary_prefill


class DeepGemmMXFP8:
    """Share native ND weights and scales; retain no tensor copies across reloads."""

    def __init__(self, kernel: Callable) -> None:
        self.kernel = kernel

    @classmethod
    def load(cls) -> "DeepGemmMXFP8":
        # Load only for explicitly enabled, compatible NPU layers. The CUDA
        # distribution uses the same package name and must not be accepted.
        try:
            module = import_module("deep_gemm")
        except ImportError as exc:
            raise RuntimeError("kimi_prefill_gemm_backend=deepgemm requires DeepGEMM-Ascend") from exc
        if not callable(getattr(module, "get_npu_arch", None)) or not callable(
            getattr(module, "fp8_fp4_gemm_nt", None)
        ):
            raise RuntimeError("Expected DeepGEMM-Ascend with fp8_fp4_gemm_nt, not CUDA DeepGEMM")
        return cls(module.fp8_fp4_gemm_nt)

    @staticmethod
    def supports_weight(weight: torch.Tensor, scale: torch.Tensor, group_size: int) -> bool:
        """Check checkpoint [N,K] / [N,K/32] before choosing persistent ND."""
        return (
            group_size == 32
            and weight.device.type == "npu"
            and weight.ndim == 2
            and weight.dtype == torch.float8_e4m3fn
            and weight.shape[0] > 1
            and weight.shape[0] % 32 == 0
            and weight.shape[1] > 0
            and weight.shape[1] % 64 == 0
            and scale.dtype == torch.uint8
            and scale.device == weight.device
            and scale.shape == (weight.shape[0], weight.shape[1] // 32)
        )

    def try_apply(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Input is already quantized; None means ineligible, errors propagate.

        Native ND weight [K,N] is contiguous. Its [N,K] transpose is the
        MN-major B operand accepted by the NT API, with no weight conversion.
        Native scale [K/64,N,2] similarly supplies an MN-major int16 view.
        """
        if (
            x.device.type != "npu"
            or x.ndim != 2
            or x.shape[0] == 0
            or x.dtype != torch.float8_e4m3fn
            or not x.is_contiguous()
            or output_dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or weight.shape[0] != x.shape[1]
            or weight.shape[0] % 64 != 0
            or weight.shape[1] <= 1
            or weight.shape[1] % 32 != 0
            or not weight.is_contiguous()
            or weight.device != x.device
            or scale.device != x.device
            or scale.dtype != torch.uint8
            or scale.shape != (x.shape[0], x.shape[1] // 64, 2)
            or weight_scale.device != x.device
            or weight_scale.dtype != torch.uint8
            or weight_scale.shape != (weight.shape[0] // 64, weight.shape[1], 2)
            or not weight_scale.is_contiguous()
        ):
            return None
        output = torch.empty((x.shape[0], weight.shape[1]), device=x.device, dtype=output_dtype)
        self.kernel(
            (x, pack_mx_scale(scale)),
            (weight.transpose(0, 1), pack_mx_scale(weight_scale.transpose(0, 1))),
            output,
            recipe=(1, 1, 32),
        )
        return output
