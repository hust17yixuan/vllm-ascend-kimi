# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-reference-exact, precompiled pixel normalization for Kimi on A2/A3."""

import torch
from torch import nn
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.transformers_utils.processor import get_processor_config
from vllm.transformers_utils.processors.kimi_k25_vision_fused import KimiK25FusedVisionProcessor


class KimiPixelNormLut(nn.Module):
    def __init__(self, reference: torch.Tensor, *, dtype: torch.dtype, device: torch.device):
        super().__init__()
        if reference.device.type != "cpu" or reference.dtype != torch.float32 or reference.shape != (256, 3):
            raise ValueError("reference must be the CPU processor's FP32 [256,3] table")
        if not torch.isfinite(reference).all():
            raise ValueError("normalization table must be finite")
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("visual dtype must be BF16, FP16 or FP32")
        # Keep exact FP32 values outside module buffers: .to(dtype) must never
        # round the only copy, and checkpoint/dummy loaders must not overwrite it.
        self._reference = tuple(reference.flatten().tolist())
        bits = reference.view(torch.int32)
        self.shared_rgb = torch.equal(bits[:, 0], bits[:, 1]) and torch.equal(bits[:, 0], bits[:, 2])
        self.register_buffer("lut", torch.empty(0, dtype=dtype, device=device), persistent=False)
        self._vector_cores = 0
        self._refresh_table()

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.uint8

    def _refresh_table(self) -> None:
        reference = torch.tensor(self._reference, dtype=torch.float32, device="cpu").reshape(256, 3)
        if self.shared_rgb:
            reference = reference[:, 0].contiguous()
        self.lut = reference.to(device=self.lut.device, dtype=self.lut.dtype)
        if self.lut.device.type == "npu":
            self._vector_cores = int(torch.npu.get_device_properties(self.lut.device).vector_core_num)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Reconstruct from FP32 after each device/dtype move, never BF16 -> FP32.
        self._refresh_table()
        return self

    def forward(self, pixels: torch.Tensor, visual_dtype: torch.dtype) -> torch.Tensor:
        if visual_dtype != self.lut.dtype:
            raise ValueError("lookup table dtype must match the patch projection dtype")
        return torch.ops._C_ascend.kimi_pixel_norm_lut(pixels, self.lut, self._vector_cores)

    def warmup(self) -> None:
        """Warm all precompiled dispatch branches before graph capture.

        There is no JIT build or shape cache: every patch count uses the same
        six native kernel binaries. Rebuild the nonpersistent table after loading.
        """
        self._refresh_table()
        sizes = (1, 335, 4097) if self.shared_rgb and self.lut.element_size() == 2 else (1,)
        for patches in sizes:
            pixels = torch.zeros((patches, 588), dtype=torch.uint8, device=self.lut.device)
            self(pixels, self.lut.dtype)
        torch.npu.synchronize(self.lut.device)


def build_kimi_pixel_norm(model_config, vision_tower: nn.Module) -> KimiPixelNormLut | None:
    if not model_config.multimodal_config.mm_device_do_normalize or isinstance(vision_tower, StageMissingLayer):
        return None
    if not hasattr(torch.ops._C_ascend, "kimi_pixel_norm_lut"):
        raise RuntimeError("Kimi device normalization requires the A2/A3 pixel LUT operator; rebuild vllm-ascend")
    config = get_processor_config(model_config.model, revision=model_config.revision)
    config = config.get("image_processor", config)
    if "media_proc_cfg" not in config:
        config = model_config.hf_image_processor_config
    media_config = config["media_proc_cfg"]
    if media_config["patch_size"] != 14:
        raise ValueError("Kimi pixel LUT currently requires 14x14 RGB patches")
    processor = KimiK25FusedVisionProcessor(media_proc_cfg=media_config)
    projection = vision_tower.patch_embed.proj
    return KimiPixelNormLut(
        torch.from_numpy(processor.normalize_lut), dtype=projection.weight.dtype, device=projection.weight.device
    )
