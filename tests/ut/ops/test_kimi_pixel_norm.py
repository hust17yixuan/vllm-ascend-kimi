# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import StageMissingLayer

from vllm_ascend.ops.kimi_pixel_norm import KimiPixelNormLut, build_kimi_pixel_norm


def test_reference_survives_dtype_roundtrips_and_is_not_checkpoint_state():
    reference = torch.linspace(-1, 1, 256).reshape(256, 1).expand(-1, 3).contiguous()
    norm = KimiPixelNormLut(reference, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert not norm.state_dict()
    norm.half()
    assert torch.equal(norm.lut.view(torch.int16), reference[:, 0].half().view(torch.int16))
    norm.bfloat16()
    assert torch.equal(norm.lut.view(torch.int16), reference[:, 0].bfloat16().view(torch.int16))
    norm.lut.zero_()
    norm.to(device="cpu")
    assert torch.equal(norm.lut.view(torch.int16), reference[:, 0].bfloat16().view(torch.int16))
    assert not hasattr(norm, "_reference")
    with pytest.raises(ValueError, match="BF16 or FP16"):
        norm.float()
    assert norm.lut.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="projection dtype"):
        norm(torch.zeros((1, 588), dtype=torch.uint8), torch.float16)


def test_rejects_different_rgb_channels_and_fp32_output():
    reference = torch.zeros((256, 3), dtype=torch.float32)
    reference[0, 1] = -0.0
    with pytest.raises(ValueError, match="identical RGB"):
        KimiPixelNormLut(reference, dtype=torch.bfloat16, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="BF16 or FP16"):
        KimiPixelNormLut(torch.zeros((256, 3)), dtype=torch.float32, device=torch.device("cpu"))
    uniform = KimiPixelNormLut(torch.zeros((256, 3)), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert uniform.lut.shape == (256,)


@pytest.mark.parametrize(
    "reference", [torch.zeros(256, 2), torch.zeros(256, 3, dtype=torch.float16), torch.full((256, 3), float("nan"))]
)
def test_rejects_invalid_reference(reference):
    with pytest.raises(ValueError):
        KimiPixelNormLut(reference, dtype=torch.bfloat16, device=torch.device("cpu"))


def test_disabled_device_normalization_does_not_construct_table_or_require_operator():
    config = SimpleNamespace(multimodal_config=SimpleNamespace(mm_device_do_normalize=False))
    assert build_kimi_pixel_norm(config, None) is None


def test_language_only_or_later_pp_stage_does_not_access_missing_tower():
    config = SimpleNamespace(multimodal_config=SimpleNamespace(mm_device_do_normalize=True))
    skipped_tower = StageMissingLayer("image_tower", nn.Identity())
    assert build_kimi_pixel_norm(config, skipped_tower) is None


@pytest.mark.parametrize(
    "model_type,architecture",
    [("kimi_k3", "KimiK3ForConditionalGeneration"), ("kimi_k31", "KimiK31ForConditionalGeneration")],
)
def test_kimi_entry_validates_fixed_preprocessor_contract(model_type, architecture):
    config = SimpleNamespace(
        multimodal_config=SimpleNamespace(mm_device_do_normalize=True),
        hf_config=SimpleNamespace(model_type=model_type, architectures=[architecture]),
        model="unused",
        revision=None,
    )
    media = {"patch_size": 14, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    tower = SimpleNamespace(
        patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)))
    )
    reference = torch.linspace(-1, 1, 256).reshape(256, 1).expand(-1, 3).contiguous().numpy()
    with (
        patch("vllm_ascend.ops.kimi_pixel_norm.get_processor_config", return_value={"media_proc_cfg": media}),
        patch(
            "vllm_ascend.ops.kimi_pixel_norm.KimiK25FusedVisionProcessor",
            return_value=SimpleNamespace(normalize_lut=reference),
        ),
    ):
        assert build_kimi_pixel_norm(config, tower).lut.shape == (256,)
        media["image_mean"] = [0.4] * 3
        with pytest.raises(ValueError, match="mean/std"):
            build_kimi_pixel_norm(config, tower)
        media["image_mean"] = [0.5] * 3
        media["patch_size"] = 16
        with pytest.raises(ValueError, match="14x14"):
            build_kimi_pixel_norm(config, tower)


def test_non_kimi_model_is_rejected_before_loading_processor():
    config = SimpleNamespace(
        multimodal_config=SimpleNamespace(mm_device_do_normalize=True),
        hf_config=SimpleNamespace(model_type="qwen3_vl", architectures=["Qwen3VLForConditionalGeneration"]),
    )
    with pytest.raises(ValueError, match="limited to Kimi"):
        build_kimi_pixel_norm(config, nn.Identity())
