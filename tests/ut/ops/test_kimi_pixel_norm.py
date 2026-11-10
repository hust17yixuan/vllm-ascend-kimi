# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import StageMissingLayer

from vllm_ascend.ops.kimi_pixel_norm import KimiPixelNormLut, build_kimi_pixel_norm


def test_reference_survives_dtype_roundtrips_and_is_not_checkpoint_state():
    reference = torch.linspace(-1, 1, 768).reshape(256, 3)
    norm = KimiPixelNormLut(reference, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert not norm.state_dict()
    norm.half().float()
    assert torch.equal(norm.lut.view(torch.int32), reference.view(torch.int32))
    norm.bfloat16()
    assert torch.equal(norm.lut.view(torch.int16), reference.bfloat16().view(torch.int16))
    with pytest.raises(ValueError, match="projection dtype"):
        norm(torch.zeros((1, 588), dtype=torch.uint8), torch.float16)


def test_rgb_table_compression_preserves_signed_zero():
    reference = torch.zeros((256, 3), dtype=torch.float32)
    reference[0, 1] = -0.0
    norm = KimiPixelNormLut(reference, dtype=torch.float32, device=torch.device("cpu"))
    assert not norm.shared_rgb
    assert torch.equal(norm.lut.view(torch.int32), reference.view(torch.int32))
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
