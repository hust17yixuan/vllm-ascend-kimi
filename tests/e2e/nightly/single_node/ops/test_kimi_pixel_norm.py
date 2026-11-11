# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.kimi_pixel_norm import KimiPixelNormLut
from vllm_ascend.ops.triton.kimi_pixel_norm import _kimi_pixel_norm_kernel


def _warmup(norm):
    registry = JitWarmupRegistry(None)
    with registry.activate():
        norm.register_warmup()
    registry.warmup()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_pixel_lut_exhaustive_values_boundaries_and_graph(dtype):
    reference = torch.linspace(-1, 1, 256).reshape(256, 1).expand(-1, 3).contiguous()
    device = torch.device("npu", torch.npu.current_device())
    norm = KimiPixelNormLut(reference, dtype=dtype, device=device)
    _warmup(norm)
    for patches in (0, 1, 3, 9, 334, 335, 4096, 4097, 33488):
        pixels = (torch.arange(patches * 588) % 256).to(torch.uint8).reshape(patches, 3, 14, 14)
        indices = pixels.long() * 3 + torch.arange(3).reshape(1, 3, 1, 1)
        expected = reference.flatten()[indices].to(device=device).to(dtype)
        inputs = pixels.to(device=device)
        actual = norm(inputs, dtype)
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = norm(inputs, dtype)
    graph.replay()
    assert torch.equal(captured.cpu().view(torch.int16), expected.cpu().view(torch.int16))


def test_pixel_lut_rejects_invalid_layout_and_dtype():
    device = torch.device("npu", torch.npu.current_device())
    table = torch.zeros(256, dtype=torch.bfloat16, device=device)
    op = torch.ops.vllm.kimi_pixel_norm_lut
    with pytest.raises(ValueError, match="uint8"):
        op(torch.zeros((1, 588), dtype=torch.float32, device=device), table, 48)
    with pytest.raises(ValueError, match="contiguous"):
        op(torch.zeros((1, 3, 14, 14), dtype=torch.uint8, device=device).transpose(2, 3), table, 48)
    with pytest.raises(ValueError, match="lookup table"):
        op(torch.zeros((1, 588), dtype=torch.uint8, device=device), table[:255], 48)
    with pytest.raises(ValueError, match="BF16 or FP16"):
        op(torch.zeros((1, 588), dtype=torch.uint8, device=device), table.float(), 48)


def test_dynamic_shapes_share_one_torch_compile_graph():
    device = torch.device("npu", torch.npu.current_device())
    reference = torch.linspace(-1, 1, 256).reshape(256, 1).expand(-1, 3).contiguous()
    norm = KimiPixelNormLut(reference, dtype=torch.bfloat16, device=device)
    _warmup(norm)
    graphs = []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(norm, backend=backend, fullgraph=True, dynamic=True)
    for patches in (36, 335, 1152, 4097):
        pixels = torch.zeros((patches, 588), dtype=torch.uint8, device=device)
        actual = compiled(pixels, torch.bfloat16)
        assert actual.shape == pixels.shape
        assert torch.equal(actual.cpu(), norm(pixels, torch.bfloat16).cpu())
    assert len(graphs) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_registry_warmup_covers_runtime_shapes_without_new_compilation(dtype):
    device = torch.device("npu", torch.npu.current_device())
    reference = torch.linspace(-1, 1, 256).reshape(256, 1).expand(-1, 3).contiguous()
    norm = KimiPixelNormLut(reference, dtype=dtype, device=device)
    _warmup(norm)
    with patch.object(_kimi_pixel_norm_kernel, "compile", side_effect=AssertionError("unexpected runtime compilation")):
        for patches in (1, 3, 36, 64, 334, 335, 1152, 4096, 4097, 33488):
            pixels = torch.zeros((patches, 588), dtype=torch.uint8, device=device)
            actual = norm(pixels, dtype)
            assert torch.equal(actual.cpu(), reference[0, 0].to(dtype).expand_as(actual.cpu()))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = norm(pixels, dtype)
        graph.replay()
        assert torch.equal(captured.cpu(), actual.cpu())
