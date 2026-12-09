# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3 or A5"
)


def reference(x, gate, weight, eps, silu=False):
    ranks, capacity, heads, dim = gate.shape
    tokens = x.shape[0]
    out = torch.zeros((ranks, capacity, heads, dim), dtype=torch.bfloat16)
    f = x.float().view(tokens, ranks, heads, dim)
    g = gate[:, :tokens].float()
    out[:, :tokens] = (
        (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).transpose(0, 1)
        * weight.float()
        * (F.silu(g) if silu else g.sigmoid())
    ).bfloat16()
    return out


@pytest.mark.parametrize(
    "ranks,capacity,tokens,heads,weight_dtype,silu",
    [
        (8, 48, 48, 12, torch.bfloat16, False),
        (8, 48, 48, 12, torch.float32, False),
        (8, 17, 12, 12, torch.float32, True),
        (1, 65, 64, 12, torch.bfloat16, False),
        (1, 1, 0, 12, torch.float32, False),
        (1, 0, 0, 12, torch.float32, False),
        (16, 4, 4, 6, torch.bfloat16, False),
        (16, 4, 3, 6, torch.float32, True),
        (16, 4, 0, 6, torch.float32, False),
        (1, 9, 7, 6, torch.bfloat16, True),
        (3, 10, 9, 1, torch.float32, False),
    ],
)
@pytest.mark.parametrize("random_inputs", [False, True], ids=["constant", "random"])
def test_fused_transpose_gated_rmsnorm(ranks, capacity, tokens, heads, weight_dtype, silu, random_inputs):
    eps = 1e-6
    generator = torch.Generator().manual_seed(24596)
    x = torch.randn((tokens, ranks, heads, 128), generator=generator).bfloat16()
    gate = torch.randn((ranks, capacity, heads, 128), generator=generator).bfloat16()
    weight = torch.randn((128,), generator=generator).to(weight_dtype)
    if not random_inputs:
        x.fill_(0.5)
        gate.fill_(0.5 if silu else 0)
        weight.fill_(1)
    gate[:, tokens:] = torch.nan
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    result = op(x.npu(), gate.npu(), weight.npu(), tokens, eps, silu)
    torch.testing.assert_close(result.cpu(), reference(x, gate, weight, eps, silu), rtol=2e-3, atol=2e-3)
    assert torch.count_nonzero(result[:, tokens:]).item() == 0


@pytest.mark.parametrize("capacity,tokens,heads,silu", [(48, 45, 12, False), (4, 3, 6, True), (9, 7, 1, False)])
def test_fused_transpose_gated_rmsnorm_out_graph(capacity, tokens, heads, silu):
    eps = 1e-6
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm.out
    weight = torch.linspace(-1.0, 1.0, 128, device="npu")
    output = torch.ones((1, capacity, heads, 128), dtype=torch.bfloat16, device="npu")
    x = output[0, :tokens]
    raw_gate = torch.zeros((1, capacity, heads + 2, 128), dtype=torch.bfloat16, device="npu")
    gate = raw_gate[:, :, 1 : heads + 1, :]
    gate[:, tokens:] = torch.nan
    result = op(x, gate, weight, tokens, eps, silu, output)
    assert result.data_ptr() == output.data_ptr()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op(x, gate, weight, tokens, eps, silu, output)
    for value in (0.5, -0.25):
        x.fill_(value)
        gate[:, :tokens].fill_(value * 3)
        expected = reference(x.cpu(), gate.cpu(), weight.cpu(), eps, silu)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-3, atol=2e-3)
        assert torch.count_nonzero(output[:, tokens:]).item() == 0


@pytest.mark.parametrize("silu", [False, True])
def test_fused_transpose_gated_rmsnorm_tp16_graph(silu):
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    generator = torch.Generator().manual_seed(24596)
    x = torch.randn((3, 16, 6, 128), generator=generator).bfloat16().npu()
    gate = torch.randn((16, 4, 6, 128), generator=generator).bfloat16().npu()
    gate[:, 3:] = torch.nan
    weight = torch.linspace(-1.0, 1.0, 128).npu()
    op(x, gate, weight, 3, 1e-6, silu)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = op(x, gate, weight, 3, 1e-6, silu)
    for scale in (0.5, -0.25):
        x.mul_(scale)
        gate[:, :3].add_(scale)
        expected = reference(x.cpu(), gate.cpu(), weight.cpu(), 1e-6, silu)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-3, atol=2e-3)
        assert torch.count_nonzero(output[:, 3:]).item() == 0


def test_fused_transpose_gated_rmsnorm_meta_layout():
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    gate = torch.empty((1, 48, 14, 128), device="meta", dtype=torch.bfloat16)[:, :, 1:13]
    x = torch.empty((48, 12, 128), device="meta", dtype=torch.bfloat16)
    w = torch.empty((128,), device="meta")
    out = op(x, gate, w, 48, 1e-6, False)
    assert out.shape == gate.shape and out.is_contiguous()
    assert op.out(x, gate, w, 48, 1e-6, False, out) is out
