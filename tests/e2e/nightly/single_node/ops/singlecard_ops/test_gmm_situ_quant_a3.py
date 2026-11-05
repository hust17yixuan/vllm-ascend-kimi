# SPDX-License-Identifier: Apache-2.0
"""External A3 package vs the original W4A8 SITU split chain."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("weight_format", [2, 29])
@pytest.mark.parametrize("expert_list", [False, True])
@pytest.mark.parametrize("group_list_type", [0, 1])
@pytest.mark.parametrize("beta,linear_beta", [(1.0, 0.0), (4.0, 25.0)])
@torch.inference_mode()
def test_a3_gmm_situ_split_parity_and_graph(weight_format, expert_list, group_list_type, beta, linear_beta):
    if not get_current_hardware_profile().supports(HardwareCapability.GMM_SITU_QUANT_A8W4):
        pytest.skip("requires A3")
    torch.npu.set_device(0)
    assert enable_custom_op(), "rebuild the vllm-ascend extension"
    assert torch.ops._C_ascend.grouped_matmul_situ_quant_a3_available(), "install the custom_transformer package"
    torch_npu.npu.config.allow_internal_format = True
    torch.manual_seed(791)
    experts, rows, capacity, k, n = 4, 64, 80, 256, 512
    w = torch.randint(-8, 8, (experts, k, n), dtype=torch.int8)
    scale_fp = torch.rand(experts, n) * 0.01 + 0.005
    assist = (8 * w.float().sum(dim=1) * scale_fp).npu()
    scale = (scale_fp.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).npu()
    packed = ((w[..., 0::2] & 15) | ((w[..., 1::2] & 15) << 4)).contiguous().npu()
    packed = torch_npu.npu_format_cast(packed, weight_format)
    if expert_list:
        weights = [t.clone().view(torch.int32) for t in packed.unbind(0)]
        scales = [t.clone() for t in scale.unbind(0)]
        assists = [t.clone() for t in assist.unbind(0)]
    else:
        weights, scales, assists = [packed.view(torch.int32)], [scale], [assist]
    x = torch.randint(-127, 128, (capacity, k), dtype=torch.int8, device="npu")
    x_scale = torch.full((capacity,), 0.01, device="npu")
    counts = torch.tensor([17, 0, 23, 24], dtype=torch.int64, device="npu")
    groups = counts.cumsum(0) if group_list_type == 0 else counts.clone()

    def fused():
        return torch.ops._C_ascend.grouped_matmul_situ_quant_a3(
            x,
            weights,
            scales,
            x_scale,
            groups,
            assists,
            group_list_type,
            beta,
            linear_beta,
        )

    def reference():
        intermediate = torch_npu.npu_grouped_matmul(
            x=[x],
            weight=weights,
            scale=[s.unsqueeze(-2) for s in scales],
            bias=assists,
            per_token_scale=[x_scale],
            split_item=2,
            group_type=0,
            group_list=groups,
            group_list_type=group_list_type,
            output_dtype=torch.bfloat16,
        )[0]
        return torch.ops._C_ascend.dequant_situ_quant(
            x=intermediate,
            group_index=counts,
            beta=beta,
            linear_beta=linear_beta,
            activate_left=True,
            quant_mode="dynamic",
        )

    def check(actual):
        expected, expected_scale = reference()
        y, y_scale = actual
        assert y.dtype == torch.int8 and y.shape == (capacity, n // 2)
        assert y_scale.dtype == torch.float32 and y_scale.shape == (capacity,)
        assert torch.isfinite(y_scale[:rows]).all()
        # The split chain rounds its intermediate to BF16; compare the
        # reconstructed outputs in reference quantization steps (LSBs).
        unit = expected_scale[:rows].float().clamp_min(1e-12).unsqueeze(-1)
        actual_units = y[:rows].float() * y_scale[:rows].unsqueeze(-1) / unit
        torch.testing.assert_close(actual_units, expected[:rows].float(), rtol=0, atol=4)
        torch.testing.assert_close(y_scale[:rows], expected_scale[:rows], rtol=0.03, atol=1e-6)

    for _ in range(3):
        result = fused()
    check(result)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = fused()
    # Dynamic routing with the same graph and an empty expert, plus padded tail.
    counts.copy_(torch.tensor([0, 31, 1, 32], dtype=torch.int64, device="npu"))
    groups.copy_(counts.cumsum(0) if group_list_type == 0 else counts)
    graph.replay()
    check(captured)

    empty_y, empty_scale = torch.ops._C_ascend.grouped_matmul_situ_quant_a3(
        x[:0],
        weights,
        scales,
        x_scale[:0],
        torch.zeros_like(groups),
        assists,
        group_list_type,
        beta,
        linear_beta,
    )
    assert empty_y.shape == (0, n // 2) and empty_scale.shape == (0,)

    # Regression guard for the supplied package's max(abs(z)) == 0 case.
    x.zero_()
    zero_y, zero_scale = fused()
    assert torch.isfinite(zero_scale[:rows]).all()
    torch.testing.assert_close(zero_scale[:rows], torch.zeros_like(zero_scale[:rows]), rtol=0, atol=1e-8)
    assert (zero_y[:rows] == 0).all()
