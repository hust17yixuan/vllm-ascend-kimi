# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 device acceptance; run before enabling the experimental router in a service."""

import pytest
import torch

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
from vllm_ascend.ops.triton.router_projection import small_m_router_projection

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.SMALL_M_ROUTER_PROJECTION), reason="A3 candidate"
)
ATOL = 2e-4
RTOL = 2e-5


def inputs(m, n, k, strided=False):
    torch.manual_seed(1031)
    padding = 11 if strided else 0
    x = torch.randn(m, k + padding, device="npu", dtype=torch.bfloat16)[:, :k]
    weight = torch.randn(n, k + padding, device="npu", dtype=torch.bfloat16)[:, :k]
    return x, weight


def check_logits(x, weight, actual):
    reference = torch.mm(x, weight.t(), out_dtype=torch.float32)
    assert actual.shape == reference.shape
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference, atol=ATOL, rtol=RTOL, equal_nan=True)
    return reference


@torch.inference_mode()
@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 7, 8, 15, 16])
@pytest.mark.parametrize("n,k", [(896, 7168), (17, 257), (1, 1), (129, 1025)])
@pytest.mark.parametrize("strided", [False, True])
def test_logits(m, n, k, strided):
    x, weight = inputs(m, n, k, strided)
    before_x, before_w = x.clone(), weight.clone()
    check_logits(x, weight, small_m_router_projection(x, weight))
    torch.testing.assert_close(x, before_x, atol=0, rtol=0)
    torch.testing.assert_close(weight, before_w, atol=0, rtol=0)


@torch.inference_mode()
def test_nan_inf_and_cancellation():
    x, weight = inputs(3, 17, 257)
    x[0, 0], x[1, 0] = float("inf"), float("nan")
    weight[0, 0] = 0
    check_logits(x, weight, small_m_router_projection(x, weight))
    x.fill_(1)
    weight[:, 0::2] = 128
    weight[:, 1::2] = -128
    check_logits(x, weight, small_m_router_projection(x, weight))


def route(logits, bias):
    weights, ids, _ = DeviceOperator.moe_gating_top_k(
        logits,
        k=16,
        k_group=1,
        group_count=1,
        group_select_mode=1,
        renorm=1,
        norm_type=1,
        out_flag=False,
        routed_scaling_factor=1.0,
        eps=1e-20,
        bias_opt=bias,
    )
    return weights, ids


@torch.inference_mode()
@pytest.mark.parametrize("tie_mode", ["random", "exact", "near"])
def test_router_ids_and_weights(tie_mode):
    x, weight = inputs(3, 896, 7168)
    weight.mul_(7168**-0.5)
    if tie_mode != "random":
        # Adjacent experts are equal except for one BF16-representable perturbation.
        weight[1::2].copy_(weight[0::2])
        if tie_mode == "near":
            weight[1::2, 0] += 2**-10
    bias = torch.zeros(896, device="npu", dtype=torch.float32)
    actual = small_m_router_projection(x, weight)
    reference = check_logits(x, weight, actual)
    actual_weights, actual_ids = route(actual, bias)
    ref_weights, ref_ids = route(reference, bias)
    torch.testing.assert_close(actual_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, ref_weights, atol=ATOL, rtol=RTOL)


@torch.inference_mode()
def test_graph_replay_updates_inputs_and_weights():
    x, weight = inputs(3, 896, 7168, strided=True)
    # Construct just the loaded module state to avoid initializing distributed
    # process groups. Exercise the real forward (including the ND format guard).
    gate = AscendGateLinear.__new__(AscendGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(weight, requires_grad=False)
    gate.bias = None
    gate.out_dtype = torch.float32
    gate._small_m_router_enabled = True
    for _ in range(3):
        gate(x)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output, output_bias = gate(x)
    assert output_bias is None
    for seed in [17, 29, 43]:
        torch.manual_seed(seed)
        x.copy_(torch.randn_like(x))
        weight.copy_(torch.randn_like(weight))
        graph.replay()
        check_logits(x, weight, output)
