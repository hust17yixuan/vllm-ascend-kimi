# SPDX-License-Identifier: Apache-2.0
"""Actual A3 compilation, eager accuracy and changing-input graph replay."""

import pytest
import torch


def _require_a3():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU hardware required")
    torch.npu.set_device(0)
    from vllm_ascend.device.device_config import uses_native_int8_sparse_adaptor
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile

    if not uses_native_int8_sparse_adaptor(get_current_hardware_profile()):
        pytest.skip("A3 hardware required")


@pytest.mark.parametrize("world", [2, 16, 17, 32])
@pytest.mark.parametrize("dim", [32, 512])
def test_small_combine_eager_and_changing_input_graph(world, dim):
    _require_a3()
    from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    # At the real 96-row boundary on A3, including a padded DCP rank tile.
    tokens, heads = get_vectorcore_num() // 3, 6
    generator = torch.Generator().manual_seed(7755)
    values = torch.randn((world, heads, tokens, dim), generator=generator).bfloat16()
    lses = torch.randint(-10, 11, (world, heads, tokens), generator=generator).float()
    lses[:, 0, 0] = -torch.inf
    values[:, 0, 0] = torch.nan
    lses[0, 1, 0] = -torch.inf
    values[0, 1, 0] = torch.nan

    def pack(values, lses):
        finite = torch.isfinite(lses)
        exponent = torch.where(lses != 0, torch.floor(torch.log2(lses.abs().clamp_min(1))), 0)
        significand = torch.where(finite, lses.abs() * torch.exp2(23 - exponent), 0)
        hi = torch.floor(significand / 65536)
        mid = torch.floor((significand - hi * 65536) / 256)
        lo = significand - hi * 65536 - mid * 256
        code = torch.where(finite, torch.where(lses < 0, -(exponent + 128), exponent + 128), 0)
        return torch.cat((values, torch.stack((code, hi, mid, lo), -1)), -1).bfloat16()

    def reference(values, lses):
        valid = torch.isfinite(lses)
        weights = torch.nan_to_num(lses.double().softmax(0), nan=0)
        result = (torch.where(valid[..., None], values.double(), 0) * weights[..., None]).sum(0)
        return result.transpose(0, 1).bfloat16()

    recv = pack(values, lses).npu()

    def run():
        return fused_dcp_lse_combine(recv, dim, 1)

    output = run()
    torch.testing.assert_close(output.cpu(), reference(values, lses), atol=2e-3, rtol=1e-2)
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            output = run()
        # Exercise changed values/LSEs and then all-invalid rows at fixed addresses.
        for all_invalid in (False, True):
            values = values * -0.5
            lses = torch.full_like(lses, -torch.inf) if all_invalid else lses + 3
            recv.copy_(pack(values, lses))
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), reference(values, lses), atol=2e-3, rtol=1e-2)
    finally:
        graph.reset()


def test_six_rank_group_tail_matches_single_stage_and_graph():
    _require_a3()
    from vllm_ascend.ops.triton import sharded_indexer as si
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    rows, world, topk = 16, 16, 2048
    generator = torch.Generator().manual_seed(7753)
    # Unique scores/IDs avoid an ambiguous tie oracle. The final group has four ranks.
    ids = torch.arange(world * rows * topk, dtype=torch.int32).reshape(world, rows, topk)
    scores = torch.randperm(world * rows * topk, generator=generator).reshape(world, rows, topk).float()
    order = scores.argsort(-1, descending=True, stable=True)
    ids, scores = ids.gather(-1, order), scores.gather(-1, order)
    packed = torch.stack((ids, scores.contiguous().view(torch.int32)), -1).reshape(-1, topk, 2).npu()
    partial = torch.empty((3 * rows, topk, 2), dtype=torch.int32, device="npu")
    output = torch.empty((rows, 1, topk), dtype=torch.int32, device="npu")
    baseline = torch.empty_like(output)

    def run():
        si._merge_candidates[(min(3 * rows, get_vectorcore_num()),)](
            packed,
            partial,
            rows,
            topk,
            topk,
            world,
            -1,
            768,
            11,
            True,
            GROUP_SIZE=6,
            OWNER_WORLD=world,
            multibuffer=False,
        )
        si._merge_candidates[(rows,)](
            partial,
            output,
            rows,
            topk,
            topk,
            3,
            -1,
            768,
            11,
            True,
            GROUP_SIZE=0,
            OWNER_WORLD=world,
            multibuffer=False,
        )

    def check():
        si._merge_candidates[(rows,)](
            packed,
            baseline,
            rows,
            topk,
            topk,
            world,
            -1,
            768,
            11,
            True,
            GROUP_SIZE=0,
            OWNER_WORLD=world,
            multibuffer=False,
        )
        torch.testing.assert_close(output.cpu(), baseline.cpu(), atol=0, rtol=0)

    run()
    check()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            run()
        # Move a different rank to each score list without changing its ordering.
        packed.copy_(packed.reshape(world, rows, topk, 2).roll(1, 0).reshape_as(packed))
        graph.replay()
        torch.npu.synchronize()
        check()
    finally:
        graph.reset()
