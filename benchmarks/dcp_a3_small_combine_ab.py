# SPDX-License-Identifier: Apache-2.0
"""A3 scalar versus small-row combine, excluding HCCL and full-service timing.

Run on one idle A3 with the candidate checkout installed:
python benchmarks/dcp_a3_small_combine_ab.py --output combine-ab.json
Allocations are included for both paths. Paired AB/BA eager/graph samples
exclude JIT compilation and graph capture, and retain all raw timings.
Both launch kernels directly; production wrapper validation is excluded.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from dcp_triton_ops import measure_pair, torch_encode_lse
from vllm.triton_utils import triton

from vllm_ascend.device.device_config import uses_native_int8_sparse_adaptor
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.ops.triton.dcp import dcp_a2a, dcp_a2a_batched
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


def scalar_combine(recv, dim):
    world, heads, tokens, _ = recv.shape
    output = torch.empty((tokens, heads, dim), dtype=recv.dtype, device=recv.device)
    dcp_a2a._fused_dcp_lse_combine_kernel[(min(tokens * heads, get_vectorcore_num()),)](
        recv,
        output,
        recv,
        recv,
        0,
        0,
        0,
        0,
        0,
        *recv.stride(),
        *output.stride(),
        dim,
        heads,
        tokens * heads,
        DCP_SIZE=world,
        SCATTER_TOKENS=False,
        LSE_PACK_DIM=4,
        BLOCK_D=triton.next_power_of_2(dim),
        RETURN_LSE=False,
        HAS_LOCAL=False,
    )
    return output


def small_combine(recv, dim):
    world, heads, tokens, _ = recv.shape
    output = torch.empty((tokens, heads, dim), dtype=recv.dtype, device=recv.device)
    dcp_a2a_batched._fused_dcp_lse_combine_a3_small_kernel[
        (min(get_vectorcore_num(), triton.cdiv(tokens * heads, 2)),)
    ](
        recv,
        output,
        *recv.stride(),
        *output.stride(),
        dim,
        heads,
        tokens * heads,
        DCP_SIZE=world,
        BLOCK_RANKS=triton.next_power_of_2(world),
        BLOCK_D=triton.next_power_of_2(dim),
        BLOCK_ROWS=2,
        multibuffer=False,
    )
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--world", type=int, default=16)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if min(vars(args)[name] for name in ("tokens", "world", "heads", "dim", "iterations", "repeats")) <= 0:
        parser.error("all numeric arguments must be positive")
    torch.npu.set_device(0)
    init_device_properties_triton()
    if not uses_native_int8_sparse_adaptor(get_current_hardware_profile()):
        parser.error("A3 hardware required")
    rows = args.tokens * args.heads
    if not dcp_a2a._a3_small_combine_rows(
        torch.bfloat16, 1, args.dim, rows, args.world, get_vectorcore_num(), False, False
    ):
        parser.error("shape does not select the A3 small-row kernel")
    generator = torch.Generator().manual_seed(7755)
    values = torch.randn((args.world, args.heads, args.tokens, args.dim), generator=generator).bfloat16()
    lses = torch.randn((*values.shape[:3], 1), generator=generator)
    lses[:, 0, 0] = -torch.inf
    values[:, 0, 0] = torch.nan
    encoded = torch_encode_lse(lses, torch.ones_like(lses))
    recv = torch.cat((values, encoded), -1).npu()
    weights = torch.nan_to_num(lses.double().softmax(0), nan=0)
    expected = (torch.where(torch.isfinite(lses), values.double(), 0) * weights).sum(0).transpose(0, 1).bfloat16()
    baseline = lambda: scalar_combine(recv, args.dim)
    candidate = lambda: small_combine(recv, args.dim)
    torch.testing.assert_close(dcp_a2a.fused_dcp_lse_combine(recv, args.dim, 1).cpu(), expected, atol=2e-3, rtol=1e-2)
    for fn in (baseline, candidate):
        torch.testing.assert_close(fn().cpu(), expected, atol=2e-3, rtol=1e-2)
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                output = fn()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), expected, atol=2e-3, rtol=1e-2)
        finally:
            graph.reset()
    result = {
        "args": vars(args),
        "device": torch.npu.get_device_name(),
        "vector_cores": get_vectorcore_num(),
        "source_sha256": {
            str(Path(module.__file__).resolve()): hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (dcp_a2a, dcp_a2a_batched)
        },
        "validation": "pass",
        "timing_unit": "us",
        "reference": "unchanged scalar combine",
        "candidate": "A3 small-row combine, direct kernel launch",
        "results": {
            mode: measure_pair(candidate, baseline, mode, args.iterations, args.repeats) for mode in ("eager", "graph")
        },
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
