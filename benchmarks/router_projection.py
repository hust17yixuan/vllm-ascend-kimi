# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-device router microbenchmark. Compile/validate before collecting latency."""

import argparse
import importlib.metadata
import json
import statistics
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.gate_linear import SMALL_M_ROUTER_MAX_TOKENS
from vllm_ascend.ops.triton.router_projection import small_m_router_projection


def route(logits):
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
        bias_opt=torch.zeros(logits.shape[-1], device=logits.device, dtype=torch.float32),
    )
    return weights, ids


def measure_pair(functions, iterations, samples, graph_mode):
    graphs = []
    outputs = []
    if graph_mode:
        replay = []
        for fn in functions:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                outputs.append(fn())
            graphs.append(graph)
            replay.append(graph.replay)
        functions = replay
    measurements = [[], []]
    for sample in range(samples):
        # Alternate order to reduce a systematic thermal/order bias.
        for index in [0, 1] if sample % 2 == 0 else [1, 0]:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                functions[index]()
            end.record()
            end.synchronize()
            measurements[index].append(start.elapsed_time(end) * 1000 / iterations)
    return measurements


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 3, 4, 7, 8, 15, 16, 32])
    parser.add_argument("--experts", type=int, default=896)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--baseline-format", choices=["nd", "nz"], default="nd")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tokens + [args.hidden, args.iterations, args.samples]) < 1 or args.experts < 16:
        parser.error("positive sizes/counts and at least 16 experts are required")
    if not get_current_hardware_profile().supports(HardwareCapability.SMALL_M_ROUTER_PROJECTION):
        parser.error("This prototype is restricted to the A3 validation target")
    torch.manual_seed(1031)
    weight = torch.randn(args.experts, args.hidden, device="npu", dtype=torch.bfloat16)
    weight.mul_(args.hidden**-0.5)
    reference_weight = torch_npu.npu_format_cast(weight, 29) if args.baseline_format == "nz" else weight
    versions = {"torch": torch.__version__, "torch_npu": torch_npu.__version__}
    for package in ["triton-ascend", "vllm", "vllm-ascend"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    report = {
        "versions": versions,
        "device": torch.npu.get_device_name(),
        "config": {**vars(args), "output": str(args.output)},
        "rows": [],
        "scope": "microbenchmark only; latency includes device scheduling and excludes first compilation",
    }
    for m in args.tokens:
        x = torch.randn(m, args.hidden, device="npu", dtype=torch.bfloat16)

        def baseline(x=x):
            return torch.mm(x, reference_weight.t(), out_dtype=torch.float32)

        def candidate(x=x):
            if x.shape[0] > SMALL_M_ROUTER_MAX_TOKENS:
                # Model integration retains ND for this opt-in gate even on fallback.
                return torch.mm(x, weight.t(), out_dtype=torch.float32)
            return small_m_router_projection(x, weight)

        expected, actual = baseline(), candidate()
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
        ref_weights, ref_ids = route(expected)
        weights, ids = route(actual)
        torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
        torch.testing.assert_close(weights, ref_weights, atol=2e-4, rtol=2e-5)
        for _ in range(10):
            baseline()
            candidate()
        torch.npu.synchronize()
        for mode in ["eager", "graph"]:
            base_us, new_us = measure_pair([baseline, candidate], args.iterations, args.samples, mode == "graph")
            row = {
                "M": m,
                "N": args.experts,
                "K": args.hidden,
                "mode": mode,
                "candidate_path": "triton" if m <= SMALL_M_ROUTER_MAX_TOKENS else "torch.mm ND fallback",
                "baseline_us": base_us,
                "candidate_us": new_us,
                "baseline_median_us": statistics.median(base_us),
                "candidate_median_us": statistics.median(new_us),
                "routing_ids_equal": True,
            }
            report["rows"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
