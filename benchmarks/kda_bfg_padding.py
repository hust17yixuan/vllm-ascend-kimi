# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-input A/B for BFG output padding, including the real gate postprocessing."""

import argparse
import importlib.metadata
import json
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from vllm_ascend.device.device_config import get_device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention, _KDAFusedBFGLinear
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod


def measure_pair(functions, iterations, samples, graph_mode):
    graphs, outputs = [], []
    if graph_mode:
        replay = []
        for fn in functions:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                outputs.append(fn())
            graphs.append(graph)
            replay.append(graph.replay)
        functions = replay
    timings = [[], []]
    for sample in range(samples):
        for index in [0, 1] if sample % 2 == 0 else [1, 0]:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                functions[index]()
            end.record()
            end.synchronize()
            timings[index].append(start.elapsed_time(end) * 1000 / iterations)
    return timings


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 3, 12, 48, 128, 256, 512])
    parser.add_argument("--local-heads", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--weight-layout", choices=["nd", "nz"], default="nd")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tokens + [args.local_heads, args.hidden, args.head_dim, args.iterations, args.samples]) < 1:
        parser.error("sizes, iterations and samples must be positive")
    if args.atol < 0 or args.rtol < 0:
        parser.error("tolerances must be nonnegative")
    if get_device_config()._device_type is not AscendDeviceType.A3:
        parser.error("This experiment targets A3")
    torch.manual_seed(1031)
    sizes = (args.local_heads, args.local_heads * args.head_dim, args.local_heads * args.head_dim)
    weight = torch.randn(sum(sizes), args.hidden, device="npu", dtype=torch.bfloat16) * args.hidden**-0.5
    baseline = SimpleNamespace(weight=torch.nn.Parameter(weight, requires_grad=False))
    candidate = SimpleNamespace(
        weight=torch.nn.Parameter(weight.clone(), requires_grad=False), output_sizes=sizes, tp_size=1
    )
    _KDAFusedBFGLinear._pad_bfg_weight(candidate)
    # Match layouts in each pair. Layout conversion is outside the timed region.
    if args.weight_layout == "nz":
        baseline.weight.data = torch_npu.npu_format_cast(baseline.weight.data, 29)
        candidate.weight.data = torch_npu.npu_format_cast(candidate.weight.data, 29)
    method = AscendUnquantizedLinearMethod()
    attention = SimpleNamespace(_fused_bfg_output_sizes=sizes, head_dim=args.head_dim)
    versions = {"torch": torch.__version__, "torch_npu": torch_npu.__version__}
    for package in ("vllm", "vllm-ascend"):
        versions[package] = importlib.metadata.version(package)
    report = {
        "versions": versions,
        "device": torch.npu.get_device_name(),
        "config": {**vars(args), "output": str(args.output)},
        "logical_width": sum(sizes),
        "physical_width": candidate.weight.shape[0],
        "scope": "single-stream microbenchmark; no QKV overlap, no model latency claim",
        "rows": [],
    }
    for tokens in args.tokens:
        x = torch.randn(tokens, args.hidden, device="npu", dtype=torch.bfloat16)

        def project(layer, x=x):
            return method.apply(layer, x)

        def complete(layer, project=project):
            return AscendKimiK3DeltaAttention._postprocess_bfg(attention, project(layer))

        expected, actual = complete(baseline), complete(candidate)
        errors = []
        for ref, got in zip(expected, actual):
            torch.testing.assert_close(got, ref, atol=args.atol, rtol=args.rtol)
            errors.append((got.float() - ref.float()).abs().max().item())
        # Check capture/replay with changed inputs, not just the captured example.
        graph = torch.npu.NPUGraph()
        for _ in range(10):
            complete(baseline)
            complete(candidate)
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            graph_outputs = complete(candidate)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.npu.synchronize()
        for ref, got in zip(complete(baseline), graph_outputs):
            torch.testing.assert_close(got, ref, atol=args.atol, rtol=args.rtol)
        for stage, fn in (("matmul", project), ("matmul_and_postprocess", complete)):
            functions = [partial(fn, baseline), partial(fn, candidate)]
            for _ in range(10):
                for operation in functions:
                    operation()
            torch.npu.synchronize()
            for mode in ("eager", "graph"):
                base_us, padded_us = measure_pair(functions, args.iterations, args.samples, mode == "graph")
                row = {
                    "M": tokens,
                    "stage": stage,
                    "mode": mode,
                    "baseline_us": base_us,
                    "padded_us": padded_us,
                    "baseline_median_us": statistics.median(base_us),
                    "padded_median_us": statistics.median(padded_us),
                    "max_abs_error_bfg": errors,
                    "changed_input_graph_replay_passed": True,
                }
                report["rows"].append(row)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
