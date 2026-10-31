# SPDX-License-Identifier: Apache-2.0
"""Compare DCP candidate merge algorithms on identical, presorted NPU input.

Run inside the built vLLM Ascend environment. This measures only merge kernels
and their intermediate writes; it excludes local packing and HCCL all-gather.
"""

import argparse
import hashlib
import json
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates


def make_input(world: int, rows: int, topk: int) -> torch.Tensor:
    rank = torch.arange(world, dtype=torch.int32)[:, None, None]
    col = torch.arange(topk, dtype=torch.int32)[None, None, :]
    ids = (rank * 100_000 + col).expand(world, rows, topk).clone()
    scores = (topk - col // 2).float().expand(world, rows, topk).clone()
    ids[:, 0, -16:] = -1
    scores[:, 0, -16:] = -torch.inf
    return torch.stack((ids, scores.view(torch.int32)), -1).reshape(world * rows, topk, 2)


def measure(packed, rows: int, world: int, topk: int, algorithm: str, iterations: int, repeats: int):
    def run():
        return merge_packed_candidates(packed, rows, world, topk, presorted=True, algorithm=algorithm)

    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(iterations):
            result = run()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    output = result.cpu().clone()
    graph.reset()
    return output, {"median_us": statistics.median(samples), "samples_us": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, default=16)
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.world, args.rows, args.topk, args.iterations, args.repeats) < 1:
        parser.error("all numeric arguments must be positive")
    torch.npu.set_device(0)
    cpu_input = make_input(args.world, args.rows, args.topk)
    digest = hashlib.sha256(cpu_input.numpy().tobytes()).hexdigest()
    packed = cpu_input.npu()
    results = {}
    reference = None
    with torch.inference_mode():
        for algorithm in ("baseline", "grouped", "merge_path"):
            output, timing = measure(
                packed, args.rows, args.world, args.topk, algorithm, args.iterations, args.repeats
            )
            if reference is None:
                reference = output
            elif not torch.equal(output, reference):
                raise AssertionError(f"{algorithm} output differs from baseline")
            results[algorithm] = timing
    print(json.dumps({"config": vars(args), "input_sha256": digest, "results": results}, indent=2))


if __name__ == "__main__":
    main()
