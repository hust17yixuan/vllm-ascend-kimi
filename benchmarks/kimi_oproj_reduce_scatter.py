# SPDX-License-Identifier: Apache-2.0
"""Benchmark the Kimi O projection and ReduceScatter on one eight-NPU node.

Run under torchrun with HCCL_OP_EXPANSION_MODE=CCU_SCHED. The device timeline
covers only warm ACLGraph replays. Each batch has a manifest in replay order.
"""

import argparse
import json
import math
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from vllm_ascend.ops.oproj_reduce_scatter import KimiOProjReduceScatter

K = 1536
N = 7168
RANKS = 8
REPLAYS = 12
GRAPHS_PER_BATCH = 4
OPS_PER_REPLAY = 24


def profile(directory):
    api = torch_npu.profiler
    config = api._ExperimentalConfig(
        profiler_level=api.ProfilerLevel.Level1,
        data_simplification=False,
        export_type=api.ExportType.Db,
    )
    return api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        on_trace_ready=api.tensorboard_trace_handler(str(directory)),
        experimental_config=config,
    )


def capture(op):
    op()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(OPS_PER_REPLAY):
            actual = op()
    for _ in range(6):
        graph.replay()
    torch.npu.synchronize()
    return graph, actual


def verify(actual, expected):
    delta = actual.float() - expected.float()
    error = (delta.square().mean() / expected.float().square().mean().clamp_min(1e-20)).sqrt()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    return error.item()


def verify_replay_updates(group, cpu_group):
    """Check row/column ordering and fresh input after capture using exact sums."""
    rank = dist.get_rank(group)
    columns = torch.arange(N, device="npu", dtype=torch.int32).remainder(3).sub(1).to(torch.bfloat16)
    weight = torch.zeros((K, N), device="npu", dtype=torch.bfloat16)
    weight[0] = columns
    weight[1] = rank + 1
    regular = KimiOProjReduceScatter(weight, group, cpu_group)
    # With no Gloo companion, even split-eligible M must use the full-width path.
    baseline = KimiOProjReduceScatter(torch_npu.npu_format_cast(weight, 29), group)
    if regular._template(40) != "pipe2" or regular._template(384) != "hybrid":
        raise AssertionError("The A5 replay validation needs both split templates")
    if baseline._template(384) != "full":
        raise AssertionError("The packed-weight path must use the full-width template")

    x = weight.new_zeros((40, K))
    shape = (40 // RANKS, N)
    shifted = x.new_empty((math.prod(shape) + 1,))[1:].view(shape)
    alias = x.view(-1)[: math.prod(shape)].view(shape)
    packed = torch_npu.npu_format_cast(x.new_empty(shape), 29)
    for invalid, expected_error in ((shifted, "32-byte"), (alias, "separate from"), (packed, "32-byte")):
        try:
            regular(x, out=invalid)
        except ValueError as error:
            if expected_error not in str(error):
                raise
        else:
            raise AssertionError("Invalid output storage was accepted")

    for m, op in ((0, regular), (39, regular), (40, regular), (384, regular), (776, regular), (384, baseline)):
        x = weight.new_zeros((m, K))
        if not m:
            if tuple(op(x).shape) != (0, N):
                raise AssertionError("The output for M=0 must have shape [0, N]")
            continue
        tokens = torch.arange(m, device="npu", dtype=torch.int32).remainder(11).sub(5).to(x.dtype)
        x[:, 0] = tokens
        x[:, 1] = 1
        rows = (m + RANKS - 1) // RANKS
        padded = F.pad(tokens, (0, rows * RANKS - m))
        row_values = padded[rank * rows : (rank + 1) * rows]
        real_rows = (torch.arange(rows, device="npu") + rank * rows < m).to(x.dtype)

        graph, actual = capture(lambda x=x, op=op: op(x))
        rank_sum = RANKS * (RANKS + 1) // 2
        offsets = real_rows[:, None] * rank_sum
        reference = row_values[:, None] * columns * RANKS
        if verify(actual, offsets + reference) != 0.0:
            raise AssertionError(f"Wrong initial rank/column ordering for M={m}")
        x[:, 0].neg_()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        if verify(actual, offsets - reference) != 0.0:
            raise AssertionError(f"Stale or misordered graph replay output for M={m}")
        del graph

    if rank == 0:
        print("Exact ordering, changed-input graph replay, empty M and packed-weight fallback passed", flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(minutes=4))
    try:
        rank = dist.get_rank()
        if dist.get_world_size() != RANKS:
            raise ValueError("This benchmark needs eight NPU ranks")
        group = dist.new_group(backend="hccl") if args.case == "localtp8" else dist.group.WORLD
        cpu_group = dist.new_group(backend="gloo")
        if args.verify_only:
            verify_replay_updates(group, cpu_group)
            return
        output_in_use = [False]
        if rank == 0:
            output_in_use[0] = args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir()))
        dist.broadcast_object_list(output_in_use, group=cpu_group)
        if output_in_use[0]:
            raise ValueError(f"The trace output must be a fresh directory: {args.output}")
        torch.manual_seed(24199 + rank)
        weight = torch.randn((N, K), device="npu", dtype=torch.bfloat16).t()
        weight.mul_(1 / math.sqrt(K * RANKS))
        op = KimiOProjReduceScatter(weight, group, cpu_group)
        baseline_weight = torch_npu.npu_format_cast(weight.contiguous(), 29)
        sizes = [int(m) for m in args.sizes.split(",")] if args.sizes else list(range(8, 769, 8))
        assert sizes and len(set(sizes)) == len(sizes) and all(0 < m <= 768 and m % 8 == 0 for m in sizes)
        expected_templates = {m: "full" if m <= 32 or m > 512 else "pipe2" if m <= 256 else "hybrid" for m in sizes}
        if any(op._template(m) != kind for m, kind in expected_templates.items()):
            raise RuntimeError("The A5 Direct-UB templates were not enabled")

        for offset in range(0, len(sizes), GRAPHS_PER_BATCH):
            batch = args.output / f"batch-{offset:03}"
            batch.mkdir(parents=True, exist_ok=True)
            graphs, metadata = [], []
            for m in sizes[offset : offset + GRAPHS_PER_BATCH]:
                x = torch.randn((m, K), device="npu", dtype=torch.bfloat16)
                output = x.new_empty((m // RANKS, N))
                baseline_out = torch.empty_like(output)

                def baseline(x=x, baseline_out=baseline_out):
                    partial = torch.mm(x, baseline_weight)
                    dist.reduce_scatter_tensor(baseline_out, partial, group=group)
                    return baseline_out

                def candidate(x=x, output=output):
                    return op(x, out=output)

                implementations = [("base", baseline), (expected_templates[m], candidate)]
                if m // RANKS % 2:
                    implementations.reverse()
                captures = {mode: capture(fn) for mode, fn in implementations}
                error = verify(output, baseline_out)
                if not math.isfinite(error) or error > 0.015:
                    raise AssertionError(f"{args.case} M={m}: rank-max relative RMS {error:.6f}")
                for mode, _ in implementations:
                    graph, result = captures[mode]
                    graphs.append((graph, x, result))
                    metadata.append(
                        {
                            "case": args.case,
                            "m": m,
                            "k": K,
                            "n": N,
                            "implementation": mode,
                            "tokens_per_dp": m // RANKS,
                            "rank_count": RANKS,
                            "max_relative_rms": error if mode != "base" else 0.0,
                        }
                    )
            with profile(batch) if rank == 0 else nullcontext():
                for graph, _, _ in graphs:
                    dist.barrier(group=group)
                    for _ in range(REPLAYS):
                        graph.replay()
                    torch.npu.synchronize()
            if rank == 0:
                (batch / "manifest.json").write_text(
                    json.dumps(
                        {"inner": OPS_PER_REPLAY, "replays": REPLAYS, "expansion": "CCU_SCHED", "cases": metadata}
                    ),
                    encoding="utf-8",
                )
                print(f"{args.case} batch {offset} done", flush=True)
            dist.barrier(group=group)
            del graphs

        if args.case == "sp8":
            # SP can also present unaligned M. Verify the padding fallback and
            # order of rank shards in a graph around dispatch boundaries.
            for m in (1, 7, 9, 33, 255, 257, 263, 265, 383, 385, 511, 513, 767):
                assert op._template(m) == "full"
                x = torch.randn((m, K), device="npu", dtype=torch.bfloat16)
                rows = (m + RANKS - 1) // RANKS
                full = F.pad(torch.mm(x, baseline_weight), (0, 0, 0, rows * RANKS - m))
                ref = x.new_empty((rows, N))
                dist.reduce_scatter_tensor(ref, full, group=group)
                graph, actual = capture(lambda x=x: op(x))
                if verify(actual, ref) != 0.0:
                    raise AssertionError(f"SP padding mismatch for M={m}")
                del graph
            if rank == 0:
                print("SP padding cases passed", flush=True)
        if rank == 0:
            print("All graph correctness checks passed", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["localtp8", "sp8"], required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Run exact-output and replay-update checks.")
    parser.add_argument("--sizes", help="Comma-separated aligned M values. Default: every M from 8 to 768.")
    args = parser.parse_args()
    if not args.verify_only and args.output is None:
        parser.error("--output is required for the device trace sweep")
    if os.environ.get("HCCL_OP_EXPANSION_MODE") != "CCU_SCHED":
        parser.error("Set HCCL_OP_EXPANSION_MODE=CCU_SCHED for this benchmark")
    run(args)
