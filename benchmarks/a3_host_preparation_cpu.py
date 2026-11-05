# SPDX-License-Identifier: Apache-2.0
"""CPU-only production-method benchmark, not a service/NPU speedup claim.

Run from the checkout: python -m benchmarks.a3_host_preparation_cpu --output host-ab.json
Requires development test dependencies. The shared CPU test harness extracts
actual production methods, replacing unrelated backend initialization only.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tests.ut.worker.v2.test_a3_host_preparation_cpu import draft, runner, scheduler


def make_case(size, a3):
    obj = runner(a3=a3)
    obj.max_num_reqs = size
    obj._init_a3_host_preparation()
    host = np.zeros(size, dtype=np.int32)
    obj.req_states = SimpleNamespace(
        num_computed_tokens_np=host,
        num_computed_tokens_cpu=torch.from_numpy(host),
        req_id_to_index={str(i): i for i in range(size)},
    )
    obj.num_computed_tokens_cpu = torch.arange(size, dtype=torch.int32) * 5
    obj.num_computed_tokens_event = SimpleNamespace(synchronize=lambda: None)
    obj.input_buffers = SimpleNamespace(seq_lens_cpu=torch.zeros(size, dtype=torch.int32))
    obj.input_buffers.seq_lens_np = obj.input_buffers.seq_lens_cpu.numpy()
    requests = list(reversed(list(obj.req_states.req_id_to_index)))
    scheduled = scheduler(cached=requests, **dict.fromkeys(requests, 4))

    def run():
        obj._update_seq_lens_cpu(scheduled, requests)

    run()
    assert obj.input_buffers.seq_lens_cpu.tolist() == [i * 5 + 4 for i in reversed(range(size))]
    return run


def make_draft_case(size, a3):
    obj = draft(a3)
    obj.max_num_reqs = size
    # Isolate static metadata; dynamic FIA D2H remains unchanged and excluded.
    obj._draft_mla_uses_device_lengths = True
    metadata = {"layer": SimpleNamespace(decode=SimpleNamespace())}

    def run():
        _, flags = obj._prepare_draft_dcp_metadata_inputs(size, size, 4)
        obj._update_draft_attn_metadata(metadata, size)
        return flags

    assert run().tolist() == [False] * size
    assert metadata["layer"].decode.actual_seq_lengths_q == [4 * (i + 1) for i in range(size)]
    return run


def measure(functions, iterations, repeats):
    samples = [[], []]
    for fn in functions:
        for _ in range(20):
            fn()
    for repeat in range(repeats):
        for index in (0, 1) if repeat % 2 == 0 else (1, 0):
            start = time.perf_counter_ns()
            for _ in range(iterations):
                functions[index]()
            samples[index].append((time.perf_counter_ns() - start) / iterations / 1000)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.iterations, args.repeats) <= 0:
        parser.error("iterations and repeats must be positive")
    root = Path(__file__).resolve().parents[1]
    result = {
        "scope": "CPU methods only; no NPU/event wait/TPOT claim",
        "args": vars(args),
        "torch_version": torch.__version__,
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in (
                "vllm_ascend/worker/v2/model_runner.py",
                "vllm_ascend/worker/v2/spec_decode/dspark/speculator.py",
            )
        },
        "cases": [],
    }
    for size in (4, 16, 32, 128):
        for operation, factory in (("runner_lengths", make_case), ("draft_static_metadata", make_draft_case)):
            samples = measure([factory(size, a3) for a3 in (False, True)], args.iterations, args.repeats)
            entry = dict(
                operation=operation,
                requests=size,
                baseline_us=statistics.median(samples[0]),
                a3_us=statistics.median(samples[1]),
                raw_baseline_us=samples[0],
                raw_a3_us=samples[1],
            )
            result["cases"].append(entry)
            print(json.dumps(entry), flush=True)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
