# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Closed-loop real-image preprocessing replay; concurrency != tensor batch size."""

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import time
from pathlib import Path


def init_worker(device, ready_dir, decode, model, dataset):
    # Each spawned worker owns this state for the executor's lifetime. Nothing
    # mutable is shared between processes or added to the inference runtime.
    global TORCH, PROC, LUT, MEDIA, ROWS, DECODE, VECTOR_CORES
    import torch
    import torch_npu  # noqa: F401
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from PIL import Image
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.transformers_utils.processors.kimi_k25_vision_fused import KimiK25FusedVisionProcessor

    from vllm_ascend.ops.triton.kimi_pixel_norm import _KIMI_PIXEL_NORM_KERNEL

    TORCH = torch
    DECODE = decode
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    os.chdir(dataset)
    cfg = json.loads((Path(model) / "preprocessor_config.json").read_text())["media_proc_cfg"]
    PROC = KimiK25FusedVisionProcessor(cfg)
    reference = torch.from_numpy(PROC.normalize_lut)
    bits = reference.view(torch.int32)
    if torch.equal(bits[:, 0], bits[:, 1]) and torch.equal(bits[:, 0], bits[:, 2]):
        reference = reference[:, 0].contiguous()
    LUT = reference.to(torch.bfloat16).npu()
    VECTOR_CORES = int(torch.npu.get_device_properties(device).vector_core_num)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        _KIMI_PIXEL_NORM_KERNEL.register_warmup(torch.bfloat16)
    registry.warmup()
    ROWS = json.loads(Path("manifest.json").read_text())["rows"]
    MEDIA = {}
    if not decode:
        for row in ROWS:
            MEDIA[row["id"]] = [{"type": "image", "image": Image.open(n).convert("RGB")} for n in row["images"]]
    shapes = json.loads(Path("dataset-shapes.json").read_text())["requests"]
    for mode in ["cpu", "device"]:
        for i in [0, 1, 2, max(range(len(ROWS)), key=lambda i: shapes[i]["patches"])]:
            run_one(i, mode, time.perf_counter())
    Path(ready_dir, f"{os.getpid()}.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "numba_threads": os.environ["NUMBA_NUM_THREADS"],
            }
        )
    )


def ready():
    return os.getpid()


def run_one(index, mode, submitted):
    from PIL import Image

    begin = time.perf_counter()
    row = ROWS[index]
    media = (
        [{"type": "image", "image": Image.open(n).convert("RGB")} for n in row["images"]]
        if DECODE
        else MEDIA[row["id"]]
    )
    decoded = time.perf_counter()
    result = PROC.preprocess(media, return_tensors="pt", do_rescale=mode == "cpu", do_normalize=mode == "cpu")
    preprocessed = time.perf_counter()
    pixels = result["pixel_values"]
    pinned = pixels.pin_memory()
    x = pinned.to("npu", non_blocking=True)
    if mode == "cpu":
        y = x.to(TORCH.bfloat16)
    else:
        y = TORCH.ops.vllm.kimi_pixel_norm_lut(x, LUT, VECTOR_CORES)
    TORCH.npu.synchronize()
    finished = time.perf_counter()
    return {
        "id": row["id"],
        "patches": pixels.shape[0],
        "images": len(media),
        "output_dtype": str(y.dtype),
        "submitted": submitted,
        "started": begin,
        "decoded": decoded,
        "preprocessed": preprocessed,
        "finished": finished,
        "latency_ms": (finished - submitted) * 1000,
        "service_ms": (finished - begin) * 1000,
        "processor_ms": (preprocessed - decoded) * 1000,
        "transfer_norm_ms": (finished - preprocessed) * 1000,
        "pid": os.getpid(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--limit", type=int, default=1730)
    p.add_argument("--decode", action="store_true")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    import numpy as np

    os.environ["NUMBA_NUM_THREADS"] = str(a.threads)
    os.environ["OMP_NUM_THREADS"] = "1"
    out = Path(a.tag).resolve()
    out.mkdir(exist_ok=False)
    ready_dir = out / "ready"
    ready_dir.mkdir()
    workers = min(a.workers, a.concurrency)
    with cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(a.device, str(ready_dir), a.decode, str(Path(a.model).resolve()), str(Path(a.dataset).resolve())),
    ) as ex:
        futures = [ex.submit(ready) for _ in range(workers)]
        for f in futures:
            f.result()
        deadline = time.monotonic() + 300
        while len(list(ready_dir.glob("*.json"))) < workers:
            if time.monotonic() > deadline:
                raise TimeoutError("workers did not warm up")
            time.sleep(0.2)
        summaries = []
        for repeat in range(a.rounds):
            for mode in ["cpu", "device"] if repeat % 2 == 0 else ["device", "cpu"]:
                completed = []
                pending = {}
                next_index = 0
                begin = time.perf_counter()
                while next_index < a.limit or pending:
                    while next_index < a.limit and len(pending) < a.concurrency:
                        submitted = time.perf_counter()
                        f = ex.submit(run_one, next_index, mode, submitted)
                        pending[f] = next_index
                        next_index += 1
                    done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    for f in done:
                        completed.append(f.result())
                        del pending[f]
                elapsed = time.perf_counter() - begin
                lat = np.array([r["latency_ms"] for r in completed])
                service = np.array([r["service_ms"] for r in completed])
                summary = {
                    "mode": mode,
                    "round": repeat,
                    "concurrency": a.concurrency,
                    "workers": workers,
                    "threads": a.threads,
                    "decode_included": a.decode,
                    "samples": len(completed),
                    "elapsed_s": elapsed,
                    "requests_s": len(completed) / elapsed,
                    "latency_ms": {str(q): float(np.percentile(lat, q)) for q in [50, 95, 99]},
                    "service_median_ms": float(np.median(service)),
                }
                (out / f"{mode}-{repeat}.json").write_text(
                    json.dumps({"summary": summary, "requests": completed}, indent=2)
                )
                summaries.append(summary)
                (out / "summary.json").write_text(json.dumps(summaries, indent=2))
                print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
