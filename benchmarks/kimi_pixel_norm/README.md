# Kimi pixel normalization replay

This benchmark compares the deployed CPU fused patch-write/lookup processor with
uint8 preprocessing, pinned H2D, and the native LUT operator. The end point is the
BF16 input to patch projection. It does not benchmark the vision transformer,
language-model generation, HTTP handling, or TTFT.

Build/install the operator extension first. Runtime warmup does not compile native
kernels. Run from an environment containing the matching vLLM fused processor.

## Dataset contract

`--dataset` contains the original image bytes and `manifest.json`:

```json
{
  "rows": [
    {"id": "test_Example_1", "images": ["images/example.png"]}
  ]
}
```

The validation run uses all 1730 samples and 2015 images of MMMU_Pro
`standard (10 options)`, revision `0d7426df4ccb3d8704a992fe6850abee7c262127`.
Preserve source image bytes and dataset order when exporting the manifest.
The complete experiment archive also contains this manifest and dataset fingerprint.

## Commands

```bash
python benchmarks/kimi_pixel_norm/inspect_dataset.py \
  --model /path/to/Kimi-K3.1-Pro-W4A8 --dataset /path/to/mmmu-images

python benchmarks/kimi_pixel_norm/benchmark.py \
  --model /path/to/Kimi-K3.1-Pro-W4A8 --dataset /path/to/mmmu-images \
  --device 0 --concurrency 1 --workers 8 --threads 4 --rounds 3 \
  --limit 1730 --tag /path/to/results/c1
```

Repeat with concurrency 16 and 128 and different output directories. The output
directory must not already exist. Add `--decode` to include opening/decoding the
original image files; otherwise each worker preloads RGB images before timing.
Both modes include real resize, padding, fused patch writing, pinning, H2D, output
dtype conversion or lookup, and synchronization until the output is ready.

Concurrency is the maximum number of in-flight requests. CPU consumers are
`min(workers, concurrency)`, each with the same Numba thread budget for both paths.
Thus C=128 includes queueing behind eight consumers; it does not claim 128 CPU
consumers or a tensor with batch dimension 128. The benchmark alternates AB/BA
order and stores every sample's timestamps, sizes, worker PID and phase times.

CPU and device paths warm both Numba signatures and the largest real input before
measurement. Kernel parameters are runtime sizes and do not create per-shape
binaries. Collect hardware counters separately from throughput measurements.

See [the acceptance protocol](../../docs/kimi_pixel_norm_acceptance.md) for gates,
precision checks, and the distinction between image-pipeline and full-model results.
