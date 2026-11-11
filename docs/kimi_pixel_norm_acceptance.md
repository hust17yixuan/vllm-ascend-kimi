# Kimi Triton pixel normalization acceptance

## Supported contract

- Kimi-K3/K3.1 only: the integration checks `model_type` and the registered conditional-generation architecture. Other models do not install this normalization module.
- Patch14, RGB mean/std `[0.5, 0.5, 0.5]`, contiguous uint8 `[P,588]` or `[P,3,14,14]` input. These preprocessing settings are checked at construction.
- One shared `[256]` lookup table; BF16/FP16 output matching patch projection. Unequal RGB tables and FP32 output are rejected. No persistent FP32 recovery table is retained.
- The CPU processor's original FP32 arithmetic order builds the temporary reference. The module retains only the two supported 16-bit recovery tables, outside checkpoint state.
- Empty inputs, tail tiles, device moves, table restoration after loading and supported dtype moves preserve the same reference bits. Missing vision towers on language-only/later PP stages skip construction.

## Implementation and JIT warmup

`vllm_ascend/ops/triton/kimi_pixel_norm.py` provides the vector kernel. Per-core loops use at most the device's actual Vector core count. The fixed tile choices are 1024, 4096 and 8192 elements, with the existing dispatch boundaries at 196608 and 2408448 elements. There is no generic RGB or FP32 dispatch.

`count` is a runtime scalar with `do_not_specialize`. The compile key contains the actual table/output dtype and tile size. `KimiPixelNormKernel` derives from `AscendTritonJitKernel` and reuses the production launch constructor. The runner calls the module's `register_warmup()` inside `jit_warmup_registry.activate()`, then the existing `registry.warmup()` compiles metadata-only `TritonWarmupTensor` inputs before graph capture. Warmup does not execute dummy pixel payloads or create a second compiler/cache framework.

A5's tested compiler rejects the direct uint8-index shared-table Gather layout. The exact uint8-to-FP16-to-int32 bridge preserves all 256 input values and works on both tested architectures. This intermediate conversion does not add an FP32 output mode.

## Correctness and compile gates

1. Exhaust all 256 pixel values for both supported output dtypes; include empty input, patch/tile tails, both shape thresholds and the largest dataset shape.
2. Reject invalid layout, dtype, model architecture and normalization configuration explicitly.
3. Check device/dtype lifecycle, nonpersistent tables, one dynamic Torch compile graph and ACL graph capture/replay.
4. In a fresh Triton cache, compile through the actual registry, then prohibit further JIT compilation while running unseen patch counts and capture/replay. Test A3 and A5 separately.
5. Replay all 1730 MMMU_Pro requests / 2015 original images at the BF16 projection-input boundary and require bitwise mismatch=0. This is not a stochastic full-model answer-accuracy test.

## Performance boundaries

The CPU baseline is the deployed `KimiK25FusedVisionProcessor` Numba fused patch-write/LUT path. Compare decoded RGB through actual resize/pad/patchify, pinning, H2D, BF16 output readiness and synchronization. Do not replace the CPU baseline with a temporary NumPy implementation or compare its whole service time against a device-only kernel time.

The current single-operator validation uses C=1, one consumer, four Numba threads, three alternating AB/BA pairs and the same 1730-request order on each host. Save every request's patch count, image count and phase times. Report total throughput, p50/p95/p99, per-shape groups and each paired round. Kernel timing is separate: five rounds, nine graph-event samples per round, 20 launches per sample, with preallocated input/output.

The historical broader gate remains throughput +5%, p50/p95 -5%, nonregressing p99 and zero errors for each of C=1/16/128, with paired uncertainty reported. The new Triton revision has not rerun C=16/128 or the decode-inclusive/full-model tests; historical Ascend C results do not satisfy these gates for it.

A3 uses a free card on 80.5.17.121; A5 uses card7 on 141.61.52.179, sharing the existing service at the user's request. All microbenchmark rounds must be retained. Shared-card observations are not dedicated-card bandwidth limits, and the two hosts' CPU results cannot establish a pure hardware speed ratio.

## Reproduction and evidence

Run the affected CPU and NPU tests with matching vLLM and Triton-Ascend:

```bash
pytest -q tests/ut/ops/test_kimi_pixel_norm.py \
  tests/ut/model_executor/warmup/test_kernel_warmup.py \
  tests/e2e/nightly/single_node/ops/test_kimi_pixel_norm.py \
  tests/ut/models/test_kimi_k3_adapter.py
```

For a cold-cache compile proof, run only `test_registry_warmup_covers_runtime_shapes_without_new_compilation` in a fresh `TRITON_CACHE_DIR`. The test registers three keys, calls the shared registry, then makes `JITFunction.compile` fail if execution or graph replay tries to compile again.

The real-image replay command and dataset contract are in [the benchmark guide](../benchmarks/kimi_pixel_norm/README.md). Artifact root: `D:/Kimi-K3.1/kimi-pixel-norm-20261110/triton-20261111/`; readable report: `D:/Kimi-K3.1/kimi-pixel-norm-20261110/RESULTS.txt`. Data revision `0d7426df4ccb3d8704a992fe6850abee7c262127`, fingerprint `f99ce0f97a27c93f`.

## Historical baseline

The 2026-11-10 Ascend C measurements belong to commit `1e25febac5d1`, with runtime baseline Ascend `e20c8a885` / vLLM `24420b7a` and review base `00f38bc48`. That implementation supported a broader dtype/channel contract. Its C=1/16/128 preprocessing throughput gains were 16.10%/23.67%/24.30%; its largest lookup achieved only about 25.25% of the copy/cast control's effective bandwidth. These are retained as historical comparisons, not transferred to the Triton implementation. Full-model generation and bandwidth-optimality remain unproven.

## 2026-11-11 Triton measurements

C=1, three alternating pairs, 1730 requests per run, one consumer and four Numba threads. Throughput uses total requests / total time; percentiles pool all three runs.

| Hardware | CPU req/s | Triton req/s | Gain | CPU p50 ms | Triton p50 ms | CPU p95 ms | Triton p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A3 | 153.40 | 180.83 | +17.88% | 3.0179 | 2.6721 | 22.4698 | 18.5726 |
| A5 | 119.55 | 146.20 | +22.30% | 4.5807 | 4.0044 | 25.9540 | 20.5006 |

A3: 101 related tests passed. A5: 16 direct UT/E2E cases passed. Each device separately passed the two cold-cache registry-only compile-proof cases. All 2,735,879,328 BF16 projection-input elements matched on each host.

A3 small-shape service median regressed 3.91%; A5 small-shape improvement was 1.01%. The paired p50 device/CPU t95 intervals cross parity on both hosts (A3 [0.7825, 1.0141], A5 [0.7532, 1.0179]). These results do not establish all performance gates. A5 kernel timing is shared-card observation with visible variation; all rounds are retained.
