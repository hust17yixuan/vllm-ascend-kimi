# A3 INT8 indexer quant/cache fusion

The A3 Kimi K3.1 indexer can write its INT8 K and FP16 scale caches with one
Triton launch. This replaces the split DynamicQuant, scale Cast, two sets of
slot-to-page index arithmetic, and two ScatterNdUpdate operations. The v1 A3
profile contained 16 kernels in this sequence for 48 rows of width 128.
Projection, normalization, Hadamard and query quantization are outside this
fusion.

## Activation and fallback

The existing `process_weights_after_loading` hook selects the implementation
automatically for the A3 native INT8 sparse adaptor when Triton is available.
No environment variable, C++ rebuild or CANN extension is added.

The supported pipeline is the base `AscendSFAIndexerBackend` for Kimi K3.1,
C8 INT8 keys with FP16 scales, head dimension 128, no indexer RoPE, and no LoRA.
At runtime, inputs must be BF16 with 1–128 rows. K and scale caches have shapes
`[pages, page_size, 1, 128]` and `[pages, page_size, 1, 1]`, respectively.
Rows are contiguous inside each plane; page strides may contain padding.
Both view pointers and the K page stride must be 32-byte aligned.

PCP and DSA-CP cache-gather paths retain their original implementation. DCP
alone does not disable fusion: the existing sharded DCP path with local cache
writes remains eligible. Batches larger than 128, unsupported cache layouts,
or missing Triton use the split path. A5 continues using its existing CANN
FP8 implementation.

## Kernel behavior

- Quantization uses the per-row FP32 `max(abs(x)) / 127` scale, round-to-even,
  and symmetric INT8 bounds. The scale is converted to FP16 only for storage.
  Zero rows write zero K and zero stored scale without dividing by zero.
- INT32 and INT64 flat slots are consumed directly. Negative padding slots
  and out-of-range slots do not write. Valid destination slots must be unique,
  matching the scatter-cache input contract.
- All page offsets use the actual view strides and 64-bit slot arithmetic.
  Pointers retain storage offsets, including when K and scale share one hybrid
  allocation. There is no cache flattening or temporary quantized tensor.
- Destination scale DMA blocks determine core ownership. Adjacent FP16
  scales in the same 32-byte block are always written by the same program,
  including when their input rows belong to different row tiles.
- Each participating core scans the small input batch. The 128-token limit
  deliberately bounds this overhead; this is a decode optimization rather
  than a large-prefill kernel.

## Validation entry points

Implementation and test cases were prepared locally. **No tests, NPU
compilation, numerical validation or performance measurements were run for
this change, as requested.** One launch is the code path's structure, not a
measured latency or end-to-end speedup claim.

From the repository root in the A3 runtime:

```bash
pytest -q tests/ut/attention/test_kimi_indexer_pipeline_cpu.py --confcutdir=tests/ut/attention
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_quant_cache_int8.py
python tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_quant_cache_int8.py --tokens 48 --trials 30
```

The NPU cases compare INT8 values and stored FP16 scales exactly against the
installed `torch_npu.npu_dynamic_quant` implementation. They also compare full
hybrid backing allocations, including untouched rows and padding. Cases cover
both slot dtypes, strided inputs, row-tile boundaries, adjacent destination
scales, invalid slots, small magnitudes, rounding boundaries and graph replay
with updated values and slots. Exact agreement with the installed CANN build
is intentionally checked rather than assumed from the mathematical formula.

Direct execution runs a paired graph microbenchmark against the production
split writer. It checks numerical agreement first, warms both paths, alternates
measurement order, and prints raw samples plus median microseconds per call.
Graph measurements contain 100 calls per replay. Use the same device and
runtime as the production profile; the result measures this cache-write chain,
not overall decode throughput.

For a service profile, the eligible chain should appear as
`_indexer_quant_cache_int8_kernel` instead of the 16 split kernels. Confirm
this activation before comparing latency, since ineligible layouts retain the
original implementation.
