# A3 KDA BFG output-padding experiment

This is an opt-in experiment, not a demonstrated speedup. No kernel source,
quantization format, QLI/DCP path, or router implementation is changed.

## Model integration

Set `VLLM_ASCEND_ENABLE_KDA_BFG_PADDING=1` before loading the model. Default `0`
keeps the original path. Restart workers to change the setting.

The experimental path requires A3, a BF16 unquantized BFG projection and PCP
disabled. A5, other dtypes and quantized projections retain the original path,
even if the flag is set. There is no restriction on the forward token count M.

After checkpoint sharding and offline F-weight composition, pad the local
weight's output axis to a multiple of 16, before the existing weight-format
conversion. For six local heads with head dimension 128:

```text
Logical B/F/G sizes: 6 + 768 + 768 = 1542
Physical weight:    [1552, 7168], final ten rows zero
MatMul output:      [M, 1552]
Consumed output:    first 1542 columns, split by the original B/F/G sizes
```

The Parameter keeps its loader attributes. Its storage is replaced, so the
model does not retain a duplicate full BFG weight. Logical TP shard sizes stay
unchanged. Padding adds approximately 0.65% weight storage and MatMul work at
this shape. This experiment targets static checkpoint loading; online weight
updates/reloading and LoRA are not validated.

Beta FP32 conversion/sigmoid, raw-gate contiguous packing, output-gate reshape
and the existing two-stream ordering are unchanged. Slicing off padding is a
view; downstream code may still materialize it. The current NZ policy is
preserved. This PR does not force ND or NZ.

## CPU checks

```bash
python -m pytest --confcutdir=tests/ut/ops -q \
  tests/ut/ops/test_kimi_bfg_padding_cpu.py \
  tests/ut/ops/test_kimi_bfg_gate_copy_cpu.py
```

The tests execute production method bodies in isolation with real CPU tensors.
They check numerical outputs, zero rows, F composition, local TP widths,
postprocessing strides, hook ordering, repeat padding and disabled/A5/PCP/dtype
fallbacks. They do not validate the complete vLLM loader or NPU compilation.

## Same-input NPU A/B

Run in the target A3 vLLM/torch-npu environment with this checkout installed.
The benchmark uses the production unquantized linear operation, padding method
and B/F/G postprocessing. It does not require the model flag to be enabled.

```bash
python benchmarks/kda_bfg_padding.py \
  --tokens 1 3 12 48 128 256 512 --local-heads 6 \
  --weight-layout nd --output bfg_padding_nd.json

python benchmarks/kda_bfg_padding.py \
  --tokens 1 3 12 48 128 256 512 --local-heads 6 \
  --weight-layout nz --output bfg_padding_nz.json
```

Each pair uses identical input and valid weights, with the same weight format.
Preparation and format conversion are outside timing. It records separate
MatMul and MatMul-plus-postprocessing measurements, eager and graph replay,
alternating A/B order and retaining raw sample times. It also checks graph
replay after changing input values. Test other head partitions with
`--local-heads 1`, `12`, and `16`; aligned widths are a useful control.

BF16 tolerances default to `--atol 0.02 --rtol 0.02`, and maximum absolute B/F/G
errors are recorded. These are microbenchmark checks, not model accuracy
acceptance. Use checkpoint-derived inputs/weights and the project precision
criteria before accepting the change.

## Model validation before merge

1. Confirm real loading succeeds and physical weights are padded only on A3.
2. Compare flag 0/1 with the same checkpoint, TP, PCP, DSpark, concurrency,
   effective token counts, input and other optimizations.
3. Verify BFG MatMul has output width 1552 for the six-head case and that no
   per-forward weight padding or extra full-output copy is introduced.
4. Check precision, graph capture/replay, multiple M values, and request padding.
5. Report MatMul, postprocessing and main-stream waits separately. The existing
   QKV overlap means their sum is not model wall-clock time saved.
6. Compare complete forward latency and client ITL separately. Revert the flag
   if regressions appear. Do not merge based solely on standalone MatMul timing.

NPU correctness, real model loading, latency and end-to-end gains remain to be
measured. No service is started by these scripts.
