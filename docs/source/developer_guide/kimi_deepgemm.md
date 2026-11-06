# Kimi DeepGEMM-Ascend dense GEMM

This experimental, opt-in backend replaces eligible Kimi K3/K3.1 **dense
MXFP8 x MXFP8 projections during eager pure prefill**. Native QMM/single-group
GMM remains the default. No speedup is asserted until the target A5 workload
passes the numerical and serving comparisons below.

## Enable

Install the optional [DeepGEMM-Ascend dependency](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/3a35326271b069b8b5bf1a754435acd6cc91575b)
in the inference environment. The integration targets commit
`3a35326271b069b8b5bf1a754435acd6cc91575b`, as pinned by DeepInfer commit
`553741557a57df44a46fb3ab72b6aafeaf945337`.

```bash
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout 3a35326271b069b8b5bf1a754435acd6cc91575b
git submodule update --init --recursive
pip install . --no-build-isolation
```

Follow that revision's toolchain requirements: Ascend 950, CANN 9.20,
compatible PyTorch/torch_npu, and a C++20 compiler with `<format>` support.
The CUDA DeepGEMM distribution also imports as `deep_gemm`; it is rejected.
DeepInfer itself is not a dependency. Other DeepGEMM revisions are not covered
by this integration's compatibility claim.

Add to the existing serving command:

```bash
--additional-config '{"kimi_prefill_gemm_backend":"deepgemm"}'
```

The only values are `native` (default) and `deepgemm`. There is deliberately no
`auto` threshold without workload measurements. Restart with `native` to
restore the normal weight layout and operator dispatch. Changing the backend
of a loaded model is unsupported.

## Selection and ownership

Kimi constructors mark only the mixed KDA QKV projection, DSA fused Q/KV-A
projection with native preprocessing, and latent routed down/up dense projections. Shared quantization
code does not match arbitrary layer-name substrings. Expert grouped GEMM,
SITU, routing, collectives, attention, KV cache and indexer quantization are
outside this backend.

At weight loading, an eligible projection has FP8 E4M3FN weights `[N,K]`,
uint8 UE8M0 scales `[N,K/32]`, group size 32, `N % 32 == 0`, and `K % 64 == 0`.
Fused-preprocess-owned weights and TP shards with partial MX groups are
excluded. Only compatible layers load the optional package; a missing or
wrong package is a startup error for those layers.

Selected layers retain **one** persistent ND `[K,N]` weight buffer and the
native scale `[K/64,N,2]`. Native decode/fallback uses these same ND buffers,
so enabling this option can change decode performance even when decode never
launches DeepGEMM. Disabled and ineligible layers retain the existing NZ/ND
policy. Measure native ND separately from the production NZ baseline.

The adapter owns the kernel callable, not weight copies. Reloading uses the
existing restore/process lifecycle and updates persistent buffers in place.
Each invocation obtains views from the current parameters; neither weights
nor scale views can become stale in an adapter cache.

At runtime, the backend requires all of the following:

- A nonempty 2-D FP8 activation, matching MX32 scales, BF16 output, and no bias.
- Explicit primary attention metadata showing prefill requests and zero
  decode requests. Cache-only indexer entries instead require positive token
  counts and zero decode tokens; they cannot establish prefill alone. Every
  entry must satisfy one of these contracts, with no speculative sequence masks.
- No Dynamo compilation, no graph runtime mode, and no active NPU stream
  capture. The compilation guard precedes the NPU capture query, including
  MRV2 capture whose runtime mode can be `NONE`.

Unknown metadata, dummy runs, mixed batches and unsupported contracts use
the existing native path. A launched kernel's failure propagates; it is not
silently retried. A fused MLA prolog that bypasses the projection naturally
does not invoke this backend.

Dummy model warmup does not compile DeepGEMM. Send representative pure-prefill
warmup requests before measuring or admitting latency-sensitive traffic;
the first invocation of an unseen specialization can include JIT compilation.
Include complete request waves and their tail: scheduler-dependent row counts
can select additional tile configurations even when input length and maximum
concurrency were already warmed. Record cold-request latency separately and
verify that a repeated measured wave creates no new compiled kernel artifacts.
Service readiness and a fixed warmup request count do not establish this.

## Shape and scale contract

Existing dynamic quantization, including `scale_alg`, is reused. Tuple and
`PreparedLinearInput` inputs are not quantized again. The adapter calls
`fp8_fp4_gemm_nt((A, SA), (B, SB), D, recipe=(1,1,32))`:

| Tensor | Native representation | DeepGEMM representation | Work per invocation |
| --- | --- | --- | --- |
| A | FP8 `[M,K]` | Same tensor | None |
| SA | uint8 `[M,K/64,2]` | int16 `[M,K/64]`, stride `(1,M)` | Pair bytes, copy to MN-major if needed |
| B | ND FP8 `[K,N]` | `[N,K]`, stride `(1,N)` | Transpose view, no weight copy |
| SB | uint8 `[K/64,N,2]` | int16 `[N,K/64]`, stride `(1,N)` | View, no scale copy |
| D | BF16 `[M,N]` | BF16 `[M,N]` | Allocate output |

The two UE8M0 bytes represent adjacent groups of 32 along K. Packing does not
convert numerical values or accept arbitrary per-token FP32 scales. Explicit
strides also handle `M=1`, where transpose/contiguous alone may leave the
wrong singleton stride.

Representative K3.1 projection shapes (actual sharding is authoritative):

| Projection | A | B logical NT | D |
| --- | --- | --- | --- |
| Mixed KDA QKV, TP x PCP = 8 | `[T,7168]` | `[4608,7168]` | `[T,4608]` |
| DSA Q/KV-A, native preprocessing only | `[t,7168]` | `[2112,7168]` | `[t,2112]` |
| Latent routed down | `[R,7168]` | `[3584,7168]` | `[R,3584]` |
| Latent routed up | `[R,3584]` | `[7168,3584]` | `[R,7168]` |

T denotes the KDA projection rows after its existing PCP gather; t and R are
the local projection row counts. This PR does not change those distributions.

## Validation and performance gate

CPU contract tests cover scale bytes/strides, optional imports, dispatch,
error propagation, compile/capture guards and weight reload address stability:

```bash
pytest -q --confcutdir=tests/ut/models \
  tests/ut/models/test_kimi_deepgemm_cpu.py \
  tests/ut/models/test_kimi_projection_compile_cpu.py
pytest -q tests/ut/test_ascend_config.py -k kimi_prefill_gemm
```

On an otherwise idle Ascend 950 with the pinned dependency:

```bash
pytest -q tests/e2e/pull_request/one_card/test_deepgemm_dense.py
python benchmarks/deepgemm_dense.py --scale-alg 0 --num-cores 32 > deepgemm_dense.jsonl
```

Repeat with the deployment's actual scale algorithm. The benchmark includes
quantization and scale-layout overhead, checks normalized RMSE against native
NZ QMM, warms JIT before timing, and emits median device and synchronized wall
time for production NZ QMM, single-group NZ GMM, native ND QMM, and DeepGEMM.
The additional `*_prepared` paths reuse the quantized activation to model
fused RMSNorm/quantization and `PreparedLinearInput` callers; compare these
against one another, separately from the paths that include quantization.
Absolute kernel timing alone cannot establish a serving benefit.

`--num-cores` controls only this standalone benchmark. Omit it to use the
Cube core count reported by DeepGEMM, and compare 8/16/24/32 on a 32-AIC
device. The generic PyTorch multiprocessor property may describe AIV cores;
it is not the GEMM AIC limit. Initialize the current NPU before querying the
DeepJIT device. The serving adapter does not change global core limits.
Benchmark NZ GMM includes the per-call group-list allocation used by the
production path; preallocating that tensor changes the host-cost comparison.

Before promoting the backend, run paired native/candidate K3.1 model accuracy
and TTFT comparisons with identical weights, TP/PCP, input lengths, batch and
prefix-cache settings. Include a multi-rank PCP smoke, eager and graph decode,
reload after capture, mixed batches, and peak HBM. Report compilation/warmup
separately. Keep the option default-off if any required case is unvalidated
or if adapter-inclusive prefill improvement is offset by ND decode regression.
