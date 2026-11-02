# Kimi K3.1 DCP8 local KV and W4A8 validation

This document records the delivered W4A8 candidate added to
[PR #4](https://github.com/hust17yixuan/vllm-ascend-kimi/pull/4), with follow-up
tracking in [issue #5](https://github.com/hust17yixuan/vllm-ascend-kimi/issues/5).
The historical handoff and interim-weight investigations remain in
[the handoff](kimi_k31_handoff_20261025.md) and
[the prefix investigation](kimi_k31_prefix_validation.md).

## Problem and resulting behavior

Kimi K3.1 combines sparse MLA history, an FP8 lightning-indexer cache and KDA
recurrent checkpoints. Matching their different byte sizes by enlarging token
blocks creates excessive alignment and replicated indexer history under DCP.
Mamba admission can also mistake computed local state for external KV, while
an aligned producer prompt can omit the checkpoint required by its first hot
replay.

The candidate gives MLA and indexer history the same token owners while keeping
their native physical pages. DCP ranks store local history, select causal local
candidates, exchange only candidates and merge the global Top-K. Recurrent
checkpoints keep full-sequence, TP-local state. The producer materializes the
preceding checkpoint before completing an aligned prompt, enabling immediate
hot-prefix reuse.

## Source and tested configuration

- Existing PR head: `1a83cc1732b73f90795015b4b27ddcab31ab7f31`.
- Matched upstream vLLM: `ced6857afa0ea7b2e3f0846a62e1394e90f15607`;
  the deployed verified-commit marker matches it.
- Local admission fix: `8de7903e6a67fb5144ee2d787ea1bf53eea48604`.
- Producer checkpoint fix: `31c2c48c3eb5fe9eef1aa25f423d2a3b47a3ecc1`.
- Delivered checkpoint: `K3_1_W4A8_MXFP`, complete 93 layers and 896 routed
  experts; no reduced-expert substitution. Quantization metadata SHA-256:
  `e83d2814040825a184ef2cbcde63624ca51de44b60ce518f3d54c6231c059a62`.
- Ascend 950, P TP8/PP4; D DP4/TP8/DCP8/global EP32. MRV2, FP8 main and
  indexer KV, prefix caching enabled, D `max_num_seqs=32`.
- The source and numerical evidence are indexed in
  [the validation JSON](kimi_k31_validation_20261025.json).

## Cache layout and ownership

`core/paired_sfa_cache.py` groups each sparse MLA layer with its matching indexer
layer by layer index. Both components use the same local token block size.
Their byte sizes remain independent: an MLA page and an indexer page belong to
one logical history block. Recurrent groups allocate distinct block IDs from
the same pool and can use the main-page physical slots. The planner pads a
recurrent state to its enclosing main page and rejects a page too small for a
checkpoint. A PP worker retains the complete group geometry even when its local
layers do not include MLA.

The byte cost per pool block is the number of main slots times main-page bytes,
plus one native indexer page per indexer layer. Allocation, capacity accounting,
copy and transfer all use this layout. Enclosing contiguous main-page copies
cover aliased recurrent views once; separate indexer key and scale planes still
receive their own copies. This avoids repeating a cyclic copy through an alias.

Token ownership is independent of the MLA/indexer byte ratio. For DCP size `R`,
rank `r`, interleave `c`, global visible prefix `n` and local token ID `i`:

```text
local_visible = (n // (R*c))*c + clamp(n % (R*c) - r*c, 0, c)
global_id = (i // c)*(R*c) + r*c + i % c
```

Attention history scales with DCP; a recurrent state represents the complete
logical sequence and its block size is not multiplied by DCP. Prefix planning
requires the match unit to divide each effective cache block. Admission uses
the scheduler's exact local-computed-token count when supplied, retaining the
legacy fallback for callers that omit it.

## Local QLI and distributed Top-K

The native `npu_quant_lightning_indexer_local_candidates` entry returns local
INT32 IDs and FP32 transport values, both `[T, 1, K]`. It reuses QLI's existing
Cube/Vector computation and BF16-derived comparator, including its existing
`CAST_ROUND` midpoint behavior. FP32 transport does not increase score precision.
Query/key are FP8 E4M3; weights and descales are FP32. Every DCP rank has the
complete identical set of indexer heads.

Per-query `local_visible_lengths[T,1]` masks the causal prefix before Top-K.
Selecting future rows and filtering them afterwards is incorrect. Empty local
prefixes and padded TND rows return `(-1, -inf)`. Key and scale leading strides
are passed independently to native tiling, including the paired 16896-byte page
containing 128 FP8 keys and 128 FP32 scales. Historical KV is not copied into a
contiguous full-history buffer.

Each owner retains `K` local candidates; `K` is not divided by DCP size. The
framework exchanges candidate IDs and comparator values in 64-query tiles,
maps IDs to global positions and merges by descending score, then ascending
global token ID. Invalid candidates stay outside the valid prefix. Actual IDs
remain INT32; an exact FP32 ID sort key avoids the Ascend INT32 AiCPU path, with
a backend guard limiting supported model length to `2**24` tokens. Stable graph
buffers derive causal query positions from varlen metadata during replay.

This path requires the native Ascend 950 C8 QLI implementation. Unsupported
C4/non-native combinations raise an explicit error. Detailed native contracts
are in the [QLI README](../csrc/attention/quant_lightning_indexer_v2/README.md).

## PD transfers

Mooncake metadata records per-layer indexer replication separately from kernel
blocks per scheduler page. A large block-size scale is not proof that history
is replicated. The receiver uses explicit replication metadata for new peers
and retains a legacy-metadata fallback. Local and remote DCP ownership,
interleave and kernel block IDs drive each transfer. The existing layer/group
and component-plane mapping is preserved.

## Producer prefix boundary correction

For a block-aligned producer prompt, the old final chunk materialized only the
terminal recurrent state. Replaying that prompt must recompute its final token
for logits, so it needs the preceding checkpoint. The scheduler now splits
before that checkpoint in the producer/standalone path. Consumer behavior and
the native internal-checkpoint path retain their existing behavior. The
temporary Eagle setting is restored with `finally`.

The measured runtime block, hash and match unit is **1536 tokens**. A launch
argument of 768 does not establish the final runtime geometry; the planner must
cover a recurrent-state page. PD removes one API prompt token before the P
scheduler, and logits require recomputing the last scheduler token. Identical
replay therefore expects:

```text
P-only hit = 1536 * floor((API_prompt_tokens - 1) / 1536)
PD P hit   = 1536 * floor((API_prompt_tokens - 2) / 1536)
```

The first diagnostic oracle omitted PD's removed token and was corrected.
A 1537-token PD API prompt legitimately has zero reuse. The real pre-fix holes
were first hot replays at API lengths 3073, 6145 and 12289: their zero hits now
become 1536, 4608 and 10752 tokens respectively.

## Validation completed on 2026-10-25

| Check | Result | Scope |
| --- | --- | --- |
| Cache, transfer, copy, indexer and P scheduler UT | 227 passed | Includes 22 split regressions |
| Native QLI | 7 numerical cases plus meta and graph replay passed | Same operator candidate |
| Candidate merge | 16 eager/graph rows and 104 ownership cases passed | Changed-score graph replay |
| Four-DP PD long-prefix matrix | 48/48 correct | Cold/hot/branch and SSE |
| P boundaries | 58/58 passed | P-only/PD, 768/1536/3072 boundaries, through 16K |
| P concurrent matrix | 64/64 correct, expected hits | 16 clients, cold/hot/repeat/branch |
| GPQA Diamond | 186/198 correct, 93.9394% | Full dataset, one sample per question |
| Final service health | Passed | P, all four D APIs and proxy |

P hit counts come from `prefix_cache_hits_total` deltas, rather than latency or
nullable `usage.cached_tokens`. Rates below use the P engine's prompt-token
count; API usage still includes the token removed before the P scheduler.

| P workload | Observed hit tokens | Expected | Hit rate |
| --- | ---: | ---: | ---: |
| 16 independent cold prefixes, about 4K each | 0 | 0 | 0% |
| Same 16 hot prefixes | 49152 | 49152 | 75.5162% |
| Repeat the hot batch | 49152 | 49152 | 75.5162% |
| Changed tails, 4055-token common prefix | 49152 | 49152 | 75.2572% |
| 16K boundary hot replay | 15360 | 15360 | 95.6056% |

The 16K denominator is 16066 engine tokens. The approximately 4K hot requests
reuse 3072 tokens each, which is the expected maximum at this match unit.

Ruff 0.14.0 lint and format pass for the 23 related Python files. Formatting
preserves their tested Python ASTs; native C++ source is unchanged from the
validated candidate. Further `format.sh ci` work was waived by the user, so
completion of that full pipeline is not claimed.

### GPQA protocol and audit

AISBench revision `9c2e0dc8ec9be88e38ce11ab7dc48f82a3874362` uses its official
zero-shot GPQA Diamond prompt, dataset option rotation and answer extraction:
`extract_non_reasoning_content` followed by the last `ANSWER: A-D` match.
Parameters are `batch_size=16`, `reasoning_effort=max`, thinking enabled,
temperature 1, top-p 0.95, seed 0 and completion cap 131072 tokens. There is one
sample and one total request attempt per question. Measured peak client
concurrency is 16; the final tail naturally has fewer active requests.

All 198 responses ended with `stop`, all included reasoning, and none were
missing, invalid or truncated. Official per-item predictions agree with the
raw responses, and official accuracy equals 186/198. Total output is 1318542
tokens; the largest response is 73761 tokens. Matching response IDs to actual
DP transfer logs accounts for 50/52/49/47 requests on D0/D1/D2/D3, with disjoint
sets totaling 198.

The client paused for 744.41 seconds after 83 responses while the producer
checkpoint fix was deployed. Only P model processes restarted; D and the proxy
continued, and the client resumed with unchanged parameters. GPQA's largest
API prompt was 2851 tokens, below the fix's first affected PD input length of
3073. Diagnostics and this maintenance overlap the run, so its elapsed time and
global counter deltas are not a serving-throughput benchmark.

### Reproduction and retained evidence

Build the repository QLI package and production binding before native tests.
The 227-test selection is:

```bash
pytest -q tests/ut/attention/test_sharded_indexer.py \
  tests/ut/core/test_paired_sfa_cache.py \
  tests/ut/patch/platform/test_mamba_prefix_admission.py \
  tests/ut/patch/platform/test_patch_mamba_block_aligned_split.py \
  tests/ut/kv_offload/mooncake_v2/test_pull_worker.py \
  tests/ut/worker/test_kv_cache_block_copy.py
pytest -q tests/ut/ops/test_quant_lightning_indexer_local_candidates.py
```

Full requests, responses and counters remain on the test hosts under
`/home/wyx/k31_pd_1025/eval/results/`:

- `local-kv-P-prefix-granularity-c16-20261025T193749` contains the P matrix.
- `w4a8-gpqa-diamond198-local-kv-c16-r1` contains the protocol, official results,
  raw responses, concurrency events and per-item audit.

The original local-KV source manifest and the producer overlay are retained in
`/mnt/share/z00951268/k31_local_kv_candidate_20261025/`, including
`p-prefix-fix-31c2c48c3/manifest.json`. Small portable summaries and the twelve
incorrect GPQA item indices are committed in the validation JSON; large raw
responses are retained at their evidence roots.

## Limits and remaining work

The user's acceptance priority is P hit rate and match granularity. D short
local-prefix hit misses remain a known limitation and are excluded from this
acceptance gate; PD transfer and answer correctness remain covered. There is
no complete old-code GPQA baseline, so 93.9394% is this candidate's observed
accuracy and does not establish absence of an accuracy regression. Historical
interim-weight failures and the stopped 128K/32-client experiment remain open
evidence for those configurations. This run does not accept A3 whole-model
support, other deployment topologies, multimodal or speculative combinations,
or a performance improvement.
