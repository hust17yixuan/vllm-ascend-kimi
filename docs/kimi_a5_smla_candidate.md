# Kimi A5 sparse MLA candidate

Status: draft implementation; hardware compilation, correctness and performance
of the final candidate are **not validated**. The backend is disabled by default.

## Scope

This candidate adds an independent Ascend Triton sparse MLA implementation. It
does **not** extend or call the installed CANN `MixedQuantSparseFlashMla` binary.
That operator's tested 512-dimensional query / 608-byte KV contract does not
accept Kimi's 576-dimensional query / 656-byte KV contract. Extending the CANN
implementation remains a separate option; no equivalence or performance claim
between these implementations is made here.

The new path keeps the existing FP8 cache producer, byte layout, page table,
indexer, prefix cache, P/D transfer and DCP data distribution. It replaces the
attention calculation at the device adaptor boundary before head padding.

## Contract

| Item | Candidate contract |
| --- | --- |
| Platform | A5 with Ascend Triton |
| Query | BF16 `[T, H, 576]`, unit feature stride |
| Heads | 1..128 accepted; 12 and 96 are the initial validation targets |
| Cache | FP8 E4M3 byte view `[pages, page_size, 1, 656]` |
| Cache row | 512 FP8 content bytes, 64 BF16 RoPE values, 4 FP32 scales |
| Quantization | One FP32 scale per 128 content elements |
| Page size | 1..1024, aligned row/page strides preserved |
| Sparse selection | `[T, 1, K]`, invalid positions masked, duplicates preserved |
| Lengths | Cumulative query ends without leading zero; per-request KV lengths |
| Mask | 0: selected positions only; 3: right-down causal |
| Output | BF16 `[T, H, 512]` |
| Statistics | FP32 max/sum `[1, T, H]`, matching existing SFA/DCP contract |
| Empty selection | Zero output, max=-inf, sum=0 |

Query/content dot products and the weighted-value reduction accumulate in FP32.
Dequantized values and softmax weights are rounded to BF16 before matrix
multiplication. This numerical choice needs comparison against the independent
FP32 reference and existing SFA; bitwise equivalence is not promised.

The kernel has no attention sink, no full-cache dequantization, no host tensor
reads, and no PyTorch computation fallback. It reads only the selected cache
positions. Four 128-wide output tiles recompute scores to reduce the UB live set;
this is a correctness candidate, not a performance-tuned kernel.

Small query batches split Top-K work into four partitions and merge their online
softmax accumulators. Other batches use one partition. Auxiliary tensors are
allocated per invocation, allowing the graph allocator to own captured buffers;
graph replay still requires explicit validation. There is no CANN metadata op.
Workspace scales with `T * H * partitions * 512 * sizeof(float)` plus statistics.

## Selecting the candidate

For a future test deployment, merge the following key into the **existing**
`--additional-config` JSON on the relevant P/D processes:

```json
{"enable_kimi_smla": true}
```

Keep `--kv-cache-dtype fp8`. The enabled path rejects unsupported platform,
query/cache geometry and metadata dtypes; it does not silently fall back to SFA.
Set the key to false or omit it to retain the old SFA path. No service launch,
restart or production source deployment is part of this change.

## Validation status and remaining gates

The user requested local edits and a PR before further use of the shared A5
environment. Do not run the following hardware gates until that restriction is
lifted. Test code is included for later execution, not evidence of passing.

An earlier, superseded kernel attempted before that restriction failed A5
compilation due to UB overflow, including after reducing the token tile to 16.
The final local revision splits the content/output dimension into 128-wide tiles
and disables preload. It has **not** been compiled on A5, and the overflow fix
is unverified. No hardware numerical test passed in this task.

| Gate | Evidence/status |
| --- | --- |
| Local Python syntax, Ruff and whitespace | Recorded in PR validation notes |
| Dispatch tests: unpadded heads, cache identity, explicit local page table, no fallback | Added; not executed |
| A5 JIT compilation | Required; final revision untested |
| FP32 reference: 12/96 heads, tails, duplicates, causal, empty rows, strided pages | Added; not executed on final revision |
| Dynamic ACL Graph replay | Added; not executed |
| Current padded SFA output/LSE comparison | Required; not yet implemented/run |
| DCP8, including a rank with zero candidates | Required; not yet run |
| Full Kimi P/D, prefix caching and concurrency | Required; not yet run |
| Repeated matched-workload latency and memory measurements | Required; not yet run |

Future targeted tests:

```bash
pytest -q tests/ut/device/test_device_op.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_kimi_sparse_mla.py
```

Do not enable this backend by default or describe it as faster/correct for
production until the relevant gates pass.
