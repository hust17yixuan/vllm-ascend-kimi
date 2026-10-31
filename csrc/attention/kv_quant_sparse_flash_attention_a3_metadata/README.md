# A3 QSFA candidate metadata

This A3-only entry appends `candidate_metadata` to the nine inputs of
`KvQuantSparseFlashAttentionVllm`. The original operator, its input order,
serialized tiling layout, and A5 implementation remain unchanged.

`candidate_metadata` is contiguous INT32 `[T, 2]`, on the query device:

| Column | Meaning |
| --- | --- |
| 0 | Number of nonnegative candidates in the compact prefix |
| 1 | Maximum local candidate ID, or -1 for an empty prefix |

The final owner-compacting DCP merge writes metadata and indices together.
The metadata certifies that every entry after the valid prefix is -1.
Do not supply counts computed from an arbitrary tensor with interior holes.
Use count -1 to request legacy processing for an uncertified row.

The fast path requires TND queries, one KV head, sparse block size 1,
one complete query row per core, and no KV split. It checks the count range
and maximum local ID against both the causal boundary and local KV length.
Unsupported tiling and rejected metadata retain the original processing.
As in the existing trimming path, a suffix shorter than 32 slots is retained
when the original row exceeds 32 slots, preserving the raw reduction extent.
Empty certified rows preserve the original raw MAX/SUM used by DCP merging;
zero-length KV rows retain the original zero/zero behavior.
Compared with mainline's untrimmed candidate extent, trimming can change the
floating-point reduction order. The native regression bounds output to one
BF16/FP16 ULP and SUM to two FP32 ULPs; MAX, retained extents, empty rows and
the uncertified fallback are checked exactly.

Python enables the entry only for A3 native INT8 sharded DCP with local Top-K
and K=2048. Shared-index layers use the existing cached indices and legacy
entry; they never reuse stale metadata. The sidecar is local to one forward
and stays on device during eager execution and graph replay.
