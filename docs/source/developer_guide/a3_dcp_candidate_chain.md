# A3 DCP candidate-chain and QSFA metadata integration

This integration joins local candidate preparation, exact owner-prefix selection,
and the A3 QSFA candidate-metadata consumer. The final owner-prefix kernel writes
the valid count and maximum owner-local candidate ID from its existing result;
QSFA can then avoid rediscovering a certified compact prefix.

## Scope and prerequisites

The change includes the candidate algorithms from PR53 and the native metadata
entry from PR69 because neither is present in the release baseline used here.
It excludes the PR8 model changes and PR55 output-pack/LSE-combine changes.

The new A3 integration is disabled by default. Enable it with:

```text
--additional-config '{"sfa_dcp_candidate_chain_opt": true}'
```

This option enables A3 owner-prefix selection, eligible fused preparation and
metadata consumption together. The new FP32 radix-preparation preference is
restricted to A3, DCP16 and at least 32 query rows. All FP32 score bits are kept;
candidate ties retain score-descending, global-ID-ascending order.

The shared candidate algorithms included from PR53 remain available to other
adaptors. In particular, the A3 switch does not disable PR53's A5 selection
policy. This is an integration PR, not a claim that all prerequisite changes are
A3-only. The new FP32 preference and QSFA metadata entry are A3-only; A5 retains
its original QSFA entry and receives no candidate metadata.

## Metadata contract

Metadata is contiguous INT32 `[query_rows, 2]`, containing a valid-prefix count
and maximum local candidate ID. It describes the final owner-compacted IDs,
never intermediate rank-group winners. It is written in the final selection
kernel, with no additional collective or CPU tensor read.

QSFA consumption requires INT8 KV, local Top-K output from a sharded DCP indexer,
K=2048, an installed A3 metadata entry and a supported native tiling. Shared-index
layers retain the original path. Counts and maximum IDs are refreshed during
graph replay. Unsafe or unhelpful metadata falls back to the existing native
candidate scan, retaining its empty-row output/MAX/SUM behavior.

The new entry is packaged only for `ascend910_93`. Rebuild the custom operators
and Torch binding before enabling this option. The original operator schema is
preserved, and the native metadata entry reuses the existing host tiling payload.

## Verification and limitations

CPU array-execution tests cover exact selection, ties, invalid values, owner
mapping, grouped fallback, final count/maximum output and the A3 switch. They
execute production source bodies without importing the NPU runtime; they do not
establish device compilation, graph-capture correctness or performance.

The existing A3 validation build exercised owner-prefix selection and native
QSFA metadata, including replay with changed inputs and fallback rows. The
native sources in this publication are unchanged from that implementation.
Full-service A/B throughput and profiling did not complete before testing was
paused. There is no measured whole-model speedup, full-model accuracy result or
A5 hardware regression result for this integration.

Useful device checks are:

```bash
pytest --noconftest -q tests/ut/ops/test_dcp_owner_prefix_npu.py \
  tests/ut/ops/test_dcp_owner_metadata_npu.py tests/ut/ops/test_dcp_radix_pack.py
pytest --noconftest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_qsfa_candidate_metadata.py
```

For a performance comparison, keep topology, weights, capture sizes, native
package and workload fixed. Toggle only the A3 integration option. Inspect the
local preparation, final owner-prefix and QSFA intervals as well as end-to-end
latency. Operator microbenchmarks must not be reported as full-model gains.
