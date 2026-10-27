# prep_query_head_major

## Description

- **Function**: Assemble the two DCP query fragments directly into contiguous `[H,T,N+R]` communication order.
- **Formula**: `out[h,t,:N] = q_nope[t,h,:]`; `out[h,t,N:] = q_rope[t,h,:]`.
- **Algorithm flow**: Specialize fixed head/feature dimensions while retaining dynamic token counts and strides. Traverse destination rows with a bounded one-dimensional grid. On A5, batch eight rows when at least eight rows per vector core exist; otherwise process one row per iteration. Clamp masked row and feature addresses to valid source elements. Omit zero-width fragments at compile time; return an empty tensor without launching when the output is empty.
- **Supported modes**: NPU inference. A5 batching is a candidate pending hardware compilation, precision and performance validation. A2/A3 retain one-row tiles.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `ql_nope` | Input | Query content `[T,H,N]`, including strided views | Same dtype as `q_pe` | ND |
| `q_pe` | Input | Query positional fragment `[T,H,R]`; R may be zero | Same dtype as `ql_nope` | ND |
| Return | Output | Contiguous `[H,T,N+R]` payload | Input dtype | ND |

## Constraints

- Inputs have matching token/head dimensions and dtype, and belong to the same device.
- Source strides, including feature strides, are used explicitly. Positive and zero strides are supported. Neither fragment needs a contiguous copy.
- Legal views and zero-width fragments stay on Triton. Kernel/import failures propagate; no `None` or Torch fallback is provided.
- Tail masks protect stores and loads; even masked pointer offsets remain inside each nonempty source view and destination allocation.

## Origin and Differences

- **Origin**: Existing DCP query-gather preparation kernel.
- **Differences**: Removes the conservative `numel()` storage proof and caller exception fallback. Adds feature strides, zero-width fragments, bounded tail addresses and A5 row batching. Physical PCP/TP head ownership and communication ordering are unchanged.

## Test Cases

CPU routing tests use a test-only reference and verify error propagation. Device tests cover split views, feature stride two, non-power-of-two widths, zero-width fragments, empty inputs and changed graph inputs. CPU address simulation is supplementary and does not validate Triton lowering.

```bash
pytest -q tests/e2e/pull_request/one_card/test_dcp_pre_post.py -k query_prep
python benchmarks/dcp_triton_ops.py --only query_gather_prep --output query-prep.json
```
