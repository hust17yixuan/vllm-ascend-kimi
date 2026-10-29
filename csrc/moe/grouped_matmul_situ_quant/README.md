# GroupedMatmulSituQuant

The A5 W4A8 MXFP SiTU path uses the CANN OPS implementation of
`GroupedMatmul(MXFP8 x MXFP4) + SiTU + dynamic MX quant` through the existing
`torch.ops._C_ascend.grouped_matmul_situ_quant_weight_nz` entry. Per-expert
TensorLists use the `.list` overload. Dispatch, input quantization and GMM2
remain outside this fusion.

## Matching runtime components

The bridge uses the full `aclnnGroupedMatmulSituQuantV2GetWorkspaceSize` ABI:
`x, weight[], weightScale[], weightAssistMatrix[], bias, xScale, smoothScale,
groupList, dequantMode, dequantDtype, quantMode, groupListType, tuningConfig,
beta(float), linearBeta(float), activateLeft, output, outputScale`.

The matching package exports both `aclnnGroupedMatmulSituQuantV2GetWorkspaceSize`
and `aclnnGroupedMatmulSituQuantV2`. Its unsuffixed compatibility entry takes
`x, xScale, weight[], weightScale[], groupList, groupListType, beta(double),
linearBeta(double), output, outputScale`; it cannot receive the full argument
list above. Mixing these ABIs can report `workspaceSize or executor is nullptr`
before any kernel runs. Rebuild the host extension when switching packages.

The previous private same-name ACLNN implementation also has a different ABI.
`build_aclnn.sh` no longer packages that legacy
operator; the old host/kernel sources are retained only as reference. Rebuild
the host extension and project OPS package instead of reusing a stale project
OPS binary containing the old operator.

Install the matching CANN GMM package into a separate prefix from the project
OPS and other incremental packages. Its installer replaces the selected
`custom_transformer` vendor directory, so do not install it over an existing
QLI or SFA vendor directory. Add its vendor and `op_api/lib` directories to
`ASCEND_CUSTOM_OPP_PATH` and `LD_LIBRARY_PATH` before worker startup, then
verify the resolved API, tiling and kernel provider as a unit.

The supplied package also exports ordinary GroupedMatmul APIs. Its loading
priority may change the backend used by GMM2 even though that Python call is
unchanged; account for this when comparing whole-model performance.

## A5 contract

- `dequant_mode=1`, `dequant_dtype=0`, `quant_mode=2`, `activateLeft=true`.
- Positive `beta` and `linear_beta`; group-list type 0 is cumulative, type 1
  is per-expert counts. Bias, weight-assist matrix and smooth scale are absent.
- Input `[M,K]` is E4M3 FP8. Weights are packed FP4 in NZ, stacked or a list.
  Weight scales retain the contiguous N-major E8M0 paired layout.
- The bridge expands packed byte shape, strides, storage shape and offsets
  into logical FP4 elements without moving weight data. It checks the physical
  16-by-32 logical-element NZ tile before using CANN's public NZ descriptor.
- Output is E4M3 `[M,N/2]`; scale is E8M0 `[M,ceil(N/128),2]` for GMM2.
- ND wrappers convert weights to NZ. An empty input returns empty outputs
  without launching the kernel. Tuning values are forwarded to CANN.

### Empty assist input compatibility

Callers still pass `weight_assist_matrix=None`. The bridge represents this
at the ACLNN boundary as a TensorList containing one zero-element FLOAT32 ND
tensor. No assist data is allocated or used by the A5 MX computation.

The revised package handles null and empty assist lists inside its V2 entry.
The zero-element tensor descriptor above remains accepted. The verified package
has compiler marker `9.2.1` and SHA256
`e93d1031f6ef8e0460879386973afb9a172e8069814a082d42237dc7c8e24a62`.
On CANN `9.2.1`, all four assist representations passed 100 direct executions
against a frozen split-reference fixture (`M=128, K=3584, N=6144, E=14`).
The rebuilt bridge also passed 100 eager calls and 100 graph replays with
exact FP8 output-byte and E8M0 scale comparisons.

The earlier package with compiler marker `9.3.0` fails null/empty-list dispatch
and intermittently produces different bytes. It does not provide the required
V2 ABI and is not compatible with this bridge. These results distinguish the
two packages; they do not isolate the compiler version as the cause. Retain
changing-route graph, GMM2 and whole-model validation before deployment.

The framework retains its existing SiTU, W4A8 MXFP, group-size-32 and positive
`linear_beta` selection conditions. This replaces an already fused kernel
on the normal path; it does not by itself remove another kernel launch.

## Validation

The CPU adapter contract test is
`tests/ut/device/test_a5_gmm_situ_cann.py`. The A5 changing-route and graph
test is `tests/e2e/nightly/single_node/ops/singlecard_ops/test_gmm_situ_small_experts.py`.
Validate the matching package's packed FP4 descriptor and NZ format on device,
compare output bytes and E8M0 scales with the split reference, and check the
following GMM2 before running the distributed performance comparison.
