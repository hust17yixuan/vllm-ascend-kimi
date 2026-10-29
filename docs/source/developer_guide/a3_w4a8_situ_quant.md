# A3 W4A8 SiTU GMM fusion

`VLLM_ASCEND_ENABLE_GMM_SITU_QUANT` selects the external
`custom_transformer` GroupedMatmulSituQuant implementation for routed-expert
W4A8 SITU GMM1. Valid values are `0` (default, original split implementation)
and `1` (opt in). This is the only new feature switch.

The fused call replaces `npu_grouped_matmul(w13)` followed by
`dequant_situ_quant` inside `AscendW4A8DynamicFusedMoEMethod.apply_gmm1_act_quant`.
Input quantization, GMM2, routing, communication, shared experts, non-SITU
activations, and other hardware paths keep their existing implementation.

## Setup and rollback

On the A3 Linux host, install the supplied
`cann-ops-transformer-custom_linux-aarch64.run` package and rebuild/install this
checkout's C++ extension using the project's normal build procedure. The package
records `custom_opp_compiler_version=9.3.0`; validate it against the target CANN
runtime before enabling it in a service.

The vendor directory must retain its name `custom_transformer`. Use either the
normal `$ASCEND_OPP_PATH/vendors/custom_transformer` installation or include the
absolute vendor directory in the existing `ASCEND_CUSTOM_OPP_PATH` search path
**before starting the worker**. For a custom install, for example:

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/opp/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
export VLLM_ASCEND_ENABLE_GMM_SITU_QUANT=1
```

Restart the service with `VLLM_ASCEND_ENABLE_GMM_SITU_QUANT=0` (or unset it) to
restore the original path. Selection and library availability are cached at
scheme initialization; changing the environment of a running worker is not a
supported switch mechanism.

Missing extension bindings or an unavailable external library produce a warning
and select the split path. Non-A3 devices and unsupported input metadata also
keep the split path. Once a fused kernel is submitted, errors propagate; no
automatic retry is attempted after a potentially asynchronous device failure.
The opt-in branch conservatively requires K and N divisible by 64 and
`0 < N <= 10240`, matching the common ND/NZ contract of the supplied package.

## Interface details

The new Torch entry is `_C_ascend.grouped_matmul_situ_quant_a3`, with a Meta
implementation for tracing. It accepts INT8 activations, INT32-packed INT4
weights, INT64 encoded channel scales, FP32 per-token input scales, FP32 MSD
compensation, and INT64 group lists. Both stacked tensors wrapped in a list and
per-expert tensor lists are passed through. ND/NZ weight storage is preserved.
`w13_scale_bias` maps to `weightAssistMatrix`; ordinary bias and smooth scale
are null. Outputs are INT8 `[M,N/2]` and FP32 `[M]`.

The wrapper passes `dequantMode=0`, `dequantDtype=0`, `quantMode=0`,
`activateLeft=true` and the model's SiTU parameters. `beta` and `linearBeta`
are explicitly converted to C `float`, matching the supplied package header.

The in-tree A5 operator has the same ACLNN symbol name with a different ABI.
The A3 wrapper resolves the two entry points only from the
`custom_transformer/op_api/lib/libcust_opapi.so` handle, never from the generic
operator lookup. It does not replace the existing A5 Torch bindings or kernel.

## Validation

Dependency-free dispatch and environment tests:

```bash
python tests/ut/quantization/methods/w4a8/test_a3_gmm_situ_dispatch.py
```

After building on A3 and installing the external package:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_gmm_situ_quant_a3.py
```

The NPU test covers ND/NZ, stacked/list weights, both group-list conventions,
default/custom SiTU parameters, empty experts, padded token capacity, graph
replay with changed routing, empty inputs, and zero rows. The zero-row assertion
specifically checks the supplied kernel's unguarded reciprocal of the output
scale. A failure there requires a corrected operator package or continued use
of the split path. Numerical parity and graph execution require actual A3
hardware; CPU dispatch tests do not establish either.
