# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A2/A3 A8W4 MSD GroupedMatmulSituQuant correctness, native NZ, and graph regressions."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("vllm_ascend.vllm_ascend_C")

BETA = 4.0
LINEAR_BETA = 25.0


@pytest.fixture(autouse=True)
def require_a2a3():
    if not torch.npu.is_available():
        pytest.skip("GroupedMatmulSituQuant A8W4 MSD requires an NPU")
    soc_version = torch_npu.npu.get_soc_version()
    if not (220 <= soc_version <= 225 or 250 <= soc_version <= 256):
        pytest.skip("GroupedMatmulSituQuant A8W4 MSD regression requires Ascend A2/A3")
    assert hasattr(torch.ops._C_ascend, "grouped_matmul_situ_quant"), "A2/A3 extension must register the fused op"
    assert hasattr(torch.ops._C_ascend, "grouped_matmul_situ_quant_weight_nz"), "NZ entry must be registered"
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.synchronize()
        torch.npu.config.allow_internal_format = previous


def _pack_int4(weight):
    lanes = weight.reshape(weight.shape[0], -1, 8).to(torch.int64)
    packed = torch.zeros(lanes.shape[:-1], dtype=torch.int64)
    for lane in range(8):
        packed |= (lanes[..., lane] & 15) << (4 * lane)
    return packed.to(torch.int32)


def _layer(experts, k, n, nz, seed):
    generator = torch.Generator().manual_seed(seed)
    logical = [torch.randint(-8, 8, (k, n), generator=generator, dtype=torch.int8) for _ in range(experts)]
    scales = [torch.rand(n, generator=generator) * 0.001 + 0.0001 for _ in range(experts)]
    packed = torch.stack([_pack_int4(weight) for weight in logical]).npu()
    if nz:
        # The loader owns INT8 NZ storage and exposes an INT32 carrier view.
        # Casting INT32 storage to NZ creates an incompatible descriptor.
        native = torch_npu.npu_format_cast(packed.view(torch.int8).clone(), 29)
        packed = native.view(torch.int32)
        assert native.data_ptr() == packed.data_ptr()
    weights = list(packed.unbind())
    if experts > 1:
        assert weights[1].storage_offset() > 0
    assert all(torch_npu.get_npu_format(weight) == (29 if nz else 2) for weight in weights)
    # MSD reads the per-channel scale as packed UINT64 bits; torch has no uint64,
    # so the flattened float32 bits are carried in int64 unchanged.
    encoded = torch.stack([scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF for scale in scales]).npu()
    return weights, list(encoded.unbind()), logical, scales


def _reference(x, x_scale, layer, counts):
    outputs, scales, activations = [], [], []
    offset = 0
    for weight, weight_scale, rows in zip(layer[2], layer[3], counts):
        if rows:
            # Bounded integers keep CPU FP32 accumulation exact. The A2/A3 MSD
            # path rounds the weight-scaled accumulator to FP16 before SiTU.
            acc = x[offset : offset + rows].float() @ weight.float()
            hidden = (acc * weight_scale).half().float() * x_scale[offset : offset + rows, None]
            gate, up = hidden.chunk(2, dim=-1)
            gate = ((2 * torch.sigmoid(gate * (2 / BETA)) - 1) * torch.sigmoid(gate)) * BETA
            up = (2 * torch.sigmoid(up * (2 / LINEAR_BETA)) - 1) * LINEAR_BETA
            act = gate * up
            row_max = act.abs().amax(dim=-1)
            inverse = torch.where(row_max > 0, 127 / row_max, torch.zeros_like(row_max))
            outputs.append((act * inverse[:, None]).round().clamp(-128, 127).to(torch.int8))
            scales.append(row_max / 127)
            activations.append(act)
        offset += rows
    if not outputs:
        n = layer[2][0].shape[1]
        return torch.empty((0, n // 2), dtype=torch.int8), torch.empty(0), torch.empty((0, n // 2))
    return torch.cat(outputs), torch.cat(scales), torch.cat(activations)


def _check(output, expected, capacity):
    y, scale = (tensor.cpu() for tensor in output)
    ref_y, ref_scale, act = expected
    assert y.dtype == torch.int8 and scale.dtype == torch.float32
    assert y.shape == (capacity, ref_y.shape[1]) and scale.shape == (capacity,)
    rows = ref_y.shape[0]
    if not rows:
        return  # Padding contents are unspecified by the operator contract.
    y, scale = y[:rows], scale[:rows]
    torch.testing.assert_close(scale, ref_scale, rtol=1e-3, atol=1e-5)
    difference = (y.to(torch.int16) - ref_y.to(torch.int16)).abs()
    assert difference.max().item() <= 1
    assert (difference == 1).float().mean().item() < 0.02
    torch.testing.assert_close(y.float() * scale[:, None], act, rtol=2e-2, atol=2e-2)


def _call(x, x_scale, layer, group_list, group_list_type, nz=False):
    op = (
        torch.ops._C_ascend.grouped_matmul_situ_quant_weight_nz if nz else torch.ops._C_ascend.grouped_matmul_situ_quant
    )
    return op.list(
        x,
        layer[0],
        layer[1],
        # No assist matrix: the kernel appends one compensation row per expert
        # block on chip, which also exercises the self-computed cAux path.
        None,
        None,  # bias is unsupported by contract
        x_scale,
        None,  # smooth_scale is unsupported by contract
        group_list,
        dequant_mode=0,
        dequant_dtype=0,
        quant_mode=0,
        group_list_type=group_list_type,
        tuning_config=None,
        beta=BETA,
        linear_beta=LINEAR_BETA,
    )


def _groups(counts, dtype, group_list_type):
    groups = torch.tensor(counts, dtype=dtype)
    return groups.cumsum(0) if group_list_type == 0 else groups


@pytest.mark.parametrize("capacity", [0, 8])
@pytest.mark.parametrize("fake", [False, True], ids=["meta", "fake_npu"])
def test_gmm_situ_quant_msd_dispatcher_shape_inference(capacity, fake):
    op_name = "_C_ascend::grouped_matmul_situ_quant"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1")
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "Meta")
    device = "npu" if fake else "meta"
    with FakeTensorMode() if fake else torch.device("meta"):
        x = torch.empty((capacity, 320), dtype=torch.int8, device=device)
        weight = torch.empty((320, 96), dtype=torch.int32, device=device)
        weight_scale = torch.empty(768, dtype=torch.int64, device=device)
        x_scale = torch.empty(capacity, dtype=torch.float32, device=device)
        group_list = torch.empty(1, dtype=torch.int64, device=device)
        # Exercise the dispatcher schema's default scalar arguments as well.
        y, scale = torch.ops._C_ascend.grouped_matmul_situ_quant(
            x=x,
            weight=[weight],
            weight_scale=[weight_scale],
            weight_assist_matrix=None,
            bias=None,
            x_scale=x_scale,
            smooth_scale=None,
            group_list=group_list,
            dequant_mode=0,
            dequant_dtype=0,
            quant_mode=0,
            group_list_type=1,
            tuning_config=None,
            beta=BETA,
            linear_beta=LINEAR_BETA,
        )
        assert y.shape == (capacity, 384) and y.dtype == torch.int8
        assert scale.shape == (capacity,) and scale.dtype == torch.float32
        assert y.device == x.device and scale.device == x.device


@pytest.mark.parametrize("nz", [False, True], ids=["nd_weights", "native_nz"])
@pytest.mark.parametrize("experts,k,n", [(1, 320, 768), (2, 320, 768), (3, 576, 1280)])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_gmm_situ_quant_msd_eager(nz, experts, k, n, group_list_type):
    capacity = 8
    generator = torch.Generator().manual_seed(71)
    x = torch.randint(-32, 32, (capacity, k), generator=generator, dtype=torch.int8)
    x[0].zero_()  # Exercise zero activation and zero quantization scale.
    x_scale = torch.rand(capacity, generator=generator) * 0.01 + 0.001
    counts = [3, 0, 2][:experts]
    layer = _layer(experts, k, n, nz, 101)
    groups = _groups(counts, torch.int64, group_list_type).npu()
    output = _call(x.npu(), x_scale.npu(), layer, groups, group_list_type, nz)
    _check(output, _reference(x, x_scale, layer, counts), capacity)


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_gmm_situ_quant_msd_graph_dynamic_groups(dtype, group_list_type):
    # Distinct shapes, expert counts and layouts share one capture. Each call
    # must retain its own scratch storage and device-side routing metadata.
    cases = []
    for index, (experts, k, n, nz) in enumerate([(2, 320, 768, False), (3, 576, 1280, True)]):
        generator = torch.Generator().manual_seed(81 + index)
        x = torch.randint(-32, 32, (8, k), generator=generator, dtype=torch.int8)
        x_scale = torch.rand(8, generator=generator) * 0.01 + 0.001
        layer = _layer(experts, k, n, nz, 201 + index)
        groups = _groups([1] * experts, dtype, group_list_type).npu()
        cases.append((x, x_scale, layer, x.npu(), x_scale.npu(), groups, nz))
    for _, _, layer, x_device, scale_device, groups, nz in cases:
        _call(x_device, scale_device, layer, groups, group_list_type, nz)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="global"):
        outputs = [_call(xd, sd, layer, groups, group_list_type, nz) for _, _, layer, xd, sd, groups, nz in cases]
    for routes in [([3, 0], [0, 2, 3]), ([0, 4], [2, 0, 1]), ([0, 0], [0, 0, 0]), ([1, 2], [1, 2, 1])]:
        for case, counts in zip(cases, routes):
            case[-2].copy_(_groups(counts, dtype, group_list_type))
        graph.replay()
        torch.npu.synchronize()
        for output, (x, x_scale, layer, *_), counts in zip(outputs, cases, routes):
            _check(output, _reference(x, x_scale, layer, counts), x.shape[0])


@pytest.mark.parametrize("nz", [False, True])
def test_gmm_situ_quant_msd_zero_capacity(nz):
    layer = _layer(2, 320, 768, nz, 301)
    x = torch.empty((0, 320), dtype=torch.int8)
    scale = torch.empty(0)
    counts = [0, 0]
    output = _call(x.npu(), scale.npu(), layer, torch.tensor(counts, device="npu"), 1, nz)
    _check(output, _reference(x, scale, layer, counts), 0)
