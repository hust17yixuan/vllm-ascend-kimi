# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute production padding/postprocessing on CPU without importing vLLM/NPU.

The AST loader isolates the real methods, not a copy of their implementation.
NPU layout conversion, full vLLM loading and performance require device tests.
"""

import ast
from enum import Enum
from functools import wraps
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def runtime():
    class Device(Enum):
        A3 = 1
        A5 = 2
        A2 = 3

    class Unquantized:
        def process_weights_after_loading(self, layer):
            self.observed_weight = layer.weight.detach().clone()

    envs = SimpleNamespace(VLLM_ASCEND_ENABLE_KDA_BFG_PADDING=True)
    config = SimpleNamespace(_device_type=Device.A3)
    scope = dict(
        torch=torch,
        wraps=wraps,
        rearrange=rearrange,
        envs=envs,
        get_device_config=lambda: config,
        AscendDeviceType=Device,
        UnquantizedLinearMethod=Unquantized,
    )
    tree = ast.parse((ROOT / "vllm_ascend/ops/kimi_kda.py").read_text(encoding="utf-8"))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_BFG_OUTPUT_ALIGNMENT" for t in node.targets)
    ]
    names = {"_configure_output_padding", "_pad_bfg_weight", "_postprocess_bfg", "_maybe_fuse_f_proj"}
    methods = [
        method
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for method in node.body
        if isinstance(method, ast.FunctionDef) and method.name in names
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *constants, *methods], type_ignores=[]))
    exec(compile(module, "kimi_kda.py", "exec"), scope)

    def layer(heads=6, dim=128, hidden=64, dtype=torch.bfloat16):
        sizes = (heads, heads * dim, heads * dim)
        result = SimpleNamespace(
            weight=torch.nn.Parameter(torch.randn(sum(sizes), hidden, dtype=dtype), requires_grad=False),
            output_sizes=sizes,
            tp_size=1,
            quant_method=Unquantized(),
            head_dim=dim,
            _fused_bfg_output_sizes=sizes,
        )
        for name in names:
            setattr(result, name, MethodType(scope[name], result))
        return result

    return SimpleNamespace(layer=layer, config=config, envs=envs, Device=Device, scope=scope)


@pytest.mark.parametrize("heads", [1, 6, 12, 16])
@pytest.mark.parametrize("rows", [0, 1, 3, 48, 128])
def test_projection_and_postprocessing_preserve_valid_outputs(runtime, heads, rows):
    torch.manual_seed(1)
    layer = runtime.layer(heads=heads)
    original = layer.weight.detach().clone()
    x = torch.randn(rows, original.shape[1], dtype=original.dtype)
    reference = layer._postprocess_bfg(torch.nn.functional.linear(x, original))
    parameter = layer.weight
    parameter.loader_marker = object()
    marker = parameter.loader_marker
    layer._configure_output_padding(False)
    layer.quant_method.process_weights_after_loading(layer)
    assert layer.weight is parameter and parameter.loader_marker is marker
    logical_width = original.shape[0]
    assert layer.weight.shape[0] == ((logical_width + 15) // 16) * 16
    torch.testing.assert_close(layer.weight[:logical_width], original, rtol=0, atol=0)
    assert torch.count_nonzero(layer.weight[logical_width:]) == 0
    # The existing weight-processing hook must see the padded ND weight.
    torch.testing.assert_close(layer.quant_method.observed_weight, layer.weight)
    storage = layer.weight.data_ptr()
    layer._pad_bfg_weight()
    assert layer.weight.data_ptr() == storage
    output = torch.nn.functional.linear(x, layer.weight)
    if output.shape[-1] > logical_width:
        output[:, logical_width:] = 999  # Padding must never leak into B/F/G.
    actual = layer._postprocess_bfg(output)
    for got, expected in zip(actual, reference):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert got.dtype == expected.dtype
    assert actual[1].is_contiguous()


@pytest.mark.parametrize("reason", ["disabled", "a5", "a2", "pcp", "fp16", "quantized"])
def test_unsupported_paths_keep_original_hook(runtime, reason):
    layer = runtime.layer(dtype=torch.float16 if reason == "fp16" else torch.bfloat16)
    if reason == "disabled":
        runtime.envs.VLLM_ASCEND_ENABLE_KDA_BFG_PADDING = False
    if reason in ("a5", "a2"):
        runtime.config._device_type = getattr(runtime.Device, reason.upper())
    if reason == "quantized":
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda _: None)
    original = layer.quant_method.process_weights_after_loading
    layer._configure_output_padding(reason == "pcp")
    assert layer.quant_method.process_weights_after_loading == original
    assert layer.weight.shape[0] == 1542


def test_padding_uses_local_tp_width_and_rejects_bad_shape(runtime):
    layer = runtime.layer()
    layer.output_sizes = tuple(size * 16 for size in layer.output_sizes)
    layer.tp_size = 16
    layer._pad_bfg_weight()
    assert layer.weight.shape == (1552, 64)
    layer.weight.data = layer.weight.data[:1500]
    with pytest.raises(ValueError, match="Unexpected KDA BFG weight width"):
        layer._pad_bfg_weight()


def test_composed_f_is_preserved_when_padding(runtime):
    layer = runtime.layer(heads=2, dim=3, hidden=8)
    runtime.scope["_F_PROJ_SHARD_ID"] = 1
    layer.weight.output_dim = 0
    layer._f_a_loaded = layer._f_b_loaded = True
    layer.f_a_weight = torch.randn(3, 8, dtype=torch.bfloat16)
    layer.f_b_weight = torch.randn(6, 3, dtype=torch.bfloat16)
    layer._maybe_fuse_f_proj()
    expected = (layer.f_b_weight.float() @ layer.f_a_weight.float()).bfloat16()
    layer._pad_bfg_weight()
    torch.testing.assert_close(layer.weight[2:8], expected, rtol=0, atol=0)


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True), ("2", None)])
def test_environment_flag(monkeypatch, value, expected):
    import importlib.util

    spec = importlib.util.spec_from_file_location("standalone_ascend_envs", ROOT / "vllm_ascend/envs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = "VLLM_ASCEND_ENABLE_KDA_BFG_PADDING"
    monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)
    if expected is None:
        with pytest.raises(ValueError):
            getattr(module, name)
    else:
        assert getattr(module, name) is expected
