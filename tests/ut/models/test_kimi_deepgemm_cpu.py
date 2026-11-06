# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests; run with --confcutdir=tests/ut/models.

Load the adapter directly and the real quantization class via AST so importing
vLLM/torch_npu is unnecessary. These tests do not validate device kernels.
"""

import ast
import importlib.util
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load_file("deepgemm_cpu", "vllm_ascend/ops/deepgemm.py")
PreparedLinearInput = load_file(
    "prepared_deepgemm_cpu", "vllm_ascend/quantization/prepared_linear_input.py"
).PreparedLinearInput


class GraphMode(Enum):
    NONE = 0
    FULL = 1


@pytest.mark.parametrize("rows,groups", [(1, 1), (7, 3), (32, 112)])
@pytest.mark.parametrize("weight_layout", [False, True])
def test_scale_packing_preserves_all_bytes(rows, groups, weight_layout):
    values = (torch.arange(rows * groups * 2) % 256).to(torch.uint8).reshape(rows, groups, 2)
    scale = values.transpose(0, 1).contiguous().transpose(0, 1) if weight_layout else values
    packed = adapter.pack_mx_scale(scale)
    assert packed.shape == (rows, groups)
    assert packed.stride() == (1, rows)
    unsigned = packed.to(torch.int32) & 0xFFFF
    torch.testing.assert_close(unsigned & 0xFF, values[..., 0].int())
    torch.testing.assert_close(unsigned >> 8, values[..., 1].int())
    if weight_layout:
        assert packed.data_ptr() == scale.data_ptr()


@pytest.mark.parametrize("scale", [torch.ones(3, 4, 2), torch.ones(3, 8, dtype=torch.uint8)])
def test_rejects_non_mx32_scale(scale):
    with pytest.raises(ValueError, match="uint8 MX32"):
        adapter.pack_mx_scale(scale)


def test_scale_slice_with_odd_byte_offset():
    values = torch.arange(13, dtype=torch.uint8)[1:].reshape(2, 3, 2)
    packed = adapter.pack_mx_scale(values).int() & 0xFFFF
    torch.testing.assert_close(packed & 0xFF, values[..., 0].int())
    torch.testing.assert_close(packed >> 8, values[..., 1].int())


@pytest.mark.parametrize(
    "metadata,expected",
    [
        (None, False),
        ({}, False),
        ({"a": SimpleNamespace(num_prefills=1, num_decodes=0)}, True),
        ({"a": SimpleNamespace(num_prefills=0, num_decodes=1)}, False),
        ({"a": SimpleNamespace(num_prefills=1, num_decodes=1)}, False),
        ({"a": SimpleNamespace(num_prefills=1)}, False),
        ({"a": SimpleNamespace(num_prefills=True, num_decodes=0)}, False),
        ({"a": SimpleNamespace(num_prefills=1, num_decodes=0, spec_sequence_masks=object())}, False),
        ({"a": SimpleNamespace(num_prefills=1, num_decodes=0), "b": SimpleNamespace()}, False),
    ],
)
def test_prefill_metadata_is_explicit(metadata, expected):
    assert adapter.is_pure_prefill(metadata) is expected


@pytest.mark.parametrize(
    "cache,expected",
    [
        (SimpleNamespace(num_actual_tokens=16, num_decode_tokens=0), True),
        (SimpleNamespace(num_actual_tokens=16, num_decode_tokens=1), False),
        (SimpleNamespace(num_actual_tokens=0, num_decode_tokens=0), False),
        (SimpleNamespace(num_actual_tokens=True, num_decode_tokens=0), False),
        (SimpleNamespace(num_actual_tokens=16), False),
        (SimpleNamespace(num_actual_tokens=torch.tensor(16), num_decode_tokens=0), False),
        (SimpleNamespace(num_actual_tokens=16, num_decode_tokens=0, num_prefills=1), False),
        (SimpleNamespace(num_actual_tokens=16, num_decode_tokens=0, spec_sequence_masks=object()), False),
    ],
)
def test_hybrid_cache_metadata_requires_primary_prefill(cache, expected):
    primary = SimpleNamespace(num_prefills=2, num_decodes=0)
    assert adapter.is_pure_prefill({"attention": primary, "indexer_cache": cache}) is expected
    assert not adapter.is_pure_prefill({"indexer_cache": cache})
    primary.num_decodes = 1
    assert not adapter.is_pure_prefill({"attention": primary, "indexer_cache": cache})


def test_optional_dependency_errors_are_actionable(monkeypatch):
    monkeypatch.setattr(adapter, "import_module", Mock(side_effect=ImportError("missing")))
    with pytest.raises(RuntimeError, match="requires DeepGEMM-Ascend"):
        adapter.DeepGemmMXFP8.load()
    monkeypatch.setattr(adapter, "import_module", lambda _: SimpleNamespace(fp8_fp4_gemm_nt=Mock()))
    with pytest.raises(RuntimeError, match="not CUDA"):
        adapter.DeepGemmMXFP8.load()


@pytest.fixture
def scheme_env(monkeypatch):
    source = ROOT / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendW8A8MXFP8DynamicLinearMethod")
    cls.decorator_list = []
    cls.bases = []
    # Weight-switch descriptors are unrelated to the methods under test.
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)]
    context = SimpleNamespace(
        cudagraph_runtime_mode=GraphMode.NONE,
        attn_metadata={"layer": SimpleNamespace(num_prefills=1, num_decodes=0)},
    )
    config = SimpleNamespace(kimi_prefill_gemm_backend="deepgemm")
    native = Mock(side_effect=lambda *a, **kw: torch.full((a[0].shape[0], 32), 2.0))
    quantize = Mock(
        side_effect=lambda x, **kw: (x.to(torch.float8_e4m3fn), torch.full((x.shape[0], 2, 2), 127, dtype=torch.uint8))
    )
    scope = dict(
        torch=torch,
        F=F,
        PreparedLinearInput=PreparedLinearInput,
        CUDAGraphMode=GraphMode,
        get_forward_context=lambda: context,
        is_forward_context_available=lambda: True,
        is_pure_prefill=adapter.is_pure_prefill,
        DeepGemmMXFP8=adapter.DeepGemmMXFP8,
        RowParallelLinear=type("RowParallelLinear", (), {}),
        get_ascend_config=lambda: config,
        is_950=lambda: True,
        _should_trans_nz=lambda _: True,
        maybe_trans_nz=Mock(side_effect=lambda w, **kw: w),
        torch_npu=SimpleNamespace(npu_quant_matmul=native, npu_dynamic_mx_quant=quantize, float8_e8m0fnu=object()),
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(source), "exec"), scope
    )
    cls = scope[cls.name]
    scheme = cls.__new__(cls)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    return SimpleNamespace(scheme=scheme, scope=scope, context=context, config=config, native=native, quantize=quantize)


def make_layer():
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.arange(32 * 128).reshape(32, 128).remainder(8).to(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(torch.full((32, 4), 127, dtype=torch.uint8), requires_grad=False)
    layer._kimi_dense_gemm_candidate = True
    layer._single_group_gmm_nz = True
    return layer


def test_nd_reload_keeps_addresses_and_refreshes_views(scheme_env, monkeypatch):
    env = scheme_env
    backend = adapter.DeepGemmMXFP8(Mock())
    monkeypatch.setattr(adapter.DeepGemmMXFP8, "supports_weight", lambda *a: True)
    monkeypatch.setattr(adapter.DeepGemmMXFP8, "load", lambda: backend)
    layer = make_layer()
    env.scheme.process_weights_after_loading(layer)
    pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
    assert not layer._mxfp8_gmm_nz_layout
    env.scope["maybe_trans_nz"].assert_not_called()
    env.scheme.process_weights_after_loading(layer)  # Idempotent.
    env.scheme.restore_weights_for_rl_loading(layer)
    assert layer.weight.shape == (32, 128)
    layer.weight.data.fill_(2)
    layer.weight_scale.data.fill_(129)
    env.scheme.process_weights_after_loading(layer)
    assert pointers == (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
    assert layer._deepgemm_backend is backend
    torch.testing.assert_close(layer.weight.float(), torch.full((128, 32), 2.0))
    assert torch.all(adapter.pack_mx_scale(layer.weight_scale.transpose(0, 1)).int() & 0xFF == 129)


@pytest.mark.parametrize("enabled,candidate,managed", [(False, True, False), (True, False, False), (True, True, True)])
def test_native_path_never_imports_optional_dependency(scheme_env, monkeypatch, enabled, candidate, managed):
    scheme_env.config.kimi_prefill_gemm_backend = "deepgemm" if enabled else "native"
    loader = Mock(side_effect=AssertionError("unexpected optional import"))
    monkeypatch.setattr(adapter.DeepGemmMXFP8, "load", loader)
    layer = make_layer()
    layer._kimi_dense_gemm_candidate = candidate
    layer._fused_preprocess_managed = managed
    scheme_env.scheme.process_weights_after_loading(layer)
    assert layer._mxfp8_gmm_nz_layout is not managed
    loader.assert_not_called()


@pytest.mark.parametrize("kind", ["tensor", "tuple", "prepared"])
@pytest.mark.parametrize("entrypoint", ["apply", "apply_single_group_gmm"])
def test_projection_preserves_prepared_input_and_errors(scheme_env, kind, entrypoint):
    env = scheme_env
    x = torch.ones(4, 128, dtype=torch.bfloat16)
    scale = torch.full((4, 2, 2), 127, dtype=torch.uint8)
    if kind == "tuple":
        x = (x.to(torch.float8_e4m3fn), scale)
    elif kind == "prepared":
        x = PreparedLinearInput(x.to(torch.float8_e4m3fn), scale, torch.bfloat16)
    backend = SimpleNamespace(try_apply=Mock(return_value=torch.ones(4, 32)))
    layer = SimpleNamespace(_deepgemm_backend=backend, weight=None, weight_scale=None)
    project = getattr(env.scheme, entrypoint)
    assert torch.all(project(layer, x) == 1)
    assert env.quantize.call_count == (1 if kind == "tensor" else 0)
    env.native.assert_not_called()
    backend.try_apply.side_effect = RuntimeError("kernel failed")
    with pytest.raises(RuntimeError, match="kernel failed"):
        project(layer, x)
    env.native.assert_not_called()


@pytest.mark.parametrize("reason", ["decode", "mixed", "capture", "graph", "bias", "absent"])
def test_fallback_before_launch(scheme_env, monkeypatch, reason):
    env = scheme_env
    backend = SimpleNamespace(try_apply=Mock(side_effect=AssertionError("ineligible launch")))
    layer = SimpleNamespace(_deepgemm_backend=backend, weight=None, weight_scale=None)
    bias = None
    if reason in ("decode", "mixed"):
        env.context.attn_metadata["layer"].num_decodes = 1
        if reason == "decode":
            env.context.attn_metadata["layer"].num_prefills = 0
    elif reason == "capture":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    elif reason == "graph":
        env.context.cudagraph_runtime_mode = GraphMode.FULL
    elif reason == "bias":
        bias = torch.zeros(32)
    else:
        env.context.attn_metadata = None
    result = env.scheme.apply(layer, torch.ones(4, 128, dtype=torch.bfloat16), bias)
    assert torch.all(result == 2)
    backend.try_apply.assert_not_called()


def test_compile_short_circuits_before_capture_query(scheme_env, monkeypatch):
    def forbidden():
        raise AssertionError("capture query entered Dynamo")

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", forbidden)
    layer = SimpleNamespace(_deepgemm_backend=object())

    def forward(x):
        result = scheme_env.scheme._try_deepgemm(layer, x, x, x.dtype)
        return x + 1 if result is None else result

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(torch.ones(4, 128)), torch.full((4, 128), 2.0))
