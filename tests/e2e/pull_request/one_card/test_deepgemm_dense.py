# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional A5 integration tests; DeepGEMM-Ascend must be installed."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu
from vllm.config import CUDAGraphMode

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.deepgemm import DeepGemmMXFP8
from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8 as qmm
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

pytestmark = pytest.mark.skipif(not is_950(), reason="DeepGEMM dense requires Ascend 950")


@pytest.mark.parametrize("m", [1, 1792, 4096])
@pytest.mark.parametrize("n,k", [(4608, 7168), (2112, 7168), (3584, 7168), (7168, 3584)])
def test_dense_projection_reload_and_graph_fallback(monkeypatch, m, n, k):
    pytest.importorskip("deep_gemm")
    scheme = qmm.AscendW8A8MXFP8DynamicLinearMethod.__new__(qmm.AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0
    monkeypatch.setattr(qmm, "get_ascend_config", lambda: SimpleNamespace(kimi_prefill_gemm_backend="deepgemm"))
    # Real hybrid metadata includes an indexer cache without request counts.
    empty_ids = torch.empty(0, dtype=torch.int64)
    empty_rope = torch.empty(0)
    indexer_metadata = AscendSFAIndexerMetadata(
        num_actual_tokens=m,
        slot_mapping=empty_ids,
        seq_lens=empty_ids,
        cum_query_lens=empty_ids,
        block_table=empty_ids,
        sin=empty_rope,
        cos=empty_rope,
        num_decode_tokens=0,
    )
    context = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"layer": SimpleNamespace(num_prefills=1, num_decodes=0), "indexer_cache": indexer_metadata},
    )
    monkeypatch.setattr(qmm, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(qmm, "get_forward_context", lambda: context)
    layer = torch.nn.Module()
    layer._kimi_dense_gemm_candidate = True
    layer._single_group_gmm_nz = True
    torch.manual_seed(0)
    weight, scales = torch_npu.npu_dynamic_mx_quant(
        torch.randn(n, k, dtype=torch.bfloat16, device="npu"),
        dst_type=torch.float8_e4m3fn,
        scale_alg=0,
    )
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales.reshape(n, k // 32), requires_grad=False)
    scheme.process_weights_after_loading(layer)
    pointers = layer.weight.data_ptr(), layer.weight_scale.data_ptr()
    assert torch_npu.get_npu_format(layer.weight) == 2
    backend = layer._deepgemm_backend
    assert isinstance(backend, DeepGemmMXFP8)
    launches = []
    kernel = backend.kernel

    def tracked_kernel(*args, **kwargs):
        launches.append(1)
        return kernel(*args, **kwargs)

    backend.kernel = tracked_kernel
    x = torch.randn(m, k, dtype=torch.bfloat16, device="npu")
    qx, sx = scheme._quantize_input(layer, x)
    for iteration in range(2):
        for value in (x, (qx, sx), PreparedLinearInput(qx, sx, torch.bfloat16)):
            before = len(launches)
            result = scheme.apply(layer, value)
            assert len(launches) == before + 1
            layer._deepgemm_backend = None
            reference = scheme.apply(layer, value)
            layer._deepgemm_backend = backend
            error = ((result.float() - reference.float()).square().mean() / reference.float().square().mean()).sqrt()
            assert error.item() < 0.01
        if iteration == 0:
            scheme.restore_weights_for_rl_loading(layer)
            layer.weight.data.copy_((-weight.float()).to(weight.dtype))
            scheme.process_weights_after_loading(layer)
            assert pointers == (layer.weight.data_ptr(), layer.weight_scale.data_ptr())

    # MRV2 can capture with mode NONE. The actual capture query must suppress
    # the Python JIT backend, and the ND native path must be capture-compatible.
    before = len(launches)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = scheme.apply(layer, PreparedLinearInput(qx, sx, torch.bfloat16))
    graph.replay()
    torch.npu.synchronize()
    assert len(launches) == before
    torch.testing.assert_close(captured, reference, rtol=0, atol=0)
