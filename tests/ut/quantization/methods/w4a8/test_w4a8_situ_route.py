# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A2/A3 融合 GMM1+SiTU+量化入口的 CPU 路由测试。

用 AST 把 ``AscendW4A8DynamicFusedMoEMethod._fused_gmm1_situ_quant`` 抠出来，放进只带
``torch.ops`` 桩的 scope 里执行，断言它选中的是哪个 aclnn 入口、传进去的形态是否合规。
不校验设备侧数学，也不需要 NPU / torch_npu：

    pytest tests/ut/quantization/methods/w4a8/test_w4a8_situ_route.py \
        --confcutdir=tests/ut/quantization/methods/w4a8
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[5]
W4A8 = "vllm_ascend/quantization/methods/w4a8/w4a8.py"
CLASS = "AscendW4A8DynamicFusedMoEMethod"
METHOD = "_fused_gmm1_situ_quant"

ND_ENTRY = "grouped_matmul_situ_quant"
NZ_ENTRY = "grouped_matmul_situ_quant_weight_nz"


def _load_method(fake_torch):
    tree = ast.parse((ROOT / W4A8).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == CLASS)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == METHOD)
    method.decorator_list = []
    scope = {"torch": fake_torch}
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), W4A8, "exec"), scope)
    return scope[METHOD]


@pytest.fixture
def entry():
    def make(name):
        plain = Mock(name=name)
        plain.list = Mock(name=f"{name}.list")
        return plain

    nd, nz = make(ND_ENTRY), make(NZ_ENTRY)
    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(_C_ascend=SimpleNamespace(**{ND_ENTRY: nd, NZ_ENTRY: nz}))
    )
    method = _load_method(fake_torch)
    return SimpleNamespace(call=method, nd=nd, nz=nz)


def _invoke(method, weight, weight_scale, weight_assist_matrix):
    return method(
        None,
        x=torch.zeros(4, 32, dtype=torch.int8),
        weight=weight,
        weight_scale=weight_scale,
        weight_assist_matrix=weight_assist_matrix,
        x_scale=torch.ones(4),
        group_list=torch.tensor([4], dtype=torch.int64),
        group_list_type=0,
        beta=2.0,
        linear_beta=0.5,
    )


def test_stacked_nd_uses_plain_entry(entry):
    weight = torch.zeros(2, 32, 8, dtype=torch.int32)  # [E, K, N/8]
    scale = torch.zeros(2, 64)
    assist = torch.zeros(2, 64)

    _invoke(entry.call, weight, scale, assist)

    entry.nd.assert_called_once()
    entry.nd.list.assert_not_called()
    entry.nz.assert_not_called()
    kwargs = entry.nd.call_args.kwargs
    assert kwargs["weight"] is weight
    assert kwargs["weight_scale"] is scale
    assert kwargs["weight_assist_matrix"] is assist
    assert kwargs["bias"] is None
    assert kwargs["smooth_scale"] is None
    assert kwargs["dequant_mode"] == 0
    assert kwargs["dequant_dtype"] == 0
    assert kwargs["quant_mode"] == 0
    assert kwargs["beta"] == 2.0
    assert kwargs["linear_beta"] == 0.5


def test_stacked_nz_uses_plain_nz_entry(entry):
    weight = torch.zeros(2, 1, 4, 16, 8, dtype=torch.int32)  # [E, N/64, K/16, 16, 8]
    scale = torch.zeros(2, 64)
    assist = torch.zeros(2, 64)

    _invoke(entry.call, weight, scale, assist)

    entry.nz.assert_called_once()
    entry.nz.list.assert_not_called()
    entry.nd.assert_not_called()
    assert entry.nz.call_args.kwargs["weight"] is weight


def test_per_expert_nd_keeps_lists(entry):
    weight = [torch.zeros(32, 8, dtype=torch.int32), torch.zeros(32, 8, dtype=torch.int32)]
    scale = [torch.zeros(64), torch.zeros(64)]
    assist = [torch.zeros(64), torch.zeros(64)]

    _invoke(entry.call, weight, scale, assist)

    entry.nd.list.assert_called_once()
    entry.nd.assert_not_called()
    kwargs = entry.nd.list.call_args.kwargs
    assert kwargs["weight"] == weight
    assert kwargs["weight"][0] is weight[0]
    assert kwargs["weight"][0].dim() == 2  # 多专家形态原样透传，不补 E 维
    assert kwargs["weight_scale"] == scale
    assert kwargs["weight_assist_matrix"] == assist


def test_single_expert_nd_gets_expert_dim(entry):
    # len(list) == 1 时 aclnn 按单张量形态处理，三份输入都必须带 E 维。
    weight = [torch.zeros(32, 8, dtype=torch.int32)]
    scale = [torch.zeros(64)]
    assist = [torch.zeros(64)]

    _invoke(entry.call, weight, scale, assist)

    entry.nd.list.assert_called_once()
    kwargs = entry.nd.list.call_args.kwargs
    assert [w.dim() for w in kwargs["weight"]] == [3]
    assert [s.dim() for s in kwargs["weight_scale"]] == [2]
    assert [a.dim() for a in kwargs["weight_assist_matrix"]] == [2]
    assert kwargs["weight"][0].shape == (1, 32, 8)
    assert kwargs["weight"][0] is not weight[0]


def test_single_expert_nz_gets_expert_dim(entry):
    weight = [torch.zeros(1, 4, 16, 8, dtype=torch.int32)]
    scale = [torch.zeros(64)]
    assist = [torch.zeros(64)]

    _invoke(entry.call, weight, scale, assist)

    entry.nz.list.assert_called_once()
    entry.nd.list.assert_not_called()
    kwargs = entry.nz.list.call_args.kwargs
    assert kwargs["weight"][0].dim() == 5
    assert kwargs["weight"][0].shape == (1, 1, 4, 16, 8)
