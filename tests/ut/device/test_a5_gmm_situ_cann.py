# SPDX-License-Identifier: Apache-2.0
"""Check the production adapter's CANN MX contract without initializing NPU."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def adaptor():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/device/device_op.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "A5DeviceAdaptor")
    names = {"npu_grouped_matmul_situ_quant", "_align_gmm_situ_weight_scale", "_restore_mxfp_semantic_dtype"}
    cls.bases = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    quant_type = type("QuantType", (), {"W4A8MXFP": object()})
    result = (object(), object())
    op = Mock(return_value=result)
    op.list = Mock(return_value=result)
    namespace = {
        "torch": SimpleNamespace(
            Tensor=torch.Tensor,
            dtype=torch.dtype,
            uint8=torch.uint8,
            float8_e8m0fnu=torch.float8_e8m0fnu,
            ops=SimpleNamespace(_C_ascend=SimpleNamespace(grouped_matmul_situ_quant_weight_nz=op)),
        ),
        "torch_npu": SimpleNamespace(get_npu_format=lambda tensor: 2, Format=SimpleNamespace(ND=2)),
        "QuantType": quant_type,
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["A5DeviceAdaptor"], op, quant_type.W4A8MXFP, result


@pytest.mark.parametrize("form", ["stacked", "list", "tuple"])
def test_cann_quant_mode_and_n_major_layout(adaptor, form):
    device, op, quant_type, result = adaptor
    x = torch.empty(4, 128)
    x_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
    groups = torch.tensor([1, 1, 2], dtype=torch.int64)
    if form == "stacked":
        weight_base = torch.empty(3, 128, 64, dtype=torch.uint8)
        scale_base = torch.empty(3, 128, 2, 2, dtype=torch.uint8)
        weight = weight_base.transpose(1, 2)
        scale = scale_base.transpose(-3, -2)
    else:
        weight = [torch.empty(128, 64, dtype=torch.uint8) for _ in range(3)]
        scale = [torch.empty(128, 2, 2, dtype=torch.uint8) for _ in range(3)]
        if form == "tuple":
            weight, scale = tuple(weight), tuple(scale)
    actual = device.npu_grouped_matmul_situ_quant(
        x=x,
        weight=weight,
        weight_scale=scale,
        x_scale=x_scale,
        group_list=groups,
        group_list_type=1,
        beta=4.0,
        linear_beta=25.0,
        mxfp_quant_dtype=quant_type,
    )
    assert actual == (*result, None)
    selected = op if form == "stacked" else op.list
    args = selected.call_args.kwargs
    assert args["quant_mode"] == 2
    assert args["dequant_mode"] == 1 and args["dequant_dtype"] == 0
    assert args["group_list"] is groups and args["group_list_type"] == 1
    assert args["beta"] == 4.0 and args["linear_beta"] == 25.0
    assert all(args[key] is None for key in ("bias", "smooth_scale", "weight_assist_matrix", "tuning_config"))
    assert args["x_scale"].dtype == torch.float8_e8m0fnu
    assert args["x_scale"].data_ptr() == x_scale.data_ptr()
    if form == "stacked":
        assert args["weight"].shape == (3, 128, 64)
        assert args["weight"].data_ptr() == weight_base.data_ptr()
        assert args["weight_scale"].shape == (3, 128, 2, 2)
        assert args["weight_scale"].dtype == torch.float8_e8m0fnu
        assert args["weight_scale"].data_ptr() == scale_base.data_ptr()
    else:
        assert all(t.dtype == torch.float8_e8m0fnu for t in args["weight_scale"])
        assert [t.data_ptr() for t in args["weight_scale"]] == [t.data_ptr() for t in scale]


def test_other_quantization_does_not_enter_cann_mx_path(adaptor):
    device, op, _, _ = adaptor
    with pytest.raises(RuntimeError, match="requires W4A8 MXFP"):
        device.npu_grouped_matmul_situ_quant(
            x=None,
            weight=None,
            weight_scale=None,
            x_scale=None,
            group_list=None,
            group_list_type=1,
            beta=4.0,
            linear_beta=25.0,
            mxfp_quant_dtype=None,
        )
    op.assert_not_called()
    op.list.assert_not_called()
