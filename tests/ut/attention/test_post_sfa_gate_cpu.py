# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check local-TP fused gate integration without loading an NPU backend."""

import ast
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def setup():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/sfa_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selector = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_try_fused_post_sfa_gate"
    )
    fused = Mock(return_value=torch.empty(16 * 4 * 768, dtype=torch.bfloat16))
    ops = SimpleNamespace(mega_post_sfa_gate=fused)
    runtime = SimpleNamespace(Tensor=torch.Tensor, bfloat16=torch.bfloat16, ops=SimpleNamespace(_C_ascend=ops))
    scope = {"torch": runtime, "OProjRowParallelOp": SimpleNamespace, "Callable": Callable}
    exec(compile(ast.Module(body=[selector], type_ignores=[]), str(path), "exec"), scope)
    projected = torch.arange(4 * 128, dtype=torch.float32).view(4, 128).bfloat16()
    projection = SimpleNamespace(
        input_is_parallel=True,
        tp_size=16,
        input_size_per_partition=768,
        apply_from_send_buf=Mock(return_value=(projected, None)),
    )
    owner = SimpleNamespace(o_proj=SimpleNamespace(custom_op=projection))
    gate = torch.ones((16, 4, 768), dtype=torch.bfloat16)
    finish = Mock()
    finish.raw.return_value = (gate, 4, 16)
    return SimpleNamespace(
        run=scope[selector.name],
        fused=fused,
        ops=ops,
        owner=owner,
        projection=projection,
        projected=projected,
        gate=gate,
        finish=finish,
    )


@pytest.mark.parametrize("tokens", [3, 4])
def test_a3_local_tp_passes_raw_gate_and_graph_capacity(setup, tokens):
    attention = torch.ones((tokens, 16 * 768), dtype=torch.bfloat16)
    output = torch.empty((tokens, 128), dtype=torch.bfloat16)

    assert setup.run(setup.owner, attention, output, 4, setup.finish)
    setup.finish.assert_not_called()
    setup.finish.raw.assert_called_once_with()
    setup.fused.assert_called_once_with(attention, setup.gate, tokens, 16, 768, 4, 4)
    setup.projection.apply_from_send_buf.assert_called_once_with(setup.fused.return_value, 4)
    torch.testing.assert_close(output, setup.projected[:tokens])


def test_unregistered_operator_preserves_fallback(setup):
    del setup.ops.mega_post_sfa_gate
    assert not setup.run(setup.owner, None, None, 4, setup.finish)
    setup.finish.raw.assert_not_called()
    setup.projection.apply_from_send_buf.assert_not_called()
