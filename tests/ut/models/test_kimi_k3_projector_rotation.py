# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Projector rotation contracts without importing the full NPU model stack.

Run directly with Python; the metadata checks need only the standard library.
The optional tensor check executes the real projector class with small CPU
linear layers, rather than constructing the entire K3 model.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None


def _load_rotation_contract(use_int8_adaptor=True):
    root = Path(__file__).resolve().parents[3]
    model_path = root / "vllm_ascend/models/kimi_k3.py"
    model_tree = ast.parse(model_path.read_text(encoding="utf-8"))
    utils_tree = ast.parse((root / "vllm_ascend/utils.py").read_text(encoding="utf-8"))
    functions = [
        node for node in utils_tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_rotation_path"
    ]
    functions.extend(
        node for node in model_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_has_projector_rotation"
    )
    namespace = {
        "Path": Path,
        "VllmConfig": object,
        "uses_native_int8_sparse_adaptor": lambda profile: use_int8_adaptor,
        "get_current_hardware_profile": lambda: SimpleNamespace(),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(model_path), "exec"), namespace)
    model = next(
        node
        for node in model_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AscendKimiK3ForConditionalGeneration"
    )
    projector_call = next(
        node
        for node in ast.walk(model)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "AscendKimiK3MultiModalProjector"
    )
    activation = next(keyword.value for keyword in projector_call.keywords if keyword.arg == "enable_rotation")
    return model_tree, namespace, compile(ast.Expression(activation), str(model_path), "eval")


class TestProjectorRotationMetadata(unittest.TestCase):
    def test_a5_keeps_global_rotation_map_as_the_only_activation(self):
        _, namespace, activation = _load_rotation_contract(use_int8_adaptor=False)
        config = SimpleNamespace(
            quant_config=SimpleNamespace(quant_description={"mm_projector.rot_proj.weight": "FLOAT", "optional": {}}),
            model_config=SimpleNamespace(model="/checkpoint"),
        )
        self.assertFalse(eval(activation, namespace, {"vllm_config": config}))
        config.quant_config.quant_description["optional"] = {
            "quarot": {"rotation_map": {"global_rotation": "rotation.safetensors"}}
        }
        self.assertTrue(eval(activation, namespace, {"vllm_config": config}))

    def test_constructor_rotation_activation(self):
        _, namespace, activation = _load_rotation_contract()
        global_rotation = {"optional": {"quarot": {"rotation_map": {"global_rotation": "rotation.safetensors"}}}}
        cases = [
            (
                "embedded F32 weight without a global map",
                {"optional": {}, "mm_projector.rot_proj.weight": "FLOAT"},
                True,
            ),
            ("embedded weight without optional metadata", {"mm_projector.rot_proj.weight": "FLOAT"}, True),
            ("existing global rotation map", global_rotation, True),
            ("global map and embedded weight", {**global_rotation, "mm_projector.rot_proj.weight": "FLOAT"}, True),
            ("unrotated projector weights", {"mm_projector.linear_1.weight": "FLOAT"}, False),
            ("empty description", {}, False),
            ("None description", None, False),
            ("None optional metadata", {"optional": None}, False),
        ]
        for label, description, expected in cases:
            with self.subTest(label=label):
                config = SimpleNamespace(
                    quant_config=SimpleNamespace(quant_description=description),
                    model_config=SimpleNamespace(model="/checkpoint"),
                )
                self.assertIs(eval(activation, namespace, {"vllm_config": config}), expected)

        for quant_config in (None, SimpleNamespace()):
            with self.subTest(quant_config=quant_config):
                config = SimpleNamespace(quant_config=quant_config, model_config=SimpleNamespace(model="/checkpoint"))
                self.assertIs(eval(activation, namespace, {"vllm_config": config}), False)

    @unittest.skipIf(torch is None, "PyTorch is unavailable; run this tensor check in the runtime container")
    def test_existing_projector_constructs_loads_and_applies_rotation(self):
        model_tree, namespace, _ = _load_rotation_contract()

        class BaseProjector(torch.nn.Module):
            def __init__(self, config, **kwargs):
                super().__init__()

            def forward(self, states):
                return states + 1

        class CpuReplicatedLinear(torch.nn.Linear):
            def __init__(self, input_size, output_size, *, bias, quant_config, prefix):
                super().__init__(input_size, output_size, bias=bias)
                self.quant_config = quant_config
                self.prefix = prefix

            def forward(self, states):
                return super().forward(states), None

        namespace.update(
            torch=torch,
            KimiK25MultiModalProjector=BaseProjector,
            ReplicatedLinear=CpuReplicatedLinear,
        )
        projector_class = next(
            node
            for node in model_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AscendKimiK3MultiModalProjector"
        )
        exec(compile(ast.Module(body=[projector_class], type_ignores=[]), "kimi_k3.py", "exec"), namespace)
        projector_type = namespace[projector_class.name]
        config = SimpleNamespace(text_hidden_size=2)
        projector = projector_type(config, prefix="mm_projector", enable_rotation=True)
        self.assertEqual(projector.rot_proj.weight.shape, (2, 2))
        self.assertIsNone(projector.rot_proj.quant_config)
        self.assertEqual(projector.rot_proj.prefix, "mm_projector.rot_proj")
        rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        projector.load_state_dict({"rot_proj.weight": rotation}, strict=True)
        states = torch.tensor([[1.0, 2.0]])
        torch.testing.assert_close(projector(states), torch.tensor([[3.0, -2.0]]))
        unrotated = projector_type(config, prefix="mm_projector", enable_rotation=False)
        self.assertIsNone(unrotated.rot_proj)
        torch.testing.assert_close(unrotated(states), states + 1)


if __name__ == "__main__":
    unittest.main()
