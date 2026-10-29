# SPDX-License-Identifier: Apache-2.0
"""Dispatch contracts runnable with unittest and no torch/NPU installation.

Load the production methods via AST, as in the device wrapper contract tests;
replace only their runtime dependencies. Numerical coverage lives in e2e.
"""

import ast
import os
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "vllm_ascend/quantization/methods/w4a8/w4a8.py"


def tensor(dtype):
    value = Mock(dtype=dtype, shape=(4, 256))
    value.to.side_effect = lambda dtype: tensor(dtype)
    value.unsqueeze.return_value = value
    return value


def load_dispatch(enabled=True, supported=True, available=True):
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    availability = next(
        n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_gmm_situ_quant_available"
    )
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef))
    cls.bases = []
    cls.decorator_list = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply_gmm1_act_quant"]
    ops = SimpleNamespace(
        grouped_matmul_situ_quant_a3_available=Mock(return_value=available),
        grouped_matmul_situ_quant_a3=Mock(return_value=("fused", "fused_scale")),
        dequant_situ_quant=Mock(return_value=("split", "split_scale")),
        grouped_matmul_swiglu_quant_v2=Mock(return_value=("swiglu", "swiglu_scale")),
    )
    profile = Mock()
    profile.supports.return_value = supported
    namespace = {
        "envs": SimpleNamespace(VLLM_ASCEND_ENABLE_GMM_SITU_QUANT=enabled),
        "get_current_hardware_profile": Mock(return_value=profile),
        "HardwareCapability": SimpleNamespace(GMM_SITU_QUANT_A8W4="a3_a8w4"),
        "enable_custom_op": Mock(),
        "logger": Mock(),
        "torch": SimpleNamespace(
            ops=SimpleNamespace(_C_ascend=ops),
            int8="int8",
            int32="int32",
            int64="int64",
            float32="float32",
            bfloat16="bfloat16",
        ),
        "torch_npu": SimpleNamespace(npu_grouped_matmul=Mock(return_value=[tensor("bfloat16")])),
        "MoEActivation": SimpleNamespace(SITU="situ"),
        "MoEMlpComputeInput": object,
        "dispose_tensor": Mock(),
    }
    constants = [
        n
        for n in module.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id.startswith("_GMM_SITU_QUANT_")
    ]
    exec(compile(ast.Module(body=[*constants, availability, cls], type_ignores=[]), str(SOURCE), "exec"), namespace)
    method = namespace[cls.name]()
    method.use_gmm_situ_quant = namespace["_gmm_situ_quant_available"]()
    method._quant_hidden_states = Mock(return_value=(tensor("int8"), tensor("float32")))
    method._get_mlp_weights = Mock(return_value=([tensor("int32")], [tensor("int64")], [], [tensor("int64")]))
    method._get_mlp_scale_bias = Mock(return_value=([tensor("float32")], None))
    method._maybe_convert_group_list = Mock(return_value=(tensor("int32"), 1))
    inputs = SimpleNamespace(
        activation="situ",
        hidden_states=object(),
        dynamic_scale=None,
        layer=object(),
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        swiglu_limit=0.0,
    )
    return method, inputs, ops, namespace


class TestA3GmmSituDispatch(unittest.TestCase):
    def test_capability_is_exclusive_to_a3(self):
        hardware = runpy.run_path(str(ROOT / "vllm_ascend/device/hardware.py"))
        device_type = hardware["AscendDeviceType"]
        source = ROOT / "vllm_ascend/device/hardware_profile.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        tree.body = [
            n for n in tree.body if not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("vllm_ascend."))
        ]
        namespace = {
            "AscendDeviceType": device_type,
            "get_device_config": lambda: SimpleNamespace(_device_type=device_type.A3),
        }
        exec(compile(tree, str(source), "exec"), namespace)
        capability = namespace["HardwareCapability"].GMM_SITU_QUANT_A8W4
        for device in device_type:
            self.assertEqual(namespace["get_hardware_profile"](device).supports(capability), device == device_type.A3)

    def test_enabled_maps_compensation_and_int64_groups(self):
        method, inputs, ops, ns = load_dispatch()
        self.assertEqual(method.apply_gmm1_act_quant(inputs), ("fused", "fused_scale"))
        kwargs = ops.grouped_matmul_situ_quant_a3.call_args.kwargs
        self.assertIs(kwargs["weight_assist_matrix"], method._get_mlp_scale_bias.return_value[0])
        self.assertIs(kwargs["weight_scale"], method._get_mlp_weights.return_value[1])
        self.assertEqual(kwargs["group_list"].dtype, "int64")
        self.assertEqual((kwargs["beta"], kwargs["linear_beta"]), (4.0, 25.0))
        ns["torch_npu"].npu_grouped_matmul.assert_not_called()
        ops.dequant_situ_quant.assert_not_called()
        ns["dispose_tensor"].assert_called_once_with(inputs.hidden_states)

    def test_stacked_and_expert_lists(self):
        for count in (1, 3):
            with self.subTest(count=count):
                method, inputs, ops, _ = load_dispatch()
                method._get_mlp_weights.return_value = (
                    [tensor("int32") for _ in range(count)],
                    [tensor("int64") for _ in range(count)],
                    [],
                    [tensor("int64")],
                )
                method._get_mlp_scale_bias.return_value = ([tensor("float32") for _ in range(count)], None)
                inputs.activation_situ_beta = inputs.activation_situ_linear_beta = None
                method.apply_gmm1_act_quant(inputs)
                kwargs = ops.grouped_matmul_situ_quant_a3.call_args.kwargs
                self.assertEqual(len(kwargs["weight"]), count)
                self.assertEqual((kwargs["beta"], kwargs["linear_beta"]), (1.0, 0.0))

    def test_disabled_and_non_a3_do_not_probe_external_package(self):
        for enabled, supported in ((False, True), (True, False)):
            with self.subTest(enabled=enabled, supported=supported):
                method, inputs, ops, ns = load_dispatch(enabled=enabled, supported=supported)
                self.assertEqual(method.apply_gmm1_act_quant(inputs), ("split", "split_scale"))
                ops.grouped_matmul_situ_quant_a3_available.assert_not_called()
                ns["enable_custom_op"].assert_not_called()
                ops.grouped_matmul_situ_quant_a3.assert_not_called()

    def test_unavailable_package_and_old_extension_fall_back(self):
        method, inputs, ops, ns = load_dispatch(available=False)
        self.assertEqual(method.apply_gmm1_act_quant(inputs), ("split", "split_scale"))
        ns["logger"].warning_once.assert_called_once()
        del ops.grouped_matmul_situ_quant_a3_available
        self.assertFalse(ns["_gmm_situ_quant_available"]())

    def test_missing_assist_or_unsupported_dtype_falls_back(self):
        for missing_assist in (True, False):
            with self.subTest(missing_assist=missing_assist):
                method, inputs, ops, ns = load_dispatch()
                if missing_assist:
                    method._get_mlp_scale_bias.return_value = (None, None)
                else:
                    method._get_mlp_weights.return_value[0][0].dtype = "int8"
                self.assertEqual(method.apply_gmm1_act_quant(inputs), ("split", "split_scale"))
                ns["torch_npu"].npu_grouped_matmul.assert_called_once()
                ops.grouped_matmul_situ_quant_a3.assert_not_called()

    def test_swiglu_is_unchanged(self):
        method, inputs, ops, _ = load_dispatch()
        inputs.activation = "silu"
        self.assertEqual(method.apply_gmm1_act_quant(inputs), ("swiglu", "swiglu_scale"))
        ops.grouped_matmul_situ_quant_a3.assert_not_called()

    def test_unsupported_projection_shapes_fall_back(self):
        for width in (0, 130, 12288):
            with self.subTest(width=width):
                method, inputs, ops, _ = load_dispatch()
                method._get_mlp_weights.return_value[1][0].shape = (4, width)
                self.assertEqual(method.apply_gmm1_act_quant(inputs), ("split", "split_scale"))
                ops.grouped_matmul_situ_quant_a3.assert_not_called()

    def test_execution_error_is_not_silently_retried(self):
        method, inputs, ops, ns = load_dispatch()
        ops.grouped_matmul_situ_quant_a3.side_effect = RuntimeError("device error")
        with self.assertRaisesRegex(RuntimeError, "device error"):
            method.apply_gmm1_act_quant(inputs)
        ns["torch_npu"].npu_grouped_matmul.assert_not_called()
        ns["dispose_tensor"].assert_not_called()

    def test_env_default_and_strict_binary_values(self):
        env = runpy.run_path(str(ROOT / "vllm_ascend/envs.py"))
        read = env["env_variables"]["VLLM_ASCEND_ENABLE_GMM_SITU_QUANT"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(read())
            for raw, expected in (("0", False), ("1", True)):
                os.environ["VLLM_ASCEND_ENABLE_GMM_SITU_QUANT"] = raw
                self.assertEqual(read(), expected)
            os.environ["VLLM_ASCEND_ENABLE_GMM_SITU_QUANT"] = "true"
            with self.assertRaises(ValueError):
                read()


if __name__ == "__main__":
    unittest.main()
