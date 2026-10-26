# SPDX-License-Identifier: Apache-2.0
"""Exercise production stream ordering without importing torch_npu or vLLM.

The methods are loaded from their AST; only tensor operations and device calls
are mocked. Kernel accuracy and actual Cube/Vector overlap require Ascend NPU.
"""

import ast
import unittest
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call


class TestSituSharedOverlap(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[3]
        self.activation = Enum("MoEActivation", "SITU SILU SWIGLUOAI")
        self.quant_type = Enum("QuantType", "NONE W8A8 W4A8 W8A8MXFP W4A8MXFP W4A4MXFP")
        self.order = Mock()
        self.events = []
        self.stream = Mock()

        def record_event():
            event = object()
            self.events.append(event)
            return event

        self.stream.record_event.side_effect = record_event
        self.order.attach_mock(self.stream.record_event, "record_event")
        self.order.attach_mock(self.stream.wait_event, "wait_event")
        self.namespace = {
            "torch": SimpleNamespace(
                float32="fp32",
                float16="fp16",
                bfloat16="bf16",
                int8="int8",
                float8_e4m3fn="fp8",
                uint8="uint8",
                npu=SimpleNamespace(current_stream=lambda: self.stream),
            ),
            "MoEActivation": self.activation,
            "QuantType": self.quant_type,
            "dataclass": dataclass,
            "_EXTRA_CTX": SimpleNamespace(moe_comm_method=object()),
        }
        comm_source = self.root / "vllm_ascend/ops/fused_moe/moe_comm_method.py"
        comm_tree = ast.parse(comm_source.read_text(encoding="utf-8"))
        comm_names = {"MoECommMethod", "MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"}
        nodes = [n for n in comm_tree.body if isinstance(n, ast.ClassDef) and n.name == "FusedExpertsResult"]
        for cls in comm_tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name not in comm_names:
                continue
            # Keep each backend's real scheduling flag and the base method,
            # without importing or initializing its communication machinery.
            cls.body = [
                n
                for n in cls.body
                if (
                    isinstance(n, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "shared_activation_overlaps_routed_gmm1" for t in n.targets
                    )
                )
                or isinstance(n, ast.FunctionDef)
                and n.name == "fused_experts"
            ] or [ast.Pass()]
            if cls.name == "MoECommMethod":
                cls.bases = []
            nodes.append(cls)
        self.load_ast(comm_source, nodes)
        mlp_source = self.root / "vllm_ascend/ops/fused_moe/moe_mlp.py"
        mlp_tree = ast.parse(mlp_source.read_text(encoding="utf-8"))
        self.load_ast(
            mlp_source,
            [n for n in mlp_tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_moe_mlp"],
        )

    def load_ast(self, source, nodes):
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        ast.fix_missing_locations(module)
        exec(compile(module, str(source), "exec"), self.namespace)

    def run_routed(self, backend, activation=None, quant_type=None, fused=True, legacy=False):
        self.order.reset_mock()
        self.events.clear()
        activation = self.activation.SITU if activation is None else activation
        quant_type = self.quant_type.W4A8MXFP if quant_type is None else quant_type
        fused_input = SimpleNamespace(
            hidden_states=SimpleNamespace(dtype="bf16"),
            activation=activation,
            quant=SimpleNamespace(quant_type=quant_type, is_quant=quant_type != self.quant_type.NONE),
            lora_context=None,
        )
        dispatch_output = SimpleNamespace(combine_metadata=object(), group_list_type=1, group_list=object())
        dispatcher = SimpleNamespace(
            token_dispatch=Mock(return_value=dispatch_output), token_combine=Mock(return_value="routed_output")
        )
        self.order.attach_mock(dispatcher.token_dispatch, "dispatch")
        self.order.attach_mock(dispatcher.token_combine, "combine")
        self.namespace["build_token_dispatch_input"] = Mock(return_value="dispatch_input")
        self.namespace["build_mlp_compute_input"] = Mock(return_value=fused_input)
        quant = SimpleNamespace(
            supports_fused_activation=Mock(return_value=fused),
            apply_gmm1_act_quant=Mock(return_value=("quantized_activation", "scale")),
            apply_gmm1=Mock(return_value="gate_up"),
            apply_act_quant=Mock(return_value=("quantized_activation", "scale")),
            apply_gmm2=Mock(return_value="mlp_output"),
        )
        self.namespace["_unified_apply_activation"] = Mock(return_value="activation_output")
        for name in ("apply_gmm1_act_quant", "apply_gmm1", "apply_act_quant", "apply_gmm2"):
            self.order.attach_mock(getattr(quant, name), name)
        self.order.attach_mock(self.namespace["_unified_apply_activation"], "activation")
        executor = self.namespace[backend]()
        executor.token_dispatcher = dispatcher
        executor.moe_config = object()
        executor._apply_mlp = Mock(side_effect=lambda mlp: self.namespace["apply_moe_mlp"](mlp, quant))
        result = executor.fused_experts(fused_input, None if legacy else quant)
        self.assertEqual(result.routed_out, "routed_output")
        self.assertIs(result.expert_tokens, dispatch_output.group_list)
        self.assertEqual(result.group_list_type, dispatch_output.group_list_type)
        dispatcher.token_combine.assert_called_once_with(
            hidden_states="mlp_output", combine_metadata=dispatch_output.combine_metadata
        )
        quant.apply_gmm2.assert_called_once_with(fused_input, "quantized_activation", "scale")
        if legacy:
            executor._apply_mlp.assert_called_once_with(fused_input)
        else:
            executor._apply_mlp.assert_not_called()
        return result

    def assert_routed_schedule(self, result, early, fused=True):
        expected = ["record_event", "dispatch"]
        if early:
            expected.append("record_event")
        expected.extend(["apply_gmm1_act_quant"] if fused else ["apply_gmm1", "activation", "apply_act_quant"])
        expected.extend(["record_event", "apply_gmm2", "record_event", "combine"])
        self.assertEqual([c[0] for c in self.order.mock_calls], expected)
        self.assertEqual(len(self.events), 4 if early else 3)
        self.assertIs(result.before_dispatch_evt, self.events[0])
        self.assertIs(result.before_gmm2_evt, self.events[-2])
        self.assertIs(result.before_combine_evt, self.events[-1])
        self.assertIs(result.shared_activation_overlap_start_evt, self.events[1] if early else result.before_gmm2_evt)

    def test_fused_situ_starts_shared_activation_after_gmm1_act_quant(self):
        for backend in ("MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"):
            with self.subTest(backend=backend):
                result = self.run_routed(backend)
                self.assert_routed_schedule(result, early=False)

    def test_nonfused_situ_waits_for_activation_quant_before_gmm2(self):
        for backend in ("MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"):
            with self.subTest(backend=backend):
                result = self.run_routed(backend, fused=False)
                self.assert_routed_schedule(result, early=False, fused=False)

    def test_other_activations_and_quantizations_preserve_backend_schedule(self):
        for backend in ("MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"):
            for activation in self.activation:
                for quant_type in self.quant_type:
                    if activation == self.activation.SITU and quant_type == self.quant_type.W4A8MXFP:
                        continue
                    with self.subTest(backend=backend, activation=activation, quant_type=quant_type):
                        result = self.run_routed(backend, activation=activation, quant_type=quant_type)
                        self.assert_routed_schedule(result, early=backend != "AllGatherCommImpl")

    def test_legacy_mlp_override_keeps_event_contract(self):
        for backend in ("MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"):
            for situ in (False, True):
                with self.subTest(backend=backend, situ=situ):
                    result = self.run_routed(
                        backend,
                        activation=self.activation.SITU if situ else self.activation.SILU,
                        quant_type=self.quant_type.W4A8MXFP if situ else self.quant_type.NONE,
                        legacy=True,
                    )
                    self.assert_routed_schedule(result, early=backend != "AllGatherCommImpl" and not situ)

    def test_shared_situ_quant_waits_for_gmm2_and_down_waits_for_combine(self):
        source = self.root / "vllm_ascend/ops/fused_moe/shared_experts.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSharedExperts")
        names = {"_run_a8_mxfp_mlp", "_wait_for_routed_stage", "_wait_for_milestone"}
        self.load_ast(source, [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names])
        shared_cls = type("SharedExecutor", (), {name: self.namespace[name] for name in names})
        shared = shared_cls()
        shared.multistream_overlap = True
        shared.situ_activation = SimpleNamespace(beta=1.0, linear_beta=None)
        shared.part2 = Mock(return_value="shared_output")
        situ_quant = Mock(return_value=("shared_quantized", "shared_scale"))
        self.namespace["SITU_MX_DST_TYPE_E4M3FN"] = 1
        self.namespace["torch"].ops = SimpleNamespace(_C_ascend=SimpleNamespace(situ_mx_quant=situ_quant))
        submitted = SimpleNamespace(hidden_states="shared_input", gate_up="shared_gate_up")
        self.order.attach_mock(situ_quant, "situ_mx_quant")
        self.order.attach_mock(shared.part2, "down")
        for backend in ("MC2CommImpl", "AlltoAllCommImpl", "AllGatherCommImpl"):
            with self.subTest(backend=backend):
                routed = self.run_routed(backend)
                self.assertIs(routed.shared_activation_overlap_start_evt, routed.before_gmm2_evt)
                milestones = SimpleNamespace(
                    has_fine_grained_stage_events=True,
                    shared_activation_overlap_start=routed.shared_activation_overlap_start_evt,
                    routed_combine_start=routed.before_combine_evt,
                )
                self.order.reset_mock()
                self.assertEqual(shared._run_a8_mxfp_mlp(submitted, milestones), "shared_output")
                self.assertEqual(
                    self.order.mock_calls,
                    [
                        call.wait_event(routed.before_gmm2_evt),
                        call.situ_mx_quant(
                            x="shared_gate_up", beta=1.0, linear_beta=0.0, activate_left=True, dst_type=1
                        ),
                        call.wait_event(routed.before_combine_evt),
                        call.down("shared_input", ("shared_quantized", "shared_scale")),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
