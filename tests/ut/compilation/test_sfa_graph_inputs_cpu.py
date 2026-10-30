# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the production SFA replay-input protocol; no NPU import.

Run directly with Python when the full vLLM/torch environment is unavailable.
The NumPy tensor double models real storage, views, offsets and copy semantics.
It does not model ACL graph scheduling or the native sparse attention kernels.
"""

import ast
import copy
import importlib.util
import sys
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("sfa_graph_cpu", ROOT / "vllm_ascend/compilation/sfa_graph.py")
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


class Tensor:
    operations = []

    def __init__(self, data, *, dtype="torch.int32", device="npu:0"):
        self.array = np.asarray(data, dtype=np.int32)
        self.dtype, self.device = dtype, device

    @property
    def shape(self):
        return self.array.shape

    def stride(self):
        return tuple(n // self.element_size() for n in self.array.strides)

    def data_ptr(self):
        return self.array.ctypes.data

    def untyped_storage(self):
        root = self.array
        while isinstance(root.base, np.ndarray):
            root = root.base
        return SimpleNamespace(data_ptr=lambda: root.ctypes.data)

    def storage_offset(self):
        return (self.data_ptr() - self.untyped_storage().data_ptr()) // self.element_size()

    def element_size(self):
        return self.array.itemsize

    def numel(self):
        return self.array.size

    def clone(self):
        self.operations.append("clone")
        return Tensor(self.array.copy(), dtype=self.dtype, device=self.device)

    def copy_(self, src, non_blocking=False):
        self.operations.append("copy")
        self.array[...] = src.array
        return self

    def __getitem__(self, key):
        return Tensor(self.array[key], dtype=self.dtype, device=self.device)


class SFA(SimpleNamespace):
    pass


class Indexer(SimpleNamespace):
    pass


def metadata(batch=3, tokens=12, value=10, shared_layers=1):
    starts = Tensor(np.arange(batch + 1) * (tokens // batch))
    lengths = Tensor(np.arange(batch) + value)
    slots = Tensor(np.arange(tokens) + value)
    block_table = Tensor(np.arange(batch * 4).reshape(batch, 4) + value)
    common = dict(
        slot_mapping=slots,
        seq_lens=lengths,
        cum_query_lens=starts[1:],
        block_table=block_table,
        sin=Tensor(np.full((tokens, 4), value)),
        cos=Tensor(np.full((tokens, 4), value + 1)),
        block_size=128,
        query_start_loc=starts,
        num_actual_tokens=tokens,
    )
    sfa = SFA(
        **common,
        num_input_tokens=tokens,
        num_prefills=0,
        pcp_has_global_prefill=False,
        positions=Tensor(np.arange(tokens)),
        dsa_cp_context=None,
        dcp_context=SimpleNamespace(slot_mapping=slots, block_table=block_table, seq_lens=Tensor(np.arange(batch) + 2)),
    )
    indexer = Indexer(
        **common,
        actual_seq_lengths_query=starts[1:],
        actual_seq_lengths_key=Tensor(np.arange(batch) + 2),
        local_visible_lengths=None,
        qli_dcp_args=dict(global_seq_lens=lengths, cp_world=8, cp_rank=0, cp_interleave=128),
        qli_metadata_group_id=99,
        qli_metadata=None,
        topk_selector=None,
    )
    return {**{f"sfa{i}": sfa for i in range(shared_layers)}, **{f"indexer{i}": indexer for i in range(shared_layers)}}


def capture(current):
    inputs = module.SFAReplayInputs(current, SFA, Indexer)
    inputs.finish_capture()
    return inputs


@dataclass(frozen=True)
class Descriptor:
    num_tokens: int
    num_reqs: int
    cg_mode: str = "FULL"
    num_active_loras: int = 0


class ReplayInputsTest(unittest.TestCase):
    def setUp(self):
        Tensor.operations.clear()

    def assert_atomic_rejection(self, original, current, match):
        bindings = capture(original)
        before = original["sfa0"].seq_lens.array.copy()
        with self.assertRaisesRegex(RuntimeError, match):
            bindings.refresh(current)
        np.testing.assert_array_equal(before, original["sfa0"].seq_lens.array)
        self.assertEqual(Tensor.operations, [])

    def test_stable_storage_changed_contents_needs_no_copy(self):
        old = metadata()
        bindings = capture(old)
        old["sfa0"].seq_lens.array[:] = [7, 3, 4]
        old["sfa0"].block_table.array[:] = np.arange(12).reshape(3, 4)[::-1]
        bindings.refresh(old)
        self.assertEqual(Tensor.operations, [])
        self.assertEqual(old["indexer0"].qli_dcp_args["global_seq_lens"].array.tolist(), [7, 3, 4])

    def test_recomputed_replacement_updates_both_consumers_before_replay(self):
        old, current = metadata(value=100), metadata(value=4)
        bindings = capture(old)
        current["sfa0"].block_table.array[:] = current["sfa0"].block_table.array[::-1].copy()
        current["indexer0"].actual_seq_lengths_key.array[:] = [1, 3, 2]
        # The previous no-op hook leaves the captured values stale.
        self.assertFalse(np.array_equal(old["sfa0"].seq_lens.array, current["sfa0"].seq_lens.array))
        pointers = [entry.tensor.data_ptr() for entry in bindings._inputs if entry.tensor is not None]
        bindings.refresh(current)
        for entry in bindings._inputs:
            if entry.tensor is not None:
                np.testing.assert_array_equal(entry.tensor.array, module._get(current[entry.layer], entry.path).array)
        self.assertEqual(pointers, [e.tensor.data_ptr() for e in bindings._inputs if e.tensor is not None])
        # A captured producer reads refreshed external inputs, not an eagerly
        # produced qli_metadata tensor from the current Python object.
        expected_plan = current["indexer0"].actual_seq_lengths_key.array + current["sfa0"].seq_lens.array
        produced_plan = old["indexer0"].actual_seq_lengths_key.array + old["sfa0"].seq_lens.array
        np.testing.assert_array_equal(produced_plan, expected_plan)

    def test_partial_alias_views_and_shared_layers_are_deduplicated(self):
        old, current = metadata(shared_layers=64), metadata(value=2, shared_layers=64)
        bindings = capture(old)
        self.assertEqual(len(bindings._groups), 2)
        self.assertEqual(len(bindings._inputs), len(module._SFA_TENSORS) + len(module._INDEXER_TENSORS))
        current["sfa0"].query_start_loc.array[:] = [0, 1, 4, 8]
        bindings.refresh(current)
        np.testing.assert_array_equal(old["sfa0"].cum_query_lens.array, [1, 4, 8])
        self.assertEqual(Tensor.operations.count("copy"), len(bindings._plan(current)))

    def test_swapping_source_buffers_stages_every_source_before_writes(self):
        old = metadata()
        bindings = capture(old)
        current = {name: copy.copy(value) for name, value in old.items()}
        before_sin, before_cos = old["sfa0"].sin.array.copy(), old["sfa0"].cos.array.copy()
        for value in current.values():
            value.sin, value.cos = value.cos, value.sin
        bindings.refresh(current)
        np.testing.assert_array_equal(old["sfa0"].sin.array, before_cos)
        np.testing.assert_array_equal(old["sfa0"].cos.array, before_sin)
        first_copy = Tensor.operations.index("copy")
        self.assertNotIn("clone", Tensor.operations[first_copy:])

    def test_incompatible_tensor_contracts_fail_atomically(self):
        for kind in ("shape", "stride", "dtype", "device", "optional"):
            with self.subTest(kind=kind):
                old, current = metadata(), metadata(value=1)
                if kind == "shape":
                    current["indexer0"].cos = Tensor(np.zeros((12, 5)))
                elif kind == "stride":
                    current["indexer0"].cos = Tensor(np.zeros((12, 8)))[:, ::2]
                elif kind == "optional":
                    current["indexer0"].local_visible_lengths = Tensor([1])
                else:
                    setattr(current["indexer0"].cos, kind, "torch.int64" if kind == "dtype" else "npu:1")
                self.assert_atomic_rejection(old, current, "changed")

    def test_broken_alias_relationship_rejected(self):
        old, current = metadata(), metadata(value=1)
        current["indexer0"].qli_dcp_args["global_seq_lens"] = Tensor([1, 2, 3])
        self.assert_atomic_rejection(old, current, "alias relationships")

    def test_static_cp_geometry_and_layer_set_rejected(self):
        for kind in ("cp_rank", "cp_world", "cp_interleave", "layer", "sharing", "dsa", "selector"):
            with self.subTest(kind=kind):
                old, current = metadata(shared_layers=2), metadata(value=1, shared_layers=2)
                if kind.startswith("cp_"):
                    current["indexer0"].qli_dcp_args[kind] += 1
                elif kind == "layer":
                    del current["sfa1"]
                elif kind == "sharing":
                    current["sfa1"] = copy.copy(current["sfa0"])
                elif kind == "dsa":
                    current["sfa0"].dsa_cp_context = object()
                else:
                    current["indexer0"].topk_selector = object()
                self.assert_atomic_rejection(old, current, "SFA graph")

    def test_actual_counts_can_shrink_with_same_padded_descriptor(self):
        old, current = metadata(), metadata(value=1)
        current["sfa0"].num_actual_tokens = 8
        current["indexer0"].num_actual_tokens = 8
        capture(old).refresh(current)

    def test_capture_time_rebinding_and_wrong_dtype_rejected(self):
        old = metadata()
        bindings = module.SFAReplayInputs(old, SFA, Indexer)
        old["indexer0"].actual_seq_lengths_key = Tensor([2, 3, 4])
        with self.assertRaisesRegex(RuntimeError, "rebound inside capture"):
            bindings.finish_capture()
        old = metadata()
        old["indexer0"].actual_seq_lengths_key.dtype = "torch.int64"
        with self.assertRaisesRegex(RuntimeError, "must already be int32"):
            capture(old)

    def test_graph_outputs_are_not_refreshed_or_retained_through_metadata(self):
        old, current = metadata(), metadata(value=1)
        output = old["indexer0"].qli_metadata = Tensor([777])
        bindings = capture(old)
        current["indexer0"].qli_metadata = Tensor([999])
        bindings.refresh(current)
        self.assertIsNone(bindings._capture_metadata)
        self.assertEqual(output.array.tolist(), [777])

    def test_return_to_cached_descriptor_and_same_tokens_different_requests(self):
        keys = [Descriptor(120, 30), Descriptor(124, 31), Descriptor(120, 24)]
        captured = {key: metadata(key.num_reqs, key.num_tokens) for key in keys}
        registry = {key: capture(value) for key, value in captured.items()}
        for key, value in [(keys[0], 3), (keys[1], 8), (keys[2], 5), (keys[0], 1)]:
            current = metadata(key.num_reqs, key.num_tokens, value=value)
            registry[key].refresh(current)
            self.assertEqual(captured[key]["sfa0"].seq_lens.array[0], value)
        self.assertEqual(captured[keys[2]]["sfa0"].seq_lens.array[0], 5)


def load_production_methods(path, class_name, method_names, namespace):
    """Execute actual runner methods without importing NPU-only dependencies."""
    source = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in method_names]
    if class_name == "AscendSFAImpl":
        cls.bases = []
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace[class_name]


class RunnerIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        events = self.events
        fake_torch = SimpleNamespace(
            npu=SimpleNamespace(current_stream=lambda: "main", stream=lambda s: nullcontext()),
            full=lambda *a: None,
        )
        hook = load_production_methods(
            "vllm_ascend/attention/sfa_v1.py", "AscendSFAImpl", {"update_graph_params"}, {"torch": fake_torch}
        )
        fake_module = ModuleType("vllm_ascend.attention.sfa_v1")
        fake_module.AscendSFAImpl = hook
        self.modules = patch.dict(sys.modules, {fake_module.__name__: fake_module})
        self.modules.start()
        self.addCleanup(self.modules.stop)

        class Base:
            def run_fullgraph(self, desc):
                return self.test_replay(desc)

            def _capture_stream(self, desc):
                events.append(("capture_stream", desc))
                return "main"

            def capture(self, model, state, *args, **kwargs):
                for desc in self.test_descs:
                    state.attn_metadata = metadata(desc.num_reqs, desc.num_tokens)
                    self._capture_stream(desc)
                if getattr(self, "fail_capture", False):
                    raise ValueError("capture failed")

        namespace = dict(
            ModelCudaGraphManager=Base,
            torch=fake_torch,
            SimpleNamespace=SimpleNamespace,
            set_current_vllm_config=lambda c: nullcontext(),
            _get_graph_update_backend=lambda g: "sfa",
            use_updatable_graph=lambda b: False,
            supports_sfa_graph_input_updates=lambda *a, **k: True,
            get_ascend_config=lambda: None,
            enable_dsa_cp=lambda: False,
            set_forward_context=lambda *a, **k: nullcontext(),
            get_forward_context=lambda: None,
            update_full_graph_params=lambda *a: events.append("legacy_params"),
            logger=SimpleNamespace(info_once=lambda *a: None),
            communicator_switch=nullcontext,
            ModelWithContext=lambda m, **kw: m,
            SFAReplayInputs=SimpleNamespace(capture=lambda m: module.SFAReplayInputs(m, SFA, Indexer)),
        )
        manager_type = load_production_methods(
            "vllm_ascend/worker/v2/aclgraph_utils.py",
            "ModelAclGraphManager",
            {"_capture_stream", "_refresh_sfa_graph_inputs", "run_fullgraph", "capture", "_graph_relay"},
            namespace,
        )
        self.manager = manager_type()
        self.manager.vllm_config = None
        self.manager.update_stream = SimpleNamespace(wait_stream=lambda s: None)
        self.manager._sfa_graph_updates_enabled = True
        self.manager._sfa_graph_inputs = {}
        self.state = SimpleNamespace(
            attn_metadata=None,
            device_metadata=SimpleNamespace(
                finish=lambda: events.append("finish_capture"), finish_replay=lambda: events.append("finish_replay")
            ),
        )
        self.manager.model_runner = SimpleNamespace(
            model_state=self.state, attn_groups=[], dp_size=1, speculative_config=None
        )

    def test_real_capture_and_hook_refresh_before_replay(self):
        descs = [Descriptor(120, 30), Descriptor(120, 24)]
        self.manager.test_descs = descs
        self.manager.capture(None, self.state, None, None, None, None, None)
        self.assertEqual(set(self.manager._sfa_graph_inputs), set(descs))
        self.assertIsNone(self.manager._sfa_capture_model_state)
        for desc in (*descs, descs[0]):
            self.state.attn_metadata = metadata(desc.num_reqs, desc.num_tokens, value=3)
            registry = self.manager._sfa_graph_inputs[desc]
            original_refresh = registry.refresh

            def refresh(current, fn=original_refresh):
                self.events.append("refresh")
                fn(current)

            registry.refresh = refresh

            def replay(*args, registry=registry):
                self.events.append("replay")
                entry = next(e for e in registry._inputs if e.path == "seq_lens")
                self.assertEqual(entry.tensor.array[0], 3)
                return "result"

            self.manager.test_replay = replay
            self.assertEqual(self.manager.run_fullgraph(desc), "result")
            self.assertEqual(self.events[-4:], ["refresh", "replay", "legacy_params", "finish_replay"])
            registry.refresh = original_refresh

    def test_failure_before_replay_still_retires_device_metadata(self):
        desc = Descriptor(12, 3)
        self.state.attn_metadata = metadata()
        self.manager._graph_relay = lambda *a: self.fail("must not replay missing or incompatible bindings")
        with self.assertRaisesRegex(RuntimeError, "no captured input"):
            self.manager.run_fullgraph(desc)
        self.assertEqual(self.events[-1], "finish_replay")
        self.manager._sfa_graph_inputs[desc] = capture(metadata())
        self.state.attn_metadata = metadata(batch=4)
        with self.assertRaisesRegex(RuntimeError, "changed shape"):
            self.manager.run_fullgraph(desc)
        self.assertEqual(self.events[-1], "finish_replay")

    def test_capture_failure_releases_bindings(self):
        self.manager.test_descs = [Descriptor(12, 3)]
        self.manager.fail_capture = True
        with self.assertRaisesRegex(ValueError, "capture failed"):
            self.manager.capture(None, self.state, None, None, None, None, None)
        self.assertEqual(self.manager._sfa_graph_inputs, {})
        self.assertIsNone(self.manager._sfa_capture_model_state)
        self.assertEqual(self.events[-1], "finish_capture")

    def test_unsupported_path_retains_legacy_replay(self):
        self.manager._sfa_graph_updates_enabled = False
        self.manager._graph_relay = lambda *a: self.events.append("legacy_replay")
        self.manager.run_fullgraph(Descriptor(12, 3))
        self.assertEqual(self.events, ["legacy_replay", "finish_replay"])

    def test_scope_gate_is_narrow(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(architecture="KimiK31ForConditionalGeneration"),
            compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY")),
            attention_config=SimpleNamespace(indexer_kv_dtype="fp8"),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=8, prefill_context_parallel_size=1, enable_dbo=False
            ),
        )
        ascend = SimpleNamespace(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_sparse_sfa_c8=True,
            enable_sparse_sfa_turboquant=False,
        )
        supported = lambda: module.supports_sfa_graph_input_updates(config, self.state, ascend, dsa_cp=False)
        self.assertTrue(supported())
        for obj, field, value in (
            (config.model_config, "architecture", "Other"),
            (config.attention_config, "indexer_kv_dtype", "int8"),
            (config.compilation_config.cudagraph_mode, "name", "FULL"),
            (config.parallel_config, "decode_context_parallel_size", 1),
            (config.parallel_config, "prefill_context_parallel_size", 2),
            (config.parallel_config, "enable_dbo", True),
            (ascend, "enable_sparse_sfa_c8", False),
            (ascend, "enable_sparse_sfa_turboquant", True),
            (ascend.sparse_kv_offload_config, "enabled", True),
            (self.state, "device_metadata", None),
        ):
            with self.subTest(field=field):
                original = getattr(obj, field)
                setattr(obj, field, value)
                self.assertFalse(supported())
                setattr(obj, field, original)
        self.assertFalse(module.supports_sfa_graph_input_updates(config, self.state, ascend, dsa_cp=True))


if __name__ == "__main__":
    unittest.main()
