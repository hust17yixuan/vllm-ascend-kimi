"""FIA must never see DSpark rejected/lookahead cache slots, including DCP."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as module
from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def drafter(monkeypatch, lengths, upper, *, device=AscendDeviceType.A3, flash=False):
    monkeypatch.setattr(module, "get_ascend_device_type", lambda: device, raising=False)
    spec = object.__new__(AscendDSparkSpeculator)
    spec.attn_architecture = "MLA"
    spec._draft_mla_uses_device_lengths = flash
    spec.use_dcp = True
    spec.max_model_len = 262144
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor(lengths, dtype=torch.int32))
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor(upper, dtype=torch.int32))
    spec.dcp_manager = object.__new__(DCPManager)
    return spec


@pytest.mark.parametrize("width", [1, 3, 7])
@pytest.mark.parametrize("valid,upper", [(73, 73), (22666, 22673), (131081, 131088)])
def test_a3_fia_dcp_uses_prepared_valid_lengths(monkeypatch, width, valid, upper):
    spec = drafter(monkeypatch, [valid, 99999, 99999, 99999], [upper, 99999, 99999, 99999])
    original = spec.input_buffers.seq_lens.clone()
    cpu, prefilling = spec._prepare_draft_dcp_metadata_inputs(1, 4, width)
    assert cpu.tolist() == [valid, 0, 0, 0], "FIA is reading beyond the prepared draft KV prefix"
    assert cpu.device.type == "cpu" and cpu.dtype == torch.int32
    assert not prefilling.any()
    assert torch.equal(original, spec.input_buffers.seq_lens)


def test_a3_dcp_exact_lengths_follow_rejection_and_batch_shrink(monkeypatch):
    spec = drafter(monkeypatch, [22666, 19051, 99999, 99999], [22673, 19058, 99999, 99999])
    first, _ = spec._prepare_draft_dcp_metadata_inputs(2, 4, 7)
    spec.input_buffers.seq_lens[:2].copy_(torch.tensor([22667, 19059]))
    second, _ = spec._prepare_draft_dcp_metadata_inputs(1, 4, 7)
    assert first.tolist() == [22666, 19051, 0, 0]
    assert second.tolist() == [22667, 0, 0, 0]


def test_a3_dcp_empty_padded_batch_is_zero(monkeypatch):
    spec = drafter(monkeypatch, [99999] * 4, [99999] * 4)
    cpu, prefilling = spec._prepare_draft_dcp_metadata_inputs(0, 4, 7)
    assert cpu.tolist() == [0] * 4 and not prefilling.any()


@pytest.mark.parametrize(
    "device,flash", [(AscendDeviceType.A5, False), (AscendDeviceType.A5, True), (AscendDeviceType.A3, True)]
)
def test_a5_and_flashmla_keep_existing_delegate(monkeypatch, device, flash):
    spec = drafter(monkeypatch, [73, 0], [80, 0], device=device, flash=flash)
    expected = (torch.tensor([87, 0], dtype=torch.int32), torch.zeros(2, dtype=torch.bool))
    spec.dcp_manager = SimpleNamespace(prepare_draft_dcp_metadata_inputs=MagicMock(return_value=expected))
    result = spec._prepare_draft_dcp_metadata_inputs(1, 2, 7)
    assert result is expected
    assert (
        spec.dcp_manager.prepare_draft_dcp_metadata_inputs.call_args.kwargs["target_seq_lens_cpu"]
        is spec.target_input_buffers.seq_lens_cpu
    )


def test_outer_context_does_not_read_unprepared_device_lengths(monkeypatch):
    spec = drafter(monkeypatch, [99999, 99999], [80, 0])
    spec.input_buffers = object()  # prepared by the parent propose later
    cpu, _ = spec._prepare_draft_dcp_metadata_inputs(1, 2, 7, prepared_inputs=False)
    assert cpu.tolist() == [87, 0]


def test_propose_outer_context_precedes_parent_input_preparation(monkeypatch):
    spec = drafter(monkeypatch, [99999, 99999], [80, 0])
    spec.input_buffers = SimpleNamespace(positions=object())
    spec.replicated_pcp = spec.enable_adaptive_verification = False
    spec.max_num_reqs, spec.max_num_tokens, spec.num_query_per_req = 2, 14, 7
    spec.vllm_config = SimpleNamespace(parallel_config=object())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    supplied = []

    @contextmanager
    def factory(*args, **kwargs):
        supplied.append(kwargs["seq_lens_cpu"].tolist())
        yield

    monkeypatch.setattr(module, "build_attn_metadata_factory", factory)
    expected = object()
    parent = MagicMock(return_value=expected)
    monkeypatch.setattr(DSparkSpeculator, "propose", parent)
    batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.array([False]))
    result = spec.propose(batch, {}, {}, None, None, None, None, None, None, None, None)
    assert result is expected and parent.call_count == 1
    assert supplied == [[87, 0]]


@pytest.mark.parametrize("architecture", ["GQA", "SFA", None])
def test_other_draft_architectures_keep_existing_delegate(monkeypatch, architecture):
    spec = drafter(monkeypatch, [73, 0], [80, 0])
    spec.attn_architecture = architecture
    spec.input_buffers = object()
    cpu, _ = spec._prepare_draft_dcp_metadata_inputs(1, 2, 7)
    assert cpu.tolist() == [87, 0]


@pytest.mark.parametrize("entrypoint", ["regular", "ACL_update"])
def test_dcp_forward_and_acl_update_receive_prepared_lengths(monkeypatch, entrypoint):
    spec = drafter(monkeypatch, [22666, 99999, 99999, 99999], [22673, 99999, 99999, 99999])
    prepared_lengths = spec.input_buffers.seq_lens
    device_reads = []

    class PreparedLengths:
        def __getitem__(self, key):
            device_reads.append(key)
            return prepared_lengths[key]

    spec.input_buffers.seq_lens = PreparedLengths()
    spec.input_buffers.positions = object()
    spec.num_query_per_req = 7
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.input_batch = SimpleNamespace(num_reqs=1)
    spec._group_causal = False
    spec.vllm_config = SimpleNamespace(parallel_config=object())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    decode = SimpleNamespace(actual_seq_lengths_q=[7])
    metadata = {"draft.0": SimpleNamespace(decode=decode)}
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", MagicMock(return_value=metadata))
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    supplied = []

    @contextmanager
    def factory(*args, **kwargs):
        supplied.append(kwargs["seq_lens_cpu"])
        yield

    monkeypatch.setattr(module, "build_attn_metadata_factory", factory)
    upper = torch.tensor([22673], dtype=torch.int32)
    if entrypoint == "ACL_update":
        result = spec.build_draft_attn_metadatas(4, upper)[0]
    else:
        result = spec._build_uniform_attn_metadata(
            num_reqs=1,
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=28, num_reqs=4),
            num_query_per_req=7,
            seq_lens_cpu_upper_bound=upper,
            step=7,
            causal=False,
        )
    assert result is metadata
    assert supplied[-1].tolist() == [22666, 0, 0, 0]
    if entrypoint == "ACL_update":
        assert supplied[0].tolist() == [22680, 0, 0, 0]
    assert decode.actual_seq_lengths_q == [7, 14, 21, 28]
    assert upper.tolist() == [22673]
    assert len(device_reads) == 1, "Graph metadata must not copy prepared lengths again in its outer context"
