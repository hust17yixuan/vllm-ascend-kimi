# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _device: SimpleNamespace(cube_core_num=4))
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"), num_ubatches=2, num_lanes=2)
    owner = verify.KDAParallelVerify(3, 3, 4, torch.device("cpu"))
    q, k, v = torch.empty(1, 7, 9, 128, dtype=torch.bfloat16).split(3, dim=2)
    shape = (3, 3, 4, 128)
    values = dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        raw_beta=torch.empty(1, 7, 3, dtype=q.dtype),
        A_log=torch.zeros(3),
        dt_bias=torch.zeros(384),
        lower_bound=-5.0,
        checkpoint_state=torch.zeros(5, 3, 128, 128),
        correction_cache=torch.empty(shape),
        kg_cache=torch.empty(3, 3, 4, 256, dtype=q.dtype),
        query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        state_indices=torch.ones(2, 4, dtype=torch.int32)[:, 0],
        spec_query_len=4,
        out=torch.full_like(v, -31),
        decay_cache=torch.empty(shape, dtype=q.dtype),
        normalized_key_cache=torch.empty(shape, dtype=q.dtype),
        store_raw_gate=False,
    )
    yield owner, values
    workspace.reset_workspace_manager()


@pytest.mark.parametrize("invalid", ["state_dtype", "beta_dtype", "qkv_storage", "output_layout"])
def test_unsupported_contract_declines_without_launch(case, monkeypatch, invalid):
    owner, values = case
    if invalid == "state_dtype":
        values["checkpoint_state"] = values["checkpoint_state"].bfloat16()
    elif invalid == "beta_dtype":
        values["raw_beta"] = values["raw_beta"].float()
    elif invalid == "qkv_storage":
        values["k"] = values["k"].clone()
    else:
        values["out"] = torch.full((1, 14, 3, 128), -31, dtype=torch.bfloat16)[:, ::2]
    owner.bind(values["checkpoint_state"], {})
    if owner.kernel is not None:
        monkeypatch.setattr(owner.kernel, "executor", Mock(side_effect=AssertionError("Must not launch")))
    assert verify.kda_recoverssm_verify(**values, parallel_verify=owner) is None
    assert torch.all(values["out"] == -31)
    assert torch.count_nonzero(values["checkpoint_state"]) == 0


@pytest.mark.parametrize("explicit_output", [False, True])
def test_bound_output_reuse_does_not_allocate(case, monkeypatch, explicit_output):
    owner, values = case
    expected = values["out"] if explicit_output else owner.output(values["v"])
    values["out"] = expected if explicit_output else None
    backend = verify.KDARecoverSSMVerify(owner, Mock(side_effect=AssertionError("Must not fall back")))
    monkeypatch.setattr(verify, "kda_recoverssm_verify", lambda *_args, **kwargs: kwargs["out"])
    workspace.current_workspace_manager().lock()
    no_allocation = Mock(side_effect=AssertionError("Serving must reuse reserved output storage"))
    monkeypatch.setattr(torch, "empty", no_allocation)
    monkeypatch.setattr(torch, "empty_like", no_allocation)
    for _ in range(2):
        output = backend(**values)
        assert output.data_ptr() == expected.data_ptr()
        assert output.shape == values["v"].shape


def test_workspace_separates_slots_and_shares_compatible_layer_outputs(case, monkeypatch):
    owner, values = case
    other = verify.KDAParallelVerify(owner.capacity, owner.heads, owner.window, owner.device)
    addresses = set()
    for ubatch in (0, 1):
        monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda value=ubatch: value)
        for lane in (0, 1):
            with workspace.use_workspace_lane(lane):
                output = owner.output(values["v"])
                assert other.output(values["v"][:, :1]).data_ptr() == output.data_ptr()
                addresses.add(output.data_ptr())
    assert len(addresses) == 4
