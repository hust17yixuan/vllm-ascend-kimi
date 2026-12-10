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
    workspace.init_workspace_manager(torch.device("cpu"))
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
    setattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE, owner)
    yield owner, values
    workspace.reset_workspace_manager()


def assert_fallback(owner, values, monkeypatch):
    owner.bind(values["checkpoint_state"], {})
    if owner.kernel is not None:
        monkeypatch.setattr(owner.kernel, "executor", Mock(side_effect=AssertionError("Must not launch")))
    fallback = Mock(return_value=values["out"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    fallback.assert_called_once()
    assert torch.all(values["out"] == -31)


def test_unsupported_checkpoint_dtype_uses_fallback(case, monkeypatch):
    owner, values = case
    values["checkpoint_state"] = values["checkpoint_state"].bfloat16()
    assert_fallback(owner, values, monkeypatch)
    assert torch.count_nonzero(values["checkpoint_state"]) == 0


def test_mixed_projection_strided_bf16_beta_uses_fallback(case, monkeypatch):
    owner, values = case
    # The fused BFG projection stores beta beside two head-width projections.
    bfg = torch.empty(1, 7, owner.heads * (1 + 2 * 128), dtype=torch.bfloat16)
    values["raw_beta"] = bfg[..., : owner.heads]
    assert values["raw_beta"].dtype == torch.bfloat16
    assert not values["raw_beta"].is_contiguous()
    assert_fallback(owner, values, monkeypatch)


def test_borrowed_and_explicit_output_reuse_without_allocation(case, monkeypatch):
    owner, values = case
    borrowed, explicit = owner.output(values["v"]), values["out"]
    monkeypatch.setattr(verify, "_fallback_verify", Mock(side_effect=AssertionError("Must not fall back")))
    monkeypatch.setattr(verify, "_launch_kda_recoverssm_verify", lambda *_args, **kwargs: kwargs["out"])
    workspace.current_workspace_manager().lock()
    no_allocation = Mock(side_effect=AssertionError("Serving must reuse reserved output storage"))
    monkeypatch.setattr(torch, "empty", no_allocation)
    monkeypatch.setattr(torch, "empty_like", no_allocation)
    for supplied, expected in ((None, borrowed), (explicit, explicit)):
        values["out"] = supplied
        output = verify.kda_recoverssm_verify(**values)
        assert output.data_ptr() == expected.data_ptr()
        assert output.shape == values["v"].shape


def test_unbound_view_of_same_storage_uses_fallback(case, monkeypatch):
    _, values = case
    correction = values["correction_cache"]
    values["correction_cache"] = correction.view_as(correction)
    assert values["correction_cache"].data_ptr() == correction.data_ptr()
    assert not hasattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)
    fallback = Mock(return_value=values["out"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    fallback.assert_called_once()
