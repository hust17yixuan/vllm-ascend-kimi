# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 packed DCP query equivalence, including ACL graph replay."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import uses_native_int8_sparse_adaptor
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware_profile import get_current_hardware_profile

from . import test_kv_quant_sparse_flash_attention_vllm_rope0 as fixture

pytestmark = pytest.mark.skipif(
    not uses_native_int8_sparse_adaptor(get_current_hardware_profile()),
    reason="Requires A3 INT8 sparse attention.",
)


@pytest.mark.parametrize("heads", [1, 12, 96, 127, 128])
@pytest.mark.parametrize("batch", [1, 8, 128])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_packed_dcp_query_matches_split_cat(heads, batch, rope_dim, dtype, monkeypatch):
    monkeypatch.setattr(fixture, "PAGE_SIZE", 768)
    case = fixture.RopeCase("packed_dcp", "TND", "PA_BSND", heads, 1, 2048, (1,) * batch, (2048,) * batch)
    data = fixture._make_cpu_case(case, dtype, rope_dim)
    data.pop("cpu")
    data.pop("query")
    data.pop("value")
    data = {k: v.npu() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
    storage = torch.randn(heads, batch, 512 + rope_dim, device="npu", dtype=dtype)
    query = storage.permute(1, 0, 2)
    q_nope, q_rope = query.split((512, rope_dim), -1)
    impl = SimpleNamespace(scale=data["scale_value"], qk_rope_head_dim=rope_dim)
    args = (
        impl,
        q_nope,
        q_rope,
        (data["key"],),
        data["sparse_indices"],
        SimpleNamespace(block_table=data["block_table"]),
        data["actual_seq_lengths_query"],
        data["actual_seq_lengths_kv"],
    )

    def run(packed):
        return BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            *args, sparse_mode=0, return_lse=True, packed_query=query if packed else None
        )

    expected = run(False)
    actual = run(True)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)

    # Replay must read fresh gathered storage and retain the contiguous query
    # allocation captured by the graph, including max/sum used by DCP.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run(True)
    storage.mul_(0.5)
    expected = run(False)
    graph.replay()
    torch.npu.synchronize()
    for value, reference in zip(captured, expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
