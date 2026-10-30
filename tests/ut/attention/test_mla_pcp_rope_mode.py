# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.mla_v1 import AscendMLAMetadata, AscendMLAMetadataBuilder
from vllm_ascend.ops import rotary_embedding


@pytest.mark.parametrize("use_rope", [False, True])
@pytest.mark.parametrize("prefill", [False, True])
def test_sharded_pcp_metadata_respects_layer_rope_mode(monkeypatch, use_rope, prefill):
    # NoPE checkpoints need not construct a rotary embedding or its lookup cache.
    monkeypatch.setattr(rotary_embedding, "_cos_cache", torch.full((2, 4), 2.0) if use_rope else None)
    monkeypatch.setattr(rotary_embedding, "_sin_cache", torch.full((2, 4), 3.0) if use_rope else None)
    monkeypatch.setattr(rotary_embedding, "_cos_mla", torch.ones(2, 1, 1, 4))
    monkeypatch.setattr(rotary_embedding, "_sin_mla", torch.zeros(2, 1, 1, 4))
    builder = AscendMLAMetadataBuilder.__new__(AscendMLAMetadataBuilder)
    builder.flashmla_state = None
    builder.pcp_enabled = builder.is_pcp_decode_sharded = True
    builder.dcp_enabled = False
    builder.use_mla_rope = use_rope
    builder.decode_threshold = 1
    builder.num_actual_tokens = 2
    builder.set_num_actual_tokens = Mock()
    builder.get_block_table_size = Mock(return_value=1)
    builder.build_prefill_metadata = Mock(return_value=None)
    builder.build_decode_metadata = Mock(return_value=None)
    builder._finalize_pcp_metadata = Mock()
    builder.metadata_cls = AscendMLAMetadata
    builder.model_config = SimpleNamespace(get_head_size=lambda: 576)
    builder.attn_mask_builder = Mock()
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=2,
        num_input_tokens=2,
        query_start_loc=torch.tensor([0, 2]),
        query_start_loc_cpu=torch.tensor([0, 2]),
        slot_mapping=torch.tensor([0, 1]),
        _seq_lens_cpu=torch.tensor([2]),
        graph_pad_size=0,
        block_table_tensor=torch.tensor([[0]]),
        positions=torch.tensor([0, 1]),
        attn_state=None,
        causal=True,
    )
    counts = (0, 1, 0, 2) if prefill else (1, 0, 2, 0)
    with (
        patch("vllm_ascend.attention.mla_v1.split_decodes_and_prefills", return_value=counts),
        patch(
            "vllm_ascend.attention.mla_v1.get_cos_and_sin_mla",
            wraps=rotary_embedding.get_cos_and_sin_mla,
        ) as get_rope,
    ):
        metadata = builder.build(0, common)

    assert get_rope.call_args.kwargs == {"use_cache": not prefill, "use_rope": use_rope}
    torch.testing.assert_close(metadata.pcp_cos, torch.full((2, 1, 1, 4), 2.0 if use_rope else 1.0))
    torch.testing.assert_close(metadata.pcp_sin, torch.full((2, 1, 1, 4), 3.0 if use_rope else 0.0))
