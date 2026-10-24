# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.models.kimi_k3 import AscendKimiMLAAttention
from vllm_ascend.ops import rotary_embedding
from vllm_ascend.patch.platform.patch_kimi_k31_config import KimiK31Config, KimiK31TextConfig


def text_config(**changes):
    config = dict(
        num_hidden_layers=5,
        linear_attn_config={"kda_layers": [1, 2, 3], "full_attn_layers": [4, 5]},
        dsa_config={
            "dsa_layers": [4, 5],
            "index_topk": 2048,
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
        },
    )
    config.update(changes)
    return config


def test_nested_dsa_config_roundtrip_and_layer_numbering():
    config = KimiK31Config(text_config=text_config())
    text = config.text_config
    assert isinstance(text, KimiK31TextConfig)
    assert text.index_n_heads == 32
    assert text.index_topk == 2048
    assert text.index_rope_dim == 0
    assert text.is_kda_layer(0)
    assert not text.is_dsa_layer(0)
    assert text.is_dsa_layer(3)
    assert text.is_dsa_layer(4)
    restored = KimiK31Config(**config.to_dict())
    assert restored.text_config.dsa_config == text.dsa_config
    assert restored.text_config.is_dsa_layer(4)


@pytest.mark.parametrize("layers", [[0, 4], [4, 6], [3, 4]])
def test_invalid_dsa_layer_layout_is_rejected(layers):
    values = text_config()
    values["dsa_config"]["dsa_layers"] = layers
    with pytest.raises(ValueError):
        KimiK31TextConfig(**values)


class TupleLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


@pytest.mark.parametrize("has_triton", [True, False])
def test_no_rope_indexer_preserves_layernorm_keys_and_head_weights(has_triton):
    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    nn.Module.__init__(backend)
    backend.head_dim = 8
    backend.qk_rope_head_dim = 0
    backend.wk_weights_proj = TupleLinear(6, 11, bias=False)
    backend.k_norm = nn.LayerNorm(8)
    backend.enable_sparse_li_c8 = False
    backend.enable_sparse_li_c4 = False
    x = torch.randn(4, 6)
    projected = backend.wk_weights_proj(x)[0]
    with patch("vllm_ascend.attention.indexer.HAS_TRITON", has_triton):
        keys, scales, weights = backend.forward_k(x, None, None)
    torch.testing.assert_close(keys[:, 0], backend.k_norm(projected[:, :8]))
    torch.testing.assert_close(weights, projected[:, 8:])
    assert scales is None


@pytest.mark.parametrize("use_rope", [True, False])
def test_rope_metadata_lookup_does_not_require_current_config(use_rope):
    cos_buffer = torch.ones(4, 1, 1, 64)
    sin_buffer = torch.zeros_like(cos_buffer)
    cos_cache = torch.randn(4, 64)
    sin_cache = torch.randn(4, 64)
    positions = torch.tensor([2, 1])
    with (
        patch.object(rotary_embedding, "_cos_mla", cos_buffer),
        patch.object(rotary_embedding, "_sin_mla", sin_buffer),
        patch.object(rotary_embedding, "_cos_cache", cos_cache),
        patch.object(rotary_embedding, "_sin_cache", sin_cache),
        patch.object(rotary_embedding, "get_current_vllm_config", side_effect=AssertionError("No forward config")),
    ):
        cos, sin = rotary_embedding.get_cos_and_sin_mla(positions, use_cache=False, use_rope=use_rope)
    expected_cos = cos_cache[positions, None, None] if use_rope else cos_buffer[:2]
    expected_sin = sin_cache[positions, None, None] if use_rope else sin_buffer[:2]
    torch.testing.assert_close(cos, expected_cos)
    torch.testing.assert_close(sin, expected_sin)
    if not use_rope:
        assert cos.data_ptr() == cos_buffer.data_ptr()
        assert sin.data_ptr() == sin_buffer.data_ptr()


def test_kimi_attention_cache_proxy_supports_v2_cleanup_assignment():
    attention = AscendKimiMLAAttention.__new__(AscendKimiMLAAttention)
    nn.Module.__init__(attention)
    inner = SimpleNamespace(kv_cache=[torch.zeros(1)])
    attention.mla_attn = SimpleNamespace(mla_attn=inner)
    replacement = []
    attention.kv_cache = replacement
    assert inner.kv_cache is replacement
    assert attention.kv_cache is replacement
