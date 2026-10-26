import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize("heads", [12, 96])
@pytest.mark.parametrize("return_lse", [False, True])
def test_kimi_smla_dispatch_preserves_cache_and_skips_padding(heads, return_lse):
    query = torch.randn(3, heads, 512, dtype=torch.bfloat16)
    rope = torch.randn(3, heads, 64, dtype=torch.bfloat16)
    cache = torch.zeros(2, 128, 1, 656, dtype=torch.uint8).view(torch.float8_e4m3fn)
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    indices = torch.zeros(3, 1, 17, dtype=torch.int32)
    ends = torch.tensor([3], dtype=torch.int32)
    lengths = torch.tensor([200], dtype=torch.int32)
    expected = (torch.empty(3, heads, 512), torch.empty(1, 3, heads), torch.empty(1, 3, heads))
    candidate = mock.Mock(return_value=expected)
    module = SimpleNamespace(kimi_sparse_mla=candidate)
    with (
        mock.patch.dict("sys.modules", {"vllm_ascend.ops.triton.kimi_sparse_mla": module}),
        mock.patch("vllm_ascend.device.device_op.HAS_TRITON", True),
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        mock.patch("vllm_ascend.device.device_op.F.pad", side_effect=AssertionError("unexpected head padding")),
        mock.patch.object(
            BaseDeviceAdaptor,
            "_execute_kv_quant_sparse_flash_attention_vllm",
            side_effect=AssertionError("unexpected SFA fallback"),
        ),
    ):
        result = BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            SimpleNamespace(enable_kimi_smla=True, scale=0.07),
            query,
            rope,
            (cache,),
            indices,
            SimpleNamespace(block_table=torch.zeros_like(table)),
            ends,
            lengths,
            block_table=table,
            sparse_mode=0,
            return_lse=return_lse,
        )
    assert result is (expected if return_lse else expected[0])
    candidate.assert_called_once()
    args = candidate.call_args.args
    assert args[0].shape == (3, heads, 576)
    torch.testing.assert_close(args[0][..., :512], query)
    torch.testing.assert_close(args[0][..., 512:], rope)
    for actual, original in zip(args[1:], (cache, indices, table, ends, lengths)):
        assert actual is original
    assert candidate.call_args.kwargs == {"scale": 0.07, "sparse_mode": 0}


def test_kimi_smla_rejects_non_a5_without_fallback():
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A3),
        ),
        pytest.raises(ValueError, match="only supported on A5"),
    ):
        BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            SimpleNamespace(enable_kimi_smla=True),
            None,
            None,
            (None,),
            None,
            SimpleNamespace(block_table=None),
            None,
            None,
        )


@pytest.mark.parametrize("group_size", [12, 64, 65, 96, 128])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("use_rope", [False, True])
def test_sparse_attention_query_group_padding_preserves_outputs(group_size, num_kv_heads, return_lse, use_rope):
    tokens, kv_tokens, head_dim = 2, 3, 4
    query = torch.randn(tokens, num_kv_heads * group_size, head_dim)
    query_rope = torch.randn(tokens, num_kv_heads * group_size, 2) if use_rope else None
    key = torch.randn(1, kv_tokens, num_kv_heads, head_dim)
    key_rope = torch.randn(1, kv_tokens, num_kv_heads, 2) if use_rope else None
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    topk = torch.arange(kv_tokens, dtype=torch.int32).view(1, 1, -1).expand(tokens, 1, -1)
    lengths = torch.tensor([tokens], dtype=torch.int32)
    scale = 0.5

    def reference(q, q_rope):
        grouped = q.unflatten(1, (num_kv_heads, -1))
        scores = torch.einsum("tkhd,skd->tkhs", grouped, key[0])
        if q_rope is not None:
            scores += torch.einsum("tkhd,skd->tkhs", q_rope.unflatten(1, (num_kv_heads, -1)), key_rope[0])
        scores *= scale
        maximum = scores.amax(dim=-1)
        total = torch.exp(scores - maximum.unsqueeze(-1)).sum(dim=-1)
        output = torch.einsum("tkhs,skd->tkhd", scores.softmax(dim=-1), key[0]).flatten(1, 2)
        return output, maximum.permute(1, 0, 2).contiguous(), total.permute(1, 0, 2).contiguous()

    def native_op(**kwargs):
        groups = kwargs["query"].shape[1] // num_kv_heads
        assert groups <= 64 or groups == 128
        assert kwargs["key"] is key and kwargs["value"] is key
        assert kwargs["key_rope"] is key_rope and kwargs["sparse_indices"] is topk
        output, maximum, total = reference(kwargs["query"], kwargs["query_rope"])
        return (output, maximum, total) if kwargs["return_softmax_lse"] else (output, torch.empty(0), torch.empty(0))

    expected = reference(query, query_rope)
    with mock.patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", create=True, side_effect=native_op) as op:
        actual = BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            SimpleNamespace(scale=scale),
            query,
            query_rope,
            (key, key_rope),
            topk,
            SimpleNamespace(block_table=block_table),
            lengths,
            torch.tensor([kv_tokens], dtype=torch.int32),
            return_lse=return_lse,
        )
    op.assert_called_once()
    if return_lse:
        for output, reference_output in zip(actual, expected):
            torch.testing.assert_close(output, reference_output)
            assert output.is_contiguous()
    else:
        torch.testing.assert_close(actual, expected[0])
        assert actual.is_contiguous()


@pytest.mark.parametrize("group_size", [8, 12, 48, 64, 96, 128])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("return_lse,native_tensor", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("rope_dim", [0, 2])
def test_fp8_sparse_attention_padding_preserves_attention_and_lse(
    group_size, num_kv_heads, return_lse, native_tensor, rope_dim
):
    generator = torch.Generator().manual_seed(42)
    tokens, kv_tokens, dim = 2, 3, 4
    query = torch.randn(tokens, num_kv_heads * group_size, dim, generator=generator)
    query_rope = torch.randn(tokens, num_kv_heads * group_size, rope_dim, generator=generator)
    key = torch.randn(1, kv_tokens, num_kv_heads, dim, generator=generator).to(torch.float8_e4m3fn)
    key_rope = torch.randn(kv_tokens, num_kv_heads, rope_dim, generator=generator)
    topk = torch.arange(kv_tokens, dtype=torch.int32).view(1, 1, -1).expand(tokens, 1, -1)
    table = torch.zeros(1, 1, dtype=torch.int32)

    def reference(q, q_rope):
        grouped = q.unflatten(1, (num_kv_heads, -1))
        scores = torch.einsum("tkhd,skd->tkhs", grouped, key[0].float())
        scores += torch.einsum("tkhd,skd->tkhs", q_rope.unflatten(1, (num_kv_heads, -1)), key_rope)
        scores *= 0.5
        maximum = scores.amax(-1)
        total = torch.exp(scores - maximum.unsqueeze(-1)).sum(-1)
        output = torch.einsum("tkhs,skd->tkhd", scores.softmax(-1), key[0].float()).flatten(1, 2)
        return output, maximum.permute(1, 0, 2).contiguous(), total.permute(1, 0, 2).contiguous()

    def native_op(impl, q, q_rope, kv, block_table, indices, *lengths, **kwargs):
        assert q.shape[1] // num_kv_heads in (1, 2, 4, 8, 16, 32, 48, 64, 128)
        assert kv is key and block_table is table and indices is topk
        output, maximum, total = reference(q, q_rope)
        if native_tensor:
            return output
        return (output, maximum, total) if return_lse else (output, torch.empty(0), torch.empty(0))

    expected = reference(query, query_rope)
    with mock.patch.object(BaseDeviceAdaptor, "_execute_kv_quant_sparse_flash_attention_vllm", side_effect=native_op):
        actual = BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            SimpleNamespace(scale=0.5),
            query,
            query_rope,
            (key,),
            topk,
            SimpleNamespace(block_table=table),
            torch.tensor([tokens]),
            torch.tensor([kv_tokens]),
            return_lse=return_lse,
        )
    for output, reference_output in zip(actual if return_lse else (actual,), expected):
        torch.testing.assert_close(output, reference_output)
        assert output.is_contiguous()


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("shape", [(2, 8), (2, 3, 8), (2, 1, 3, 8)])
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rotary_preserves_storage_and_adapts_native_signature(device, shape, inverse):
    x = torch.randn(shape)
    cos, sin = torch.randn(2, 1, 1, 4), torch.randn(2, 1, 1, 4)
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch.object(torch.ops._C_ascend, "inplace_partial_rotary_mul", create=True) as op,
    ):
        result = BaseDeviceAdaptor.apply_partial_rotary_inplace(x, cos, sin, start=4, end=8, inverse=inverse)
    assert result is x
    work, actual_cos, actual_sin = op.call_args.args
    assert work.ndim == 4
    assert work.data_ptr() == x.data_ptr()
    assert actual_cos is cos
    assert op.call_args.kwargs["partial_slice"] == [4, 8]
    if device == AscendDeviceType.A5:
        assert "negate_sin" not in op.call_args.kwargs
        torch.testing.assert_close(actual_sin, -sin if inverse else sin)
    else:
        assert actual_sin is sin
        assert op.call_args.kwargs["negate_sin"] is inverse


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("custom_ops", [False, True])
def test_rms_norm_cast_only_uses_supported_fused_operator(device, custom_ops):
    x, weight = torch.randn(2, 8), torch.ones(8)
    outputs = (x, x.float())
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch("vllm_ascend.utils.enable_custom_op", return_value=custom_ops),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        result = BaseDeviceAdaptor.rms_norm_cast(x, weight, 1e-6)
    if device == AscendDeviceType.A3 and custom_ops:
        assert result is outputs
        op.assert_called_once_with(x, weight, 1e-6)
    else:
        assert result is None
        op.assert_not_called()


def test_host_registration_flags_follow_runtime_abi():
    assert BaseDeviceAdaptor.host_register_flags() == 0x10000002
    assert A5DeviceAdaptor.host_register_flags() == 0x2


def test_deepseek_v41_backend_is_device_routed():
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    with mock.patch.dict("sys.modules", {"vllm_ascend.vllm_ascend_C": mock.Mock()}):
        assert A5DeviceAdaptor.get_dsv41_packed_cache_ops().__name__ == "MixedQuantPackedCacheOps"


@pytest.mark.parametrize("adaptor", [BaseDeviceAdaptor, A5DeviceAdaptor])
@pytest.mark.parametrize("block_table_mode", ["pa", "none", "omitted"])
@pytest.mark.parametrize("contiguous", [False, True])
def test_fia_only_contiguizes_non_pa_inputs(adaptor, block_table_mode, contiguous):
    use_pa = block_table_mode == "pa"
    omit_block_table = block_table_mode == "omitted"
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn_like(key)
    if contiguous:
        key = key.contiguous()
        value = value.contiguous()
    block_table = torch.tensor([[0]], dtype=torch.int32) if use_pa else None
    kwargs = {} if omit_block_table else {"block_table": block_table}
    expected = (object(), object())

    with mock.patch(
        "vllm_ascend.device.device_op.torch_npu.npu_fused_infer_attention_score", return_value=expected
    ) as mock_fia:
        result = adaptor.npu_fused_infer_attention_score(
            query=torch.randn(3, 2, 4),
            key=key,
            value=value,
            attn_metadata=None,
            key_cache=None,
            value_cache=None,
            current_key=key,
            current_value=value,
            num_heads=2,
            num_key_value_heads=2,
            head_size=4,
            scale=0.5,
            is_prefill_no_cache=not use_pa,
            **kwargs,
        )

    assert result is expected
    mock_fia.assert_called_once()
    call_kwargs = mock_fia.call_args.kwargs
    for name, original in (("key", key), ("value", value)):
        actual = call_kwargs[name]
        torch.testing.assert_close(actual, original)
        if use_pa or contiguous:
            assert actual is original
        else:
            assert actual.is_contiguous()
            assert actual.data_ptr() != original.data_ptr()
        if use_pa:
            assert actual.stride() == original.stride()
    assert call_kwargs.get("block_table") is block_table
    assert ("block_table" in call_kwargs) is (not omit_block_table)


def test_reshape_and_cache_makes_scatter_inputs_contiguous():
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn(2, 3, 4).transpose(0, 1)
    slot_mapping = torch.arange(8, dtype=torch.int32)[::2]
    key_cache = object()
    value_cache = object()

    assert not key.is_contiguous()
    assert not value.is_contiguous()
    assert not slot_mapping.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_scatter:
        BaseDeviceAdaptor.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)

    mock_scatter.assert_called_once()
    call_kwargs = mock_scatter.call_args.kwargs
    assert call_kwargs["key"] is not key
    assert call_kwargs["value"] is not value
    assert call_kwargs["slot_mapping"] is not slot_mapping
    assert call_kwargs["key"].is_contiguous()
    assert call_kwargs["value"].is_contiguous()
    assert call_kwargs["slot_mapping"].is_contiguous()
    torch.testing.assert_close(call_kwargs["key"], key)
    torch.testing.assert_close(call_kwargs["value"], value)
    torch.testing.assert_close(call_kwargs["slot_mapping"], slot_mapping)
    assert call_kwargs["key_cache"] is key_cache
    assert call_kwargs["value_cache"] is value_cache
    assert call_kwargs["cache_mode"] == "Norm"


def test_base_reshape_and_cache_uses_custom_scatter_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        BaseDeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_public_scatter.assert_not_called()
    mock_custom_scatter.assert_called_once()
    assert mock_custom_scatter.call_args.args[2] is key_cache
    assert mock_custom_scatter.call_args.args[3] is value_cache
    assert mock_custom_scatter.call_args.kwargs["cache_mode"] == "Norm"
    assert mock_custom_scatter.call_args.kwargs["scatter_mode"] == "NHSD"


def test_a5_reshape_and_cache_uses_bsnd_view_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        A5DeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_custom_scatter.assert_not_called()
    mock_public_scatter.assert_called_once()
    call_kwargs = mock_public_scatter.call_args.kwargs
    assert call_kwargs["key_cache"].shape == (4, 128, 8, 64)
    assert call_kwargs["value_cache"].shape == (4, 128, 8, 64)
    assert not call_kwargs["key_cache"].is_contiguous()
    assert not call_kwargs["value_cache"].is_contiguous()
    assert call_kwargs["key_cache"].data_ptr() == key_cache.data_ptr()
    assert call_kwargs["value_cache"].data_ptr() == value_cache.data_ptr()


@pytest.mark.parametrize("adaptor", [BaseDeviceAdaptor, A5DeviceAdaptor])
def test_kv_cache_load_makes_seq_lens_contiguous(adaptor):
    cache_kv_c = object()
    cache_k_pe = object()
    block_table = object()
    context_seq_len_npu = torch.arange(8, dtype=torch.int32)[::2]
    seq_starts = object()
    key = object()
    value = object()

    assert not context_seq_len_npu.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_gather_pa_kv_cache") as mock_gather:
        adaptor.kv_cache_load(
            cache_kv_c,
            cache_k_pe,
            block_table,
            context_seq_len_npu,
            seq_starts,
            key,
            value,
        )

    mock_gather.assert_called_once()
    call_args = mock_gather.call_args.args
    assert call_args[0] is cache_kv_c
    assert call_args[1] is cache_k_pe
    assert call_args[2] is block_table
    assert call_args[3] is not context_seq_len_npu
    assert call_args[3].is_contiguous()
    torch.testing.assert_close(call_args[3], context_seq_len_npu)
    assert mock_gather.call_args.kwargs["seq_offset"] is seq_starts
    assert mock_gather.call_args.kwargs["key"] is key
    assert mock_gather.call_args.kwargs["value"] is value
    assert mock_gather.call_args.kwargs["is_seq_lens_cumsum"] is False


@pytest.mark.parametrize(
    "adaptor,token_fused",
    [(BaseDeviceAdaptor, False), (A5DeviceAdaptor, False), (A5DeviceAdaptor, True)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kv_cache_load_passes_strided_views_directly_to_native(adaptor, token_fused, dtype):
    blocks, block_size, key_dim, rope_dim = 3, 128, 512, 64
    prefix = 256
    page_elements = block_size * (key_dim + rope_dim) + 128
    raw = torch.empty(prefix + blocks * page_elements, dtype=dtype)
    key_stride = key_dim + rope_dim if token_fused else key_dim
    rope_stride = key_dim + rope_dim if token_fused else rope_dim
    rope_offset = prefix + (key_dim if token_fused else block_size * key_dim)
    cache_k = raw.as_strided((blocks, block_size, 1, key_dim), (page_elements, key_stride, key_stride, 1), prefix)
    cache_v = raw.as_strided(
        (blocks, block_size, 1, rope_dim), (page_elements, rope_stride, rope_stride, 1), rope_offset
    )
    table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    lengths = torch.tensor([127], dtype=torch.int32)
    offsets = torch.tensor([128], dtype=torch.int32)
    key = torch.empty(127, 1, key_dim, dtype=dtype)
    value = torch.empty(127, 1, rope_dim, dtype=dtype)
    assert not cache_k.is_contiguous() and not cache_v.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_gather_pa_kv_cache") as gather:
        adaptor.kv_cache_load(cache_k, cache_v, table, lengths, offsets, key, value)

    gather.assert_called_once()
    # Identity preserves both the physical page stride and component offset;
    # making a dense copy of either cache would violate this contract.
    for actual, expected in zip(gather.call_args.args, (cache_k, cache_v, table, lengths)):
        assert actual is expected
    assert gather.call_args.kwargs["seq_offset"] is offsets
    assert gather.call_args.kwargs["key"] is key
    assert gather.call_args.kwargs["value"] is value
    assert gather.call_args.kwargs["is_seq_lens_cumsum"] is False


@pytest.mark.parametrize(
    "shape,dim,indices,value,dtype",
    [
        ((8,), 0, [1, 4, 6], True, torch.bool),
        ((4, 3), 0, [1, 3], -1, torch.int32),
        ((4, 3), 1, [0, 2], 7, torch.int64),
        ((2, 3, 4), -2, [-1, 0], -3.5, torch.float32),
        ((2, 3), 1, [], 9, torch.int64),
        ((5,), 0, [1, 1, 3], 6, torch.int64),
    ],
)
def test_a5_index_fill_matches_torch_index_fill(shape, dim, indices, value, dtype):
    source = torch.arange(math.prod(shape)).reshape(shape)
    source = (source % 2).bool() if dtype is torch.bool else source.to(dtype)
    index = torch.tensor(indices, dtype=torch.int64)
    expected = source.clone().index_fill_(dim, index, value)
    actual_input = source.clone()

    actual = A5DeviceAdaptor.index_fill(actual_input, dim, index, value)

    assert actual is actual_input
    torch.testing.assert_close(actual, expected)


def test_a5_index_fill_uses_scatter():
    tensor = mock.Mock()
    tensor.dim.return_value = 1
    tensor.size.return_value = 8
    tensor.shape = (8,)

    result = A5DeviceAdaptor.index_fill(tensor, 0, torch.tensor([1, 3]), 5)

    assert result is tensor
    tensor.scatter_.assert_called_once()
    tensor.index_fill_.assert_not_called()


@pytest.mark.parametrize("packed_cache", [False, True])
@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("architecture", ["DeepseekV41ForCausalLM", "DeepseekV41DSparkModel", "DeepseekV3ForCausalLM"])
def test_v41_runner_support_is_hardware_scoped(packed_cache, use_v2, architecture):
    from types import SimpleNamespace

    from vllm_ascend.platform import _validate_model_runner_config

    config = SimpleNamespace(model_config=SimpleNamespace(architecture=architecture), use_v2_model_runner=use_v2)
    with mock.patch("vllm_ascend.platform.get_current_hardware_profile") as profile:
        profile.return_value.supports.return_value = packed_cache
        if packed_cache and not use_v2 and architecture != "DeepseekV3ForCausalLM":
            with pytest.raises(ValueError, match="requires Model Runner V2"):
                _validate_model_runner_config(config)
        else:
            _validate_model_runner_config(config)
