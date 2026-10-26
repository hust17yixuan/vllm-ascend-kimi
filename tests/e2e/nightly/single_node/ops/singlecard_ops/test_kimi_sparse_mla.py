# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Standalone A5 correctness gate; does not start or modify a serving process."""

import pytest
import torch
import torch_npu  # noqa: F401


def load_candidate():
    from vllm_ascend.ops.triton.kimi_sparse_mla import kimi_sparse_mla

    return kimi_sparse_mla


def case(heads=12, topk=65, causal=False, strided=False, empty=False, tokens=3):
    g = torch.Generator().manual_seed(20261026)
    page_size, pages = 128, 4
    q = torch.randn(tokens, heads, 576, generator=g).to(torch.bfloat16) * 0.3
    content = (torch.randn(pages, page_size, 1, 512, generator=g) * 0.4).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, page_size, 1, 64, generator=g).to(torch.bfloat16) * 0.3
    scales = torch.rand(pages, page_size, 1, 4, generator=g) * 0.7 + 0.3
    cache = torch.cat((content.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), -1)
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32)
    ends = torch.tensor([tokens - 1, tokens], dtype=torch.int32)
    lens = torch.tensor([193, 143], dtype=torch.int32)
    indices = torch.randint(0, 220, (tokens, 1, topk), generator=g, dtype=torch.int32)
    indices[:, :, ::7] = -1
    if empty:
        indices[1].fill_(-1)
    decoded = content.float() * scales.repeat_interleave(128, -1)
    expected = torch.zeros(tokens, heads, 512)
    expected_lse = torch.full((1, tokens, heads), -float("inf"))
    for t in range(tokens):
        r = 0 if t < tokens - 1 else 1
        limit = int(lens[r])
        if causal:
            limit -= int(ends[r]) - t - 1
        idx = indices[t, 0].long()
        idx = idx[(idx >= 0) & (idx < limit)]
        if not idx.numel():
            continue
        p, offset = table[r, idx // page_size].long(), idx % page_size
        c, k = decoded[p, offset, 0], rope[p, offset, 0].float()
        scores = (q[t, :, :512].float() @ c.T + q[t, :, 512:].float() @ k.T) * 0.07
        expected[t] = scores.softmax(-1) @ c
        expected_lse[0, t] = scores.logsumexp(-1)
    q, cache = q.npu(), cache.view(torch.float8_e4m3fn).npu()
    if strided:
        storage = torch.empty((pages * 2, page_size, 1, 656), device="npu", dtype=cache.dtype)
        storage[::2].copy_(cache)
        cache = storage[::2]
        qs = torch.empty((tokens * 2, heads, 576), device="npu", dtype=q.dtype)
        qs[::2].copy_(q)
        q = qs[::2]
    args = (q, cache, indices.npu(), table.npu(), ends.npu(), lens.npu())
    return args, expected, expected_lse


@pytest.mark.parametrize(
    "heads,topk,causal,strided,empty",
    [
        (12, 65, False, False, False),
        (96, 65, False, False, False),
        (12, 257, False, False, True),
        (96, 2048, False, False, True),
        (12, 65, True, False, False),
        (96, 129, True, True, True),
        (12, 0, False, False, True),
    ],
)
def test_numerical(heads, topk, causal, strided, empty):
    torch.npu.set_device(0)
    op = load_candidate()
    args, expected, lse = case(heads, topk, causal, strided, empty)
    out, m, s = op(*args, scale=0.07, sparse_mode=3 if causal else 0)
    torch.npu.synchronize()
    assert out.dtype == torch.bfloat16 and out.shape == expected.shape
    assert m.shape == lse.shape and s.shape == lse.shape
    torch.testing.assert_close(out.cpu().float(), expected, atol=0.02, rtol=0.02)
    torch.testing.assert_close((m + s.log()).cpu(), lse, atol=0.02, rtol=0.02)


def test_graph_changes_inputs():
    torch.npu.set_device(0)
    op = load_candidate()
    args, _, _ = case(96, 129, False, True, True)
    for _ in range(2):
        op(*args, scale=0.07)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = op(*args, scale=0.07)
    args[0].mul_(0.7)
    args[2][0].fill_(-1)
    args[4][0] = 1
    args[5][1] = 100
    args[5][0] = 0
    args[3][1, 0] = 0
    expected = op(*args, scale=0.07)
    graph.replay()
    torch.npu.synchronize()
    for a, b in zip(result, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_prefill_workspace_branch():
    torch.npu.set_device(0)
    args, expected, lse = case(12, 129, True, True, True, tokens=17)
    out, m, s = load_candidate()(*args, scale=0.07, sparse_mode=3)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().float(), expected, atol=0.02, rtol=0.02)
    torch.testing.assert_close((m + s.log()).cpu(), lse, atol=0.02, rtol=0.02)
