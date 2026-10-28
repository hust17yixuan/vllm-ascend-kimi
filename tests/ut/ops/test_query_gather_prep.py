# SPDX-License-Identifier: Apache-2.0

import torch

from vllm_ascend.ops.triton.query_gather_prep import _qualifies_fast_path


def test_nope_tail_view_uses_backing_storage_bounds():
    query = torch.empty(3, 12, 512)
    tail = torch.empty(3, 12, 192)[..., 128:]
    assert not tail.is_contiguous()
    assert _qualifies_fast_path(query, tail, 512, 64, 64, 576)


def test_query_gather_rejects_nonunit_tail_stride():
    query = torch.empty(3, 12, 512)
    tail = torch.empty(3, 12, 128)[..., ::2]
    assert not _qualifies_fast_path(query, tail, 512, 64, 64, 576)


def test_query_gather_rejects_padded_lane_outside_storage():
    query = torch.empty(3, 12, 512)
    tail = torch.empty(3, 12, 63)
    assert not _qualifies_fast_path(query, tail, 512, 64, 63, 576)
