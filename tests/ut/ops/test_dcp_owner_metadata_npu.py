# SPDX-License-Identifier: Apache-2.0
"""Exact final candidate metadata, including graph input mutation."""

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("NPU required", allow_module_level=True)

from tests.ut.ops.test_dcp_owner_prefix_npu import packed_and_expected
from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates, pack_local_candidates


@pytest.mark.parametrize("world,rows", [(3, 5), (16, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["random", "ties", "all_ties", "owner_wins", "peer_wins"])
def test_final_owner_metadata_graph_replay(world, rows, dtype, pattern):
    torch.npu.set_device(0)
    source, expected = packed_and_expected(world, rows, dtype, pattern)
    packed = source.npu()
    output = torch.full(expected.shape, -123, dtype=torch.int32, device="npu")
    metadata = torch.full((rows, 2), -123, dtype=torch.int32, device="npu")

    def run():
        return merge_packed_candidates(
            packed,
            rows,
            world,
            2048,
            local_rank=world - 1,
            interleave=768,
            presorted=True,
            owner_sharded=True,
            out=output,
            candidate_metadata=metadata,
        )

    def check(reference):
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        wanted = torch.stack(((reference[:, 0] >= 0).sum(-1).int(), reference[:, 0].amax(-1)), -1)
        torch.testing.assert_close(metadata.cpu(), wanted, rtol=0, atol=0)

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    check(expected)
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph, stream=stream):
            run()
        for changed in ["owner_wins", "peer_wins", "invalid"]:
            replacement, reference = packed_and_expected(world, rows, dtype, changed)
            packed.copy_(replacement)
            metadata.fill_(-123)
            graph.replay()
            torch.npu.synchronize()
            check(reference)
    finally:
        graph.reset()


def test_a3_fp32_pack_dispatch_and_graph_mutation():
    from tests.ut.ops.test_dcp_radix_pack import _expected_pack

    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(53069)
    ids = torch.randint(0, 16384, (32, 1, 2048), generator=generator, dtype=torch.int32)
    scores = torch.randn(ids.shape, generator=generator)
    device_ids, device_scores = ids.npu(), scores.npu()

    def run():
        return pack_local_candidates(
            device_ids, device_scores, 16, 15, 768, sort_candidates=True, fuse_sort=True, prefer_fp32_radix=True
        )

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph, stream=stream):
            output = run()
        for pattern in ["random", "ties", "invalid"]:
            changed_ids = ids.clone()
            changed_scores = scores.clone()
            if pattern == "ties":
                changed_scores.fill_(1)
                changed_scores[..., 0] = -0.0
            if pattern == "invalid":
                changed_ids.fill_(-1)
            device_ids.copy_(changed_ids)
            device_scores.copy_(changed_scores)
            graph.replay()
            torch.npu.synchronize()
            wanted = _expected_pack(changed_ids[:, 0], changed_scores[:, 0], 16, 768)
            torch.testing.assert_close(output.cpu(), wanted, rtol=0, atol=0)
    finally:
        graph.reset()
