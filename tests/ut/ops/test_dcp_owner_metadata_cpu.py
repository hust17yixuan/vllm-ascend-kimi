# SPDX-License-Identifier: Apache-2.0
"""Final owner-prefix metadata must describe the IDs consumed by QSFA."""

import numpy as np

from tests.ut.ops.test_dcp_kernels_cpu import Pointer, load_kernels


def test_owner_prefix_writes_final_local_count_and_maximum():
    tl, kernels = load_kernels("vllm_ascend/ops/triton/sharded_indexer.py", ("_merge_owner_prefix",))
    ids = np.array(
        [
            [[0, 1, 2, 3, 8, 9, 10, 11]] * 3,
            [[4, 5, 6, 7, 12, 13, 14, 15], [-1] * 8, [4, 5, 6, 7, 12, 13, 14, 15]],
        ],
        dtype=np.int32,
    )
    scores = np.array(
        [
            [[9, 8, 7, 6, 5, 4, 3, 2]] * 3,
            [[10, 8, 6, 4, 2, 0, -2, -4], [-np.inf] * 8, [30, 29, 28, 27, 26, 25, 24, 23]],
        ],
        dtype=np.float32,
    )
    packed = np.stack((ids, scores.view(np.int32)), -1)
    output = np.full((3, 8), -123, np.int32)
    metadata = np.full((3, 2), -123, np.int32)
    tl.grid = (2,)
    for program in range(2):
        tl.pid = (program,)
        kernels["_merge_owner_prefix"](
            Pointer(packed),
            Pointer(output),
            3,
            2,
            1,
            4,
            3,
            8,
            2,
            candidate_metadata=Pointer(metadata),
        )
    np.testing.assert_array_equal(
        output,
        [
            [0, 1, 2, -1, -1, -1, -1, -1],
            [-1] * 8,
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
    )
    np.testing.assert_array_equal(metadata, [[3, 2], [0, -1], [8, 7]])
