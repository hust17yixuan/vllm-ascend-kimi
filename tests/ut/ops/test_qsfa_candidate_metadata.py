# SPDX-License-Identifier: Apache-2.0
"""Host regression for the exact A3 candidate-metadata fast-path decision."""

import ast
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "csrc/attention/kv_quant_sparse_flash_attention_vllm/op_kernel/qsfa_candidate_metadata.h"


@pytest.fixture
def assert_ulps():
    path = ROOT / "tests/e2e/nightly/single_node/ops/singlecard_ops/test_qsfa_candidate_metadata.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "assert_within_ulps"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["assert_within_ulps"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ulp_comparison_counts_representable_steps(assert_ulps, dtype):
    one = torch.tensor([1.0], dtype=dtype)
    below = torch.nextafter(one, torch.zeros_like(one))
    twice_below = torch.nextafter(below, torch.zeros_like(one))
    assert_ulps(below, one, 1)
    assert_ulps(-below, -one, 1)
    assert_ulps(twice_below, one, 2)
    assert_ulps(torch.tensor([-0.0], dtype=dtype), torch.zeros_like(one), 0)
    with pytest.raises(AssertionError):
        assert_ulps(twice_below, one, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bad", [0.0, float("inf"), float("nan")])
def test_ulp_comparison_rejects_endpoint_and_nonfinite_errors(assert_ulps, dtype, bad):
    maximum = torch.tensor([torch.finfo(dtype).max], dtype=dtype)
    with pytest.raises(AssertionError):
        assert_ulps(torch.tensor([bad], dtype=dtype), maximum, 2)
    if not torch.isfinite(torch.tensor(bad)):
        with pytest.raises(AssertionError):
            assert_ulps(maximum, torch.tensor([bad], dtype=dtype), 2)


def test_candidate_metadata_contract():
    assert HEADER.is_file()
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A host C++ compiler is required")
    source = r"""
#include <cassert>
#define __aicore__
#include "qsfa_candidate_metadata.h"
int main() {
    assert(!QsfaCandidateMetadataRemovesTail(2048, 2048));
    assert(!QsfaCandidateMetadataRemovesTail(2047, 2048));
    assert(!QsfaCandidateMetadataRemovesTail(2017, 2048));
    assert(QsfaCandidateMetadataRemovesTail(2016, 2048));
    assert(QsfaCandidateMetadataRemovesTail(0, 2048));
    assert(QsfaCandidateMetadataRemovesTail(1, 31));
    assert(!QsfaCandidateMetadataRemovesTail(69, 100));
    assert(QsfaCandidateMetadataRemovesTail(68, 100));
    // No rounding may turn a partial tile into extra valid candidates.
    for (int slots : {1, 31, 32, 33, 128, 2048}) {
        for (int count = 0; count <= slots; ++count) {
            const int maxId = count ? 8191 : -1;
            assert(QsfaCanUseCandidateMetadata(count, maxId, slots, 8192));
            assert(!QsfaCanUseCandidateMetadata(count, 8192, slots, 8192));
        }
        assert(!QsfaCanUseCandidateMetadata(-1, -1, slots, 8192));
        assert(!QsfaCanUseCandidateMetadata(slots + 1, 1, slots, 8192));
        assert(!QsfaCanUseCandidateMetadata(1, -1, slots, 8192));
        assert(!QsfaCanUseCandidateMetadata(0, 0, slots, 8192));
        assert(!QsfaCanUseCandidateMetadata(0, -1, slots, 0));
    }
}
"""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "main.cpp").write_text("#include <initializer_list>\n" + source)
        subprocess.run(
            [compiler, "-std=c++17", "-I", str(HEADER.parent), str(path / "main.cpp"), "-o", str(path / "check")],
            check=True,
        )
        subprocess.run([str(path / "check")], check=True)
