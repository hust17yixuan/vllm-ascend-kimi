# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU numerical contract test runnable without importing the NPU runtime."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


def load_sparse_wrapper():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/device/device_op.py"
    module = ast.parse(source.read_text())
    adaptor = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "BaseDeviceAdaptor")
    adaptor.body = [
        n for n in adaptor.body if isinstance(n, ast.FunctionDef) and n.name == "execute_sparse_flash_attention_process"
    ]
    namespace = {"torch": torch, "F": F, "_SFA_MAX_GENERIC_QUERY_GROUP_SIZE": 64, "_SFA_PADDED_QUERY_GROUP_SIZE": 128}
    exec(compile(ast.Module(body=[adaptor], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["BaseDeviceAdaptor"]


class TestA3C8Padding(unittest.TestCase):
    def test_int8_attention_and_lse_preserve_each_kv_group(self):
        # A3's INT8 native tiler accepts powers of two through 128 heads.
        # A 96-head gathered Kimi query must not reach it unpadded.
        adaptor = load_sparse_wrapper()
        for group in (6, 64, 65, 96, 128):
            for kv_heads in (1, 2):
                for rope_dim in (0, 2):
                    for return_lse in (False, True):
                        with self.subTest(group=group, kv_heads=kv_heads, rope_dim=rope_dim, return_lse=return_lse):
                            self._check_case(adaptor, group, kv_heads, rope_dim, return_lse)

    def _check_case(self, adaptor, group, kv_heads, rope_dim, return_lse):
        generator = torch.Generator().manual_seed(17)
        q = torch.randn(2, kv_heads * group, 4, generator=generator)
        rope = torch.randn(2, kv_heads * group, rope_dim, generator=generator)
        key = torch.randint(-4, 5, (1, 3, kv_heads, 4), generator=generator, dtype=torch.int8)
        key_rope = torch.randn(3, kv_heads, rope_dim, generator=generator)
        table = torch.zeros(1, 1, dtype=torch.int32)
        topk = torch.arange(3, dtype=torch.int32).view(1, 1, 3).expand(2, 1, 3)

        def reference(query, query_rope):
            scores = torch.einsum("tkhd,skd->tkhs", query.unflatten(1, (kv_heads, -1)), key[0].float())
            scores += torch.einsum("tkhd,skd->tkhs", query_rope.unflatten(1, (kv_heads, -1)), key_rope)
            scores *= 0.5
            maximum = scores.amax(-1)
            total = torch.exp(scores - maximum.unsqueeze(-1)).sum(-1)
            result = torch.einsum("tkhs,skd->tkhd", scores.softmax(-1), key[0].float()).flatten(1, 2)
            return (
                result,
                maximum.permute(1, 0, 2).contiguous(),
                total.permute(1, 0, 2).contiguous(),
            )

        def native(impl, query, query_rope, cache, block_table, indices, *lengths, **kwargs):
            native_group = query.shape[1] // kv_heads
            self.assertIn(
                native_group,
                (1, 2, 4, 8, 16, 32, 64, 128),
                f"unsupported A3 native query group {native_group}",
            )
            self.assertIs(cache, key)
            self.assertIs(block_table, table)
            self.assertIs(indices, topk)
            result = reference(query, query_rope)
            return result if return_lse else result[0]

        expected = reference(q, rope)
        original_pad = F.pad

        def pad_nonempty(tensor, padding):
            # Ascend ConstantPadNd rejects an output with a zero dimension.
            # NoPE must resize its empty RoPE view without invoking that op.
            self.assertNotEqual(tensor.shape[-1], 0, "NoPE called native padding on an empty RoPE tensor")
            return original_pad(tensor, padding)

        with (
            patch.object(adaptor, "_execute_kv_quant_sparse_flash_attention_vllm", create=True, side_effect=native),
            patch.object(F, "pad", side_effect=pad_nonempty),
        ):
            actual = adaptor.execute_sparse_flash_attention_process(
                SimpleNamespace(scale=0.5),
                q,
                rope,
                (key,),
                topk,
                SimpleNamespace(block_table=table),
                torch.tensor([2]),
                torch.tensor([3]),
                return_lse=return_lse,
            )
        for output, want in zip(actual if return_lse else (actual,), expected):
            torch.testing.assert_close(output, want)
            self.assertTrue(output.is_contiguous())


if __name__ == "__main__":
    unittest.main()
