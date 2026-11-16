# SPDX-License-Identifier: Apache-2.0
"""CPU-only regressions for composing PR41 with the latest native DCP path.

Run with --confcutdir=tests/ut/attention. Production functions are loaded by
AST, matching the existing standalone indexer tests; no NPU kernel is loaded.
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
HELPERS = "vllm_ascend/attention/context_parallel/sfa_dcp_utils.py"


def _load(path, names, scope, owner=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    body = tree.body
    if owner is not None:
        cls = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
        cls.bases, cls.decorator_list = [], []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        body = [cls]
    else:
        body = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
        for node in body:
            node.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *body], type_ignores=[])), path, "exec"), scope)


@pytest.mark.parametrize("full_history,local_tokens", [(True, 0), (True, 2), (False, 2)])
def test_full_history_and_native_a5_metadata_remain_separate(monkeypatch, full_history, local_tokens):
    scope = {"torch": torch, "AscendSFAIndexerMetadata": SimpleNamespace}
    _load(HELPERS, {"build_sfa_dcp_compact_kv_metadata", "get_sfa_dcp_local_block_table"}, scope)
    compact = Mock(wraps=scope["build_sfa_dcp_compact_kv_metadata"])
    scope.update(
        build_sfa_dcp_compact_kv_metadata=compact,
        get_cos_and_sin_mla=lambda positions, **kwargs: (
            torch.zeros(len(positions), 1, 1, 64),
            torch.zeros(len(positions), 1, 1, 64),
        ),
        get_dcp_group=lambda: SimpleNamespace(world_size=8, rank_in_group=1),
        split_decodes_and_prefills=lambda *args, **kwargs: (0, 2, 0, local_tokens),
        is_pd_decode_recompute_scheduler_enabled=lambda config: False,
    )
    module = ModuleType("vllm_ascend.ops.triton.sharded_indexer")

    def local_lengths(seq_lens, output, world, rank, interleave):
        cycle = world * interleave
        output.copy_((seq_lens // cycle) * interleave + (seq_lens % cycle - rank * interleave).clamp(0, interleave))

    module.build_local_key_lengths = Mock(side_effect=local_lengths)
    module.build_local_lengths = Mock()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    _load("vllm_ascend/attention/indexer.py", {"_build"}, scope, owner="AscendSFAIndexerMetadataBuilder")
    cls = scope["AscendSFAIndexerMetadataBuilder"]
    builder = cls()
    builder.use_dcp = builder.use_dsa_cp = False
    builder.use_rope = False
    builder.use_pcp = builder.use_sharded_dcp = builder.use_native_dcp_qli = True
    builder.kernel_block_size = 128
    builder.max_local_block_table_cols = 12
    builder.replicated_col_idx_buf = torch.arange(96, dtype=torch.int32)
    builder.dcp_collective_rank_order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1536),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    builder.device = torch.device("cpu")
    builder._slot_capacity = 16
    builder._sharded_seq_buffers = {}
    builder._mask_lim_slot_mapping = Mock()
    builder._device_metadata_enabled = True
    builder._defer_local_qli_metadata = Mock()
    builder.decode_threshold = 4
    block_table = torch.arange(24, dtype=torch.int32).reshape(2, 12)
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=local_tokens,
        num_input_tokens=local_tokens,
        slot_mapping=torch.arange(local_tokens),
        block_table_tensor=block_table,
        positions=torch.arange(local_tokens),
        query_start_loc=torch.tensor([0, local_tokens // 2, local_tokens], dtype=torch.int32),
        seq_lens=torch.tensor([2048, 4096], dtype=torch.int32),
    )
    context = SimpleNamespace(
        global_batch=SimpleNamespace(is_prefilling_np=torch.tensor([full_history]), num_reqs=2),
        global_block_tables=(block_table,),
        global_block_table_num_blocks=(torch.tensor([12, 12], dtype=torch.int32),),
    )
    result = builder._build(common, "group", False, False, pcp_context=context, pcp_cache_group_idx=0)
    assert result.num_actual_tokens == local_tokens
    assert result.slot_mapping is common.slot_mapping
    if full_history:
        compact.assert_called_once()
        assert result.kv_gather_block_ids.tolist() == list(range(24))
        assert result.block_table.shape == (2, 96)
        assert result.actual_seq_lengths_key is result.seq_lens
        torch.testing.assert_close(result.actual_seq_lengths_key, common.seq_lens)
        assert result.qli_dcp_args is None
        assert result.local_visible_lengths is None
        module.build_local_key_lengths.assert_not_called()
        builder._defer_local_qli_metadata.assert_not_called()
    else:
        compact.assert_not_called()
        assert result.kv_gather_block_ids is None
        assert result.block_table.data_ptr() == common.block_table_tensor.data_ptr()
        torch.testing.assert_close(result.block_table, common.block_table_tensor)
        torch.testing.assert_close(result.actual_seq_lengths_key, torch.tensor([512, 1536], dtype=torch.int32))
        torch.testing.assert_close(result.qli_dcp_args["global_seq_lens"], common.seq_lens)
        assert {k: result.qli_dcp_args[k] for k in ("cp_world", "cp_rank", "cp_interleave")} == {
            "cp_world": 8,
            "cp_rank": 1,
            "cp_interleave": 1536,
        }
        module.build_local_key_lengths.assert_called_once()
        builder._defer_local_qli_metadata.assert_called_once_with(result)


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("interleave", [128, 768])
def test_history_mapping_reuses_pr_causal_attention_oracle(world, interleave):
    scope = {"torch": torch}
    _load(HELPERS, {"as_byte_view", "_index_select_kv_blocks", "build_sfa_dcp_compact_kv_metadata"}, scope)
    name = "test_pcp_dcp_history_view_preserves_causal_topk_and_attention"
    _load("tests/ut/attention/test_sfa_cp_precision.py", {name}, scope)
    scope[name](world, interleave)
