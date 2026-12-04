# SPDX-License-Identifier: Apache-2.0
"""Shape-dispatched BF16 Kimi O projection and token ReduceScatter on Ascend."""

from __future__ import annotations

import logging
import weakref
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

logger = logging.getLogger(__name__)

_TP_SIZE = 8
_A5_LOCAL_K = 1536
_A5_HIDDEN_SIZE = 7168
_PIPE2_MIN_M = 40
_HYBRID_MIN_M = 264
_HYBRID_MAX_M = 512
_NZ_FORMAT = 29
_SLOT_BYTES = 4 * 1024 * 1024


def _native_ops():
    ops = torch.ops._C_ascend_oproj_rs
    if hasattr(ops, "ub_rs_get_slot_tensor"):
        return ops
    library = Path(__file__).resolve().parents[1] / "libvllm_ascend_oproj_rs.so"
    if not library.is_file():
        return None
    try:
        torch.ops.load_library(str(library))
    except (RuntimeError, OSError) as error:
        logger.warning("Could not load the O projection ReduceScatter library: %s", error)
        return None
    return ops


def _gather(value, group):
    values = [None] * _TP_SIZE
    dist.all_gather_object(values, value, group=group)
    return values


def _init_ub(device, cpu_group, eligible):
    """Return an IPC context only when every rank can use the same device path."""
    try:
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        node = None
    ops = _native_ops() if eligible else None
    peers = _gather((node, ops is not None), cpu_group)
    if not node or any(peer != (node, True) for peer in peers):
        return None

    rank = dist.get_rank(cpu_group)
    ctx_id = 0
    share = None
    verify_pids = False
    with torch.npu.device(device):
        try:
            ctx_id = ops.ub_rs_create_ctx(rank, _TP_SIZE, _SLOT_BYTES)
            if ctx_id > 0:
                key, pid, verify_pids, multi_port_status = ops.ub_rs_get_export_info(ctx_id)
                if multi_port_status == 0:
                    share = (pid, bytes(key.tolist()))
        except RuntimeError as error:
            logger.warning("Could not allocate Direct-UB buffers on rank %s: %s", rank, error)

        shares = _gather(share, cpu_group)
        if any(info is None for info in shares):
            if ctx_id > 0:
                ops.ub_rs_destroy_ctx(ctx_id)
            return None

        ready = True
        try:
            if verify_pids:
                pids = [pid for peer, (pid, _) in enumerate(shares) if peer != rank]
                ready = ops.ub_rs_set_import_pids(ctx_id, pids) == 0
        except RuntimeError as error:
            logger.warning("Could not authorize Direct-UB peers on rank %s: %s", rank, error)
            ready = False

        # Finish authorizing peer PIDs before any rank imports the buffers.
        if all(_gather(ready, cpu_group)):
            try:
                for peer, (_, key) in enumerate(shares):
                    if peer != rank:
                        key_tensor = torch.tensor(list(key), dtype=torch.uint8, device="cpu")
                        if ops.ub_rs_import_peer(ctx_id, peer, key_tensor) != 0:
                            ready = False
                            break
            except RuntimeError as error:
                logger.warning("Could not import Direct-UB buffers on rank %s: %s", rank, error)
                ready = False
        else:
            ready = False
        if not all(_gather(ready, cpu_group)):
            ops.ub_rs_destroy_ctx(ctx_id)
            return None
    return ops, ctx_id


class KimiOProjReduceScatter(torch.nn.Module):
    """Prepare fixed BF16 [K, N] weights before capturing one or more ACLGraphs.

    Call from every device-group rank in the same order with identical tensor
    metadata. The optional Gloo group must contain the same ranks in the same
    order. Keep this module and its groups alive until all ranks have finished
    their eager calls and graphs that use it. Recreate it after changing the weights or device.
    Serialize invocations on a single stream per instance because the
    split templates reuse the same Direct-UB slots. A supplied output buffer
    must be ND, 32-byte aligned, and use storage separate from the input and weights.

    The bias-free output is [ceil(M / world_size), N]. Split templates are
    enabled for the tested A5 TP8 shape with ND input weights; the device group
    should use CCU_SCHED. Otherwise the operator uses a full GEMM and HCCL RS.
    """

    def __init__(
        self,
        weight_kn: torch.Tensor,
        device_group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if weight_kn.ndim != 2 or min(weight_kn.shape) == 0:
            raise ValueError("weight_kn must be a nonempty [K, N] tensor")
        if weight_kn.dtype != torch.bfloat16 or weight_kn.device.type != "npu":
            raise ValueError("weight_kn must be an NPU BF16 tensor")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Prepare KimiOProjReduceScatter outside ACLGraph capture")
        self.device_group = device_group
        self.world_size = dist.get_world_size(device_group)
        self.k, self.n = weight_kn.shape
        self._ub = None
        self._comm_stream = None

        # Accept already packed full weights for the ordinary full-width path.
        weight_format = torch_npu.get_npu_format(weight_kn)
        if cpu_group is not None and self.world_size == _TP_SIZE:
            if dist.get_backend(cpu_group) != "gloo" or (
                dist.get_process_group_ranks(cpu_group) != dist.get_process_group_ranks(device_group)
            ):
                raise ValueError("cpu_group must be a Gloo group with the same ordered ranks as device_group")
            eligible = (
                (self.k, self.n) == (_A5_LOCAL_K, _A5_HIDDEN_SIZE)
                and weight_format == 2
                and torch.npu.get_device_name(weight_kn.device).startswith("Ascend950")
            )
            self._ub = _init_ub(weight_kn.device, cpu_group, eligible)

        w0 = w1 = None
        if self._ub is not None:
            ops, ctx_id = self._ub
            weakref.finalize(self, ops.ub_rs_destroy_ctx, ctx_id)
            self._comm_stream = torch.npu.Stream(device=weight_kn.device)
            left, right = weight_kn.detach().chunk(2, dim=1)
            w0 = torch_npu.npu_format_cast(left.contiguous(), _NZ_FORMAT)
            w1 = torch_npu.npu_format_cast(right.contiguous(), _NZ_FORMAT)
        full = weight_kn.detach()
        if weight_format == 2 and self.k % 16 == 0 and self.n % 16 == 0:
            full = torch_npu.npu_format_cast(full.contiguous(), _NZ_FORMAT)
        self.register_buffer("_full", full, persistent=False)
        self.register_buffer("_left", w0, persistent=False)
        self.register_buffer("_right", w1, persistent=False)

    def _template(self, m: int) -> str:
        if self._ub is None or m % self.world_size or not _PIPE2_MIN_M <= m <= _HYBRID_MAX_M:
            return "full"
        return "pipe2" if m < _HYBRID_MIN_M else "hybrid"

    @torch.no_grad()
    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.k or x.dtype != torch.bfloat16 or x.device != self._full.device:
            raise ValueError("x must be BF16 [M, K] on the weight device")
        m = x.shape[0]
        rows = (m + self.world_size - 1) // self.world_size
        if out is None:
            out = x.new_empty((rows, self.n))
        else:
            if (
                out.shape != (rows, self.n)
                or out.dtype != x.dtype
                or out.device != x.device
                or not out.is_contiguous()
                or torch_npu.get_npu_format(out) != 2
                or out.data_ptr() % 32
            ):
                raise ValueError("out must be 32-byte-aligned, contiguous ND BF16 [ceil(M/world_size), N]")
            if torch._C._overlaps(out, x) or torch._C._overlaps(out, self._full):
                raise ValueError("out must use storage separate from the input and packed weights")

        template = self._template(m)
        if template == "full":
            if m > 0:
                partial = torch.mm(x, self._full)
                pad = rows * self.world_size - m
                if pad:
                    partial = F.pad(partial, (0, 0, 0, pad))
                dist.reduce_scatter_tensor(out, partial, group=self.device_group)
            return out

        ops, ctx_id = self._ub
        main = torch.npu.current_stream(x.device)
        comm = self._comm_stream
        half_n = self.n // 2
        if template == "pipe2":
            left = ops.ub_rs_get_slot_tensor(ctx_id, 0, m, half_n)
            right = ops.ub_rs_get_slot_tensor(ctx_id, 1, m, half_n)
            torch.mm(x, self._left, out=left)
            left_ready = main.record_event()
            with torch.npu.stream(comm):
                comm.wait_event(left_ready)
                ops.ub_reduce_scatter_slot(out, ctx_id, 0, rows, half_n, 0)
            torch.mm(x, self._right, out=right)
            main.wait_stream(comm)
            ops.ub_reduce_scatter_slot(out, ctx_id, 1, rows, half_n, half_n)
            return out

        left = torch.mm(x, self._left)
        left_out = x.new_empty((rows, half_n))
        left_ready = main.record_event()
        with torch.npu.stream(comm):
            comm.wait_event(left_ready)
            dist.reduce_scatter_tensor(left_out, left, group=self.device_group)
        right = ops.ub_rs_get_slot_tensor(ctx_id, 0, m, half_n)
        torch.mm(x, self._right, out=right)
        ops.ub_reduce_scatter_slot(out, ctx_id, 0, rows, half_n, half_n)
        main.wait_stream(comm)
        out[:, :half_n].copy_(left_out)
        return out
