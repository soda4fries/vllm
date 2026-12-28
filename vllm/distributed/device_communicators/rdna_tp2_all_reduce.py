# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 all-reduce and all-gather for two gfx1201 GPUs.

Each rank pushes its data into the peer's inbox: over PCIe into the peer's
device memory when both GPUs report peer access and `push` is set, otherwise
through a host buffer both ranks map. Messages of up to 512 KiB. The kernels
replay in CUDA graphs and both ranks add in rank order, so they return the
same bits.
"""

import os
import tempfile

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
    _all_ranks_true,
    _can_p2p,
)
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
from vllm.platforms import current_platform

MAX_BYTES = 512 * 1024
_HOST_REGISTER_MAPPED = 2
# ROCm IPC allocations must be page-aligned.
_PUSH_BYTES = 2 << 20


def _fits(*tensors: torch.Tensor) -> bool:
    return 0 < sum(t.nbytes for t in tensors) <= MAX_BYTES and all(
        t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.nbytes % 16 == 0
        and t.data_ptr() % 16 == 0
        for t in tensors
    )


class RdnaTP2AllReduce(QuickAllReduce):
    """Fills the TP communicator's quick-reduce slot, which is empty on
    gfx1201, so its all-reduce dispatch picks these kernels first."""

    def __init__(
        self, group: ProcessGroup, device: torch.device, push: bool = False
    ) -> None:
        assert dist.get_world_size(group) == 2
        self.disabled = True
        self.host: torch.Tensor | None = None
        self.peer_bufs: list[int] | None = None
        self.rank = rank = dist.get_rank(group)
        self.state = torch.zeros(4, dtype=torch.int32, device=device)
        size = torch.ops._C_custom_ar.rdna_tp2_ar_inbox_bytes()
        if push and _all_ranks_true(
            group, torch.accelerator.device_count() == 2 and _can_p2p(rank, 2)
        ):
            assert size <= _PUSH_BYTES
            self.peer_bufs = CustomAllreduce.create_shared_buffer(_PUSH_BYTES, group)
            self.inbox, self.dest = self.peer_bufs[rank], self.peer_bufs[1 - rank]
            self.disabled = False
            return
        paths = ["", ""]
        if rank == 0:
            fd, paths[0] = tempfile.mkstemp(dir="/dev/shm", prefix="vllm-rdna-tp2-")
            os.ftruncate(fd, 2 * size)
            os.close(fd)
        dist.all_gather_object(paths, paths[rank], group=group)
        try:
            host = torch.from_file(
                paths[0], shared=True, size=2 * size, dtype=torch.uint8
            )
        finally:
            dist.barrier(group=group)
            if rank == 0:
                os.unlink(paths[0])
        self.cudart = CudaRTLibrary()
        err = self.cudart.cudaHostRegister(
            host.data_ptr(), 2 * size, _HOST_REGISTER_MAPPED
        )
        if not _all_ranks_true(group, err == 0 and host.is_pinned()):
            if err == 0:
                self.cudart.cudaHostUnregister(host.data_ptr())
            return
        self.host = host
        self.shared = current_platform.get_accelerator_view_from_cpu_tensor(host)
        base = self.shared.data_ptr()
        self.inbox, self.dest = base + rank * size, base + (1 - rank) * size
        self.disabled = False

    def should_quick_allreduce(self, inp: torch.Tensor) -> bool:
        return not self.disabled and _fits(inp)

    def quick_all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.reduce_pair(inp, None, out=out)

    def reduce_pair(
        self,
        inp: torch.Tensor,
        rest: torch.Tensor | None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum of both ranks' `inp` and `rest` laid end to end, without a
        copy to join them first."""
        if out is None:
            out = inp.new_empty(inp.numel() + (0 if rest is None else rest.numel()))
            if rest is None:
                out = out.view_as(inp)
        torch.ops._C_custom_ar.rdna_tp2_ar_all_reduce(
            out, inp, rest, self.inbox, self.dest, self.state, self.rank
        )
        return out

    def can_pair(self, inp: torch.Tensor, rest: torch.Tensor) -> bool:
        return not self.disabled and _fits(inp, rest)

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor | None:
        """Both ranks' `inp` joined along its first or last dimension, or None
        for inputs these kernels do not take."""
        dim %= inp.ndim
        rows = 1 if dim == 0 else inp.shape[:-1].numel()
        width = inp.nbytes // rows if rows else 0
        if (
            self.disabled
            or dim not in (0, inp.ndim - 1)
            or not inp.is_contiguous()
            or not 0 < width <= MAX_BYTES
            or width % 16
            or inp.data_ptr() % 16
        ):
            return None
        shape = list(inp.shape)
        shape[dim] *= 2
        out = inp.new_empty(shape)
        src = inp.view(torch.uint8).view(rows, width)
        dst = out.view(torch.uint8).view(rows, 2 * width)
        step = MAX_BYTES // width
        for row in range(0, rows, step):
            torch.ops._C_custom_ar.rdna_tp2_ar_all_gather(
                dst[row : row + step],
                src[row : row + step],
                width // 16,
                self.inbox,
                self.dest,
                self.state,
                self.rank,
            )
        return out

    def close(self) -> None:
        if self.disabled:
            return
        self.disabled = True
        if self.peer_bufs is not None:
            CustomAllreduce.free_shared_buffer(self.peer_bufs, rank=self.rank)
        elif self.host is not None:
            self.cudart.cudaHostUnregister(self.host.data_ptr())
