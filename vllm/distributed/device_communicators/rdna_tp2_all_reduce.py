# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 all-reduce and all-gather for two gfx1201 GPUs through host memory.

Messages of up to 512 KiB. The kernels replay in CUDA graphs and both ranks
add in rank order, so they return the same bits.
"""

import os
import tempfile

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
from vllm.platforms import current_platform

MAX_BYTES = 512 * 1024
_HOST_REGISTER_MAPPED = 2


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

    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        assert dist.get_world_size(group) == 2
        self.disabled = True
        self.rank = rank = dist.get_rank(group)
        size = torch.ops._C_custom_ar.rdna_tp2_ar_buffer_bytes()
        paths = ["", ""]
        if rank == 0:
            fd, paths[0] = tempfile.mkstemp(dir="/dev/shm", prefix="vllm-rdna-tp2-")
            os.ftruncate(fd, size)
            os.close(fd)
        dist.all_gather_object(paths, paths[rank], group=group)
        try:
            self.host = torch.from_file(
                paths[0], shared=True, size=size, dtype=torch.uint8
            )
        finally:
            dist.barrier(group=group)
            if rank == 0:
                os.unlink(paths[0])
        self.cudart = CudaRTLibrary()
        err = self.cudart.cudaHostRegister(
            self.host.data_ptr(), size, _HOST_REGISTER_MAPPED
        )
        if not _all_ranks_true(group, err == 0 and self.host.is_pinned()):
            if err == 0:
                self.cudart.cudaHostUnregister(self.host.data_ptr())
            return
        self.shared = current_platform.get_accelerator_view_from_cpu_tensor(self.host)
        self.state = torch.zeros(4, dtype=torch.int32, device=device)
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
            out, inp, rest, self.shared, self.state, self.rank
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
                self.shared,
                self.state,
                self.rank,
            )
        return out

    def close(self) -> None:
        if not self.disabled:
            self.disabled = True
            self.cudart.cudaHostUnregister(self.host.data_ptr())
