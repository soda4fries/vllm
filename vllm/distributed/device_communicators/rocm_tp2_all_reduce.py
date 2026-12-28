# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Large-message BF16 all-reduce for two gfx950 GPUs over XGMI.

Bit-identical to AITER's two-stage custom all-reduce, and safe under graph
capture without buffer registration.
"""

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops

MIN_BYTES = 4 * 1024**2
MAX_BYTES = 96 * 1024**2


class TP2LargeAllReduce:
    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        self.device = device
        self._ptr = ops.tp2_ar_init(dist.get_rank(group=group))
        handles: list[torch.Tensor | None] = [None, None]
        dist.all_gather_object(handles, ops.tp2_ar_get_handle(self._ptr), group=group)
        peer = handles[1 - dist.get_rank(group=group)]
        assert peer is not None
        ops.tp2_ar_open_handle(self._ptr, peer)
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def should_use(self, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.dtype == torch.bfloat16
            and inp.device == self.device
            and MIN_BYTES <= nbytes <= MAX_BYTES
            and nbytes % 16 == 0
            and inp.is_contiguous()
            and inp.data_ptr() % 16 == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        ops.tp2_ar_all_reduce(self._ptr, inp, out, 128, 512)
        return out

    def fused_add_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-reduce, then the residual add and RMSNorm of AITER's two-stage
        fused kernel, with the same rounding."""
        reduced = self.all_reduce(inp)
        out, residual_out = torch.empty_like(inp), torch.empty_like(residual)
        ops.tp2_ar_add_rms_norm(out, residual_out, reduced, residual, weight, eps)
        return out, residual_out

    def close(self) -> None:
        if self._ptr:
            ops.tp2_ar_destroy(self._ptr)
            self._ptr = 0
