# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write replay-local gfx12 timestamps. Only diagnostic graphs carry markers."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit(do_not_specialize=["slot"])
def _stamp(Index, Records, slot, STRIDE: tl.constexpr):
    row = tl.load(Index)
    tl.store(Records + row * STRIDE + slot, tl.extra.hip.memrealtime())


class Clock:
    def __init__(self, rows):
        self.records = torch.zeros((rows + 1, 512), device="cuda", dtype=torch.int64)
        self.index = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.slots = {}

        def tick(x: torch.Tensor, label: str) -> None:
            self.tick(label)

        direct_register_custom_op(
            "a4_tick", tick, mutates_args=["x"], fake_impl=lambda x, label: None
        )
        self.tick("target.start")

    def tick(self, label):
        slot = self.slots.setdefault(label, len(self.slots))
        assert slot < self.records.shape[1]
        _stamp[(1,)](self.index, self.records, slot, self.records.shape[1], num_warps=1)

    def export(self, count):
        ticks = self.records[1 : count + 1, : len(self.slots)].cpu().tolist()
        return [dict(zip(self.slots, row, strict=True)) for row in ticks]
