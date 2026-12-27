# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the routed experts beside the H24 GDP scan on a gfx950 TP1 prefill.

The scan is a serial recurrence with 96 workgroups, so it leaves most compute
units idle. The routed shortcut is read before attention and does not depend on
it. `ml5_fork` therefore only parks the shortcut here, the GDP op starts the
experts on the side stream next to the scan, and `ml5_join_inplace` waits.
Kernels, shapes and inputs are the same as on the serial path. Only the stream
and the start time change.

The fork point is VLLM_ROCM_ML5_TP1_PREFILL_FORK:
  prep  start with GDP stage A
  scan  start with GDP stage B
Only GDP layers use this fork. Sparse MQA can still use OP1 after its indexer
releases workspace-manager lane 0. A GDP layer that does not
reach the fused GDP prefill starts its experts at the join.
"""

from dataclasses import dataclass

import torch

from vllm import envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context

MIN_ROWS = 4096
MAX_ROWS = 16384


@dataclass
class _Parked:
    moe: torch.nn.Module
    shortcut: torch.Tensor
    local: torch.Tensor
    marked: bool = False


_parked: _Parked | None = None


def enabled(vllm_config: VllmConfig, moe) -> bool:
    parallel = vllm_config.parallel_config
    return (
        envs.VLLM_ROCM_ML5_TP1_PREFILL_FORK != "off"
        and moe.overlap
        and not moe.prefill_overlap
        and not moe.tp2_router
        and envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
        and not envs.VLLM_ROCM_ML5_TP1_H24_PIPELINE
        and not envs.VLLM_ROCM_ML5_TP1_ROUTE_UP
        and envs.VLLM_MISTRAL_GFX950_MOE_PREFILL == "flydsl"
        and not envs.VLLM_BATCH_INVARIANT
        and parallel.world_size_across_dp == 1
        and parallel.prefill_context_parallel_size == 1
        and (moe.hidden_size, moe.latent_size) == (3072, 768)
    )


def active(moe, rows: int) -> bool:
    return (
        moe.tp1_prefill_fork is not None
        and MIN_ROWS <= rows <= MAX_ROWS
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def park(moe, shortcut: torch.Tensor) -> torch.Tensor:
    """Return the buffer the side stream fills before the join."""
    global _parked
    assert _parked is None, "A parked expert call was never joined"
    local = shortcut.new_empty((shortcut.shape[0], moe.latent_size))
    _parked = _Parked(moe, shortcut, local)
    return local


def mark(point: str) -> None:
    """Record the start event if the parked experts begin at this point."""
    p = _parked
    if p is not None and not p.marked and p.moe.tp1_prefill_fork == point:
        p.moe.start.record()
        p.marked = True


def launch() -> None:
    """Submit the experts if their start event has been recorded.

    Called after the scan is submitted, so the scan is first in line for
    compute units when both become ready.
    """
    global _parked
    p = _parked
    if p is None or not p.marked:
        return
    _parked = None
    moe = p.moe
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        p.local.copy_(moe.local_route(p.shortcut, p.shortcut))
        moe.done.record()
    # The join holds both tensors, so neither is freed before done.wait().
    p.shortcut.record_stream(moe.side)
    p.local.record_stream(moe.side)
    moe.tp1_forked_ptr = p.local.data_ptr()


def finish(moe, local: torch.Tensor) -> None:
    """Order the main stream after the experts. Start them now if still parked."""
    p = _parked
    if p is not None:
        assert p.moe is moe
        if not p.marked:
            moe.start.record()
            p.marked = True
        launch()
    assert moe.tp1_forked_ptr == local.data_ptr(), "The compiled graph moved local"
    moe.done.wait()
