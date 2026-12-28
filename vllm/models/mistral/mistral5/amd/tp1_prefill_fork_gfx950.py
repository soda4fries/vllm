# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the routed experts beside the GDP scan of a gfx950 TP1 prefill.

The scan (stage B of the fused GDP prefill) is a serial recurrence that leaves
most compute units idle, and the routed experts read the pre-attention
shortcut, which does not depend on it. On these layers the MoE fork only parks
the shortcut; the GDP prefill starts the experts on the side stream once stage
A is enqueued and submits them after the scan, so the scan is first in line for
compute units. The join waits for them. Kernels, shapes and inputs are those of
the serial path; only the stream and start time change. A layer whose batch
does not reach the fused GDP prefill starts its experts at the join.
"""

import contextlib
from collections.abc import Iterator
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
    started: bool = False


_parked: _Parked | None = None


def enabled(vllm_config: VllmConfig, config, moe, attn) -> bool:
    """A TP1 MoE layer beside a GDP mixer that has the fused prefill."""
    parallel = vllm_config.parallel_config
    return (
        moe.overlap
        and not moe.route_up
        and not envs.VLLM_BATCH_INVARIANT
        and getattr(attn, "gfx950_prefill", None) is not None
        and parallel.world_size_across_dp == 1
        and parallel.prefill_context_parallel_size == 1
        and (config.hidden_size, config.moe_latent_size) == (3072, 768)
    )


def active(moe, rows: int) -> bool:
    return (
        moe.scan_fork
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


def _launch() -> None:
    global _parked
    p, _parked = _parked, None
    assert p is not None and p.started
    moe = p.moe
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        p.local.copy_(moe.local_route(p.shortcut, p.shortcut))
        moe.done.record()
    # The join holds both tensors, so neither is freed before done.wait().
    p.shortcut.record_stream(moe.side)
    p.local.record_stream(moe.side)
    moe.scan_forked_ptr = p.local.data_ptr()


@contextlib.contextmanager
def beside_scan() -> Iterator[None]:
    """Wrap the scan's launch: parked experts wait for what precedes it."""
    p = _parked
    if p is None:
        yield
        return
    p.moe.start.record()
    p.started = True
    yield
    _launch()


def finish(moe, local: torch.Tensor) -> None:
    """Order the main stream after the experts; start them now if still parked."""
    p = _parked
    if p is not None:
        assert p.moe is moe
        moe.start.record()
        p.started = True
        _launch()
    assert moe.scan_forked_ptr == local.data_ptr(), "The compiled graph moved local"
    moe.done.wait()
