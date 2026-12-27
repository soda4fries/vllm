# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run gfx950 TP1 long-prefill routed experts beside the paired mixer.

ML5 routes the pre-attention shortcut. The side stream can run the router,
down projection and experts on the same input while the main stream runs
the mixer. All modes start experts after GDP projections. The `all` mode
also overlaps sparse MQA after its indexer releases the shared workspace. The
`early` mode gives those experts a workspace lane of their own, so they start
before the indexer.
"""

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.worker.workspace import current_workspace_manager, use_workspace_lane

if TYPE_CHECKING:
    from vllm.models.mistral.mistral_large5.amd.moe import MistralLatentMoE

# Deferred launches keyed by MoE layer name: (moe, shortcut, routed buffer).
_pending: dict[str, tuple["MistralLatentMoE", torch.Tensor, torch.Tensor]] = {}


def mode() -> str:
    return envs.VLLM_ROCM_ML5_TP1_GDP_EXPERT_OVERLAP


def eligible(moe: "MistralLatentMoE", rows: int) -> bool:
    return (
        moe.tp1_mixer_overlap
        and 4096 <= rows <= 16384
        and not BreakableCUDAGraphCapture.is_active()
        and not torch.cuda.is_current_stream_capturing()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
    )


def fork(moe: "MistralLatentMoE", shortcut: torch.Tensor) -> torch.Tensor:
    """Return the routed buffer; the side stream fills it before the join."""
    local = shortcut.new_empty((shortcut.shape[0], moe.latent_size))
    _pending[moe.name] = (moe, shortcut, local)
    if moe.tp1_early_experts:
        start(moe.name)
    return local


def start(moe_name: str | None) -> None:
    """Called by the paired mixer op once its shared-workspace users are queued."""
    if moe_name is None or (entry := _pending.pop(moe_name, None)) is None:
        return
    moe, shortcut, local = entry
    # Early experts run beside the indexer, which owns the default lane.
    lane = (
        use_workspace_lane(current_workspace_manager().num_lanes - 1)
        if moe.tp1_early_experts
        else nullcontext()
    )
    moe.start.record()
    with torch.cuda.stream(moe.side), lane:
        moe.start.wait()
        local.copy_(moe.local_route(shortcut, shortcut))
        moe.done.record()
    shortcut.record_stream(moe.side)
    local.record_stream(moe.side)


def join(moe: "MistralLatentMoE", local: torch.Tensor) -> None:
    start(moe.name)  # No-op unless the paired mixer op did not run.
    moe.done.wait()
    local.record_stream(torch.cuda.current_stream())
