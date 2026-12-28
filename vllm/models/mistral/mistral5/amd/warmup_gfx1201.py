# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton compiles for Mistral 5 on gfx1201 that the first requests would
otherwise pay for. Triton specializes each pointer on 16-byte alignment, so
every alignment the serving path can produce is compiled here."""

from collections.abc import Callable
from itertools import product
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _views(n: int, dtype: torch.dtype, device: torch.device, value=0):
    """An aligned view and one that starts an element later."""
    buf = torch.full((n + 1,), value, dtype=dtype, device=device)
    return buf[:-1], buf[1:]


@torch.no_grad()
def warm_route(route: Callable, num_experts: int, topk: int, device) -> None:
    """Compile the router for aligned and offset scores and padding masks.
    The TP2 split routing hands rank 1 a shard that starts at ceil(M / 2)."""
    scores = [
        s.view(1, num_experts) for s in _views(num_experts, torch.float32, device)
    ]
    masks = (None, *_views(1, torch.bool, device))
    for x, mask in product(scores, masks):
        route(x, x, topk, True, is_padding=mask)
    logger.info_once("gfx1201 router warm-up complete", scope="process")


@torch.no_grad()
def warm_conv(state: torch.Tensor, weight: torch.Tensor, num_spec: int) -> None:
    """Compile the GDP prefill convolution for the bound state layout."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        _causal_conv1d_fwd_kernel,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    dim, width = weight.shape
    x = state.new_empty((8, dim)).T
    out = torch.empty_like(x)
    starts = state.new_empty(2, dtype=torch.int32)
    flags = state.new_empty(1, dtype=torch.bool)
    batch = state.new_empty(1, dtype=torch.int32)
    offsets = torch.empty_like(batch)
    # Compacted prefill slots have unit stride; a pure prefill reads column
    # zero of the MTP block table. The real state gives the pointer range and
    # page stride, and is never launched on.
    for stride in dict.fromkeys((1, 1 + num_spec)):
        slots = state.new_empty((1, stride), dtype=torch.int32)[:, 0]
        _causal_conv1d_fwd_kernel.warmup(
            x,
            weight,
            None,
            state,
            slots,
            flags,
            starts,
            batch,
            offsets,
            out,
            dim,
            state.shape[0],
            *x.stride(),
            *weight.stride(),
            *state.stride(),
            slots.stride(0),
            *out.stride(),
            PAD_SLOT_ID,
            NULL_BLOCK_ID,
            HAS_BIAS=False,
            KERNEL_WIDTH=width,
            SILU_ACTIVATION=True,
            HAS_NULL_BLOCK=True,
            NP2_STATELEN=1 << (width - 2).bit_length(),
            BLOCK_M=8,
            BLOCK_N=256,
            num_stages=2,
            launch_pdl=False,
            grid=(1, 1),
        )
    logger.info_once("gfx1201 GDP conv warm-up complete", scope="process")


def warmup(worker: "Worker") -> None:
    """Compile Mistral 5's gfx1201 prefill kernels before serving."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.mistral.mistral5.amd.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE
    from vllm.v1.attention.backends.mla.indexer import (
        _BUILD_PREFILL_CHUNK_METADATA_KERNEL,
    )

    _BUILD_PREFILL_CHUNK_METADATA_KERNEL.warmup(worker.vllm_config)
    for module in worker.get_model().modules():
        if isinstance(module, MistralGDPAttention):
            warm_conv(*module._conv_state_and_weight(), module.num_spec)
        elif isinstance(module, MistralLatentMoE) and module.warm_route is not None:
            module.warm_route(module.gate.weight.device)
