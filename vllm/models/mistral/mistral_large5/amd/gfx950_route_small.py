# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route decode batches of up to four rows in two launches instead of four.

The served path runs the router, the latent down projection, the top-10 selection
and the expert preparation one after another. Here the first launch covers the two
projections and the scores, the second the selection and the preparation. The
outputs are the same bits. A row with NaN selects other experts, but its expert output
is NaN either way. The router's sum order belongs to the installed AITER and Triton, so
repeat the exactness gate after changing either.
"""

from functools import cache, partial
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask

from .gfx950_route_glue import GATE, K, has_plain_weights

if TYPE_CHECKING:
    from .moe import MistralLatentMoE

ROWS = 4
TOPK = 10


def _eligible(moe: "MistralLatentMoE") -> bool:
    if not envs.VLLM_ROCM_ML5_ROUTE_SMALL or not has_plain_weights(moe):
        return False
    from .moe import sigmoid_bias_routing
    from .mxfp4_routed_experts import (
        MistralMxfp4FlydslExperts,
        MistralMxfp4Mxfp8BF16MoEMethod,
    )

    method = moe.experts.routed_experts.quant_method
    routing = getattr(moe.experts.router, "custom_routing_function", None)
    return (
        isinstance(method, MistralMxfp4Mxfp8BF16MoEMethod)
        and method.experts_cls is MistralMxfp4FlydslExperts
        and isinstance(routing, partial)
        and routing.func is sigmoid_bias_routing
        and routing.keywords["bias_space"] == "score"
        and moe.router_biases is not None
        and moe.router_biases.shape == (GATE,)
        and moe.router_biases.dtype == torch.float32
    )


def prepare(moe: "MistralLatentMoE") -> None:
    moe.route_small = _eligible(moe)
    if moe.route_small:
        _prime(moe.router_biases.device)


@cache
def _prime(device: torch.device) -> None:
    """Compile every row count now, so that no kernel compiles once the server runs."""
    gate = torch.zeros((GATE, K), dtype=torch.bfloat16, device=device)
    down = torch.zeros((768, K), dtype=torch.bfloat16, device=device)
    bias = torch.zeros(GATE, device=device)
    for rows in range(1, ROWS + 1):
        x = torch.zeros((rows, K), dtype=torch.bfloat16, device=device)
        _route(x, gate, down, bias, 1.0)


def takes(moe: "MistralLatentMoE", x: torch.Tensor) -> bool:
    return (
        moe.route_small
        and 0 < x.shape[0] <= ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and moe.experts.router.capture_fn is None
    )


def _route(x, gate, down, bias, scale):
    """The latent, expert IDs, weights and expert tables of `x`."""
    from . import gfx950_route_small_fly as fly
    from .mxfp4_routed_experts_flydsl import new_tables

    rows = x.shape[0]
    padding = get_moe_padding_mask(rows)
    score, key, latent = fly.project(x, gate, down, bias)
    weights = score.new_empty((rows, TOPK))
    ids = key.new_empty((rows, TOPK))
    tables = new_tables(latent)
    fly.rank(score, key, latent, padding, scale, weights, ids, tables)
    return latent, ids, weights, tables


def run_experts(moe: "MistralLatentMoE", x: torch.Tensor) -> torch.Tensor:
    """`moe.experts` on the router and down projections of `x`."""
    from .mxfp4_routed_experts_flydsl import fused_mxfp4_experts_flydsl

    latent, ids, weights, tables = _route(
        x,
        moe.gate._bf16x3_weight[0],
        moe.routed_expert_down_proj.weight,
        moe.router_biases,
        moe.experts.router.custom_routing_function.keywords["routed_scale"],
    )
    experts = moe.experts.routed_experts
    return fused_mxfp4_experts_flydsl(
        latent,
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        ids,
        weights,
        moe.experts.moe_config.activation_clamped_relu2_limit,
        w2_rows=experts.quant_method.w2_rows,
        tables=tables,
    )
