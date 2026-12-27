# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the MoE router and latent down projection of a decode batch in one launch.

The checkpoint stores the router in BF16, so terms two and three of its BF16x3
split are zero and the first term alone gives the same FP32 logits. Both GEMMs
keep the K order of the kernels they replace: AITER gemm_a16w32 for the router
and the hipBLASLt solution for the down projection.
"""

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.router.gate_linear import (
    rocm_bf16x3_router_gemm_dispatch_impl,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.utils import refill_derived
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .rdna_decode import GFX950

if TYPE_CHECKING:
    from .moe import MistralLatentMoE

K = 3072
GATE = 512
DOWN = 768
# Other row counts reach BF16 kernels with another K order.
ROWS = range(40, 129, 8)


def has_plain_weights(moe: "MistralLatentMoE") -> bool:
    """Whether the router is BF16 in effect and the down projection plain BF16."""
    if not GFX950 or moe.tp2_router:
        return False
    gate, down = moe.gate, moe.routed_expert_down_proj
    split = gate._bf16x3_weight
    return (
        gate.allow_rocm_bf16x3_router_gemm
        and split is not None
        and split.shape == (3, GATE, K)
        and not split[1:].any().item()
        and isinstance(down.quant_method, UnquantizedLinearMethod)
        and down.bias is None
        and down.weight.shape == (DOWN, K)
        and down.weight.dtype == torch.bfloat16
    )


def _eligible(moe: "MistralLatentMoE") -> bool:
    return envs.VLLM_ROCM_ML5_ROUTE_GLUE != "off" and has_plain_weights(moe)


def prepare(moe: "MistralLatentMoE") -> None:
    """Set moe.route_weight, the router and down weights as one [1280, 3072] copy."""
    packed = None
    if _eligible(moe):
        gate, down = moe.gate._bf16x3_weight[0], moe.routed_expert_down_proj.weight
        if envs.VLLM_ROCM_ML5_ROUTE_GLUE == "flydsl":
            from .gfx950_route_glue_fly import pack_weights

            packed = pack_weights(gate, down)
        else:
            packed = torch.cat((gate, down))
    refill_derived(moe, "route_weight", packed)


@triton.jit
def _route_gemm(
    X,
    W,
    Logits,
    Latent,
    m,
    K: tl.constexpr,
    GATE: tl.constexpr,
    DOWN: tl.constexpr,
    BN: tl.constexpr,
):
    # Workgroups go to XCDs round robin. Each XCD owns whole weight columns.
    TILES: tl.constexpr = (GATE + DOWN) // BN // 8
    pid = tl.program_id(0)
    nth = pid // 8
    tile = pid % 8 * TILES + nth % TILES
    # Rows t and t + 2 of the 16-row tiles share the K order of the down GEMM.
    pair = nth // TILES
    odd = pair % 2
    r = tl.arange(0, 32)
    rows = (pair // 2 * 4 + odd) * 16 + r + r // 16 * 16
    live = (rows < m)[:, None]
    ks = tl.arange(0, 256)
    x = X + rows[:, None] * K + ks[None, :]
    w = W + (tile * BN + tl.arange(0, BN))[None, :] * K + ks[:, None]
    acc = tl.zeros((32, BN), tl.float32)
    total = tl.zeros((32, BN), tl.float32)
    if tile < GATE // BN:
        # AITER gemm_a16w32: twelve partials of 256 columns.
        n = tile * BN + tl.arange(0, BN)
        half = tl.arange(0, 128)
        xh = X + rows[:, None] * K + half[None, :]
        wh = W + n[None, :] * K + half[:, None]
        for i in range(12):
            # Triton would fold `total` into a single dot as its accumulator.
            acc = tl.zeros((32, BN), tl.float32)
            for j in tl.static_range(0, 256, 128):
                a = tl.load(xh + i * 256 + j, live, other=0.0)
                b = tl.load(wh + i * 256 + j)
                acc = tl.dot(a, b, acc=acc)
            total += acc
        tl.store(Logits + rows[:, None] * GATE + n[None, :], total, live)
    else:
        # hipBLASLt: K units of 1024 from unit `odd`, summed per quarter unit.
        n = (tile - GATE // BN) * BN + tl.arange(0, BN)
        for i in range(12):
            c = (odd + i % 3) % 3 * 1024 + i // 3 * 256
            a = tl.load(x + c, live, other=0.0)
            b = tl.load(w + c)
            acc = tl.dot(a, b, acc=acc)
            if i % 3 == 2:
                total += acc
                acc = tl.zeros((32, BN), tl.float32)
        tl.store(
            Latent + rows[:, None] * DOWN + n[None, :], total.to(tl.bfloat16), live
        )


def route_gemm(x, weight, block_n=32, warps=4, stages=3):
    m = x.shape[0]
    tiles = triton.cdiv(m, 16)
    pairs = tiles // 4 * 2 + min(tiles % 4, 2)
    logits = x.new_empty((m, GATE), dtype=torch.float32)
    latent = x.new_empty((m, DOWN))
    _route_gemm[(pairs * ((GATE + DOWN) // block_n),)](
        x,
        weight,
        logits,
        latent,
        m,
        K,
        GATE,
        DOWN,
        block_n,
        num_warps=warps,
        num_stages=stages,
    )
    return logits, latent


def _project(
    x: torch.Tensor,
    packed: torch.Tensor,
    gate: torch.Tensor,
    split: torch.Tensor,
    down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] not in ROWS or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return (
            rocm_bf16x3_router_gemm_dispatch_impl(x, gate, split),
            rocm_unquantized_gemm_impl(x, down),
        )
    if envs.VLLM_ROCM_ML5_ROUTE_GLUE == "triton":
        return route_gemm(x, packed)
    from . import gfx950_route_glue_fly

    return gfx950_route_glue_fly.route_gemm(x, packed)


direct_register_custom_op(
    op_name="ml5_route_gemm",
    op_func=_project,
    fake_impl=lambda x, packed, gate, split, down: (
        x.new_empty((x.shape[0], gate.shape[0]), dtype=torch.float32),
        x.new_empty((x.shape[0], down.shape[0])),
    ),
)
