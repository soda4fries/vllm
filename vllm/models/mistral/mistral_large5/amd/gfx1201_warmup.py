# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-start coverage for the gfx1201 TP2 generation profiles."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@torch.no_grad()
def warm_bf16(model):
    """Use actual local shards, including padded weights, once per launch layout."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_wmma import (
        _CONFIG,
        bf16_linear,
    )

    seen = set()
    eager = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    for layer in model.modules():
        weight = getattr(layer, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
            continue
        if weight.shape not in _CONFIG or weight.stride(1) != 1:
            continue
        n, k = weight.shape
        head = layer is model.lm_head
        if head != (n == 131072):
            continue
        bias = getattr(layer, "bias", None)
        key = (n, k, weight.stride(0), None if bias is None else bias.dtype)
        if key in seen:
            continue
        x = weight.new_zeros((128, k))
        # Outside a forward context the head uses per-M WMMA through M48.
        # Eager Triton specializes M as one, generic or divisible by 16.
        for context, rows in ((None, range(1, 49)), (eager, (1, 2, 16, 128))):
            with override_forward_context(context):
                for m in rows:
                    if bf16_linear(x[:m], weight, bias, head=head) is None:
                        raise RuntimeError(f"Missing BF16 warm-up for {key} M={m}")
        seen.add(key)
    logger.info(
        "R9700 BF16 warm-up complete M1-48 and eager M1-128, shards=%s",
        sorted(seen, key=str),
    )


def wide_mx8_rows(spec: str, budget: int) -> list[int]:
    """Expand an explicit set of wide prefill sizes before allocating scratch."""
    rows = set()
    for part in spec.split(","):
        first, sep, last = part.partition("-")
        lo = int(first)
        hi = int(last) if sep else lo
        if not 48 < lo <= hi <= budget:
            raise ValueError(f"Invalid wide GDP warm-up range {part} for {budget=}")
        rows.update(range(lo, hi + 1))
    return sorted(rows)


@torch.no_grad()
def warm_mx8_gdp(gate, spec: str, budget: int) -> None:
    """Compile the actual late16 wide kernels without padding any live request."""
    from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import (
        rdna_mx8_linear,
    )

    rows = wide_mx8_rows(spec, budget)
    weight, scales = gate.weight, gate.weight_scale
    x = weight.new_zeros((rows[-1], weight.shape[1]), dtype=torch.bfloat16)
    # The wide FlyDSL factory specializes on exact M, including partial tiles.
    for m in rows:
        if (
            rdna_mx8_linear(x[:m], weight, scales, head=False, decode_graph=False)
            is None
        ):
            raise RuntimeError(f"Missing late16 MX8 GDP prefill M={m}")
    logger.info(
        "R9700 late16 MX8 GDP warm-up complete, %d widths M=%s", len(rows), spec
    )


@torch.no_grad()
def warm_conv(state, weight, num_spec):
    """Compile the GDP prefill convolution after binding the actual page layout."""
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
    # Compacted prefill indices have unit stride. A pure prefill can
    # instead use column zero of the MTP block table. Pass the real state
    # for its HIP pointer range and page stride, but never launch on it.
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
    logger.info_once(
        "R9700 GDP conv warm-up complete, state stride=%s, slot strides=1/%d",
        state.stride(),
        1 + num_spec,
        scope="process",
    )


@torch.no_grad()
def warm_ar_experts(layer, *, k_major: bool):
    """Prime both sort/WMMA tiles with local weights and private scratch."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.speculative_config is not None:
        return
    if k_major:
        from .rdna_mxfp4_zskip_gfx1201 import grouped_wmma_zskip as run
    else:
        from .rdna_mxfp4_wmma import grouped_wmma as run

    w1 = layer.w13_weight
    x = w1.new_zeros((48, 768), dtype=torch.bfloat16)
    ids = torch.arange(480, dtype=torch.int32, device=x.device).reshape(48, 10)
    weights = x.new_full((48, 10), 0.1, dtype=torch.float32)
    # Sort and W1 specialize at 16/48 routes per tile. W2 also has a
    # direct M1 variant. Use valid, distinct expert IDs in each row.
    for rows in (1, 16, 48):
        run(
            x[:rows],
            w1,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            ids[:rows],
            weights[:rows],
            16.0,
        )
    logger.info_once(
        "R9700 AR expert warm-up complete M1-48, tiles=16/48, K-major=%s",
        k_major,
        scope="process",
    )
