# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental Mixed-max maps: the dense matrices that Mixed keeps in MXFP8 or
BF16, rounded to 4 to 6 bit MX floats (E2M1, E2M2, E2M3) at load.

The rounded values replace the weight in its loaded format, which holds them
exactly, so prefill and wide batches keep their kernels. Narrow decode reads a
packed copy of the same values in the same sum order.
"""

import functools

import torch

from vllm import envs
from vllm.logger import init_logger

from . import dense_policy

# Map -> group -> weight bits.
MAPS: dict[str, dict[str, int]] = {
    "mx4": {"shared": 4, "attn": 4, "output": 4, "latent": 4},
    "mx46": {"shared": 4, "attn": 6, "output": 6, "latent": 4},
    "mx456": {"shared": 5, "attn": 6, "output": 6, "latent": 5},
    "mx6": {"shared": 6, "attn": 6, "output": 6, "latent": 6},
}
LEAVES = {
    "M": (("output", "self_attn.o_proj"),),
    "*": (("attn", "self_attn.qkv_proj"), ("attn", "self_attn.o_proj")),
    "E": (
        ("shared", "mlp.shared_experts.w1"),
        ("shared", "mlp.shared_experts.w2"),
        ("latent", "mlp.routed_expert_down_proj"),
        ("latent", "mlp.routed_expert_up_proj"),
    ),
}
MANTISSA = {4: 1, 5: 2, 6: 3}


def targets(name: str) -> dict[str, int]:
    """Module path -> weight bits, in block order."""
    bits, out, block = MAPS[name], {}, -1
    for symbol in dense_policy.PATTERN:
        block += symbol in "M*"
        for group, leaf in LEAVES.get(symbol, ()):
            if group in bits:
                out[f"model.layers.{block}.{leaf}"] = bits[group]
    return out


@functools.cache
def _tables(bits: int, device: torch.device):
    """E2Mx magnitudes, round-to-nearest-even boundaries and E4M3FN bytes."""
    m = 1 << MANTISSA[bits]
    grid = [i / m for i in range(m)]
    grid += [2.0**e * (1 + i / m) for e in range(3) for i in range(m)]
    values = torch.tensor(grid, dtype=torch.float32)
    bounds = (values[1:] + values[:-1]) / 2
    # A tie goes to the even code: above an odd code it must round up.
    bounds[1::2] = torch.nextafter(bounds[1::2], torch.zeros(()))
    fp8 = values.to(torch.float8_e4m3fn).view(torch.uint8)
    return tuple(t.to(device) for t in (values, bounds, torch.cat((fp8, fp8 | 128))))


@torch.no_grad()
def round_blocks(source: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [N, K] -> uint8 codes [N, K] and E8M0 scales [N, K / 32].

    Each block takes the power of two with the least squared error among the one
    that covers its peak and both neighbors. The sign is the top code bit.
    """
    n, k = source.shape
    values, bounds, _ = _tables(bits, source.device)
    codes = torch.empty((n, k), dtype=torch.uint8, device=source.device)
    scales = torch.empty((n, k // 32), dtype=torch.uint8, device=source.device)
    for a in range(0, n, 512):
        x = source[a : a + 512].float().view(-1, k // 32, 32)
        mag = x.abs()
        peak = mag.amax(-1)
        exp = torch.where(peak > 0, torch.frexp(peak).exponent + 124, 127)
        best = None
        for shift in (0, -1, 1):
            s = (exp + shift).clamp(8, 240)
            unit = torch.exp2(s.float() - 127)[..., None]
            code = torch.bucketize(mag / unit, bounds)
            err = (values[code] * unit - mag).square().sum(-1)
            if best is None:
                best, pick, scale = err, code, s
            else:
                better = err < best
                best = torch.where(better, err, best)
                pick = torch.where(better[..., None], code, pick)
                scale = torch.where(better, s, scale)
        pick += (x < 0) * len(values)
        codes[a : a + 512] = pick.view(-1, k).to(torch.uint8)
        scales[a : a + 512] = scale.to(torch.uint8)
    return codes, scales


@torch.no_grad()
def store(layer: torch.nn.Module, codes: torch.Tensor, scales: torch.Tensor, bits: int):
    """Write the rounded values into the loaded weight."""
    values, _, fp8 = _tables(bits, codes.device)
    if layer.weight.dtype == torch.bfloat16:
        signed = torch.cat((values, -values))
        unit = torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
        layer.weight.copy_(signed[codes.int()] * unit)
        return
    layer.weight.view(torch.uint8).copy_(fp8[codes.int()])
    layer.weight_scale.copy_(scales)


def _attach(layer, codes, scales, bits: int):
    """Register a gfx1201 decode copy and check it against the owner's kernels."""
    from vllm.model_executor.kernels.linear.mxfp8 import rdna_panel_gfx1201 as panels
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    weight = layer.weight
    n, k = codes.shape
    gen = torch.Generator(device=weight.device).manual_seed(n + bits)
    x = torch.randn((panels.MAX_ROWS, k), generator=gen, device=weight.device)
    x = x.bfloat16()

    def run(m):
        if weight.dtype == torch.bfloat16:
            return rocm_unquantized_gemm_impl(x[:m], weight)
        if weight.dtype == torch.uint8:
            return torch.ops.vllm.ml5_rdna_mx4_gdp(x[:m], weight, layer.weight_scale)
        if n == 9216:
            return torch.ops.vllm.ml5_gfx1201_mx8(
                x[:m], weight, layer.weight_scale, False, True
            )
        return torch.ops.vllm.rdna_mxfp8_linear(x[:m], weight, layer.weight_scale, None)

    released = run(panels.MAX_ROWS)
    panels.register(weight, codes, scales, bits)
    # The first layer of each shape also compiles every decode width.
    key = (n, k, bits)
    rows = (4,) if key in _WARM else range(1, panels.MAX_ROWS + 1)
    _WARM.add(key)
    for m in rows:
        if not torch.equal(run(m).view(torch.int16), released[:m].view(torch.int16)):
            raise RuntimeError(f"gfx1201 panel mismatch {key} M={m}")


_WARM: set[tuple[int, ...]] = set()


@torch.no_grad()
def attach_gdp_panels(model: torch.nn.Module) -> None:
    """Decode copies of the quantized GDP input projections, same bits."""
    if not envs.VLLM_ROCM_ML5_GFX1201_GDP_PANEL:
        return
    count = {4: 0, 8: 0}
    for name in dense_policy.plan(dense_policy.MX4, "gfx1201", 2):
        if not name.endswith(".wqkv_gate"):
            continue
        layer = model.get_submodule(name.removeprefix("language_model."))
        weight = layer.weight
        if weight.dtype == torch.uint8:
            codes, bits = torch.stack((weight & 15, weight >> 4), -1).flatten(1), 4
        elif weight.dtype == torch.float8_e4m3fn:
            codes, bits = weight.view(torch.uint8), 8
        else:
            continue
        _attach(layer, codes, layer.weight_scale, bits)
        count[bits] += 1
    init_logger(__name__).info(
        "gfx1201 GDP decode panels: %d MXFP4, %d MXFP8", count[4], count[8]
    )


@torch.no_grad()
def install(model: torch.nn.Module) -> None:
    """Round every target of the selected map. Runs once, before lossless packing."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )

    name = envs.VLLM_ROCM_ML5_MIXED_MAX
    if name not in MAPS:
        raise ValueError(f"Unknown Mixed-max map {name!r}")
    total = 0
    plan = targets(name)
    for path, bits in plan.items():
        layer = model.get_submodule(path)
        source = layer.weight
        if source.dtype != torch.bfloat16:
            source = dequant_mxfp8_to_bf16(source, layer.weight_scale)
        codes, scales = round_blocks(source, bits)
        store(layer, codes, scales, bits)
        _attach(layer, codes, scales, bits)
        total += codes.numel()
    init_logger(__name__).warning(
        "Mixed-max map %s: %d matrices, %d weights rounded, UNQUALIFIED",
        name, len(plan), total,
    )  # fmt: skip
