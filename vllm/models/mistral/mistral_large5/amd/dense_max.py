# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental Mixed-max maps on gfx1151: dense matrices rounded to 4 to 6 bit MX
floats (E2M1, E2M2, E2M3) at load. Maps with GDP inputs or dense FFN apply to the
Released tier, the others also to the matrices Mixed keeps in MXFP8 or BF16.

The rounded values replace the weight in its loaded format, which holds them
exactly, so prefill and wide batches keep their kernels. Narrow decode reads a
packed copy of the same values in the same sum order.
"""

import functools
import hashlib
import json

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx_copy
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.utils.torch_utils import direct_register_custom_op

from . import dense_policy

# Map -> group -> weight bits.
MAPS: dict[str, dict[str, int]] = {
    "mx4": {"shared": 4, "attn": 4, "output": 4, "latent": 4},
    "mx46": {"shared": 4, "attn": 6, "output": 6, "latent": 4},
    "mx456": {"shared": 5, "attn": 6, "output": 6, "latent": 5},
    "mx6": {"shared": 6, "attn": 6, "output": 6, "latent": 6},
    # With the 40 matrices that Mixed has in MXFP4: Released tier only.
    "mx6all": dict.fromkeys(("shared", "attn", "output", "latent", "gdp", "dense"), 6),
    "mx6g5": {"shared": 6, "attn": 6, "output": 6, "latent": 6, "gdp": 5, "dense": 6},
    "mx6in": {"gdp": 6, "dense": 6},
}
LEAVES = {
    "M": (("gdp", "self_attn.wqkv_gate"), ("output", "self_attn.o_proj")),
    "-": (("dense", "mlp.w1"), ("dense", "mlp.w2")),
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
            # FP64: near ties must not depend on the device's summation order.
            err = (values[code] * unit - mag).double().square().sum(-1)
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
    """Write the rounded values into the loaded weight and its batch panels."""
    values, _, fp8 = _tables(bits, codes.device)
    if layer.weight.dtype == torch.bfloat16:
        signed = torch.cat((values, -values))
        for a in range(0, len(codes), 2048):  # the load leaves little free memory
            unit = torch.exp2(scales[a : a + 2048].float() - 127)
            rows = signed[codes[a : a + 2048].int()] * unit.repeat_interleave(32, 1)
            layer.weight[a : a + 2048].copy_(rows)
        return
    layer.weight.view(torch.uint8).copy_(fp8[codes.int()])
    layer.weight_scale.copy_(scales)
    if hasattr(layer, "panel_weight"):
        from vllm.model_executor.kernels.linear.mxfp8.rdna import panels

        layer.panel_weight.copy_(panels(layer.weight))
        layer.panel_scale.copy_(panels(layer.weight_scale))


def _gdp_pair(
    x: torch.Tensor, w: torch.Tensor, db: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    x2 = x.reshape(-1, x.shape[-1])
    if (copy := rdna_mx_copy.lookup(w, x2.shape[0])) is not None:
        pair = copy.gdp_pair(x2, db)
    else:
        pair = tuple(rocm_unquantized_gemm_impl(x2, t) for t in (w, decay))
    return tuple(y.view(*x.shape[:-1], -1) for y in pair)


def _gdp_pair_fake(x, w, db, decay):
    return tuple(x.new_empty((*x.shape[:-1], t.shape[0])) for t in (w, decay))


if not hasattr(torch.ops.vllm, "ml5_rdna_mx_gdp_pair"):
    direct_register_custom_op(
        "ml5_rdna_mx_gdp_pair", _gdp_pair, fake_impl=_gdp_pair_fake
    )


class RoundedGdp(UnquantizedLinearMethod):
    """Rounded BF16 GDP input. Narrow batches run its copy and the decay rows in
    one launch."""

    def apply_with_decay(self, layer, x, decay):
        return torch.ops.vllm.ml5_rdna_mx_gdp_pair(
            x, layer.weight, layer._mx_decay_beta, decay.weight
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
    total, digests = 0, {}
    plan = targets(name)
    torch.accelerator.empty_cache()  # the loader's cached blocks can fill the memory
    for path, bits in plan.items():
        layer = model.get_submodule(path)
        source = layer.weight
        if source.dtype == torch.uint8:
            raise ValueError(f"Mixed-max map {name} needs the Released tier: {path}")
        if source.dtype != torch.bfloat16:
            source = dequant_mxfp8_to_bf16(source, layer.weight_scale)
        codes, scales = round_blocks(source, bits)
        store(layer, codes, scales, bits)
        rdna_mx_copy.register(layer.weight, codes, scales, bits)
        total += codes.numel()
        sha = hashlib.sha256(codes.cpu().numpy())
        sha.update(scales.cpu().numpy())
        digests[path] = [bits, sha.hexdigest()]
        if path.endswith(".wqkv_gate"):
            decay = model.get_submodule(path.replace("wqkv_gate", "w_decay_beta"))
            layer._mx_decay_beta = decay.weight.contiguous()
            layer.quant_method = RoundedGdp()
    torch.accelerator.empty_cache()  # leave room for what loads next
    init_logger(__name__).warning(
        "Strix Mixed-max map %s: %d matrices, %d weights rounded, UNQUALIFIED, "
        "sha256 %s",
        name, len(plan), total,
        hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
    )  # fmt: skip
