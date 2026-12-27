# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strix Mixed-max: rounding, record layout and decode copies."""

from collections import Counter

import pytest
import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.models.mistral.mistral_large5.amd import dense_max
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151

gfx1151 = pytest.mark.skipif(not GFX1151, reason="requires gfx1151")


def test_off_by_default_and_target_counts():
    assert envs.environment_variables["VLLM_ROCM_ML5_MIXED_MAX"]() == "off"
    others = {
        "self_attn.o_proj": 40,
        "self_attn.qkv_proj": 8,
        "mlp.shared_experts.w1": 28,
        "mlp.shared_experts.w2": 28,
        "mlp.routed_expert_down_proj": 28,
        "mlp.routed_expert_up_proj": 28,
    }
    mixed = {"self_attn.wqkv_gate": 32, "mlp.w1": 4, "mlp.w2": 4}
    for name, groups in dense_max.MAPS.items():
        expected = others if "shared" in groups else {}
        expected = expected | (mixed if "gdp" in groups else {})
        found = Counter(p.split(".", 3)[3] for p in dense_max.targets(name))
        assert found == expected


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_rounding_is_exact_in_both_storage_formats(bits):
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(64, 3072, generator=gen) * 0.02).bfloat16()
    x[3, :32] = 0
    x[5, 64:96] = 0
    x[5, 70] = 3.0
    codes, scales = dense_max.round_blocks(x, bits)
    values, _, fp8 = dense_max._tables(bits, x.device)
    unit = torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
    y = torch.cat((values, -values))[codes.int()] * unit
    assert torch.equal(y.bfloat16().float(), y)
    stored = fp8[codes.int()].view(torch.float8_e4m3fn)
    assert torch.equal(stored.float() * unit, y)
    # No representable neighbor at the chosen scale is closer.
    gap = (y - x.float()).abs()
    grid = torch.cat((-values.flip(0), values))
    nearest = (grid * unit[:8, :, None] - x[:8].float()[..., None]).abs().amin(-1)
    assert torch.equal(gap[:8], nearest)


def _source(n, k, bf16, bits, gen):
    layer = torch.nn.Module()
    x = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).bfloat16()
    codes, scales = dense_max.round_blocks(x, bits)
    if bf16:
        layer.weight = torch.nn.Parameter(x, requires_grad=False)
    else:
        fp8 = torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
        layer.weight = torch.nn.Parameter(fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
    dense_max.store(layer, codes, scales, bits)
    return layer, codes, scales


@gfx1151
@pytest.mark.parametrize("bits", [4, 5, 6])
@pytest.mark.parametrize(
    "n,k,bf16",
    [
        (4096, 3072, False),
        (3072, 4096, False),
        (4608, 3072, False),
        (3072, 1536, True),
        (768, 3072, True),
        (3072, 768, True),
        (18432, 3072, True),
        (12288, 3072, False),
        (3072, 12288, False),
    ],
)
def test_copy_matches_the_released_kernel(n, k, bf16, bits):
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx_copy
    from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_gemv
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    gen = torch.Generator("cuda").manual_seed(n + k + bits)
    layer, codes, scales = _source(n, k, bf16, bits, gen)
    w = layer.weight

    def released(x):
        if bf16:
            return rocm_unquantized_gemm_impl(x, w)
        return rdna_gemv(x, w, layer.weight_scale)

    x = torch.randn(7, k, device="cuda", generator=gen).bfloat16()
    rows = range(1, 6 if bf16 else 8)
    want = [released(x[:m]) for m in rows]
    rdna_mx_copy.register(w, codes, scales, bits)
    for m, ref in zip(rows, want):
        copy = rdna_mx_copy.lookup(w, m)
        assert copy is not None
        assert torch.equal(copy(x[:m]).view(torch.int16), ref.view(torch.int16))
    assert rdna_mx_copy.lookup(w, rows.stop) is None
    if not bf16:
        dense = dequant_mxfp8_to_bf16(w, layer.weight_scale)
        eye = torch.eye(k, device="cuda", dtype=torch.bfloat16)[:7]
        assert torch.equal(copy(eye), dense[:, :7].T)
    rdna_mx_copy._COPIES.clear()


@gfx1151
@pytest.mark.parametrize("bits", [4, 5, 6])
def test_gdp_pair_matches_two_released_launches(bits):
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx_copy
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    gen = torch.Generator("cuda").manual_seed(bits)
    layer, codes, scales = _source(18432, 3072, True, bits, gen)
    db = (torch.randn(96, 3072, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(5, 3072, device="cuda", generator=gen).bfloat16()
    want = [
        [rocm_unquantized_gemm_impl(x[:m], w) for w in (layer.weight, db)]
        for m in range(1, 6)
    ]
    rdna_mx_copy.register(layer.weight, codes, scales, bits)
    for m, refs in enumerate(want, 1):
        pair = rdna_mx_copy.lookup(layer.weight, m).gdp_pair(x[:m], db)
        for y, ref in zip(pair, refs):
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    rdna_mx_copy._COPIES.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("bits", [5, 6])
def test_rounding_does_not_depend_on_the_device(bits):
    gen = torch.Generator().manual_seed(bits)
    x = (torch.randn(8192, 3072, generator=gen) * 0.02).bfloat16()
    for a, b in zip(
        dense_max.round_blocks(x, bits), dense_max.round_blocks(x.cuda(), bits)
    ):
        assert torch.equal(a, b.cpu())
