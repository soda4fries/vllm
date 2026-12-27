# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise checks for the gfx1151 decode kernels of one and of 16 requests."""

import pytest
import torch

pytest.importorskip("flydsl")

from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_packed_scales_gfx1151 import (
    pack_scales,
    w1_escapes,
)

gfx1151 = pytest.mark.skipif(not rdna_decode.GFX1151, reason="gfx1151 kernels")


def _weights(experts, device="cpu", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    kw = dict(dtype=torch.uint8, device=device, generator=g)
    out = []
    for n, k in ((4096, 768), (768, 4096)):
        w = torch.randint(0, 256, (experts, n, k // 2), **kw)
        s = torch.randint(119, 122, (experts, n, k // 32), **kw)
        out += [w, s]
    return out


def _unpack(p1, p2):
    word = p1.long() & 0xFFFFFFFF
    word = word[..., 0] | (word[..., 1] << 32)
    base1 = (word >> 48) & 255
    s1 = ((word[..., None] >> (torch.arange(24) * 2)) & 3) + base1[..., None]
    base2 = p2[:, 32].long()
    words = p2[:, :32].long().view(-1, 32, 96, 4, 2)
    words = words[..., 0] | (words[..., 1] << 8)
    codes = (words[..., None] >> (torch.arange(8) * 2)) & 3
    s2 = codes.permute(0, 2, 4, 3, 1).reshape(-1, 768, 128) + base2[..., None]
    return s1, base1 != 0, s2, base2 != 0


def test_pack_scales_round_trip_and_escape():
    w1, s1, w2, s2 = _weights(18)
    s1[3, 7, 5] = 100  # wide row
    s2[17, 13, 9] = 126  # escapes the lane of rows 8-15
    w1[0, 0, 16:32] &= 0x88  # zero block: free exponent
    s1[0, 0, 1] = 0
    p1, p2, kept = pack_scales(w1, s1, w2, s2)
    a, ok1, b, ok2 = _unpack(p1, p2)
    assert kept == 9 and (~ok1).sum() == 1 and (~ok2).sum() == 8
    assert not ok1[3, 7] and not ok2[17, 8:16].any()
    live = torch.ones_like(s1, dtype=torch.bool)
    live[0, 0, 1] = False
    assert ((a == s1) | ~live)[ok1].all() and (b == s2)[ok2].all()


@pytest.mark.parametrize("value", [1, 253, 255])
def test_pack_scales_rejects_exponents_outside_fast_decode(value):
    w1, s1, w2, s2 = _weights(1)
    w1[0, 5] = 0x11
    s1[0, 5, 3] = value
    assert pack_scales(w1, s1, w2, s2) is None


@gfx1151
@pytest.mark.parametrize("rows", [5, 16, 17, 32, 48])
def test_packed_experts_match_released(rows):
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import rdna_mxfp4_experts
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_zskip_gfx1151 import (
        repack_w2_k_major,
    )

    w = _weights(512, "cuda")
    w[1][::3, ::101, 2] = 110
    w[3][::5, ::53, 7] = 110
    km = repack_w2_k_major(w[2], w[3])
    *scales, kept = pack_scales(*w)
    assert kept
    x = torch.randn((rows, 768), device="cuda").to(torch.bfloat16)
    ids = torch.rand((rows, 512), device="cuda").topk(10, -1).indices.int()
    ids[-1, 5:] = -1
    wt = torch.rand((rows, 10), device="cuda")
    ref = rdna_mxfp4_experts(x, *w, ids, wt, 16.0, decode_w2=km)
    out = rdna_mxfp4_experts(x, *w, ids, wt, 16.0, decode_w2=km, decode_scales=scales)
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


@gfx1151
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_packed_experts_m4_match_released(rows):
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import rdna_mxfp4_experts
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_zskip_gfx1151 import (
        repack_w2_k_major,
    )

    w = _weights(512, "cuda")
    w[3][::5, ::53, 7] = 110  # raw W2 lanes
    km = repack_w2_k_major(w[2], w[3])
    *scales, kept = pack_scales(*w)
    assert kept and not w1_escapes(scales[0])
    x = torch.randn((rows, 768), device="cuda").to(torch.bfloat16)
    ids = torch.rand((rows, 512), device="cuda").topk(10, -1).indices.int()
    ids[-1, 5:] = -1
    wt = torch.rand((rows, 10), device="cuda")
    ref = rdna_mxfp4_experts(x, *w, ids, wt, 16.0, decode_w2=km)
    out = rdna_mxfp4_experts(
        x, *w, ids, wt, 16.0, decode_w2=km, decode_scales_m4=scales
    )
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


@gfx1151
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_bf16_router_matches_fp32_router(rows):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        fp32_router_gemm_dispatch_impl,
    )
    from vllm.model_executor.layers.utils import maybe_pad_weight_avoid_cache_aliasing
    from vllm.models.mistral.mistral_large5.amd import rdna_router_gfx1151 as router

    copy = torch.randn((512, 3072), device="cuda").to(torch.bfloat16)
    weight = maybe_pad_weight_avoid_cache_aliasing(copy.float())  # as loaded
    x = torch.randn((rows, 3072), device="cuda").to(torch.bfloat16)
    ref = fp32_router_gemm_dispatch_impl(x, weight, False)
    out = router.router_logits(x, router.pack_router(weight))
    assert torch.equal(ref.view(torch.int32), out.view(torch.int32))
    weight[3, 5] += weight[3, 5] * 2**-20
    assert router.pack_router(weight) is None


@gfx1151
@pytest.mark.parametrize("requests,width", [(1, 4), (3, 4), (16, 2), (12, 4)])
def test_gdp_state_log_matches_snapshots(requests, width):
    from vllm.models.mistral.mistral_large5.amd import rdna_gdp_statelog as log
    from vllm.models.mistral.mistral_large5.amd.rdna_gdp_statelog_flydsl import (
        gdp_step_log,
    )

    heads, rows, dev = 24, requests * width, "cuda"
    g = torch.Generator(dev).manual_seed(0)
    a_log, bias = torch.randn(2, heads, device=dev, generator=g)
    state = 0.05 * torch.randn(rows + 1, heads, 64, 128, device=dev, generator=g)
    slots = torch.randperm(rows, device=dev).add(1).int().view(requests, width)
    logged, mode = state.clone(), log.new_mode(state, width)
    starts = torch.arange(0, rows + 1, width, device=dev, dtype=torch.int32)
    accepted = torch.ones(requests, device=dev, dtype=torch.int32)
    for window in range(9):
        qkv = torch.randn(rows + 1, 16896, device=dev, generator=g).to(torch.bfloat16)
        gates = torch.randn(rows + 1, 96, device=dev, generator=g).to(torch.bfloat16)
        ref, out = torch.empty(2, rows + 1, heads, 64, device=dev).to(torch.bfloat16)
        rdna_decode.gdp_step(
            qkv, gates, a_log, bias, state, slots, ref, starts, accepted
        )
        gdp_step_log(
            qkv, gates, a_log, bias, logged, mode, slots, out, starts, accepted
        )
        assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
        accepted.random_(1, width + 1)
        if window % 4 == 3:
            # What a kernel that reads whole states sees after a fallback.
            first = log.commit(logged, mode, slots, starts, accepted)
            assert (first == 1).all() and not mode.any()
            pick = slots.gather(1, accepted[:, None].long() - 1)[:, 0].long()
            committed = logged[slots[:, 0].long()]
            assert torch.equal(
                state[pick].view(torch.int32), committed.view(torch.int32)
            )
            state[slots[:, 0].long()] = state[pick]
            accepted.fill_(1)


@gfx1151
@pytest.mark.parametrize("rows", [9, 13, 16])
def test_int4_wmma_matches_released(monkeypatch, rows):
    from vllm.model_executor.kernels.linear.mixed_precision import (
        rdna_hybrid_w4a16 as hybrid,
    )

    n, k = 8192, 3072
    w = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device="cuda")
    s = (torch.rand((n, k // 32), device="cuda") * 0.01 + 1e-4).to(torch.bfloat16)
    zp = torch.randint(-(2**31), 2**31 - 1, (n // 8, k // 32), device="cuda").int()
    x = torch.randn((rows, k), device="cuda").to(torch.bfloat16)
    out = []
    for on in "01":
        monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_INT4_WMMA", on)
        y = hybrid._rdna_hybrid_w4a16_apply_impl(x, w, s, zp, None, 40, 32)
        out.append(y.view(torch.int16))
    assert torch.equal(*out)


@gfx1151
@pytest.mark.parametrize("rows", [17, 32, 48])
@pytest.mark.parametrize("padded", [False, True])
def test_route_batch_matches_torch_ops(monkeypatch, rows, padded):
    from vllm.models.mistral.mistral_large5.amd.moe import sigmoid_bias_routing

    logits = (torch.randn((rows, 512), device="cuda") * 8).round() / 4  # ties
    bias = torch.rand(512, device="cuda") * 0.1
    pad = torch.arange(rows, device="cuda") >= rows - 3 if padded else None
    out = []
    for on in "01":
        monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_ROUTE_BATCH", on)
        out.append(
            sigmoid_bias_routing(
                None,
                logits,
                10,
                True,
                router_biases=bias,
                routed_scale=3.16,
                bias_space="score",
                is_padding=pad,
            )
        )
    (w0, i0), (w1, i1) = out
    assert torch.equal(w0.view(torch.int32), w1.view(torch.int32))
    assert torch.equal(i0, i1)
