# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks of the gfx950 certified greedy target head."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import gfx950_certified_head as ch
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950

INF = float("inf")


def _decode(codes, scales):
    """Proxy rows from the lane-ordered nibbles and scales."""
    b, groups = codes.shape[:2]
    nib = (codes.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
    q = torch.where(nib > 7, nib - 16, nib).transpose(1, 2).reshape(b * 64, -1)
    s = scales.transpose(1, 2).reshape(b * 64, groups).float()
    return q.double() * s.repeat_interleave(32, dim=1).double()


@pytest.mark.parametrize("noise", [False, True])
def test_radius_covers_the_released_scores(noise):
    gen = torch.Generator().manual_seed(3)
    w = torch.randn(128, 3072, generator=gen).bfloat16()
    w[5] = 0
    w[:, 32:64] = 0
    w[9, 0] = 40.0
    codes, scales, radius = ch.build_proxy(w, 64, noise=gen if noise else None)
    p = _decode(codes, scales)
    if not noise:
        step = w.float().view(128, -1, 32).abs().amax(-1) / 7
        err = (w.double() - p).abs().view(128, -1, 32).amax(-1)
        assert (err <= step.double() * 0.51).all()
    x = torch.randn(64, 3072, generator=gen).bfloat16()
    gap = (x.float() @ w.float().T).double() - x.double() @ p.T
    bound = x.double().norm(dim=1)[:, None] * radius[0].double()
    assert (gap.abs() <= bound).all()
    assert (radius[1].double() >= p.norm(dim=1)).all()
    assert radius[:, 5].tolist() == [0, 0]


def test_refresh_in_place_and_weight_envelope():
    w = torch.randn(64, 256).bfloat16()
    out = ch.build_proxy(w)
    w[3] = -w[3]
    fresh = ch.build_proxy(w)
    ptr = [t.data_ptr() for t in out]
    assert ch.build_proxy(w, out=out) is not None
    assert ptr == [t.data_ptr() for t in out]
    assert all(torch.equal(a, b) for a, b in zip(out, fresh, strict=True))
    for bad in (INF, float("nan"), 2.0**50, 2.0**-60):
        w[1, 1] = bad
        with pytest.raises(ValueError, match="envelope"):
            ch.build_proxy(w)


def test_eligibility_follows_the_active_slots():
    state = [np.zeros(8), np.zeros(8, dtype=bool), np.zeros(8, dtype=bool)]
    slots = np.array([2, 6])
    assert ch.eligible(slots, *state)
    assert not ch.eligible(np.array([], dtype=np.intp), *state)
    for s in state:
        s[6] = 1
        assert not ch.eligible(slots, *state)
        assert ch.eligible(np.array([2]), *state)
        s[6] = 0


def test_grammar_rows_must_belong_to_the_only_request():
    worker = SimpleNamespace(mask_stride=4)
    runner = SimpleNamespace(structured_outputs_worker=worker)
    batch = SimpleNamespace(req_ids=["a"], logits_indices=torch.arange(4))
    bits = np.full((4, ch.V // 32), -1, dtype=np.int32)
    out = SimpleNamespace(structured_output_request_ids=["a"], grammar_bitmask=bits)
    assert ch.grammar_bits(runner, batch, out) is bits
    batch.logits_indices = torch.arange(5)
    assert ch.grammar_bits(runner, batch, out) is None
    batch.logits_indices = torch.arange(1)
    batch.req_ids = ["b"]
    assert ch.grammar_bits(runner, batch, out) is None
    batch.req_ids = ["a", "b"]
    assert ch.grammar_bits(runner, batch, out) is None
    batch.req_ids = ["a"]
    out.grammar_bitmask = bits[:2]
    assert ch.grammar_bits(runner, batch, out) is None


def test_runner_without_a_ready_head_uses_the_full_head():
    runner = SimpleNamespace(model=SimpleNamespace())
    assert ch.try_sample_logits(runner, None, None, None) is None
    runner.model.certified_head = SimpleNamespace(ready=False)
    assert ch.try_sample_logits(runner, None, None, None) is None


@pytest.mark.skipif(not GFX950, reason="requires gfx950")
@pytest.mark.parametrize("backend", ["flydsl", "triton"])
def test_kept_scores_are_the_released_scores(backend):
    if backend == "flydsl":
        pytest.importorskip("flydsl")
    gen = torch.Generator("cuda").manual_seed(0)
    w = torch.randn(ch.V, ch.K, generator=gen, device="cuda").mul_(0.02).bfloat16()
    w[70000] = w[123]
    # The constructor compares every row of the full mode with torch.mm.
    head = ch.CertifiedHead(w, backend)
    for m in range(1, 5):
        x = torch.randn(m, ch.K, generator=gen, device="cuda").bfloat16()
        x[0] = w[123] * 64
        full = torch.mm(x, w.t(), out_dtype=torch.float32)
        for bad in (None, float("nan"), INF):
            if bad is not None:
                x[-1, 7] = bad
                full = torch.mm(x, w.t(), out_dtype=torch.float32)
            out = head.replay(x, torch.arange(m, device="cuda"))
            kept = ~torch.isneginf(out)
            a, b = out.view(torch.int32), full.view(torch.int32)
            assert torch.equal(a[kept], b[kept])
            if bad is not None:
                assert torch.equal(a, b)
                continue
            assert torch.equal(out.argmax(1), full.argmax(1))
            assert (full < full.amax(1, keepdim=True))[~kept].all()
            assert kept[0, [123, 70000]].all()
            # Forbid the winner of row 0, then allow only a random half.
            bits = np.full((4, ch.V // 32), -1, dtype=np.int32)
            bits[0, 123 // 32] &= ~np.int32(1 << 123 % 32)
            half = np.random.default_rng(m).integers(-(2**31), 2**31, bits.shape)
            for grammar in (bits, half.astype(np.int32)):
                out = head.replay(x, torch.arange(m, device="cuda"), grammar)
                word = torch.from_numpy(grammar[:m]).cuda()
                on = (word[:, :, None] >> torch.arange(32, device="cuda")) & 1
                off = on.view(m, ch.V) == 0
                a, b = (t.masked_fill(off, -INF) for t in (out, full))
                assert torch.equal(a.argmax(1), b.argmax(1))
                kept = ~torch.isneginf(a)
                assert torch.equal(a[kept], b[kept])


@pytest.mark.skipif(not GFX950, reason="requires gfx950")
@pytest.mark.parametrize("backend", ["flydsl", "triton"])
@pytest.mark.parametrize("rank", [0, 1])
def test_half_head_merges_the_released_winner(backend, rank, monkeypatch):
    if backend == "flydsl":
        pytest.importorskip("flydsl")
        from vllm.models.mistral.mistral_large5.amd import (
            gfx950_certified_head_fly as fly,
        )

        modules = [ch, fly]
    else:
        modules = [ch]
    # The peer holds the same rows, so its terms and winners are this rank's own.
    for module in modules:
        monkeypatch.setattr(
            module,
            "tensor_model_parallel_all_gather",
            lambda t, dim=-1: t.repeat(2, *[1] * (t.ndim - 1)),
        )
    gen = torch.Generator("cuda").manual_seed(rank)
    v = ch.V // 2
    w = torch.randn(v, ch.K, generator=gen, device="cuda").mul_(0.02).bfloat16()
    w[70000] = w[123]
    head = ch.CertifiedHead(w, backend, rank)
    for m in range(1, 5):
        x = torch.randn(m, ch.K, generator=gen, device="cuda").bfloat16()
        x[0] = w[123] * 64
        rows = torch.arange(m, device="cuda")
        full = torch.mm(x, w.t(), out_dtype=torch.float32)
        bits = np.full((4, ch.V // 32), -1, dtype=np.int32)
        bits[0, rank * v // 32 + 123 // 32] &= ~np.int32(1 << 123 % 32)
        half = np.random.default_rng(m).integers(-(2**31), 2**31, bits.shape)
        for grammar in (None, bits, half.astype(np.int32)):
            out, want = head.replay(x, rows, grammar), full
            if grammar is not None:
                word = torch.from_numpy(grammar[:m, head.words]).cuda()
                on = (word[:, :, None] >> torch.arange(32, device="cuda")) & 1
                want = full.masked_fill(on.view(m, v) == 0, -INF)
            assert torch.equal(out.argmax(1), want.argmax(1) + rank * v)
            assert torch.equal(out.amax(1), want.amax(1))
            assert (~torch.isneginf(out)).sum(1).eq(1).all()
        x[-1, 7] = float("nan")
        assert head.replay(x, rows)[-1].argmax() == 0
