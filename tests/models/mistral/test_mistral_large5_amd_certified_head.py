# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression checks for the greedy Strix target head."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.lossless_pack.format import RAW, decode, encode
from vllm.models.mistral.mistral_large5.amd.certified_head_strix import (
    StrixCertifiedHead,
    build_proxy,
    eligible,
    optional_head,
    plain_projection,
    standard_verification,
)


def _proxy(w):
    codes, scales, radius = build_proxy(w, chunk_rows=3)
    q = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(1).float() - 8
    return q * scales.float().repeat_interleave(32, dim=1), radius


def _reference(w, x, capacity):
    """Independent FP64 oracle for the survivor union over the real INT4 bytes."""
    proxy, radius = _proxy(w)
    full = (x.double() @ w.double().T).float()
    a = (x.double() @ proxy.double().T).float()
    norm = x.double().norm(dim=-1, keepdim=True)
    if not torch.isfinite(a).all() or (norm < 2**-24).any() or (norm > 2**48).any():
        return full, True
    seed = a.argmax(-1, keepdim=True)
    upper = a.double() + norm * radius
    keep = (upper >= full.gather(1, seed)).any(dim=0)
    if keep.sum() > capacity:
        return full, True
    return full.masked_fill(~keep, -torch.inf), False


@pytest.mark.parametrize("m", range(1, 5))
def test_one_ulp_winner_and_exact_tie_in_padded_escape_blocks(m):
    w = torch.zeros(12, 3136, dtype=torch.bfloat16)[:, :3072]
    w[0, 0] = w[5, 0] = w[11, 0] = 1
    w[5, 1] = w[11, 1] = 2**-23
    w[2, 64:128] = 1
    w[2, 64] = 2**-15
    w[7, 64:128] = 1
    w[7, 64] = 2**-16
    packed = encode(w, dense_escapes=True, chunk_rows=3)
    assert packed.e[2, 1] != RAW and packed.e[7, 1] == RAW
    assert packed.e[5, 0] == packed.e[11, 0] == RAW
    exact = decode(packed)
    assert torch.equal(exact.view(torch.int16), w.view(torch.int16))
    x = torch.zeros(m, 3072, dtype=torch.bfloat16)
    x[:, :2] = 1
    proxy, radius = _proxy(w)
    assert (x.float() @ proxy.T).argmax(-1).tolist() == [0] * m
    assert radius[3] == 0 and not proxy[3].any()
    out, fallback = _reference(exact, x, 3)
    assert not fallback
    assert out.argmax(-1).tolist() == [5] * m
    assert (out[:, 5] == 1 + 2**-23).all()
    assert torch.equal(out[:, 5], out[:, 11])
    assert torch.isneginf(out[:, 3]).all()


def test_actual_int4_radius_contains_scores_and_zero_rows_can_win():
    gen = torch.Generator().manual_seed(61)
    w = torch.randn(57, 3072, generator=gen).bfloat16()
    w[1::9] = 0
    x = torch.randn(4, 3072, generator=gen).bfloat16()
    proxy, radius = _proxy(w)
    a = x.float() @ proxy.T
    scores = (x.double() @ w.double().T).float()
    assert ((a - scores).abs() <= x.double().norm(dim=1)[:, None] * radius).all()
    w = torch.tensor([[-1], [0], [0], [-2]], dtype=torch.bfloat16).repeat(1, 64)
    out, fallback = _reference(w, torch.ones(1, 64), 2)
    assert not fallback and out.argmax() == 1
    assert out.tolist() == [[-torch.inf, 0, 0, -torch.inf]]


def test_capacity_is_shared_and_overflow_recovers_full_logits():
    w = torch.eye(8, 64, dtype=torch.bfloat16)
    x = w[:4]
    out, fallback = _reference(w, x, 4)
    assert not fallback and torch.isneginf(out[:, 4:]).all()
    out, fallback = _reference(w, x, 3)
    assert fallback and torch.equal(out, torch.eye(4, 8))


@pytest.mark.parametrize("value", [0, 2**-80, torch.nan, torch.inf, -torch.inf])
def test_bad_query_falls_back_for_whole_batch(value):
    w = torch.eye(8, 64, dtype=torch.bfloat16)
    x = w[:2].clone()
    x[1, 1] = value
    out, fallback = _reference(w, x, 4)
    full = (x.double() @ w.double().T).float()
    assert fallback and torch.equal(out.view(torch.int32), full.view(torch.int32))


def test_reload_refreshes_proxy_in_place():
    w = torch.eye(8, 64, dtype=torch.bfloat16)
    packed = encode(w, dense_escapes=True)
    head = StrixCertifiedHead(w, packed)
    assert head.ready and head.valid.item()
    addresses = [t.data_ptr() for t in (head.codes, head.scales, head.radius)]
    w[2].fill_(-3.5)
    head.refresh(w, encode(w, dense_escapes=True, out=packed))
    assert torch.equal(decode(head.packed), w)
    for addr, got, expected in zip(
        addresses, (head.codes, head.scales, head.radius), build_proxy(w), strict=True
    ):
        assert got.data_ptr() == addr and torch.equal(got, expected)
    w[0, 0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        build_proxy(w)


def test_eligibility_tracks_slot_reuse_and_mixed_batches():
    temperatures = np.zeros(8)
    processing = np.zeros(8, dtype=bool)
    prompts = np.zeros(8, dtype=bool)

    def check(slots, *, dims=None, scores=False, masked=False, replay=False):
        return eligible(
            np.array(slots, dtype=np.intp),
            temperatures,
            processing,
            prompts,
            logprobs_dims=dims,
            prompt_scores=scores,
            masked=masked,
            replay=replay,
        )

    assert not check([])
    for state in (temperatures, processing, prompts):
        assert check([6, 2])
        state[6] = 1
        assert not check([2, 6])
        assert check([2])
        state[6] = 0
        assert check([6])
    for dims in ((0, 0), (5, 0), (0, 2)):
        assert not check([6], dims=dims)
    assert not check([6], scores=True)
    assert not check([6], masked=True)
    assert not check([6], replay=True)
    assert check([6])


def test_single_request_grammar_mapping():
    from types import SimpleNamespace

    from vllm.models.mistral.mistral_large5.amd.certified_head_strix import (
        _single_grammar,
    )

    runner = SimpleNamespace(
        batch_sharder=None, structured_outputs_worker=SimpleNamespace(mask_stride=4)
    )
    bits = np.arange(4 * 8192, dtype=np.int32).reshape(4, -1)
    output = SimpleNamespace(structured_output_request_ids=["a"], grammar_bitmask=bits)
    batch = SimpleNamespace(req_ids=["a"], logits_indices=torch.arange(1))
    assert _single_grammar(runner, batch, None) is None
    for m in range(1, 5):
        batch.logits_indices = torch.arange(m)
        assert np.array_equal(_single_grammar(runner, batch, output), bits[:m])
    for ids in (["b"], ["a", "b"], []):
        batch.req_ids = ids
        assert _single_grammar(runner, batch, output) is None
    batch.req_ids = ["a"]
    for invalid in (bits[:3], bits[:, :-1], bits.astype(np.int64)):
        output.grammar_bitmask = invalid
        assert _single_grammar(runner, batch, output) is None
    output.grammar_bitmask = bits
    runner.batch_sharder = object()
    assert _single_grammar(runner, batch, output) is None


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="requires CPU Triton interpreter"
)
def test_seed_threshold_requires_an_allowed_token_at_each_position():
    from vllm.models.mistral.mistral_large5.amd.certified_head_strix import _norms

    x = torch.ones(4, 3072, dtype=torch.bfloat16)
    scores = torch.eye(4)
    xn, thr = torch.empty(4), torch.empty(4)
    flag = torch.tensor([2], dtype=torch.int32)
    ids = torch.tensor([0, 31, 32, 262143], dtype=torch.int32)
    mask = torch.full((4, 8192), -1, dtype=torch.int32)
    for row, token in enumerate(ids.tolist()):
        word, bit = divmod(token, 32)
        mask[row, word] = (1 << 31) - 1 if bit == 31 else -1 - (1 << bit)
        _norms[(4,)](x, scores, xn, thr, flag, ids, mask, M=4, K=3072)
        expected = torch.ones(4)
        expected[row] = -torch.inf
        assert torch.equal(thr, expected)
        mask[row, word] = -1
    _norms[(4,)](x, scores, xn, thr, flag, ids, mask, M=4, K=3072)
    assert torch.equal(thr, torch.ones(4))


@pytest.mark.parametrize("method", ["fly", "synthetic", "block", "future"])
def test_nonstandard_verifier_requires_full_distribution(method):
    # Review witness: FLy accepts draft 9 via entropy despite winner 34.
    drafts = [9, 34, 34]
    scores = torch.linspace(-0.2, 0.0, 35)
    pruned = scores.masked_fill(scores < 0, -torch.inf)
    assert scores.argmax() == pruned.argmax() == drafts[-1]
    assert scores.softmax(0)[drafts[0]] > 0 and pruned.softmax(0)[drafts[0]] == 0
    spec = SimpleNamespace(
        rejection_sample_method=method, enable_adaptive_verification=False
    )
    assert not standard_verification(spec)
    spec.rejection_sample_method = "standard"
    assert standard_verification(spec)
    spec.enable_adaptive_verification = True
    assert not standard_verification(spec)
    assert standard_verification(None)


@pytest.mark.parametrize("kind", ["overflow", "flush", "subnormal", "nan"])
def test_unsafe_projection_envelope_on_load_and_reload(kind):
    w = torch.zeros(4, 64, dtype=torch.bfloat16)
    w[0, 0] = 1
    packed = encode(w, dense_escapes=True)
    head = StrixCertifiedHead(w, packed)
    if kind == "overflow":
        w[0, 0] = w[0, 2] = 2.0**100
        w[1, 2] = -1.5 * 2.0**100
        x = torch.tensor([2.0**28, 0, -(2.0**27)])
        scores = (w[:, :3].float() * x).sum(-1)
        assert scores[0] == torch.inf and scores.argmax() == 0
    elif kind == "flush":
        w[0, 0] = 2.0**-119
    elif kind == "subnormal":
        w.view(torch.int16)[0, 0] = 1
    else:
        w[0, 0] = torch.nan
    assert optional_head(w, packed, 2**30) is None
    assert optional_head(w, packed, 2**30, head) is None
    assert not head.ready and head.valid.item() == 0


def test_unmodified_target_required():
    p = SimpleNamespace(
        scale=1.0,
        soft_cap=None,
        head_dtype=torch.float32,
        logits_as_input=False,
        vocab_size=262144,
        org_vocab_size=262144,
    )
    h = SimpleNamespace(tp_size=1, bias=None)
    assert plain_projection(p, h, lora=None)
    assert not plain_projection(p, h, lora=object())
    assert not plain_projection(p, h, lora=None, embedding_bias=torch.ones(2))
    h.bias = torch.zeros(2)
    assert not plain_projection(p, h, lora=None)
    h.bias = None
    p.scale = 2
    assert not plain_projection(p, h, lora=None)
    p.scale = 1
    p.soft_cap = 1
    raw = torch.tensor([10.0, 11.0])
    assert raw.argmax() == 1 and raw.tanh().argmax() == 0
    assert not plain_projection(p, h, lora=None)


def test_owner_isolation_and_optional_memory_failure(monkeypatch):
    from vllm.models.mistral.mistral_large5.amd import certified_head_strix as ch

    w = torch.eye(4, 64, dtype=torch.bfloat16)
    packed = encode(w, dense_escapes=True)
    a, b = ch.register(w, packed), ch.register(w.clone(), packed)
    a.invalidate()
    assert not a.valid.item() and b.valid.item()
    assert a.valid.data_ptr() != b.valid.data_ptr()
    assert optional_head(w, packed, 1) is None

    def oom(*args, **kwargs):
        if kwargs.get("out") is not None:
            kwargs["out"][0].zero_()
        raise torch.OutOfMemoryError("simulated allocation failure")

    monkeypatch.setattr(ch, "build_proxy", oom)
    assert optional_head(w, packed, 2**30) is None
    assert optional_head(w, packed, 2**30, b) is None
    assert not b.ready and not b.valid.item()
    assert torch.equal(decode(packed), w)


@pytest.mark.parametrize(
    "rep,freq,pres,ok",
    [
        (1.0, 0.0, 0.0, True),
        (1.12, 0.0, 0.0, False),
        (1.0, 0.25, 0.0, False),
        (1.0, 0.0, -0.25, False),
    ],
)
def test_completion_neutrality(rep, freq, pres, ok):
    from vllm.v1.worker.gpu.sample.penalties import use_penalty

    params = SimpleNamespace(
        repetition_penalty=rep, frequency_penalty=freq, presence_penalty=pres
    )
    needs_processing = np.array([use_penalty(params)])
    for dims in (None, (0, 0), (1, 0), (0, 1)):
        result = eligible(
            np.array([0]),
            np.zeros(1),
            needs_processing,
            np.zeros(1, dtype=bool),
            logprobs_dims=dims,
            prompt_scores=False,
            masked=False,
            replay=False,
        )
        # In the worker (0,0) requests a normalized chosen-token score.
        # A null completion field or false chat field maps to None.
        assert bool(result) == (ok and dims is None)
