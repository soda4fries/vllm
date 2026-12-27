# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1201 pair exchange must keep the argmax of the gathered logits."""

from contextvars import ContextVar

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import gfx1201_greedy_gather as gather

WIDTH = 8192


def _first_max(logits):
    """The rejection kernels' rule: NaN reads as -inf, ties take the first."""
    return logits.masked_fill(logits.isnan(), -float("inf")).argmax(dim=-1)


def _rows():
    gen = torch.Generator().manual_seed(1201)
    x = torch.randn(64, 2 * WIDTH, generator=gen)
    x[0, [5, WIDTH + 5]] = 9.0  # tie across ranks
    x[1, [WIDTH - 1, WIDTH]] = 9.0  # tie at the boundary
    x[2, [WIDTH + 7, WIDTH + 9]] = 9.0  # tie inside rank 1
    x[3, :WIDTH] = -float("inf")
    x[4, WIDTH:] = -float("inf")
    x[5] = -float("inf")
    x[6, 3] = float("nan")
    x[7, :WIDTH] = float("nan")
    x[8, WIDTH:] = float("nan")
    x[9] = float("nan")
    x[10, WIDTH + 1] = float("inf")
    x[11] = 0.0
    x[11, WIDTH:] = -0.0
    x[12] = x[12].round()  # many ties
    x[13] = -1.0
    return x


@pytest.fixture
def exchange(monkeypatch):
    monkeypatch.setattr(gather, "greedy_argmax", _first_max)

    def run(x):
        halves = x.split(WIDTH, dim=1)
        halves = [h.contiguous() for h in halves]
        pairs = []
        for half in halves:
            value, index = gather.local_winner(half)
            pairs.append(torch.cat((value.view(torch.int32).long(), index), dim=1))
        monkeypatch.setattr(gather, "_mask_half", ContextVar("t", default=lambda _: 0))
        out = []
        for rank, half in enumerate(halves):
            monkeypatch.setattr(
                gather, "get_tensor_model_parallel_rank", lambda rank=rank: rank
            )
            monkeypatch.setattr(
                gather,
                "tensor_model_parallel_all_gather",
                lambda pair, dim, rank=rank: (
                    torch.cat(pairs) if torch.equal(pair, pairs[rank]) else None
                ),
            )
            out.append(gather.greedy_gather(half))
        return out

    return run


def test_both_ranks_keep_the_global_winner(exchange):
    x = _rows()
    want = _first_max(x)
    for rank, got in enumerate(exchange(x)):
        assert got.shape == x.shape and got.dtype == torch.float32
        assert torch.equal(_first_max(got), want)
        own = slice(rank * WIDTH, (rank + 1) * WIDTH)
        assert torch.equal(got[:, own].view(torch.int32), x[:, own].view(torch.int32))
        peer = got[:, (1 - rank) * WIDTH : (2 - rank) * WIDTH]
        assert ((peer != -float("inf")).sum(1) <= 1).all()


def test_grammar_masks_each_half_before_its_winner(monkeypatch):
    """Masking halves, exchanging, then masking the row == masking the gather."""
    monkeypatch.setattr(gather, "greedy_argmax", _first_max)
    x = _rows()
    rng = np.random.default_rng(1201)
    allowed = rng.random((len(x), 2 * WIDTH)) < 0.3
    allowed[14] = False
    allowed[15, :WIDTH], allowed[16, WIDTH:] = False, False
    allowed[17] = np.arange(2 * WIDTH) == int(_first_max(x)[17])
    bits = np.packbits(allowed, axis=1, bitorder="little").view(np.int32)

    def mask(logits, packed):
        raw = np.unpackbits(packed.copy().view(np.uint8), axis=1, bitorder="little")
        return logits.masked_fill(torch.from_numpy(raw == 0), -float("inf"))

    want = _first_max(mask(x, bits))
    halves = [
        mask(half, gather.half_bitmask(bits, rank))
        for rank, half in enumerate(x.split(WIDTH, dim=1))
    ]
    winners = [gather.local_winner(half) for half in halves]
    for rank, half in enumerate(halves):
        row = gather.winner_row(half, *winners[1 - rank], rank)
        assert torch.equal(_first_max(row), want)
        assert torch.equal(_first_max(mask(row, bits)), want)


def test_winner_ids_match_the_gathered_argmax(monkeypatch):
    monkeypatch.setattr(gather, "greedy_argmax", _first_max)
    x = _rows()
    halves = [h.contiguous() for h in x.split(WIDTH, dim=1)]
    pairs = []
    for half in halves:
        value, index = gather.local_winner(half)
        pairs.append(torch.cat((value.view(torch.int32).long(), index), dim=1))
    monkeypatch.setattr(
        gather, "tensor_model_parallel_all_gather", lambda pair, dim: torch.cat(pairs)
    )
    for half in halves:
        assert torch.equal(gather.global_winner(half), _first_max(x))


def _accept_reference(winners, drafts, starts):
    """`_rejection_kernel`'s greedy branch, one request at a time."""
    out = []
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        tokens = []
        for row in range(a, b):
            tokens.append(winners[row])
            if row + 1 >= b or drafts[row + 1] != winners[row]:
                break
        out.append(tokens)
    return out


@pytest.mark.parametrize("seed", range(20))
def test_accept_greedy_follows_the_rejection_kernel(seed):
    rng = np.random.default_rng(seed)
    steps = int(rng.integers(2, 5))
    counts = rng.integers(1, steps + 1, 16)  # ragged, as in mixed steps
    starts = np.concatenate(([0], counts.cumsum()))
    winners = rng.integers(0, 3, starts[-1])  # few values, many accepts
    drafts = rng.integers(-1, 3, starts[-1])
    sampled, count = gather.accept_greedy(
        torch.from_numpy(winners),
        torch.from_numpy(drafts).int(),
        torch.from_numpy(starts).int(),
        steps,
    )
    assert (sampled.dtype, count.dtype) == (torch.int64, torch.int32)
    assert sampled.shape == (16, steps)
    got = [row[:n].tolist() for row, n in zip(sampled, count, strict=True)]
    assert got == _accept_reference(winners, drafts, starts)


def test_declined_outside_an_eligible_sample_call():
    assert gather._mask_half.get() is None
    assert gather.greedy_gather(torch.zeros(4, WIDTH)) is None


def test_other_layouts_are_declined():
    x = torch.zeros(4, WIDTH)
    token = gather._mask_half.set(lambda local: None)
    assert gather.greedy_gather(x.bfloat16()) is None
    assert gather.greedy_gather(x.t().contiguous().t()) is None
    assert gather.greedy_gather(x[None]) is None
    gather._mask_half.reset(token)


def test_switch_defaults_off(monkeypatch):
    from vllm import envs

    monkeypatch.delenv("VLLM_ROCM_ML5_GFX1201_GREEDY_GATHER", raising=False)
    assert envs.VLLM_ROCM_ML5_GFX1201_GREEDY_GATHER is False
