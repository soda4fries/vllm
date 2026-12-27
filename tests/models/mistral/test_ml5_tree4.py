# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree windows against the released linear kernels, bit for bit (gfx1151)."""

import itertools
import random
from typing import Literal

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("needs gfx1151", allow_module_level=True)

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.mistral.mistral_large5.amd import rdna_decode, tree4

if not rdna_decode.GFX1151:
    pytest.skip("needs gfx1151", allow_module_level=True)

H, DIM = 24, 24 * 128 * 4 + 24 * 64 * 3


def bits(x):
    return x.contiguous().view(torch.uint8)


def ints(x):
    return torch.tensor(x, dtype=torch.int32, device="cuda")


def path_model(target, drafts, mode):
    """Rows consumed and tokens emitted by following the matching child."""
    parents = {0: [-1, 0, 1, 2], 1: [-1, 0, 1, 0], 2: [-1, 0, 1, 1]}[mode]
    rows = [0]
    while True:
        here = rows[-1]
        for row in range(here + 1, 4):
            if parents[row] == here and drafts[row - 1] == target[here]:
                rows.append(row)
                break
        else:
            return rows, [target[r] for r in rows]


def test_accept_every_case():
    # Includes a runner-up equal to its sibling: the chain match wins.
    cases = 0
    for mode in range(3):
        for target in itertools.product(range(3), repeat=4):
            for drafts in itertools.product(range(3), repeat=3):
                rows, tokens = path_model(target, drafts, mode)
                state, commit = ints([mode, 7]), ints([9])
                out, count, rejected = tree4.accept(
                    torch.tensor(target, device="cuda"),
                    ints([0, *drafts]),
                    state,
                    commit,
                )
                n = int(count)
                runner = mode > 0 and rows[-1] == 3
                assert out[0, :n].tolist() == tokens
                assert n + int(rejected) == 4
                assert state.tolist() == [mode, int(runner)]
                assert int(commit) == (len(rows) - 1 if runner else -1)
                cases += 1
    assert cases == 3 * 3**7


def window(gen):
    x = torch.randn(4, DIM, generator=gen, device="cuda").to(torch.bfloat16)
    gates = torch.randn(4, H * 4, generator=gen, device="cuda").to(torch.bfloat16)
    return x, gates


@pytest.fixture
def layer():
    gen = torch.Generator("cuda").manual_seed(4)
    return dict(
        gen=gen,
        w=(torch.randn(DIM, 4, generator=gen, device="cuda") / 2).to(torch.bfloat16),
        a=torch.randn(H, generator=gen, device="cuda"),
        b=torch.randn(H, generator=gen, device="cuda"),
        conv=torch.randn(6, DIM, 6, generator=gen, device="cuda").to(torch.bfloat16),
        ssm=torch.randn(6, H, 64, 128, generator=gen, device="cuda"),
        slots=ints([[2, 5, 1, 4]]),
    )


def run(layer, conv, ssm, x, gates, accepted, tree):
    starts, accepted = ints([0, 4]), ints([accepted])
    slots = layer["slots"]
    if tree is None:
        mixed = causal_conv1d_update(
            x,
            conv,
            layer["w"],
            activation="silu",
            conv_state_indices=slots[:, 0],
            num_accepted_tokens=accepted,
            query_start_loc=starts,
            max_query_len=4,
            out=torch.empty_like(x),
        )
    else:
        mixed = tree4.conv_window(x, layer["w"], conv, slots, accepted, tree)
    out = torch.empty((4, H, 64), dtype=torch.bfloat16, device="cuda")
    if tree is not None:
        tree4.gdp_step(
            mixed,
            gates,
            layer["a"],
            layer["b"],
            ssm,
            slots,
            out,
            starts,
            accepted,
            tree,
        )
    else:
        rdna_decode.gdp_step(
            mixed, gates, layer["a"], layer["b"], ssm, slots, out, starts, accepted
        )
    return out


def test_gdp_every_parent_and_stop(layer):
    """300 windows. Each path is judged against the same tokens run linearly."""
    conv, ssm = layer["conv"], layer["ssm"]
    linear, forked = (conv.clone(), ssm.clone()), (conv.clone(), ssm.clone())
    slots = layer["slots"][0].tolist()
    accepted, alt, wrong = 1, 0, 0
    paths: list[tuple[int, int | Literal["runner"]]] = [(0, n) for n in (1, 2, 3, 4)]
    paths += [(m, n) for m in (1, 2) for n in (1, 2, 3)]
    paths += [(1, "runner"), (2, "runner")]
    rng = random.Random(4)
    for step in range(300):
        mode, stop = paths[step] if step < len(paths) else rng.choice(paths)
        x, gates = window(layer["gen"])
        lx, lg = x.clone(), gates.clone()
        rows = list(range(4))[: mode if stop == "runner" else stop]
        if stop == "runner":
            lx[mode], lg[mode] = x[3], gates[3]
            rows.append(3)
        n = len(rows)
        want = run(layer, *linear, lx, lg, accepted, None)[:n]
        before = [t.clone() for t in forked]
        got = run(layer, *forked, x, gates, accepted, ints([mode, alt]))[rows]
        assert torch.equal(bits(want), bits(got))
        last = 3 if stop == "runner" else n - 1
        assert torch.equal(linear[1][slots[n - 1]], forked[1][slots[last]])
        history = [n - 1, n, 5 if stop == "runner" else n + 1]
        have = forked[0][slots[0]][:, history]
        assert torch.equal(bits(linear[0][slots[0]][:, n - 1 : n + 2]), bits(have))
        if stop == "runner":  # The wrong parent must show.
            bad = run(layer, *before, x, gates, accepted, ints([3 - mode, alt]))
            wrong += not torch.equal(bits(want[-1]), bits(bad[3]))
        accepted, alt = n, int(stop == "runner")
    assert wrong >= 40


@pytest.mark.parametrize("dst", [-1, 1, 2])
def test_commit_rows(dst):
    cache = torch.randint(0, 255, (5, 64, 528), dtype=torch.uint8, device="cuda")
    hidden = torch.randn(4, 3072, device="cuda").to(torch.bfloat16)
    want, want_hidden = cache.clone(), hidden.clone()
    # The window crosses a page into a lower physical block.
    slots = torch.tensor([3 * 64 + 62, 3 * 64 + 63, 64, 65], device="cuda")
    rows = torch.arange(4, device="cuda")
    entries = [
        tree4.paged_entry(cache, slots),
        (hidden.data_ptr(), 0, 6144, 1 << 30, 1536, rows.data_ptr()),
    ]
    tree4.commit_rows(ints([dst]), torch.tensor(entries, device="cuda"))
    if dst > 0:
        flat = want.view(-1, 528)
        flat[slots[dst]] = flat[slots[3]].clone()
        want_hidden[dst] = want_hidden[3].clone()
    assert torch.equal(cache, want) and torch.equal(bits(hidden), bits(want_hidden))


def test_top2_matches_argmax():
    vocab = torch.randperm(262144, device="cuda")[:65536].sort().values
    top, drafts = tree4.DraftTop2(), torch.zeros(1, 3, dtype=torch.int64, device="cuda")
    for seed in range(20):
        gen = torch.Generator("cuda").manual_seed(seed)
        logits = torch.randn(1, 65536, generator=gen, device="cuda") * 4
        if seed % 3 == 0:  # ties, also for the best score
            logits = logits.round()
        if seed == 5:
            logits[0, 7] = float("nan")
        x = logits.to(torch.bfloat16)
        flat = x[0].float().nan_to_num(nan=-float("inf"))
        first = int(flat.argmax())
        rest = flat.clone()
        rest[first] = -float("inf")
        for step in (0, 1):
            out = top(
                tree4.top2_parts(x), vocab, torch.tensor(step, device="cuda"), drafts
            )
            assert int(out) == int(vocab[first])
            assert int(top.runner[step]) == int(vocab[int(rest.argmax())])
        logp = flat.double().log_softmax(0)
        want = torch.stack((logp[first], logp[int(rest.argmax())])).float()
        assert torch.allclose(top.logp[2:4], want, atol=1e-4)
        mode = int(tree4.window_state()[0])
        torch.accelerator.synchronize()
        assert int(top.host_mode[0]) == mode and mode in (0, 1, 2)
        assert int(drafts[0, 2]) == int(top.runner[1 if mode == 2 else 0])
    tree4.window_state().zero_()
