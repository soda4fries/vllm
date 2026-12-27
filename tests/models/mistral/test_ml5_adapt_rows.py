# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verify rows: what the host reads and what the target window gets."""

import itertools
import math

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("needs gfx1151", allow_module_level=True)

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.mistral.mistral_large5.amd import adapt_rows, rdna_decode, runner_up


def test_pick_matches_the_full_head():
    gen = torch.Generator("cuda").manual_seed(1)
    vocab = torch.randperm(1024, generator=gen, device="cuda") * 3
    host = torch.zeros((3, 2), pin_memory=True)
    for case in range(200):
        logits = 4 * torch.randn(32, 32, generator=gen, device="cuda")
        if case % 5 == 0:  # a tie between two parts keeps the first row
            part = (int(logits.argmax()) // 32 + 1 + case % 31) % 32
            logits[part, 0] = logits.max()
        best, rows = logits.topk(2, dim=1)
        mass = (logits - best[:, :1]).exp().sum(1, keepdim=True)
        index = rows + 32 * torch.arange(32, device="cuda")[:, None]
        step = torch.tensor(case % 3, dtype=torch.int32, device="cuda")
        out = torch.empty(1, dtype=torch.int64, device="cuda")
        second = torch.zeros(3, dtype=torch.int64, device="cuda")
        adapt_rows._pick[(1,)](
            torch.cat([best, mass], 1),
            index.int(),
            vocab,
            step,
            out,
            second,
            host,
            PARTS=32,
            num_warps=1,
        )
        flat = logits.view(-1)
        torch.accelerator.synchronize()
        first, runner = flat.sort(descending=True, stable=True).indices[:2]
        assert out == vocab[first] and second[case % 3] == vocab[runner]
        want = (flat.topk(2).values - flat.logsumexp(0)).cpu()
        torch.testing.assert_close(host[case % 3], want, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "drafts,runner", [(1, None), (2, None), (3, None), (1, 0), (2, 0), (2, 1)]
)
def test_publish_marks_skipped_drafts(drafts, runner):
    ids = torch.tensor([5, 6, 7, 8, 9], dtype=torch.int32, device="cuda")
    slot = torch.tensor([1, 2, 3, 4], device="cuda")
    host = torch.tensor([1, 2, 3, 4]).pin_memory()
    adapt_rows._publish[(1,)](
        torch.tensor([[11, 12, 13]], device="cuda"),
        torch.tensor([21, 22, 23], device="cuda"),
        ids,
        slot,
        host,
        runner_up.hidden(),
        drafts,
        -1 if runner is None else runner,
        num_warps=1,
    )
    chain = [11, 12, 13][:drafts] + [-1] * (3 - drafts)
    window = chain.copy()
    if runner is not None:
        window[drafts] = 21 + runner
    assert ids.tolist() == [5, *window, 9]
    assert slot.tolist() == [*window, 4]
    assert host.tolist() == [*chain, 4 if runner is None else 21 + runner]
    assert int(runner_up.hidden()) == (0 if runner is None else drafts - runner)
    runner_up.hidden().zero_()


def test_rule_stops_on_weak_drafts():
    def scores(*probs):
        return [math.log(x) for p in probs for x in (p, 0.6 * (1 - p))]

    for mixed in (True, False):
        for options, strong in zip(adapt_rows.rule(mixed, False), ([0.95], [0.99] * 2)):
            assert adapt_rows.choose(scores(*strong), options).runner is None
            assert adapt_rows.choose(scores(0.05, 0.05), options) is None
        first, second = adapt_rows.rule(mixed, True)
        assert adapt_rows.choose(scores(0.35), first).runner == 0
        assert adapt_rows.choose(scores(0.95, 0.5), second).runner == 1


H, DIM = 24, 24 * 128 * 4 + 24 * 64 * 3


def ints(x):
    return torch.tensor(x, dtype=torch.int32, device="cuda")


def released(x, gates, weight, a, bias, conv, state, slots, accepted):
    """One plain window through the released kernels, on copies of the states."""
    conv, state = conv.clone(), state.clone()
    rows, starts = x.shape[0], ints([0, x.shape[0]])
    qkv = causal_conv1d_update(
        x,
        conv,
        weight,
        activation="silu",
        conv_state_indices=slots[:, 0],
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        max_query_len=4,
        out=torch.empty_like(x),
    )
    out = x.new_empty(rows, H, 64)
    rdna_decode.gdp_step(qkv, gates, a, bias, state, slots, out, starts, accepted)
    return out, conv, state


@pytest.mark.parametrize("rows,hide", [(3, 0), (3, 1), (4, 0), (4, 1), (4, 2)])
def test_gdp_window_follows_the_parent(rows, hide):
    gen = torch.Generator("cuda").manual_seed(rows * 10 + hide)

    def normal(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=gen, device="cuda").to(dtype)

    weight, a, bias = normal(DIM, 4), normal(H).float(), normal(H).float()
    slots, parent = ints([[2, 5, 1, 4]]), rows - 2 - hide
    for case in range(20):
        x, gates = normal(rows, DIM), normal(rows, H * 4)
        conv = normal(6, DIM, 6)
        state = 0.1 * normal(6, H, 64, 128, dtype=torch.float32)
        accepted = ints([case % 4 + 1])
        args = (weight, a, bias, conv, state, slots, accepted)
        chain, chain_conv, chain_state = released(x, gates, *args)
        path = [*range(parent + 1), rows - 1]
        own, _, own_state = released(x[path], gates[path], *args)

        runner_up.hidden().fill_(hide)
        new_conv, new_state = conv.clone(), state.clone()
        qkv = runner_up.conv_window(x, weight, new_conv, slots, accepted)
        out = torch.empty_like(chain)
        runner_up.gdp_step(qkv, gates, a, bias, new_state, slots, out, accepted)
        runner_up.hidden().zero_()

        last = rows - 1
        assert torch.equal(out[:last], chain[:last])
        assert torch.equal(out[last], own[-1])
        assert torch.equal(new_conv[2, :, : rows + 2], chain_conv[2, :, : rows + 2])
        order = slots[0].tolist()
        for row in range(last):
            assert torch.equal(new_state[order[row]], chain_state[order[row]])
        assert torch.equal(new_state[order[last]], own_state[order[parent + 1]])


def test_state_log_replays_the_accepted_rows(monkeypatch):
    """One state and a log give the bits of one state per row, over windows of 2 to 4
    rows that accept 1 to 4 tokens, runner-ups included."""
    from vllm.models.mistral.mistral_large5.amd import rdna_gdp_statelog as log
    from vllm.models.mistral.mistral_large5.amd.rdna_gdp_statelog_flydsl import (
        gdp_step_log,
    )

    monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_ADAPT_ROWS", "1")
    monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_RUNNER_UP", "1")
    gen = torch.Generator("cuda").manual_seed(3)

    def normal(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=gen, device="cuda").to(dtype)

    a, bias, accepted = normal(H).float(), normal(H).float(), ints([1])
    slots, conv, words = ints([[2, 5, 1, 4]]), normal(6, DIM, 6), DIM // 2
    order = slots[0].tolist()
    whole = 0.1 * normal(6, H, 64, 128, dtype=torch.float32)
    logged, mode = whole.clone(), log.new_mode(whole, 4)
    layer = [conv.data_ptr(), 6 * words, mode.data_ptr(), mode.stride(0)]
    table = torch.tensor([[*layer, slots.data_ptr()]], device="cuda")
    windows = [(4, 1), (4, 2), (3, 1), (2, 0), (3, 0), (4, 0)]
    for case in range(60):
        rows, hide = windows[(case * 7 + case // 6) % 6]
        x, gates = normal(rows, DIM), normal(rows, H * 4)
        want, out = torch.empty(2, rows, H, 64, device="cuda").to(torch.bfloat16)
        starts, args = ints([0, rows]), (x, gates, a, bias)
        runner_up.hidden().fill_(hide)
        gdp_step_log(*args, logged, mode, slots, out, starts, accepted)
        if rows == 2:
            rdna_decode.gdp_step(*args, whole, slots, want, starts, accepted)
        else:
            runner_up.gdp_step(*args, whole, slots, want, accepted)
        runner_up.hidden().zero_()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))

        count = case % (rows - (hide > 0)) + 1
        if hide and case % 3:
            count = rows - hide
            whole[order[count - 1]] = whole[order[rows - 1]]
            place = ints([count - 1])
            runner_up.commit_states(place, table, rows - 1, words, log=True)
        accepted.fill_(count)
        if case % 5 == 4:
            log.commit(logged, mode, slots, starts, accepted)
            whole[order[0]] = whole[order[count - 1]]
            assert torch.equal(logged[order[0]], whole[order[0]])
            accepted.fill_(1)


def test_extend_only_on_a_hit():
    for parent, count, pick in itertools.product((0, 1), (1, 2, 3), (7, 8)):
        sampled = torch.tensor([[7, 7, 9, 9]], device="cuda")
        accepted, rejected, place = ints([count]), ints([4 - count]), ints([5])
        runner_up._extend[(1,)](
            sampled,
            accepted,
            rejected,
            torch.tensor(pick, device="cuda"),
            torch.tensor([3], device="cuda"),
            place,
            parent,
            num_warps=1,
        )
        hit = count == parent + 1 and pick == 7
        assert int(accepted) == count + hit and int(rejected) == 4 - count - hit
        assert int(place) == (parent + 1 if hit else -1)
        assert (sampled[0, parent + 1] == 3) == hit


@pytest.mark.parametrize("hide", [0, 1, 2])
def test_siblings_leave_the_last_row(hide):
    scores = torch.arange(8.0, device="cuda")
    runner_up.hidden().fill_(hide)
    runner_up._mask_siblings[(1,)](scores, ints([6]), runner_up.hidden(), num_warps=1)
    index = ints([0, 1, 2, 3, 4, 5, -1, -1])
    runner_up._drop_siblings[(1,)](
        index, ints([6]), runner_up.hidden(), K=8, num_warps=2
    )
    runner_up.hidden().zero_()
    gone = {5 - k for k in range(1, hide + 1)}
    assert {i for i in range(8) if scores[i] == -math.inf} == gone
    assert index.tolist() == [-1 if i in gone or i > 5 else i for i in range(8)]


def test_commit_moves_the_row_on_a_hit():
    # Both states share one block per slot, so neither is contiguous over slots.
    slots, words, size = ints([[3, 0, 2, 1]]), 40, 24 * 64 * 128
    for place in (-1, 1, 2):
        block = torch.randn(4, 6 * words + size + 24, device="cuda")
        conv, state = block[:, : 6 * words], block[:, 6 * words : 6 * words + size]
        want = block.clone()
        want_conv = want[:, : 6 * words].view(4, 6, words)
        want_state = want[:, 6 * words : 6 * words + size]
        if place >= 0:
            want_conv[3, 2 + place] = want_conv[3, 2 + 3]
            want_state[slots[0, place]] = state[slots[0, 3]]
        stride = block.stride(0)
        layer = [conv.data_ptr(), stride, state.data_ptr(), stride, slots.data_ptr()]
        table = torch.tensor([layer], device="cuda")
        runner_up.commit_states(ints([place]), table, 3, words, log=False)
        assert torch.equal(block, want)

        rows = torch.arange(4 * 300, dtype=torch.int32, device="cuda").view(4, 300)
        want = rows.clone()
        if place >= 0:
            want[place] = rows[3]
        order = torch.arange(4, device="cuda")
        entry = [rows.data_ptr(), 0, 1200, 1 << 30, 300, order.data_ptr()]
        runner_up._commit_rows[(1,)](
            ints([place]),
            torch.tensor([entry], device="cuda"),
            3,
            BLOCK=256,
            num_warps=2,
        )
        assert torch.equal(rows, want)
