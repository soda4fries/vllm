# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for the ROCm Mistral 5 Gated DeltaProduct path."""

import itertools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.models.mistral.mistral5.amd import gdp
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_offsets

needs_rocm = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="requires ROCm Triton kernels"
)


@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_log_decay_fp32(lower_bound: float | None) -> None:
    logits = torch.tensor([[-15.0, 100.0], [1.0, 0.1]], dtype=torch.bfloat16)
    a_log = torch.tensor([0.3, 0.5])
    dt_bias = torch.tensor([-1.0, -0.5])
    expected = -a_log.exp() * F.softplus(logits.float() + dt_bias)
    if lower_bound is not None:
        expected = expected.clamp_min(lower_bound)
    torch.testing.assert_close(
        gdp.compute_log_decay(a_log, logits, dt_bias, lower_bound), expected
    )


@pytest.mark.parametrize("dim_first", [False, True])
def test_state_shape_with_mtp_history(
    monkeypatch: pytest.MonkeyPatch, dim_first: bool
) -> None:
    monkeypatch.setattr(gdp, "is_conv_state_dim_first", lambda: dim_first)
    config = SimpleNamespace(
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
    )
    shape = gdp.MistralGDPAttention.state_shape(config, tp_size=4, num_spec=3)
    assert shape == ((1792, 6) if dim_first else (6, 1792), (4, 64, 128))
    cache = SimpleNamespace(mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto")
    assert gdp.MistralGDPAttention.state_dtype(torch.bfloat16, cache) == (
        torch.bfloat16,
        torch.float32,
    )


def _inputs(
    tokens: int, updates: int, qk_heads: int, v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Slices from a single projection give the non-dense token strides used
    # by the model. The real Mistral 5 key and value head dimensions are 128/64.
    device = "cuda"
    columns = [qk_heads * 128, qk_heads * updates * 128, v_heads * updates * 64]
    packed = torch.randn(tokens, sum(columns) + 32, dtype=torch.bfloat16, device=device)
    q, k, v, _ = packed.split([*columns, 32], dim=-1)
    logits = torch.randn(tokens, v_heads * (1 + updates), device=device)
    decay, beta = logits.split([v_heads, v_heads * updates], dim=-1)
    return (
        q.unflatten(-1, (qk_heads, 128)),
        k.unflatten(-1, (qk_heads, updates, 128)),
        v.unflatten(-1, (v_heads, updates, 64)),
        -0.4 * F.softplus(decay),
        beta.unflatten(-1, (v_heads, updates)).sigmoid(),
    )


def _reference_window(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct FP32 Householder recurrence, including each token's snapshot."""
    state = initial_state.float()
    if not q.size(0):
        return state.new_empty(0, *v.shape[1::2]), state.new_empty(0, *state.shape)
    heads_per_qk = v.size(1) // q.size(1)
    q, k = [
        (
            x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        ).repeat_interleave(heads_per_qk, dim=1)
        for x in (q, k)
    ]
    outputs, states = [], []
    for t in range(q.size(0)):
        state = state * g[t, :, None, None].exp()
        for u in range(k.size(2)):
            key = k[t, :, u, None, :]
            residual = v[t, :, u].float() - (state * key).sum(-1)
            state = state + (residual * beta[t, :, u, None])[:, :, None] * key
        states.append(state)
        outputs.append((state * q[t, :, None, :]).sum(-1) * q.size(-1) ** -0.5)
    return torch.stack(outputs), torch.stack(states)


@needs_rocm
@pytest.mark.parametrize(("updates", "qk_heads"), [(1, 2), (3, 1), (3, 2)])
@torch.inference_mode()
def test_prefill_packed_householder(updates: int, qk_heads: int) -> None:
    # Includes an empty sequence and an expanded sequence crossing a FLA chunk.
    offsets = [0, 5, 5, 72]
    inputs = _inputs(offsets[-1], updates, qk_heads, v_heads=2)
    initial_state = 0.05 * torch.randn(3, 2, 64, 128, device="cuda")
    output, final = gdp.gated_delta_net_prefill(
        *inputs,
        initial_state,
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        query_lens_cpu=[1, 5, 0, 67, 0],
        first_prefill=1,
    )

    ref_output, ref_state = [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), initial_state[i]
        )
        ref_output.append(out)
        ref_state.append(snapshots[-1] if end > start else initial_state[i])
    torch.testing.assert_close(
        output.float(), torch.cat(ref_output), atol=3e-3, rtol=2e-2
    )
    torch.testing.assert_close(final, torch.stack(ref_state), atol=5e-3, rtol=3e-2)


@needs_rocm
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("speculative", [False, True])
@torch.inference_mode()
def test_decode_updates_padded_pool(
    state_dtype: torch.dtype, speculative: bool
) -> None:
    offsets = [0, 3, 5, 5] if speculative else [0, 1, 2, 2]
    rows = [[1, 4, 5], [2, 3, 6], [0, 0, 0]] if speculative else [[1], [2], [0]]
    accepted = [2, 3, 1] if speculative else None
    tokens = offsets[-1] + 2
    inputs = _inputs(tokens, updates=3, qk_heads=1, v_heads=2)
    # Simulate page padding: the pool rows are separated by an unused interval.
    backing = 0.05 * torch.randn(16, 2, 64, 128, device="cuda", dtype=state_dtype)
    original = backing.clone()
    pool = backing[::2]
    output = gdp.gated_delta_net_decode(
        *inputs,
        pool,
        torch.tensor(rows, device="cuda", dtype=torch.int32),
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        None
        if accepted is None
        else torch.tensor(accepted, device="cuda", dtype=torch.int32),
    )

    expected = original.clone()
    expected_output = torch.zeros_like(output.float())
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        read_slot = rows[i][0 if accepted is None else accepted[i] - 1]
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), original[2 * read_slot]
        )
        expected_output[start:end] = out
        for j, snapshot in enumerate(snapshots):
            expected[2 * rows[i][j]] = snapshot.to(state_dtype)
    torch.testing.assert_close(output.float(), expected_output, atol=8e-4, rtol=4e-3)
    torch.testing.assert_close(backing, expected, atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(backing[1::2], original[1::2], atol=0, rtol=0)
    torch.testing.assert_close(backing[0], original[0], atol=0, rtol=0)


@needs_rocm
@pytest.mark.parametrize("heads", [12, 24])
@pytest.mark.parametrize("lengths", [[1, 67, 300], [8192]])
@torch.inference_mode()
def test_gfx950_prefill_matches_triton(lengths: list[int], heads: int) -> None:
    """The FlyDSL prefill must reproduce causal_conv1d_fn + FLA bit for bit."""
    from vllm.models.mistral.mistral5.amd.gdp_prefill_gfx950 import (
        gdp_prefill_gfx950,
        gdp_prefill_gfx950_supported,
    )

    torch.manual_seed(0)
    n, tokens = len(lengths), sum(lengths)
    conv_dim = heads * 704
    starts = torch.tensor(
        [0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32
    )
    # A slice of a wider projection gives the model's non-dense token stride.
    x = torch.randn(tokens, conv_dim + 64, device="cuda", dtype=torch.bfloat16)
    x = x[:, :conv_dim]
    weight = 0.5 * torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(1, 2 * n, 2, device="cuda", dtype=torch.int32)
    has_state = torch.arange(n, device="cuda") % 2 == 0
    conv_state = torch.randn(
        2 * n + 1, conv_dim, 3, device="cuda", dtype=torch.bfloat16
    )
    ssm_state = 0.05 * torch.randn(2 * n + 1, heads, 64, 128, device="cuda")
    g = -0.4 * F.softplus(torch.randn(tokens, heads, device="cuda"))
    beta = torch.randn(tokens, heads, 3, device="cuda").sigmoid()

    expected_conv, expected_ssm = conv_state.clone(), ssm_state.clone()
    mixed = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        bias=None,
        conv_states=expected_conv,
        query_start_loc=starts,
        cache_indices=slots,
        has_initial_state=has_state,
    ).transpose(0, 1)
    q, k, v = mixed.split([heads * 128, heads * 384, heads * 192], dim=-1)
    initial_state = expected_ssm[slots].masked_fill(~has_state[:, None, None, None], 0)
    expected, final_state = gdp.gated_delta_net_prefill(
        q.unflatten(-1, (heads, 128)),
        k.unflatten(-1, (heads, 3, 128)),
        v.unflatten(-1, (heads, 3, 64)),
        g,
        beta,
        initial_state,
        starts,
        query_lens_cpu=lengths,
    )
    expected_ssm[slots] = final_state

    output = torch.empty(tokens, heads, 64, device="cuda", dtype=torch.bfloat16)
    assert gdp_prefill_gfx950_supported(x, weight, conv_state, ssm_state, output)
    step_starts, chunk_indices = gdp._prefill_chunks(starts, 3, lengths)
    gdp_prefill_gfx950(
        x,
        weight,
        conv_state,
        g,
        beta,
        ssm_state,
        slots,
        has_state,
        output,
        step_starts,
        chunk_indices,
        prepare_chunk_offsets(step_starts, 64),
    )
    assert torch.equal(output, expected)
    assert torch.equal(ssm_state, expected_ssm)
    assert torch.equal(conv_state, expected_conv)


@needs_rocm
@pytest.mark.parametrize("heads", [12, 24])
@pytest.mark.parametrize("speculative", [False, True])
@torch.inference_mode()
def test_gfx950_decode_step_matches_fla(
    monkeypatch: pytest.MonkeyPatch, heads: int, speculative: bool
) -> None:
    """The decode step follows the FLA recurrence; the window kernel its bits."""
    from vllm.models.mistral.mistral5.amd import gdp_decode_gfx950 as step

    torch.manual_seed(0)
    nseq, window = 6, 4 if speculative else 1
    tokens = nseq * window
    qkv = torch.randn(tokens, heads * 704, device="cuda", dtype=torch.bfloat16)
    gates = torch.randn(tokens, heads * 4, device="cuda", dtype=torch.bfloat16)
    a_log = 0.3 * torch.randn(heads, device="cuda")
    dt_bias = torch.randn(heads, device="cuda")
    pool = 0.05 * torch.randn(1 + nseq * window, heads, 64, 128, device="cuda")
    slots = torch.arange(1, 1 + tokens, device="cuda", dtype=torch.int32)
    slots = slots.view(nseq, window)
    starts = torch.arange(0, tokens + 1, window, device="cuda", dtype=torch.int32)
    accepted = (
        torch.randint(1, window + 1, (nseq,), device="cuda", dtype=torch.int32)
        if speculative
        else None
    )

    def run(state: torch.Tensor) -> torch.Tensor:
        out = qkv.new_empty(tokens, heads, 64)
        step.gdp_step(qkv, gates, a_log, dt_bias, state, slots, out, starts, accepted)
        return out

    expected_state = pool.clone()
    q, k, v = qkv.split([heads * 128, heads * 384, heads * 192], dim=-1)
    decay, beta = gates.split([heads, heads * 3], dim=-1)
    expected = gdp.gated_delta_net_decode(
        q.unflatten(-1, (heads, 128)),
        k.unflatten(-1, (heads, 3, 128)),
        v.unflatten(-1, (heads, 3, 64)),
        gdp.compute_log_decay(a_log, decay, dt_bias, None),
        beta.unflatten(-1, (heads, 3)).float().sigmoid(),
        expected_state,
        slots,
        starts,
        accepted,
    )
    triton_state = pool.clone()
    with monkeypatch.context() as m:
        m.setattr(step.window, "supported", lambda *args: False)
        triton_out = run(triton_state)
    torch.testing.assert_close(triton_out, expected, atol=8e-4, rtol=4e-3)
    torch.testing.assert_close(triton_state, expected_state, atol=2e-3, rtol=1e-2)
    if speculative:
        window_state = pool.clone()
        assert torch.equal(run(window_state), triton_out)
        assert torch.equal(window_state, triton_state)


@needs_rocm
@pytest.mark.parametrize(("nseq", "steps"), [(16, 4), (64, 2)])
@torch.inference_mode()
def test_gfx950_window_convolution_matches_conv1d_update(nseq: int, steps: int):
    """Both window convolution kernels give causal_conv1d_update's bits."""
    from vllm.models.mistral.mistral5.amd import gdp_decode_gfx950 as step

    torch.manual_seed(0)
    heads, dim, tokens = 24, 16896, nseq * steps
    qkv = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    gates = torch.randn(tokens, heads * 4, device="cuda", dtype=torch.bfloat16)
    a_log = 0.3 * torch.randn(heads, device="cuda")
    dt_bias = torch.randn(heads, device="cuda")
    weight = 0.5 * torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16)
    conv = torch.randn(
        1 + tokens, steps + 2, dim, device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)
    pool = 0.05 * torch.randn(1 + tokens, heads, 64, 128, device="cuda")
    slots = torch.arange(1, 1 + tokens, device="cuda", dtype=torch.int32)
    slots = slots.view(nseq, steps)
    starts = torch.arange(0, tokens + 1, steps, device="cuda", dtype=torch.int32)
    accepted = torch.randint(1, steps + 1, (nseq,), device="cuda", dtype=torch.int32)

    expected_conv = conv.clone()
    mixed = gdp.causal_conv1d_update(
        qkv,
        expected_conv,
        weight,
        activation="silu",
        conv_state_indices=slots[:, 0],
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        max_query_len=steps,
        out=torch.empty_like(qkv),
    )
    expected_state = pool.clone()
    expected = qkv.new_empty(tokens, heads, 64)
    step.window.gdp_step_window(
        mixed, gates, a_log, dt_bias, expected_state, slots, expected, starts, accepted
    )

    fused_conv, fused_state = conv.clone(), pool.clone()
    out, _ = step.convolve_windows(
        qkv, fused_conv, weight, gates, a_log, dt_bias, fused_state, slots, starts,
        accepted,
    )  # fmt: skip
    assert out is not None
    assert torch.equal(out, expected)
    assert torch.equal(fused_state, expected_state)
    assert torch.equal(fused_conv, expected_conv)

    alone_conv = conv.clone()
    alone = torch.empty_like(qkv)
    args = (qkv, alone_conv, weight, slots, starts, accepted, alone)
    assert step.window_conv.supported(*args)
    step.window_conv.run(*args)
    assert torch.equal(alone, mixed)
    assert torch.equal(alone_conv, expected_conv)
