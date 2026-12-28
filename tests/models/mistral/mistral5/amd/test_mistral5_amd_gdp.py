# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for the ROCm Mistral 5 Gated DeltaProduct path."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.models.mistral.mistral5.amd import gdp
from vllm.platforms import current_platform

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


def _require_gfx1151() -> None:
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")


@torch.inference_mode()
def test_gfx1151_prefill_matches_reference() -> None:
    _require_gfx1151()
    from vllm.models.mistral.mistral5.amd import gdp_prefill_gfx1151

    # Includes an empty sequence and sequences crossing a 16-token chunk.
    offsets = [0, 5, 5, 72]
    inputs = _inputs(offsets[-1], updates=3, qk_heads=2, v_heads=2)
    initial_state = 0.05 * torch.randn(3, 2, 64, 128, device="cuda")
    starts = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    assert gdp_prefill_gfx1151.can_use_gdp_prefill(*inputs, initial_state, starts)
    output, final = gdp_prefill_gfx1151.gdp_prefill(*inputs, initial_state, starts)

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


@torch.inference_mode()
def test_gfx1151_conv_prefill_matches_triton() -> None:
    _require_gfx1151()
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.models.mistral.mistral5.amd import gdp_prefill_gfx1151

    # The fused path covers one TP1 Mistral 5 Nano layer: 24 heads.
    heads, updates, tokens = 24, 3, 300
    columns = [heads * 128, heads * updates * 128, heads * updates * 64]
    dim = sum(columns)
    offsets = [0, 100, 100, tokens]
    starts = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    slots = torch.tensor([3, 1, 4], device="cuda", dtype=torch.int32)
    has_state = torch.tensor([True, False, True], device="cuda")
    x = torch.randn(tokens, dim + 64, device="cuda", dtype=torch.bfloat16)[:, :dim]
    weight = torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16) * 0.5
    conv_state = torch.randn(6, dim, 3, device="cuda", dtype=torch.bfloat16)
    ssm = 0.05 * torch.randn(6, heads, 64, 128, device="cuda")
    logits = torch.randn(tokens, heads * (1 + updates), device="cuda")
    decay, beta = logits.split([heads, heads * updates], dim=-1)
    g = -0.4 * F.softplus(decay)
    beta = beta.unflatten(-1, (heads, updates)).sigmoid()

    ref_conv, ref_ssm = conv_state.clone(), ssm.clone()
    mixed = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        bias=None,
        activation="silu",
        conv_states=ref_conv,
        has_initial_state=has_state,
        cache_indices=slots,
        query_start_loc=starts,
    ).transpose(0, 1)
    q, k, v = mixed.split(columns, dim=-1)
    initial_state = ref_ssm[slots]
    initial_state.masked_fill_(~has_state[:, None, None, None], 0)
    expected, final = gdp.gated_delta_net_prefill(
        q.unflatten(-1, (heads, 128)),
        k.unflatten(-1, (heads, updates, 128)),
        v.unflatten(-1, (heads, updates, 64)),
        g,
        beta,
        initial_state,
        starts,
    )
    ref_ssm[slots] = final

    out = torch.empty(tokens, heads, 64, device="cuda", dtype=torch.bfloat16)
    assert gdp_prefill_gfx1151.try_gdp_conv_prefill(
        x, weight, conv_state, g, beta, ssm, slots, has_state, starts, out
    )
    torch.testing.assert_close(conv_state, ref_conv, atol=0, rtol=0)
    torch.testing.assert_close(out.float(), expected.float(), atol=3e-3, rtol=2e-2)
    torch.testing.assert_close(ssm, ref_ssm, atol=5e-3, rtol=3e-2)


def _require_gfx1201() -> None:
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")


@torch.inference_mode()
def test_gfx1201_prefill_matches_reference() -> None:
    _require_gfx1201()
    from vllm.models.mistral.mistral5.amd import gdp_prefill_gfx1201

    # Includes an empty sequence and sequences crossing a 16-token chunk.
    offsets = [0, 5, 5, 72]
    inputs = _inputs(offsets[-1], updates=3, qk_heads=12, v_heads=12)
    initial_state = 0.05 * torch.randn(3, 12, 64, 128, device="cuda")
    starts = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    assert gdp_prefill_gfx1201.can_use_gdp_prefill(*inputs, initial_state, starts)
    output, final = gdp_prefill_gfx1201.gdp_prefill(*inputs, initial_state, starts)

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


@torch.inference_mode()
def test_gfx1201_prefill_matches_triton() -> None:
    """One TP2 Nano layer (12 heads) against the FLA Triton prefill."""
    _require_gfx1201()
    from vllm.models.mistral.mistral5.amd import gdp_prefill_gfx1201

    offsets = [0, 1000, 1017, 2048]
    inputs = _inputs(offsets[-1], updates=3, qk_heads=12, v_heads=12)
    initial_state = 0.05 * torch.randn(3, 12, 64, 128, device="cuda")
    starts = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    expected, expected_state = gdp.gated_delta_net_prefill(
        *inputs, initial_state, starts
    )
    output, final = gdp_prefill_gfx1201.gdp_prefill(*inputs, initial_state, starts)
    torch.testing.assert_close(output.float(), expected.float(), atol=3e-3, rtol=2e-2)
    torch.testing.assert_close(final, expected_state, atol=5e-3, rtol=3e-2)
