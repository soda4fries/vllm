# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which prefill batches take the fused gfx950 GDP kernels."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import gdp, rdna_decode

HEADS, UPDATES = 24, 3


class Took(Exception):
    pass


def took(name):
    def path(*args, **kwargs):
        raise Took(name)

    return path


def path_of(lengths):
    tokens = sum(lengths)
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    metadata = NS(
        prefill_state_indices=torch.arange(len(lengths)),
        prefill_query_start_loc=starts,
        prefill_has_initial_state=torch.zeros(len(lengths), dtype=torch.bool),
        num_prefills=len(lengths),
        num_prefill_tokens=tokens,
    )
    layer = NS(
        kv_cache=(None, None),
        local_k_heads=HEADS,
        local_v_heads=HEADS,
        num_householder=UPDATES,
        head_k_dim=128,
        head_v_dim=64,
        _gates=lambda x: (None, None),
    )
    x = torch.zeros(tokens, 1)
    with pytest.raises(Took) as path:
        gdp.MistralGDPAttention._prefill_fused(layer, metadata, x, x, x, None, None)
    return path.value.args[0]


@pytest.mark.parametrize("short", ["0", "1"])
def test_short_batches_need_the_switch(monkeypatch, short):
    monkeypatch.setenv("VLLM_ROCM_ML5_GFX950_GDP_PREFILL", "1")
    monkeypatch.setenv("VLLM_ROCM_ML5_SHORT_GDP_PREFILL", short)
    monkeypatch.setattr(rdna_decode, "GFX950", True)
    monkeypatch.setattr(rdna_decode, "INVARIANT", False)
    monkeypatch.setattr(
        gdp, "_gfx950_flydsl_fused", lambda: (took("fused"), lambda *a, **kw: True)
    )
    monkeypatch.setattr(gdp, "gdp_conv_prep", took("release"))
    expected = "fused" if short == "1" else "release"
    for lengths in ([1], [2], [1, 1], [43, 1], [255]):
        assert path_of(lengths) == expected
    assert path_of([256]) == path_of([1, 255]) == "fused"


@pytest.mark.parametrize("tokens", [1, 2, 3, 64])
@pytest.mark.parametrize("flag", ["SHORT_PROMPT_FIX", "SHORT_GDP_PREFILL"])
def test_expanded_gates_are_contiguous_steps(tokens, monkeypatch, flag):
    """The Triton kernels index raw rows, so a strided view gives wrong states."""
    g, beta = torch.rand(tokens, HEADS), torch.rand(tokens, HEADS, UPDATES)
    _, original = gdp._expand_gates(g, beta)
    assert original.stride() == beta.transpose(1, 2).reshape(1, -1, HEADS).stride()
    monkeypatch.setenv("VLLM_ROCM_ML5_" + flag, "1")
    decay, strength = gdp._expand_gates(g, beta)
    assert decay.is_contiguous() and strength.is_contiguous()
    for update in range(UPDATES):
        assert torch.equal(strength[0, update::UPDATES], beta[..., update])
        expected = g if update == 0 else torch.zeros_like(g)
        assert torch.equal(decay[0, update::UPDATES], expected)
