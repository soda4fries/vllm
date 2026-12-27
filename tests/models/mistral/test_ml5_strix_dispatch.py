# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the Strix GDP state layouts and tree draft selection."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm import envs
from vllm.models.mistral.mistral_large5.amd import gdp, rdna_decode, runner_up, tree4


def test_incompatible_gdp_layouts(monkeypatch):
    monkeypatch.setattr(rdna_decode, "GFX1151", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_ML5_GFX1151_TREE4", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_ML5_GFX1151_GDP_STATELOG", True)
    with pytest.raises(ValueError, match="TREE4 and GDP_STATELOG"):
        tree4.enabled(NS(speculative_config=NS()))


@pytest.mark.parametrize(
    ("layout", "runner_ups"),
    [("linear", 0), ("tree", 0), ("log", 0), ("runner_up", 1), ("log", 1)],
)
def test_single_gdp_writer(monkeypatch, layout, runner_ups):
    monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_RUNNER_UP", str(runner_ups))
    monkeypatch.setattr(rdna_decode, "GFX1151", True)
    monkeypatch.setattr(rdna_decode, "USE_FUSED_DECODE", True)
    calls = {name: Mock() for name in ("linear", "tree", "log", "runner_up")}
    monkeypatch.setattr(runner_up, "gdp_step", calls["runner_up"])
    monkeypatch.setattr(rdna_decode, "gdp_step", calls["linear"])
    monkeypatch.setattr(tree4, "gdp_step", calls["tree"])
    monkeypatch.setitem(
        sys.modules,
        f"{gdp.__package__}.rdna_gdp_statelog_flydsl",
        NS(gdp_step_log=calls["log"]),
    )
    layer = NS(
        tree=object() if layout == "tree" else None,
        use_state_log=layout == "log",
        state_mode=object(),
        local_k_heads=24,
        local_v_heads=24,
        head_k_dim=128,
        head_v_dim=64,
        num_householder=3,
        decay_lower_bound=None,
        A_log=None,
        dt_bias=None,
        kv_cache=(None, object()),
    )
    out = torch.empty(4, 1)
    result = gdp.MistralGDPAttention._decode(
        layer,
        torch.empty(4, 1),
        torch.empty(4, 1),
        torch.arange(4).view(1, 4),
        torch.tensor([0, 4]),
        torch.tensor([2]),
        convolve=False,
        out=out,
    )
    assert result is out
    for name, call in calls.items():
        assert call.call_count == int(layout == name)
    assert calls[layout].call_args.args[4] is layer.kv_cache[1]


@pytest.mark.parametrize("use_pass", [False, True])
@pytest.mark.parametrize("use_shortlist", [False, True])
def test_tree_top_two(monkeypatch, use_pass, use_shortlist):
    from vllm.model_executor.kernels.linear.mixed_precision import (
        rdna_int4_shortlist_gfx1151 as shortlist,
    )
    from vllm.models.mistral.mistral_large5.amd.tree4_runtime import (
        Tree4MTPSpeculator,
    )

    monkeypatch.setattr(envs, "VLLM_ROCM_ML5_GFX1151_DRAFT_PASS", use_pass)
    monkeypatch.setattr(envs, "VLLM_ROCM_ML5_DRAFT_SHORTLIST", use_shortlist)
    monkeypatch.setattr(shortlist, "top2_parts", Mock(return_value="short"))
    monkeypatch.setattr(tree4, "top2_parts", Mock(return_value="full"))
    draft = NS(
        windows=NS(top2=lambda parts, *_: parts),
        model=NS(lm_head=object(), draft_vocab_ids=object(), logits_processor=Mock()),
        current_draft_step=0,
        draft_tokens=None,
    )
    result = Tree4MTPSpeculator.sample_draft(draft, torch.empty(1, 3072))
    assert result == ("short" if use_pass and use_shortlist else "full")
    assert draft.model.logits_processor.call_count == int(result == "full")


@pytest.mark.parametrize("case", ["identical", "different_sign_bit", "unsupported"])
def test_router_requires_exact_copy_at_every_width(monkeypatch, case):
    from vllm.models.mistral.mistral_large5.amd import moe

    packed = torch.zeros(1)
    widths = []

    def twin(x, weight):
        assert weight is packed
        widths.append(len(x))
        if len(x) == 4 and case == "unsupported":
            return None
        if len(x) == 4 and case == "different_sign_bit":
            return torch.tensor([-0.0])
        return torch.tensor([0.0])

    monkeypatch.setitem(
        sys.modules,
        f"{moe.__package__}.rdna_router_gfx1151",
        NS(EXPERTS=2, HIDDEN=3, MAX_ROWS=4, pack_router=lambda _: packed, twin=twin),
    )
    monkeypatch.setattr(
        moe, "fp32_router_gemm_dispatch_impl", lambda *_: torch.tensor([0.0])
    )
    got = moe._pack_exact_router(torch.zeros(2, 3))
    assert got is (packed if case == "identical" else None)
    assert widths == [1, 2, 3, 4]
