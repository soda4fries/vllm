# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from vllm.models.mistral.mistral_large5.amd import gfx950_draft_shortlist as shortlist
from vllm.models.mistral.mistral_large5.amd import rdna_decode

gfx950 = pytest.mark.skipif(not rdna_decode.GFX950, reason="gfx950 kernels")
V, K = shortlist.V, shortlist.K


def head(rows, scale, tp_rank=0, tp_size=1):
    layer = torch.nn.Module()
    layer.tp_rank, layer.tp_size = tp_rank, tp_size
    layer.weight, layer.weight_scale = rows.t(), scale
    shortlist.attach(layer)
    return layer


@pytest.fixture(scope="module")
def layer():
    g = torch.Generator("cuda").manual_seed(0)
    w = torch.randn((V, K), device="cuda", generator=g).clamp(-4, 4) * 100
    scale = torch.rand((V, 1), device="cuda", generator=g) * 1e-3 + 1e-3
    return head(w.to(torch.float8_e4m3fn), scale)


@gfx950
def test_codes_rank_like_the_weights(layer):
    row = torch.arange(0, V, 997, device="cuda")
    wave, lane = row % shortlist.WAVES, row // shortlist.WAVES
    planes = layer.shortlist_codes[wave, :, lane].view(len(row), -1, 2)
    bits = (planes[..., None] >> torch.arange(32, device="cuda")) & 1
    level = (2 * (bits[:, :, 0] + 2 * bits[:, :, 1]) - 3).flatten(1)
    kept = (layer.weight.t()[row].float() * layer.weight_scale[row])[
        :, layer.shortlist_columns.long()
    ]
    assert torch.equal(level < 0, kept < 0)
    approx = level * layer.shortlist_terms[wave, lane, :1]
    assert (approx - kept).square().sum() / kept.square().sum() < 0.2


@gfx950
def test_greedy_ids(layer):
    rows = layer.weight.t()
    assert shortlist.greedy_ids(layer, rows[:2].bfloat16()) is None
    for r in (0, 1, 63, 64, 4095, 4096, 150000, V - 1):
        assert shortlist.greedy_ids(layer, rows[r : r + 1].bfloat16()).item() == r
    for bad in (float("nan"), float("inf"), 0.0, 3e38):
        x = torch.full((1, K), bad, dtype=torch.bfloat16, device="cuda")
        assert 0 <= shortlist.greedy_ids(layer, x).item() < V


@gfx950
def test_two_ranks_pick_one_row(layer, monkeypatch):
    rows, scale, half = layer.weight.t(), layer.weight_scale, V // 2
    ranks = lambda: [
        head(rows[r * half :][:half], scale[r * half :][:half], r, 2) for r in (0, 1)
    ]
    assert not any(hasattr(h, "shortlist_codes") for h in ranks())
    monkeypatch.setenv("VLLM_ROCM_ML5_TP2_ASSIST", "1")
    heads, sent = ranks(), []
    gather = lambda best, dim: sent.append(best) or torch.cat((sent * 2)[:2])
    monkeypatch.setattr(shortlist, "tensor_model_parallel_all_gather", gather)
    for r in (0, 4095, half - 1, half, 150000, V - 1):
        sent.clear()
        x = rows[r : r + 1].bfloat16()
        shortlist.greedy_ids(heads[0], x)
        assert shortlist.greedy_ids(heads[1], x).item() == r
