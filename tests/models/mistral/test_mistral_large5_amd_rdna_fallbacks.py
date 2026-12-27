# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default-off replacements for RDNA decode fallbacks must keep every bit."""

import pytest
import torch

from vllm import ir
from vllm.models.mistral.mistral_large5.amd import is_rdna
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.platforms import current_platform

rdna = pytest.mark.skipif(
    not (current_platform.is_rocm() and is_rdna()), reason="requires RDNA"
)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@rdna
@pytest.mark.parametrize("width", [768, 3072])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 6, 9, 16, 24, 33, 48])
def test_draft_norms_match_aten(width, rows):
    from vllm.models.mistral.mistral_large5.amd import rdna_draft_exact as exact

    gen = torch.Generator("cuda").manual_seed(rows * width)

    def rand(scale):
        x = torch.randn(rows, width, device="cuda", generator=gen)
        return (x * scale).bfloat16()

    weight = rand(1)[0] * 0.1 + 1
    for case, scale in enumerate((0.02, 1, 30, 1, 1, 1, 1e-39)):
        x, residual = rand(scale), rand(3)
        if case == 3:
            x[0, 7] = float("nan")
        elif case == 4:
            x[-1, 9] = float("inf")
        elif case == 5:
            x.zero_()
            residual.zero_()
        want = ir.ops.rms_norm(x, weight, 1e-5)
        assert _same(want, exact.rms_norm_exact(x, weight, 1e-5))
        want = ir.ops.fused_add_rms_norm(x.clone(), residual.clone(), weight, 1e-5)
        got = exact.rms_norm_exact(x, weight, 1e-5, residual)
        assert all(_same(a, b) for a, b in zip(want, got, strict=True))


@rdna
def test_draft_relu2_matches_aten_on_every_input():
    from vllm.models.mistral.mistral_large5.amd import rdna_draft_exact as exact

    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
    x = bits.to(torch.int16).view(torch.bfloat16).view(16, 4096)
    assert _same(clamped_relu2(x, 16.0), exact.clamped_relu2_exact(x, 16.0))


@pytest.mark.parametrize("width", [768, 3072])
def test_block_width_follows_aten_up_to_48_rows(width):
    from vllm.models.mistral.mistral_large5.amd.rdna_draft_exact import (
        aten_block_width,
    )

    got = [aten_block_width(width, rows) for rows in (1, 2, 4, 8, 16, 48)]
    wide = [512, 256, 128, 64, 32, 32]
    assert got == (wide if width == 3072 else [128, 128, 128, 64, 32, 32])


@pytest.mark.parametrize("rows", [1, 4, 9, 12, 15, 16, 27, 36, 45, 48])
def test_selected_rows_keep_the_split_count_of_their_batch(monkeypatch, rows):
    """The heuristic must not move when it became a function of its own."""
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa_triton as mqa

    monkeypatch.setattr(mqa, "num_compute_units", lambda index: 64)
    monkeypatch.setattr(mqa, "GFX1201", True)
    monkeypatch.setattr(mqa, "GFX1151", False)
    got = mqa.default_num_splits(rows, 8, 2048, 0, fp8=False)
    assert got == {1: 16, 4: 16, 9: 4, 12: 4, 15: 4, 16: 4}.get(
        rows, 2 if rows < 33 else 1
    )
    assert mqa.default_num_splits(rows, 8, 2048, 0, fp8=True) == 16


@rdna
@pytest.mark.parametrize("rows", [4, 12, 36, 45, 48])
def test_selected_rows_keep_the_norm_order_of_their_batch(rows):
    from vllm.models.mistral.mistral_large5.amd import rdna_draft_exact as exact

    gen = torch.Generator("cuda").manual_seed(rows)
    x = torch.randn(rows, 3072, device="cuda", generator=gen).bfloat16()
    y = torch.randn(rows, 3072, device="cuda", generator=gen).bfloat16()
    weight = torch.randn(3072, device="cuda", generator=gen).bfloat16()
    want = ir.ops.fused_add_rms_norm(x.clone(), y.clone(), weight, 1e-5)
    keep = torch.arange(2, rows, 3, device="cuda")
    with exact.batch_rows(rows):
        got = exact.rms_norm_exact(x[keep], weight, 1e-5, y[keep])
    assert all(_same(a[keep], b) for a, b in zip(want, got, strict=True))


@pytest.mark.parametrize(
    "name",
    [
        "VLLM_ROCM_ML5_RDNA_DRAFT_EXACT",
        "VLLM_ROCM_ML5_GFX1201_ROUTER_DECODE",
        "VLLM_ROCM_ML5_GFX1201_DRAFT_ROWS",
    ],
)
def test_switches_default_off(monkeypatch, name):
    from vllm import envs

    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) is False
