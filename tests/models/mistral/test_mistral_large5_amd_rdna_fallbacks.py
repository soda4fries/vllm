# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default-off replacements for RDNA decode fallbacks must keep every bit."""

from types import SimpleNamespace

import pytest
import torch

from vllm import ir
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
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
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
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


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("specialized", [False, True])
def test_moe_output_alias(monkeypatch, switch, supported, specialized):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(mk.current_platform.__class__, "is_rocm", lambda self: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setenv("VLLM_ROCM_ML5_MOE_OUTPUT_ALIAS", str(int(switch)))
    scratch, output = torch.zeros(4, 8), torch.zeros(4, 8)
    experts = SimpleNamespace(
        a2_scale=None,
        reduces_into_output=supported,
        moe_problem_size=lambda *args: (4, 4, 4, 8, 1),
        apply=lambda output, **kwargs: output.fill_(3),
    )
    kernel = SimpleNamespace(
        fused_experts=experts,
        _allocate_buffers=lambda *args: (None, None, scratch, specialized),
    )
    x = torch.zeros(4, 8)
    result = mk.FusedMoEKernelModularImpl._fused_experts(
        kernel,
        in_dtype=x.dtype,
        a1q=x,
        a1q_scale=None,
        w1=torch.zeros(2, 4, 8),
        w2=torch.zeros(2, 8, 4),
        topk_weights=torch.zeros(4, 1),
        topk_ids=torch.zeros(4, 1, dtype=torch.int32),
        activation=None,
        global_num_experts=2,
        local_num_experts=2,
        expert_map=None,
        apply_router_weight_on_input=False,
        expert_tokens_meta=None,
        output_alias=output,
    )
    assert result is (output if switch and supported and not specialized else scratch)
    assert (result == 3).all()
