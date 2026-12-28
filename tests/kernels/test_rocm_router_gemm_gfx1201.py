# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of the gfx1201 FlyDSL router GEMM behind
fp32_router_gemm_dispatch for the [512, 3072] FP32 router weight."""

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx1201() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1201

    return on_gfx1201()


pytestmark = pytest.mark.skipif(
    not _on_gfx1201(), reason="the FlyDSL router GEMM is gfx1201-only"
)


@pytest.mark.parametrize("num_tokens", [0, 1, 3, 16, 17, 48, 512, 4096])
def test_gfx1201_router_gemm_matches_reference(num_tokens: int) -> None:
    # Importing gate_linear registers the dispatch custom op.
    from vllm.model_executor.layers.fused_moe.router import gate_linear  # noqa: F401
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        can_use_rocm_fp32_router_gemm,
    )

    torch.manual_seed(0)
    x = torch.randn(num_tokens, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 3072, device="cuda") * 0.02
    assert can_use_rocm_fp32_router_gemm(x, w)

    out = torch.ops.vllm.fp32_router_gemm_dispatch(x, w, False)
    assert out.dtype == torch.float32
    assert out.shape == (num_tokens, 512)
    ref = (x.double() @ w.double().T).float()
    torch.testing.assert_close(out, ref, atol=5e-4, rtol=0.0)


def test_gfx1201_router_gemm_rows_do_not_depend_on_batch() -> None:
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        rocm_fp32_router_gemm,
    )

    torch.manual_seed(0)
    x = torch.randn(300, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 3072, device="cuda") * 0.02
    full = rocm_fp32_router_gemm(x, w)
    for start, end in ((0, 1), (0, 3), (5, 21), (17, 300)):
        assert torch.equal(rocm_fp32_router_gemm(x[start:end], w), full[start:end])


def test_gfx1201_router_gemm_leaves_other_inputs_to_fallback() -> None:
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        can_use_rocm_fp32_router_gemm,
    )

    w = torch.randn(512, 3072, device="cuda")
    assert not can_use_rocm_fp32_router_gemm(torch.randn(4, 3072, device="cuda"), w)
    assert not can_use_rocm_fp32_router_gemm(
        torch.randn(4097, 3072, device="cuda", dtype=torch.bfloat16), w
    )
    assert not can_use_rocm_fp32_router_gemm(
        torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16), w[:256]
    )
