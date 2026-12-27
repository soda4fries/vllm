# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nano routing must reproduce the BK512 reduction, including ties and zero."""

import pytest
import torch

from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="requires gfx1201"
)
@pytest.mark.parametrize("decode", [False, True])
def test_router_prefill_exact(monkeypatch, decode):
    from vllm.model_executor.layers.fused_moe.router import (
        rocm_fp32_router_gemm as ops,
    )

    if not ops.on_gfx1201():
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    monkeypatch.setenv("VLLM_ROCM_ML5_GFX1201_ROUTER_DECODE", str(int(decode)))
    torch.manual_seed(701)
    weight = torch.randn(512, 3072, device="cuda")
    x = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
    x[0].fill_(-0.0)
    weight[1].copy_(weight[0])
    kernel = ops._flydsl_router()
    assert kernel is not None
    calls = []

    def record(a, b, out):
        calls.append(a.size(0))
        kernel(a, b, out)

    monkeypatch.setattr(ops, "_flydsl_router", lambda: record)
    gemm = ops.rocm_fp32_router_gemm
    gemm(x[:32].float(), weight)
    widths = (1, 2, 3, 4, 12, 24, 31, 32, 133, 2048, 4095, 4096)
    for rows in widths:
        actual = gemm(x[:rows], weight)
        with monkeypatch.context() as mp:
            mp.setattr(ops, "_flydsl_router", lambda: None)
            expected = gemm(x[:rows], weight)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [rows for rows in widths if decode or rows >= 32]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gemm(x, weight)
    actual.fill_(torch.nan)
    x.normal_()
    graph.replay()
    monkeypatch.setattr(ops, "_flydsl_router", lambda: None)
    assert torch.equal(actual.view(torch.int32), gemm(x, weight).view(torch.int32))
