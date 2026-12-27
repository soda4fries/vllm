# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ML5 routed experts on gfx950 without the W2 rows ReLU squared zeroes."""

import inspect
import re
from functools import partial

import pytest
import torch

flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")
pytest.importorskip("aiter")

from vllm.models.mistral.mistral_large5.amd import gfx950_w2_skip  # noqa: E402


def _early_barriers(isa: str) -> list[str]:
    """Barriers that LDS accesses from before the previous barrier may cross."""
    since, wait, bad = 0, None, []
    for line in isa.splitlines():
        op, _, args = line.split(";")[0].strip().partition(" ")
        if op.startswith(("ds_read", "ds_write")):
            since, wait = since + 1, None
        elif op == "s_waitcnt" and (count := re.search(r"lgkmcnt\((\d+)\)", args)):
            wait = int(count[1])
        elif op == "s_barrier":
            if wait is None or wait > since:
                bad.append(f"{wait} may be pending, {since} are recent")
            since, wait = 0, None
    return bad


def test_w2_skip_waits(monkeypatch, tmp_path):
    """Compile for gfx950 on the CPU. No LDS access may outlive two barriers."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    launch = gfx950_w2_skip.compile_w2_skip.__wrapped__()
    zero = {fx.Int32: fx.Int32(32), fx.Stream: fx.Stream(None)}
    types = [p.annotation for p in inspect.signature(launch.func).parameters.values()]
    args = [zero.get(t, fx.Int64(0)) for t in types]
    flyc.compile(launch, *args, compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    isa = path.read_text()
    # One barrier after the tables, then one per K step on both paths.
    assert isa.count("s_barrier") == 1 + 2 * gfx950_w2_skip.K_STEPS
    assert not _early_barriers(isa)
    assert re.search(r"vgpr_spill_count: +0\b", isa)


def test_early_barriers_flags_a_missing_wait():
    step = "ds_read_b128 v[0:3], v9\ns_waitcnt lgkmcnt({})\ns_barrier\n"
    assert not _early_barriers(step.format(1) * 2)
    assert _early_barriers(step.format(1) + step.format(2))
    assert _early_barriers("ds_read_b128 v[0:3], v9\ns_barrier")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires gfx950")
@pytest.mark.parametrize("dead", [0.0, 0.7, 1.0])
def test_w2_skip_matches_released_experts(dead):
    from vllm.models.mistral.mistral_large5.amd import (
        mxfp4_routed_experts_flydsl as experts,
    )
    from vllm.models.mistral.mistral_large5.amd import rdna_decode

    if not rdna_decode.GFX950:
        pytest.skip("requires gfx950")
    torch.manual_seed(42)

    def packed(n, k):
        w = torch.randint(256, (512, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randint(119, 124, (512, n, k // 32), dtype=torch.uint8, device="cuda")
        return w, s

    raw = *packed(4096, 768), *packed(768, 4096)
    # Positive inputs meet negative weights in the dead columns and positive ones in
    # the others.
    column = torch.rand(512, 4096, 1, device="cuda") < dead
    raw[0].copy_(torch.where(column, raw[0] | 0x88, raw[0] & 0x77))
    rows = gfx950_w2_skip.w2_to_rows(raw[2])
    shuffled = experts.preshuffle_expert_weights(*raw)
    for tokens in (2, 4, 32, 64, 160):
        x = torch.rand(tokens, 768, dtype=torch.bfloat16, device="cuda")
        ids = torch.rand(tokens, 512, device="cuda").topk(10).indices.int()
        weights = torch.rand(tokens, 10, device="cuda").softmax(-1)
        out = torch.empty_like(x)

        run = partial(experts.fused_mxfp4_experts_flydsl, x, *shuffled, ids, weights)
        run(output=out, w2_rows=rows)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(output=out, w2_rows=rows)
        for skewed in (False, True):
            if skewed:
                ids[:] = torch.arange(10, device="cuda")
                ids[-1] = -1
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, run())
