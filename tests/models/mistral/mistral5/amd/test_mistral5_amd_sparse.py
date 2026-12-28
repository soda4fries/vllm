# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics and HIP graph coverage for the NemoChonk ROCm sparse path."""

import pytest
import torch

from vllm.models.mistral.mistral5.amd.indexer import (
    _bf16_indexer_logits,
    _indexer_q_quant_scale,
    _write_indexer_k,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_bf16_rows,
    write_fp8_rows,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)


@pytest.fixture(autouse=True)
def require_supported_arch():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx950, on_gfx1151, on_gfx1201

    if not (on_gfx950() or on_gfx1151() or on_gfx1201()):
        pytest.skip("requires gfx950, gfx1151 or gfx1201")


def _fp8_reference(x: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    f = x.float()
    scale = ((f.abs().amax(dim=-1).clamp_min(floor) / 448).log2().ceil()).exp2()
    inv = torch.where(scale > 0, scale.reciprocal(), 0)
    fp8 = (f * inv.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return fp8, scale


@pytest.mark.parametrize("heads", [8, 16])  # 32 global heads at TP4 and TP2
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("fp8", [False, True])
def test_sparse_mqa_packed_rows(heads: int, splits: int, fp8: bool):
    torch.manual_seed(42)
    page, stride_rows = 64, 81
    width = FP8_ROW_BYTES if fp8 else 512
    dtype = torch.uint8 if fp8 else torch.bfloat16
    backing = torch.zeros((2, stride_rows, width), device="cuda", dtype=dtype)
    cache = backing[:, :page, :]
    k = torch.randn((2 * page + 1, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    slots = torch.arange(k.shape[0], device="cuda", dtype=torch.int64)
    slots[-1] = -1
    if fp8:
        write_fp8_rows(k, v, cache, slots, scale_floor=2**-10)
        values, scales = _fp8_reference(
            torch.cat((k[:-1], v[:-1]), dim=-1).reshape(-1, 4, 128),
            448 * 2**-10,
        )
        torch.testing.assert_close(
            cache[..., :512].reshape(-1, 4, 128), values.view(torch.uint8)
        )
        torch.testing.assert_close(
            cache[..., 512:].view(torch.float32).reshape(-1, 4), scales
        )
        ref = (values.float() * scales.unsqueeze(-1)).flatten(1)
        fn = triton_sparse_mqa_fp8_fwd
    else:
        write_bf16_rows(k, v, cache, slots)
        ref = torch.cat((k[:-1], v[:-1]), dim=-1).float()
        fn = triton_sparse_mqa_fwd
    assert not backing[:, page:].count_nonzero().item()
    q = torch.randn((3, heads, 256), device="cuda", dtype=torch.bfloat16)
    topk = torch.full((3, 128), -1, device="cuda", dtype=torch.int32)
    topk[0, :112] = torch.randperm(128, device="cuda")[:112]
    topk[1, 1:4] = torch.tensor([63, 64, 127], device="cuda", dtype=torch.int32)
    req = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    table = torch.tensor([[1, 0], [0, 1]], device="cuda", dtype=torch.int32)
    rows, stride = flat_kv_row_view(cache, page)
    indices, counts = triton_convert_req_index_to_global_index(
        req,
        table,
        topk,
        BLOCK_SIZE=page,
        BLOCK_STRIDE_ROWS=stride,
        NUM_TOPK_TOKENS=topk.shape[1],
        return_valid_counts=True,
    )
    out, maxima, lse = fn(
        q,
        rows.unsqueeze(1),
        indices.unsqueeze(1),
        256**-0.5,
        topk_length=counts,
        num_splits=splits,
    )
    assert counts.tolist() == [112, 3, 0]
    for token in range(2):
        logical = topk[token][topk[token] >= 0]
        physical = table[req[token], logical // page] * page + logical % page
        keys, values = ref[physical].split(256, dim=-1)
        logits = q[token].float() @ keys.T * 256**-0.5
        torch.testing.assert_close(
            out[token].float(), logits.softmax(-1) @ values, atol=0.008, rtol=0.012
        )
        torch.testing.assert_close(lse[token], logits.logsumexp(-1), atol=0.002, rtol=0)
        torch.testing.assert_close(maxima[token], logits.amax(-1), atol=0.002, rtol=0)
    assert not out[2].count_nonzero().item()
    assert torch.isposinf(lse[2]).all()
    assert torch.isneginf(maxima[2]).all()


def test_fp8_indexer_block_flat_q_weight_scale_and_padding():
    torch.manual_seed(12)
    q = torch.randn((3, 8, 128), device="cuda", dtype=torch.bfloat16)
    q[0].zero_()
    weights = torch.randn((3, 10), device="cuda", dtype=torch.bfloat16)[:, :8]
    quant, weighted = _indexer_q_quant_scale(q, weights, 32, 0.125, 0.0)
    expected, scale = _fp8_reference(q, 0.0)
    torch.testing.assert_close(
        quant[:, :8].view(torch.uint8), expected.view(torch.uint8)
    )
    torch.testing.assert_close(weighted[:, :8], weights.float() * scale * 0.125)
    assert not quant[:, 8:].view(torch.uint8).count_nonzero().item()
    assert not weighted[:, 8:].count_nonzero().item()

    k = torch.randn((3, 133), device="cuda", dtype=torch.bfloat16)[:, :128]
    backing = torch.zeros((2, 67, 132), device="cuda", dtype=torch.uint8)
    cache = backing[:, :64]
    slots = torch.tensor([65, -1, 62], device="cuda")
    _write_indexer_k(k, cache, slots, 1e-4)
    expected, scales = _fp8_reference(k, 1e-4)
    flat = cache.view(2, -1)
    values = flat[:, : 64 * 128].view(2, 64, 128)
    scale_rows = flat[:, 64 * 128 :].view(torch.float32)
    torch.testing.assert_close(values[1, 1], expected[0].view(torch.uint8))
    torch.testing.assert_close(values[0, 62], expected[2].view(torch.uint8))
    torch.testing.assert_close(scale_rows[1, 1], scales[0])
    torch.testing.assert_close(scale_rows[0, 62], scales[2])
    assert not backing[:, 64:].count_nonzero().item()


def test_bf16_indexer_per_query_causal_lengths():
    q = torch.randn((3, 8, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((3, 8), device="cuda", dtype=torch.bfloat16)
    cache = torch.randn((3, 72, 128), device="cuda", dtype=torch.bfloat16)[:, :64]
    req = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32)
    seqs = torch.tensor([65, 27], device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 0], [1, -1]], device="cuda", dtype=torch.int32)
    logits = torch.full((3, 96), -float("inf"), device="cuda")
    _bf16_indexer_logits[(3, 2)](
        q,
        weights,
        cache,
        req,
        starts,
        seqs,
        table,
        logits,
        0,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        cache.stride(0),
        table.stride(0),
        table.shape[1],
        logits.stride(0),
        0.125,
        HEADS=8,
        PADDED=16,
        DIM=128,
        PAGE_SIZE=64,
        TILE=32,
        SPLITS=2,
        num_warps=4,
        matrix_instr_nonkdim=16,
    )
    for i, (pages, length) in enumerate((([2], 64), ([2, 0], 65), ([1], 27))):
        keys = cache[pages].reshape(-1, 128)[:length].float()
        expected = ((keys @ q[i].float().T).relu() @ weights[i].float()) * 0.125
        torch.testing.assert_close(logits[i, :length], expected, atol=1e-4, rtol=1e-4)
        assert torch.isneginf(logits[i, length:]).all()


@pytest.mark.parametrize("dispatch", [False, True])
@pytest.mark.parametrize("heads", [4, 8])
def test_fp8_indexer_paged_logits_consume_packed_cache(dispatch: bool, heads: int):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits,
        rocm_fp8_paged_mqa_logits_triton,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.manual_seed(29)
    q = torch.randn((2, heads, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((2, heads), device="cuda", dtype=torch.bfloat16)
    q_fp8, w = _indexer_q_quant_scale(q, weights, 32, 0.125, 0.0)
    cache = torch.empty((2, 80, 132), device="cuda", dtype=torch.uint8)[:, :64]
    _write_indexer_k(k, cache, torch.arange(128, device="cuda"), 0.0)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    seq_len = torch.tensor([[66, 67]], device="cuda", dtype=torch.int32)
    init_workspace_manager(torch.device("cuda"))
    try:
        args = (q_fp8.unsqueeze(0), cache.unsqueeze(2), w, seq_len, table)
        if dispatch:
            # The model's block-flat cache must reach the block-flat reader.
            logits = rocm_fp8_paged_mqa_logits(*args, None, 128, cache_layout="NORMAL")
        else:
            logits = rocm_fp8_paged_mqa_logits_triton(*args, 128)
        k_fp8, k_scale = _fp8_reference(k, 0.0)
        order = torch.roll(torch.arange(128, device="cuda"), 64)
        for i, length in enumerate((66, 67)):
            keys = k_fp8[order[:length]].float()
            score = (keys @ q_fp8[i].float().T).relu() @ w[i]
            expected = score * k_scale[order[:length]]
            torch.testing.assert_close(
                logits[i, :length], expected, atol=1e-4, rtol=1e-4
            )
    finally:
        reset_workspace_manager()


def test_fp8_sparse_decode_replay_reads_updated_slots_and_indices():
    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.ones_like(k)
    cache = torch.zeros((2, 64, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    slots = torch.zeros(1, device="cuda", dtype=torch.int64)
    topk = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    counts = torch.ones(1, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def run():
        write_fp8_rows(k, v, cache, slots)
        triton_sparse_mqa_fp8_fwd(
            q,
            cache.view(-1, 1, FP8_ROW_BYTES),
            topk,
            256**-0.5,
            topk_length=counts,
            out=out,
            num_splits=4,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    slots.fill_(70)
    topk.fill_(70)
    v.fill_(2)
    graph.replay()
    torch.testing.assert_close(out, torch.full_like(q, 2))
    counts.zero_()
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(q))


@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("tokens", [16, 300])
def test_fp8_flydsl_gfx1151_prefill_matches_triton(tokens: int, counted: bool):
    """The gfx1151 FlyDSL prefill kernel must match the Triton kernel."""
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_prefill_gfx1151 import (
        can_use_gfx1151_fp8_prefill,
        flydsl_sparse_mqa_fp8_prefill_fwd,
    )

    torch.manual_seed(0)
    rows, topk = 1000, 2048
    cache = torch.zeros((rows, 1, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    k = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    write_fp8_rows(k, torch.randn_like(k), cache.view(1, rows, -1), slots)
    q = torch.randn((tokens, 16, 256), device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, rows, (tokens, 1, topk), device="cuda").int()
    indices[..., -7:] = -1
    counts = None
    if counted:
        counts = torch.randint(0, topk + 1, (tokens,), device="cuda").int()
        counts[0] = 0
    assert can_use_gfx1151_fp8_prefill(q, cache, indices, counts, None, None)
    expected = triton_sparse_mqa_fp8_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    out, maxima, lse = flydsl_sparse_mqa_fp8_prefill_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts
    )
    torch.testing.assert_close(out, expected[0], atol=0.016, rtol=0.016)
    torch.testing.assert_close(maxima, expected[1], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(lse, expected[2], atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("tokens", [1, 4])
def test_fp8_gfx1151_pipelined_decode_matches_sparse_mqa(monkeypatch, tokens: int):
    """Up to four tokens run the pipelined kernel, bit-identical to `_sparse_mqa`."""
    from vllm.models.mistral.mistral5.amd import sparse_mqa_triton
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    torch.manual_seed(0)
    rows, topk = 4096, 2048
    cache = torch.zeros((rows, 1, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    k = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    write_fp8_rows(k, torch.randn_like(k), cache.view(1, rows, -1), slots)
    q = torch.randn((tokens, 16, 256), device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, rows, (tokens, 1, topk), device="cuda").int()
    indices[..., -7:] = -1
    counts = torch.randint(1, topk + 1, (tokens,), device="cuda").int()
    pipelined = triton_sparse_mqa_fp8_fwd(q, cache, indices, 256**-0.5, None, counts)
    monkeypatch.setattr(sparse_mqa_triton, "_GFX1151_DECODE_TOKENS", 0)
    expected = triton_sparse_mqa_fp8_fwd(q, cache, indices, 256**-0.5, None, counts)
    for actual, reference in zip(pipelined, expected):
        assert torch.equal(actual, reference)


def _gfx1201_fp8_case(tokens: int):
    torch.manual_seed(0)
    rows, topk = 1000, 2048
    cache = torch.zeros((rows, 1, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    k = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    write_fp8_rows(k, torch.randn_like(k), cache.view(1, rows, -1), slots)
    q = torch.randn((tokens, 8, 256), device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, rows, (tokens, 1, topk), device="cuda").int()
    indices[..., -7:] = -1
    counts = torch.randint(0, topk + 1, (tokens,), device="cuda").int()
    counts[0] = 0
    return q, cache, indices, counts


@pytest.mark.parametrize("tokens", [1, 2, 3, 48, 300])
def test_fp8_flydsl_gfx1201_matches_triton(tokens: int):
    """The gfx1201 FlyDSL kernel (eight heads, two tokens per workgroup) must
    match the Triton kernel."""
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")
    from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_gfx1201 import (
        sparse_mqa_fp8_fwd,
    )

    q, cache, indices, counts = _gfx1201_fp8_case(tokens)
    expected = triton_sparse_mqa_fp8_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    out, maxima, lse = sparse_mqa_fp8_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts
    )
    torch.testing.assert_close(out, expected[0], atol=0.016, rtol=0.016)
    torch.testing.assert_close(maxima, expected[1], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(lse, expected[2], atol=1e-3, rtol=1e-4)


def test_fp8_flydsl_gfx1201_rows_do_not_depend_on_batch():
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")
    from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_gfx1201 import (
        sparse_mqa_fp8_fwd,
    )

    q, cache, indices, counts = _gfx1201_fp8_case(300)
    full = sparse_mqa_fp8_fwd(q, cache, indices, 256**-0.5, topk_length=counts)[0]
    for start, end in ((0, 1), (0, 3), (1, 49), (5, 300)):
        part = sparse_mqa_fp8_fwd(
            q[start:end],
            cache,
            indices[start:end],
            256**-0.5,
            topk_length=counts[start:end],
        )[0]
        assert torch.equal(part, full[start:end])


def test_stable_prefill_topk_prefers_lowest_index_on_ties():
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_stable_indexer_top_k_supported():
        pytest.skip("requires AITER")
    rows, width, k = 4, 8192, 2048
    # Few distinct scores, so the k-th score is tied across many columns.
    logits = torch.randint(0, 4, (rows, width), device="cuda").float()
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    first = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    second = torch.empty_like(first)
    for out in (first, second):
        rocm_aiter_ops.indexer_top_k_prefill(logits, starts, ends, out, k, stable=True)
    assert torch.equal(first, second)
    # Highest scores first, lowest index among equal scores.
    keys = logits * width - torch.arange(width, device="cuda")
    expected = keys.topk(k, dim=-1).indices
    assert torch.equal(first.sort(-1).values, expected.int().sort(-1).values)


def _gfx1151_fp8_logits():
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    pytest.importorskip("flydsl")
    from vllm.v1.attention.ops.flydsl_kernels.rdna_fp8_mqa_prefill import (
        flydsl_fp8_mqa_prefill_logits_gfx1151,
    )

    return flydsl_fp8_mqa_prefill_logits_gfx1151


@pytest.mark.parametrize(("m", "n"), [(17, 4097), (96, 8192), (8, 100001)])
def test_gfx1151_fp8_indexer_prefill_logits(m: int, n: int):
    """FlyDSL prefill logits against the torch reference, through the op."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    flydsl_logits = _gfx1151_fp8_logits()
    torch.manual_seed(2026)
    q = torch.randn(m, 6, 128, device="cuda").to(torch.float8_e4m3fn)[:, :4]
    k = torch.randn(n, 192, device="cuda").to(q.dtype)[:, :128]
    scale = torch.rand(n, 1, device="cuda")
    weights = torch.randn(m, 8, device="cuda")[:, ::2]
    lo = torch.arange(m, device="cuda", dtype=torch.int32)
    hi = lo + n - m + 1
    hi[0] = 0
    args = q, (k, scale), weights, lo, hi
    logits = flydsl_logits(*args)
    assert logits is not None
    expected = rocm_aiter_mla_sparse.fp8_mqa_logits_torch(*args)
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-4)
    actual = rocm_aiter_mla_sparse.rocm_fp8_mqa_logits(*args)
    assert torch.equal(actual.view(torch.int32), logits.view(torch.int32))
    # Keys with a non-unit inner stride stay on the existing path.
    assert flydsl_logits(q, (k.T.contiguous().T, scale), weights, lo, hi) is None


def test_gfx1151_fp8_indexer_prefill_logits_wide_replay():
    """64-bit base offsets, and a graph replay with new keys and bounds."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    flydsl_logits = _gfx1151_fp8_logits()
    torch.manual_seed(43)
    m, n = 32, 4096
    offset = (1 << 32) + 128
    sizes = [m * 4 * 128, n * 128, m * n * 4]
    arena = torch.empty(offset + sum(sizes), device="cuda", dtype=torch.uint8)
    q_bytes, k_bytes, out_bytes = arena[offset:].split(sizes)
    q = q_bytes.view(torch.float8_e4m3fn).view(m, 4, 128)
    k = k_bytes.view(q.dtype).view(n, 128)
    out = out_bytes.view(torch.float32).view(m, n)
    q.copy_(torch.randn(q.shape, device="cuda"))
    k.zero_()
    scale = torch.rand(n, device="cuda")
    w = torch.randn(m, 4, device="cuda")
    lo = torch.zeros(m, device="cuda", dtype=torch.int32)
    hi = lo + 2048
    args = q, (k, scale), w, lo, hi
    assert flydsl_logits(*args, out=out) is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_logits(*args, out=out)
    for end in (2047, 2049, n):
        k.copy_(torch.randn(k.shape, device="cuda"))
        hi.fill_(end)
        out.fill_(float("nan"))
        graph.replay()
        expected = rocm_aiter_mla_sparse.fp8_mqa_logits_torch(*args)
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("n", [8192, 73728, 73729, 131072])
def test_gfx1151_fused_indexer_prefill_replay(n: int):
    """Fused selection equals stable top-k of the full logits, also when a
    graph replay changes which rows take the device-side fallback."""
    flydsl_logits = _gfx1151_fp8_logits()
    from vllm.v1.attention.ops.flydsl_kernels.rdna_fused_idxtopk_prefill import (
        try_indexer_prefill,
    )
    from vllm.v1.attention.ops.flydsl_kernels.rdna_stable_topk import (
        top_k_per_row_prefill,
    )

    torch.manual_seed(42)
    m = 513
    q = torch.randn(m, 5, 128, device="cuda").to(torch.float8_e4m3fn)[:, :4]
    k = torch.randn(n, 192, device="cuda").to(q.dtype)[:, :128]
    scale = torch.rand(n, device="cuda")
    weights = torch.randn(m, 8, device="cuda")[:, ::2]
    lo = torch.arange(m, device="cuda", dtype=torch.int32)
    hi = lo + n - m + 1
    hi[:4] = lo[:4] + torch.tensor([0, 2047, 2048, 2049], device="cuda")
    args = q, (k, scale), weights, lo, hi
    out = torch.empty((m, 2052), dtype=torch.int32, device="cuda")[:, :2048]
    ref = torch.empty_like(out)
    assert try_indexer_prefill(*args, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        try_indexer_prefill(*args, out)
    for step in [3, 1]:
        # Zero-weight rows tie across all columns, including the cutoff.
        weights[::step].zero_()
        out.fill_(-77)
        graph.replay()
        scores = flydsl_logits(*args)
        assert scores is not None
        top_k_per_row_prefill(scores, lo, hi, ref, m, n, 1, 2048)
        assert torch.equal(ref, out)
