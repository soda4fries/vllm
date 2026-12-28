# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics and HIP graph coverage for the NemoChonk gfx950 sparse path."""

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
def require_gfx950():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")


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


def test_fp8_indexer_paged_logits_consume_packed_cache():
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits_triton,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.manual_seed(29)
    q = torch.randn((2, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((2, 8), device="cuda", dtype=torch.bfloat16)
    q_fp8, w = _indexer_q_quant_scale(q, weights, 32, 0.125, 0.0)
    cache = torch.empty((2, 80, 132), device="cuda", dtype=torch.uint8)[:, :64]
    _write_indexer_k(k, cache, torch.arange(128, device="cuda"), 0.0)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    seq_len = torch.tensor([[66, 67]], device="cuda", dtype=torch.int32)
    init_workspace_manager(torch.device("cuda"))
    try:
        logits = rocm_fp8_paged_mqa_logits_triton(
            q_fp8.unsqueeze(0),
            cache.unsqueeze(2),
            w,
            seq_len,
            table,
            128,
        )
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
@pytest.mark.parametrize("tokens", [1, 300])
def test_fp8_flydsl_prefill_matches_triton(tokens: int, counted: bool):
    """The FlyDSL prefill kernel must reproduce the Triton kernel bit for bit."""
    from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_prefill_gfx950 import (
        can_use_gfx950_fp8_prefill,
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
    counts = (
        torch.randint(0, topk + 1, (tokens,), device="cuda", dtype=torch.int32)
        if counted
        else None
    )
    assert can_use_gfx950_fp8_prefill(q, cache, indices, counts, None, 1)
    expected = triton_sparse_mqa_fp8_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    actual = flydsl_sparse_mqa_fp8_prefill_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)


# 4 and 64 tokens take 16 and 4 splits, 160 tokens one split with XCD grouping.
@pytest.mark.parametrize("tokens", [4, 64, 160])
def test_hip_fp8_decode_matches_triton_and_replays(tokens: int):
    from vllm.models.mistral.mistral5.amd.sparse_mqa import hip_sparse_mqa_fp8_decode

    torch.manual_seed(17)
    cache = torch.empty((32, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    k = torch.randn(2048, 256, device="cuda", dtype=torch.bfloat16)
    write_fp8_rows(k, torch.randn_like(k), cache, torch.arange(2048, device="cuda"))
    q = torch.randn(tokens, 16, 256, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(2048, (tokens, 1, 2048), dtype=torch.int32, device="cuda")
    counts = torch.full((tokens,), 2048, dtype=torch.int32, device="cuda")
    counts[:2] = torch.tensor([0, 17], device="cuda")
    indices[2, :, :2] = -1
    args = q, cache.view(-1, 1, FP8_ROW_BYTES), indices, 256**-0.5
    expected = triton_sparse_mqa_fp8_fwd(*args, topk_length=counts)[0]
    out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hip_sparse_mqa_fp8_decode(*args, topk_length=counts, out=out)
    graph.replay()
    torch.testing.assert_close(out, expected, atol=0.002, rtol=0.012)
    assert not out[0].count_nonzero().item()
    saved, saved_indices = out.clone(), indices.clone()
    indices.fill_(-1)
    graph.replay()
    assert not out.count_nonzero().item()
    indices.copy_(saved_indices)
    graph.replay()
    assert torch.equal(out, saved)


@pytest.mark.parametrize("tokens", [72, 127, 128])
def test_token_fp8_decode_matches_hip_decode(tokens: int):
    """The fused kernel must reproduce the two-split HIP decode bit for bit."""
    from vllm.models.mistral.mistral5.amd import (
        sparse_mqa_fp8_token_decode_gfx950 as token_decode,
    )
    from vllm.models.mistral.mistral5.amd.sparse_mqa import hip_sparse_mqa_fp8_decode

    torch.manual_seed(17)
    token_decode.zero_row()
    page, stride, topk = 1280, 1536, 2048
    requests = torch.arange(tokens, device="cuda", dtype=torch.int32) // 2
    table = torch.zeros((tokens, 103), device="cuda", dtype=torch.int32)
    rows = torch.zeros(
        (2 * tokens * stride, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8
    )
    q = torch.empty((tokens, 16, 256), device="cuda", dtype=torch.bfloat16)
    positions = torch.empty((tokens, topk), device="cuda", dtype=torch.int32)
    expected, actual = torch.empty_like(q), torch.empty_like(q)

    def fill(low: int, high: int):
        q.normal_()
        lens = torch.randint(low, high + 1, (tokens, 1), device="cuda")
        order = torch.arange(topk, device="cuda", dtype=torch.int32)
        positions.copy_(torch.where(order < lens, order, -1))
        table[:, :2] = torch.randperm(2 * tokens, device="cuda").view(tokens, 2)
        rows[:, :512].random_(0, 127)
        scales = rows[:, 512:].view(torch.float32)
        scales.copy_(2.0 ** torch.randint(-10, -5, scales.shape, device="cuda"))

    def run_hip():
        indices, counts = triton_convert_req_index_to_global_index(
            requests,
            table,
            positions,
            BLOCK_SIZE=page,
            BLOCK_STRIDE_ROWS=stride,
            NUM_TOPK_TOKENS=topk,
            return_valid_counts=True,
        )
        args = (q, rows.unsqueeze(1), indices.unsqueeze(1), 1 / 16)
        hip_sparse_mqa_fp8_decode(*args, topk_length=counts, out=expected)

    def run_fused():
        assert token_decode.supported(q, positions, requests, table, actual)
        token_decode.token_sparse_mqa_fp8_decode(
            q, rows, positions, requests, table, page, stride, 1 / 16, actual
        )

    fill(1024, 1536)
    run_hip()
    run_fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_hip()
        run_fused()
    for bounds in ((1, 40), (1000, 1030), (1024, 1536), (1500, 2048)):
        fill(*bounds)
        actual.fill_(7)
        graph.replay()
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("gaps", [(120, 126), (126, 134), (129, 134), (128, 160)])
def test_token_fp8_decode_matches_hip_decode_on_subnormal_weights(gaps):
    """Keys far below the maximum get weights that BF16 holds as subnormals.

    In each group of eight keys two large values cancel, so the accumulator keeps
    only the small ones and shows every bit that the MFMA alignment drops.
    """
    from vllm.models.mistral.mistral5.amd import (
        sparse_mqa_fp8_token_decode_gfx950 as token_decode,
    )
    from vllm.models.mistral.mistral5.amd.sparse_mqa import hip_sparse_mqa_fp8_decode

    torch.manual_seed(23)
    token_decode.zero_row()
    tokens, page, topk = 128, 1280, 2048
    requests = torch.arange(tokens, device="cuda", dtype=torch.int32) // 2
    table = torch.arange(tokens, device="cuda", dtype=torch.int32).view(-1, 2)
    cache = torch.zeros((tokens, page, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    slots = torch.arange(tokens * page, device="cuda")
    first = slots[:: 2 * page]
    sign = torch.randn(256, device="cuda").sign()
    heads = 1 + torch.arange(16, device="cuda")[:, None] % 4 / 128
    q = (sign * heads).expand(tokens, 16, 256).to(torch.bfloat16).contiguous()
    order = torch.arange(topk, device="cuda", dtype=torch.int32)
    low, high = gaps
    for _ in range(4):
        gap = low + (high - low) * torch.rand(len(slots), 1, device="cuda")
        noise = 1 + 0.3 * torch.randn(len(slots), 256, device="cuda")
        key = -gap * (16 / 1.4426950408889634 / 256) * sign * noise
        small = 2.0 ** torch.randint(-17, -5, (len(slots), 1), device="cuda")
        value = (
            8 * torch.randn_like(key) * torch.where(slots[:, None] % 8 < 2, 1, small)
        )
        key[1::8], value[1::8] = key[::8], -value[::8]
        key[first], value[first] = 0, 0
        write_fp8_rows(key.to(torch.bfloat16), value.to(torch.bfloat16), cache, slots)
        rows = cache.view(-1, FP8_ROW_BYTES)
        lens = torch.randint(2, topk + 1, (tokens, 1), device="cuda")
        positions = torch.where(order < lens, order, -1).int()
        expected, actual = torch.empty_like(q), torch.empty_like(q)
        indices, counts = triton_convert_req_index_to_global_index(
            requests,
            table,
            positions,
            BLOCK_SIZE=page,
            BLOCK_STRIDE_ROWS=page,
            NUM_TOPK_TOKENS=topk,
            return_valid_counts=True,
        )
        hip_sparse_mqa_fp8_decode(
            q,
            rows.unsqueeze(1),
            indices.unsqueeze(1),
            1 / 16,
            topk_length=counts,
            out=expected,
        )
        args = (q, rows, positions, requests, table, page, page, 1 / 16, actual)
        token_decode.token_sparse_mqa_fp8_decode(*args)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("tokens", [1, 300])
def test_bf16_flydsl_prefill_matches_triton(tokens: int, heads: int, counted: bool):
    """The FlyDSL BF16 prefill kernel must reproduce the Triton kernel bit for bit."""
    from vllm.models.mistral.mistral5.amd.sparse_mqa_bf16_prefill_gfx950 import (
        can_use_gfx950_bf16_prefill,
        flydsl_sparse_mqa_bf16_prefill_fwd,
    )

    torch.manual_seed(0)
    rows, topk = 1000, 2048
    cache = torch.zeros((rows, 1, 512), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    write_bf16_rows(k, torch.randn_like(k), cache.view(1, rows, -1), slots)
    q = torch.randn((tokens, heads, 256), device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, rows, (tokens, 1, topk), device="cuda").int()
    indices[..., -7:] = -1
    counts = (
        torch.randint(0, topk + 1, (tokens,), device="cuda", dtype=torch.int32)
        if counted
        else None
    )
    assert can_use_gfx950_bf16_prefill(q, cache, indices, counts, None, 1)
    expected = triton_sparse_mqa_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    actual = flydsl_sparse_mqa_bf16_prefill_fwd(
        q, cache, indices, 256**-0.5, topk_length=counts, num_splits=1
    )
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)


@pytest.mark.parametrize("tokens,heads", [(1, 8), (4, 8), (8, 8), (4, 16)])
def test_bf16_decode_matches_triton(tokens: int, heads: int):
    """Two launches give the bytes of the remap, split and merge, on replay too."""
    from vllm.models.mistral.mistral5.amd.sparse_mqa_bf16_decode_gfx950 import (
        sparse_mqa_bf16_decode,
        supported,
    )

    torch.manual_seed(tokens * heads)
    page, stride_rows, blocks = 384, 480, 24

    def randn(*shape):
        return torch.randn(shape, device="cuda").to(torch.bfloat16)

    cache = randn(blocks, stride_rows, 512)[:, :page]
    rows, stride = flat_kv_row_view(cache, page)
    table = torch.randperm(blocks, device="cuda").to(torch.int32)[None]
    request = torch.zeros(tokens, dtype=torch.int32, device="cuda")
    query = randn(tokens, heads, 256)
    out, graph = torch.empty_like(query), torch.cuda.CUDAGraph()

    def indices(length: int):
        """Decode rows of one request: a valid prefix, then padding."""
        topk = torch.full((tokens, 2048), -1, dtype=torch.int32, device="cuda")
        for i in range(tokens):
            n = max(length - i, 1)
            topk[i, : min(n, 2048)] = torch.randperm(n, device="cuda")[:2048]
        return topk

    def ahead():
        sparse_mqa_bf16_decode(
            query, rows, topk, request, table, page, stride, 1 / 16, out
        )

    topk = indices(blocks * page)
    assert supported(query, topk)
    ahead()
    with torch.cuda.graph(graph):
        ahead()
    for length in (blocks * page, 2049, 1300, 130, 33, 5, 1):
        query.copy_(randn(*query.shape) * (1 + length % 3))
        topk.copy_(indices(length))
        graph.replay()
        remapped, counts = triton_convert_req_index_to_global_index(
            request,
            table,
            topk,
            BLOCK_SIZE=page,
            BLOCK_STRIDE_ROWS=stride,
            NUM_TOPK_TOKENS=2048,
            return_valid_counts=True,
        )
        expected, _, _ = triton_sparse_mqa_fwd(
            query,
            rows.unsqueeze(1),
            remapped.unsqueeze(1),
            1 / 16,
            topk_length=counts,
        )
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8)), length


def test_sparse_mqa_compiles_once_for_all_row_counts():
    """The row count is a runtime argument, not a specialization key."""
    from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import _sparse_mqa

    names = [p.name for p in _sparse_mqa.params if p.do_not_specialize]
    assert names == ["num_rows"]


@pytest.mark.parametrize("num_blocks", [64, 77])
def test_runtime_block_gather_matches_gfx950_gather(num_blocks):
    """Both indexer cache gathers copy the same FP8 rows and scales."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    torch.manual_seed(0)
    block_size, dim, lens = 64, 128, [70, 129, 5]
    cache = torch.randint(
        0, 120, (num_blocks, block_size, dim + 4), dtype=torch.uint8, device="cuda"
    )
    blocks_per_seq = -(-max(lens) // block_size)
    table = torch.randperm(num_blocks, device="cuda")[: 3 * blocks_per_seq]
    table = table.view(3, blocks_per_seq).int()
    cu = torch.tensor([0, *lens], device="cuda").cumsum(0).int()
    seq = torch.repeat_interleave(torch.arange(3), torch.tensor(lens)).int().cuda()
    outputs = []
    for runtime in (False, True):
        k = torch.zeros(sum(lens), dim, dtype=ops.FP8_DTYPE, device="cuda")
        scale = torch.zeros(sum(lens), 4, dtype=torch.uint8, device="cuda")
        ops.cp_gather_indexer_k_quant_cache_triton(
            cache, k, scale, table, cu, seq, runtime_blocks=runtime
        )
        outputs.append((k.view(torch.uint8), scale))
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert torch.equal(outputs[0][1], outputs[1][1])
