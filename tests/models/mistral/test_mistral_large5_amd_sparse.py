# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics and HIP graph coverage for the NemoChonk ROCm sparse path."""

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd.indexer import (
    _bf16_indexer_logits,
    _indexer_q_quant_scale,
    _write_indexer_k,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa import (
    MistralSparseMQABackend,
    SparseMQAMetadata,
    SparseMQAMetadataBuilder,
    sparse_mqa_cache_config,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_bf16_rows,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops import rocm_aiter_mla_sparse, rocm_octave


@pytest.fixture(autouse=True)
def require_sparse_device():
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


@pytest.mark.parametrize("prefill", [False, True])
def test_rdna_stable_indexer_ties_and_replay(prefill: bool):
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    k = 2048
    ops = rocm_aiter_mla_sparse._indexer_topk_ops(True, k, 1)
    scores = torch.zeros((3, 4112), device="cuda")
    result = torch.empty((3, k + 4), device="cuda", dtype=torch.int32)
    start = 7 if prefill else 0
    starts = torch.full((3,), start, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([k - 1, k, k + 1], device="cuda", dtype=torch.int32)
    ends = starts + lengths
    args = (result[:, :k], 3, *scores.stride(), k)

    def select():
        if prefill:
            ops.top_k_per_row_prefill(scores, starts, ends, *args)
        else:
            ops.top_k_per_row_decode(scores, 3, ends[-1:], *args)

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    expected = torch.arange(k, device="cuda", dtype=torch.int32).repeat(3, 1)
    expected[0, -1] = -1
    for value in (0, 1, 0):
        scores[2, start + k] = value
        expected[2, -1] = k - 1 + value
        result.fill_(-2)
        graph.replay()
        assert torch.equal(result[:, :k], expected)
        assert (result[:, k:] == -2).all()


def test_fp8_indexer_decode_uses_wide_logits_offsets(monkeypatch):
    from vllm.platforms.rocm import on_gfx1151

    heads = 4 if on_gfx1151() else 16
    rows, stride = 2049, 1 << 20
    logits = torch.empty((rows, stride), device="cuda", dtype=torch.float32)
    logits[-1, :2].fill_(float("nan"))
    monkeypatch.setattr(
        rocm_aiter_mla_sparse, "_decode_logits_workspace", lambda *_: logits
    )
    q = torch.ones((rows, 1, heads, 128), device="cuda", dtype=torch.bfloat16)
    q = q.to(torch.float8_e4m3fn)
    weights = torch.ones((rows, heads), device="cuda", dtype=torch.float32)
    cache = torch.empty((1, 64, 132), device="cuda", dtype=torch.uint8)
    keys = torch.ones((2, 128), device="cuda", dtype=torch.bfloat16)
    _write_indexer_k(keys, cache, torch.arange(2, device="cuda"), 0.0)
    lengths = torch.zeros(rows, device="cuda", dtype=torch.int32)
    lengths[-1] = 2
    block_tables = torch.zeros((rows, 1), device="cuda", dtype=torch.int32)
    rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits_triton(
        q, cache, weights, lengths, block_tables, stride
    )
    torch.testing.assert_close(
        logits[-1, :2], torch.full_like(logits[-1, :2], heads * 128)
    )


@pytest.mark.parametrize("heads", [8, 16])  # 32 global heads at TP4 and TP2
@pytest.mark.parametrize("splits", [1, 4, 16])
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

    if fp8 and splits == 1:
        from vllm.models.mistral.mistral_large5.amd.sparse_mqa import (
            rdna_sparse_mqa_fp8_fwd,
        )

        # Compare the production prefill path to the same FP32 oracle.
        big, big_max, big_lse = rdna_sparse_mqa_fp8_fwd(
            q.repeat(6, 1, 1),
            rows.unsqueeze(1),
            indices.repeat(6, 1).unsqueeze(1),
            256**-0.5,
            topk_length=counts.repeat(6),
            num_splits=1,
        )
        for token in range(2):
            logical = topk[token][topk[token] >= 0]
            physical = table[req[token], logical // page] * page + logical % page
            keys, values = ref[physical].split(256, dim=-1)
            logits = q[token].float() @ keys.T * 256**-0.5
            for i in range(token, 18, 3):
                torch.testing.assert_close(
                    big[i].float(), logits.softmax(-1) @ values, atol=0.008, rtol=0.012
                )
                torch.testing.assert_close(
                    big_lse[i], logits.logsumexp(-1), atol=0.002, rtol=0
                )
                torch.testing.assert_close(
                    big_max[i], logits.amax(-1), atol=0.002, rtol=0
                )
        assert not big[2::3].count_nonzero().item()
        assert torch.isposinf(big_lse[2::3]).all()
        assert torch.isneginf(big_max[2::3]).all()
        # Cross the prefill dispatch boundary with the same packed rows.
        prefill = fn(
            q.repeat(6, 1, 1),
            rows.unsqueeze(1),
            indices.repeat(6, 1).unsqueeze(1),
            256**-0.5,
            topk_length=counts.repeat(6),
            num_splits=1,
        )
        for actual, expected in zip(prefill, (out, maxima, lse), strict=True):
            torch.testing.assert_close(
                actual.view(6, *expected.shape), expected.expand(6, *expected.shape)
            )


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
    from vllm.platforms.rocm import on_gfx1151
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.manual_seed(29)
    heads, padded = (4, 4) if on_gfx1151() else (8, 32)
    q = torch.randn((2, heads, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((2, heads), device="cuda", dtype=torch.bfloat16)
    q_fp8, w = _indexer_q_quant_scale(q, weights, padded, 0.125, 0.0)
    cache = torch.empty((2, 80, 132), device="cuda", dtype=torch.uint8)[:, :64]
    _write_indexer_k(k, cache, torch.arange(128, device="cuda"), 0.0)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    seq_len = torch.tensor([[66, 67]], device="cuda", dtype=torch.int32)
    init_workspace_manager(torch.device("cuda"))
    try:
        logits = rocm_fp8_paged_mqa_logits(
            q_fp8.unsqueeze(0),
            cache.unsqueeze(2),
            w,
            seq_len,
            table,
            torch.empty(0, device="cuda", dtype=torch.int32),
            128,
            cache_layout="NORMAL",
        )
        k_fp8, k_scale = _fp8_reference(k, 0.0)
        order = torch.roll(torch.arange(128, device="cuda"), 64)
        for i, length in enumerate((66, 67)):
            keys = k_fp8.float()[order[:length]]
            score = (keys @ q_fp8[i].float().T).relu() @ w[i]
            expected = score * k_scale[order[:length]]
            torch.testing.assert_close(
                logits[i, :length], expected, atol=1e-4, rtol=1e-4
            )
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize(("m", "n"), [(17, 4097), (8, 100001)])
def test_gfx1151_fused_indexer_prefill_logits(m, n):
    from vllm import envs
    from vllm.platforms.rocm import on_gfx1151
    from vllm.v1.attention.ops.rocm_rdna_mqa_logits import try_rdna_fp8_mqa_logits

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    torch.manual_seed(2026)
    q = torch.randn(m, 4, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn(n, 128, device="cuda").to(q.dtype)
    scale = torch.rand(n, 1, device="cuda")
    weights = torch.randn(m, 4, device="cuda")
    lo = torch.arange(m, device="cuda", dtype=torch.int32)
    hi = lo + n - m + 1
    args = q, (k, scale), weights, lo, hi
    expected = rocm_aiter_mla_sparse.fp8_mqa_logits_torch(*args)
    fused = try_rdna_fp8_mqa_logits(*args)
    assert fused is not None
    torch.testing.assert_close(fused, expected, rtol=1e-5, atol=1e-4)
    actual = rocm_aiter_mla_sparse.rocm_fp8_mqa_logits(*args)
    selected = fused if envs.VLLM_ROCM_USE_RDNA_FUSED_MQA_PREFILL else expected
    torch.testing.assert_close(actual, selected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("m", "n"), [(17, 2049), (96, 8192), (33, 8193), (8, 106496), (128, 131072)]
)
def test_gfx1151_indexer_prefill_exact(m: int, n: int):
    """Match the previous kernel's bits and ordered selections, including ties."""
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.v1.attention.ops.flydsl_kernels.rdna_fp8_mqa_prefill import (
        flydsl_fp8_mqa_prefill_logits_gfx1151,
    )
    from vllm.v1.attention.ops.flydsl_kernels.rdna_stable_topk import (
        top_k_per_row_prefill,
    )
    from vllm.v1.attention.ops.rocm_rdna_mqa_logits import (
        _triton_fp8_mqa_logits,
        try_rdna_fp8_mqa_logits,
    )

    torch.manual_seed(42)
    q = torch.randn(m, 6, 128, device="cuda").to(torch.float8_e4m3fn)[:, :4]
    k = torch.randn(n, 192, device="cuda").to(q.dtype)[:, :128]
    scale = torch.rand(n, 1, device="cuda")
    w = torch.randn(m, 4, device="cuda")
    if n == 8192:
        k.copy_(k[:16].repeat(n // 16, 1))
        scale.fill_(0.25)
        w = torch.randn(m, 8, device="cuda")[:, ::2]
    lo = torch.arange(m, device="cuda", dtype=torch.int32)
    hi = lo + n - m + 1
    hi[0] = 0
    args = q, (k, scale), w, lo, hi
    expected = _triton_fp8_mqa_logits(*args, "gfx1151")
    logits = flydsl_fp8_mqa_prefill_logits_gfx1151(*args)
    assert logits is not None
    assert torch.equal(logits.view(torch.int32), expected.view(torch.int32))

    def indices(scores, sentinel):
        out = torch.full((m, 2048), sentinel, device="cuda", dtype=torch.int32)
        top_k_per_row_prefill(scores, lo, hi, out, m, n, 1, 2048)
        return out

    assert torch.equal(indices(logits, -77), indices(expected, -99))
    # Non-unit inner strides must still take the Triton path.
    k_strided = k.T.contiguous().T
    args = q, (k_strided, scale), w, lo, hi
    assert flydsl_fp8_mqa_prefill_logits_gfx1151(*args) is None
    actual = try_rdna_fp8_mqa_logits(*args)
    assert actual is not None
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("n", [73728, 73729, 131072])
def test_gfx1151_fused_indexer_replay(n):
    """A changed fallback queue must select the same ordered indices on replay."""
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.v1.attention.ops.flydsl_kernels.rdna_fp8_mqa_prefill import (
        flydsl_fp8_mqa_prefill_logits_gfx1151,
    )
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
    assert try_indexer_prefill(*args, out, sampled=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        try_indexer_prefill(*args, out, sampled=True)
    for step in [3, 1]:
        # Zero-weight rows tie across all columns, including the cutoff.
        weights[::step].zero_()
        out.fill_(-77)
        graph.replay()
        scores = flydsl_fp8_mqa_prefill_logits_gfx1151(*args)
        assert scores is not None
        top_k_per_row_prefill(scores, lo, hi, ref, m, n, 1, 2048)
        assert torch.equal(ref, out)


def test_gfx1151_indexer_prefill_wide_replay():
    """Exercise 64-bit base offsets and a replay with new keys and bounds."""
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.v1.attention.ops.flydsl_kernels.rdna_fp8_mqa_prefill import (
        flydsl_fp8_mqa_prefill_logits_gfx1151,
    )
    from vllm.v1.attention.ops.rocm_rdna_mqa_logits import _triton_fp8_mqa_logits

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
    assert flydsl_fp8_mqa_prefill_logits_gfx1151(*args, out=out) is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_fp8_mqa_prefill_logits_gfx1151(*args, out=out)
    for end in (2047, 2049, n):
        k.copy_(torch.randn(k.shape, device="cuda"))
        hi.fill_(end)
        out.fill_(float("nan"))
        graph.replay()
        expected = _triton_fp8_mqa_logits(*args, "gfx1151")
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    ("tokens", "heads"), [(4, 8), (4, 16), (32, 8), (64, 16), (160, 8)]
)
def test_gfx950_sparse_mqa_split_merge_replay(tokens: int, heads: int):
    from vllm.models.mistral.mistral_large5.amd.sparse_mqa_gfx950 import (
        hip_sparse_mqa_fp8_fwd,
    )
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    torch.manual_seed(17)
    cache = torch.empty((32, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    k = torch.randn(2048, 256, device="cuda", dtype=torch.bfloat16)
    write_fp8_rows(k, torch.randn_like(k), cache, torch.arange(2048, device="cuda"))
    q = torch.randn(tokens, heads, 256, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(2048, (tokens, 1, 2048), dtype=torch.int32, device="cuda")
    counts = torch.full((tokens,), 2048, dtype=torch.int32, device="cuda")
    counts[:2] = torch.tensor([0, 17], device="cuda")
    indices[2, :, :2] = -1
    args = q, cache.view(-1, 1, FP8_ROW_BYTES), indices, 256**-0.5
    ref = triton_sparse_mqa_fp8_fwd(*args, topk_length=counts)
    out = torch.empty_like(q)
    hip_sparse_mqa_fp8_fwd(*args, topk_length=counts, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, maxima, lse = hip_sparse_mqa_fp8_fwd(*args, topk_length=counts, out=out)
    graph.replay()
    torch.testing.assert_close(out, ref[0], atol=0.002, rtol=0.012)
    torch.testing.assert_close(maxima, ref[1], atol=1e-5, rtol=0)
    torch.testing.assert_close(lse, ref[2], atol=1e-5, rtol=0)
    saved = out.clone()
    saved_indices = indices.clone()
    indices.fill_(-1)
    graph.replay()
    assert not out.count_nonzero().item()
    indices.copy_(saved_indices)
    graph.replay()
    assert torch.equal(out, saved)


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize(
    "rows,width",
    [(n, 4608) for n in (1, 3, 4, 8, 32)] + [(n, 2560) for n in (1, 3, 4, 8)],
)
def test_gfx950_attention_front(rows: int, fp8: bool, width: int):
    """The bundled launches write the bytes of the separate ones, on replay too."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    shuffle_weight = pytest.importorskip("aiter.ops.shuffle").shuffle_weight
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.models.mistral.mistral_large5.amd import gfx950_attn_region as region
    from vllm.models.mistral.mistral_large5.amd import gfx950_attn_region_fly as fly

    torch.manual_seed(rows)
    e8m0 = torch.float8_e8m0fnu

    def randn(*shape):
        return torch.randn(shape, device="cuda").to(torch.bfloat16)

    def mx8_weight(n):
        weight = (randn(n, 3072) * 16).to(torch.float8_e4m3fn)
        scale = torch.randint(110, 121, (n, 96), dtype=torch.uint8, device="cuda")
        return shuffle_weight(weight.contiguous()), scale.view(e8m0)

    qkv_w, query_w, key_w = mx8_weight(width), mx8_weight(512), randn(132, 3072)
    query_norm, key_norm = (randn(3072), randn(3072)), (randn(128), randn(128))
    x = randn(rows, 3072)
    slots = torch.randperm(8 * 64, device="cuda")[:rows]
    row = (FP8_ROW_BYTES, torch.uint8) if fp8 else (512, torch.bfloat16)
    lens = torch.randint(1, 8 * 64, (rows,), dtype=torch.int32, device="cuda")
    table = torch.randperm(8, device="cuda").to(torch.int32).expand(rows, 8)
    table = table.contiguous()

    def buffers():
        index = torch.zeros(8, 64, 132, dtype=torch.uint8, device="cuda")
        cache = torch.zeros(8, 64, row[0], dtype=row[1], device="cuda")
        topk = torch.zeros(rows, 2048, dtype=torch.int32, device="cuda")
        return index, cache, topk, torch.zeros(rows, 8 * 64, device="cuda")

    def mx8(a, scale, weight):
        return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            a, weight[0], scale.view(e8m0), weight[1], torch.bfloat16
        )

    def separate(index, cache, topk, logits):
        query = region.query_norm(x, *query_norm, True)
        query = mx8(*mxfp8_e4m3_quantize(query), query_w)
        key = rocm_unquantized_gemm_impl(x, key_w)
        _write_indexer_k(region.key_norm(key, *key_norm), index, slots, 0.0)
        qkv = mx8(*mxfp8_e4m3_quantize(x), qkv_w)
        (write_fp8_rows if fp8 else write_bf16_rows)(
            qkv[:, -512:-256], qkv[:, -256:], cache, slots
        )
        topk.fill_(-1)
        q, w = _indexer_q_quant_scale(
            query.view(rows, 4, 128), key[:, 128:], 16, 0.25, 0.0
        )
        workspace = rocm_aiter_mla_sparse._decode_logits_workspace
        rocm_aiter_mla_sparse._decode_logits_workspace = lambda *_: logits
        try:
            rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits_triton(
                q[:, None], index, w, lens, table, logits.shape[1]
            )
        finally:
            rocm_aiter_mla_sparse._decode_logits_workspace = workspace
        return qkv, query, key

    x_q, x_scale = mxfp8_e4m3_quantize(x)

    def bundled(index, cache, topk, logits):
        qkv, key, *query = fly.project(
            x_q, x_scale, x, qkv_w, key_w, query_norm, topk, True
        )
        if rows > fly.KEY_ROWS:
            key = rocm_unquantized_gemm_impl(x, key_w)
        query = fly.store(
            query, query_w, key, key_norm, index, slots, qkv, cache, slots, (0.0, 0.0)
        )
        region.index_logits(query, key[:, 128:], index, lens, table, logits, 0.25, 0.0)
        return qkv, query, key

    ours, graph = buffers(), torch.cuda.CUDAGraph()
    bundled(*ours)
    with torch.cuda.graph(graph):
        out = bundled(*ours)
    for _ in range(3):
        x.copy_(randn(rows, 3072))
        for new, old in zip(mxfp8_e4m3_quantize(x), (x_q, x_scale)):
            old.copy_(new)
        for buffer in ours:
            buffer.zero_()
        graph.replay()
        expected = buffers()
        expected = *separate(*expected), *expected
        for a, b in zip((*out, *ours), expected, strict=True):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )


@pytest.mark.parametrize("tokens,heads", [(1, 8), (4, 8), (8, 8), (4, 16)])
def test_gfx950_mqa_ahead(tokens: int, heads: int):
    """Two launches give the bytes of the remap, split and merge, on replay too."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    from vllm.models.mistral.mistral_large5.amd.gfx950_mqa_ahead import sparse_mqa_ahead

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
        sparse_mqa_ahead(query, rows, stride, page, topk, table, request, 1 / 16, out)

    topk = indices(blocks * page)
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


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_gfx950_index_topk(rows: int):
    """The partitioned top-k selects and orders the keys AITER's decode top-k does."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.mistral.mistral_large5.amd.gfx950_index_topk_fly import index_topk

    torch.manual_seed(rows)
    inf, nan = float("inf"), float("nan")
    scores = torch.empty((rows, 40960), device="cuda")
    lens = torch.empty(rows, dtype=torch.int32, device="cuda")
    ours, theirs = (
        torch.empty((rows, 2048), dtype=torch.int32, device="cuda") for _ in range(2)
    )
    graph = torch.cuda.CUDAGraph()
    lens.fill_(4096)
    index_topk(scores.normal_(), lens, ours)
    with torch.cuda.graph(graph):
        index_topk(scores, lens, ours)
    shapes = {
        "plain": lambda x: x,
        "ties": lambda x: x.round(),
        "equal": lambda x: x * 0 + 1,
        "signed zeros": lambda x: x.sign() * 0.0,
        "wide": lambda x: x * torch.exp(20 * torch.randn_like(x)),
        "one outlier": lambda x: x.scatter(1, x.argmax(1, keepdim=True), 1e30),
        "infinite": lambda x: torch.where(x.abs() > 1.5, x * inf, x),
        "nan": lambda x: torch.where(x > 2, nan, x),
    }
    for name, shape in shapes.items():
        for length in (3, 2048, 2049, 9000, 12288, 12289, 40960):
            scores.copy_(shape(torch.randn_like(scores)))
            lens.copy_((length - torch.arange(rows, device="cuda")).clamp_min(0))
            graph.replay()
            rocm_aiter_ops.indexer_top_k_decode(
                scores, 1, lens, theirs, 2048, stable=True
            )
            assert torch.equal(ours, theirs), (name, length)


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("tokens", [72, 127, 128])
def test_gfx950_token_mqa_matches_released_decode(tokens: int, fp8: bool):
    from vllm.models.mistral.mistral_large5.amd import gfx950_token_mqa
    from vllm.models.mistral.mistral_large5.amd.sparse_mqa_gfx950 import (
        hip_sparse_mqa_fp8_fwd,
    )
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    torch.manual_seed(17)
    gfx950_token_mqa._zero_row()
    page, stride, topk, width = 1280, 1536, 2048, 528 if fp8 else 512
    requests = torch.arange(tokens, device="cuda", dtype=torch.int32) // 2
    table = torch.zeros((tokens, 103), device="cuda", dtype=torch.int32)
    dtype = torch.uint8 if fp8 else torch.bfloat16
    rows = torch.zeros((2 * tokens * stride, width), device="cuda", dtype=dtype)
    q = torch.empty((tokens, 16, 256), device="cuda", dtype=torch.bfloat16)
    positions = torch.empty((tokens, topk), device="cuda", dtype=torch.int32)
    released = hip_sparse_mqa_fp8_fwd if fp8 else triton_sparse_mqa_fwd
    expected, actual = torch.empty_like(q), torch.empty_like(q)

    def fill(low: int, high: int):
        q.normal_()
        lens = torch.randint(low, high + 1, (tokens, 1), device="cuda")
        order = torch.arange(topk, device="cuda", dtype=torch.int32)
        positions.copy_(torch.where(order < lens, order, -1))
        table[:, :2] = torch.randperm(2 * tokens, device="cuda").view(tokens, 2)
        if fp8:
            rows[:, :512].random_(0, 127)
            scales = rows[:, 512:].view(torch.float32)
            scales.copy_(2.0 ** torch.randint(-10, -5, scales.shape, device="cuda"))
        else:
            rows.normal_(std=0.4)

    def run_released():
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
        released(*args, topk_length=counts, out=expected)

    def run_fused():
        assert gfx950_token_mqa.supported(q, positions, requests, table, actual)
        gfx950_token_mqa.run(
            q,
            rows,
            positions,
            requests,
            table,
            page,
            stride,
            1 / 16,
            actual,
        )

    fill(1024, 1536)
    run_released()
    run_fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_released()
        run_fused()
    for bounds in ((1, 40), (1000, 1030), (1024, 1536), (1500, 2048)):
        fill(*bounds)
        actual.fill_(7)
        graph.replay()
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("gaps", [(120, 126), (126, 134), (129, 134), (128, 160)])
def test_gfx950_token_mqa_matches_released_on_subnormal_weights(gaps):
    """Keys far below the maximum get weights that BF16 holds as subnormals.

    In each group of eight keys two large values cancel, so the accumulator keeps
    only the small ones and shows every bit that the MFMA alignment drops.
    """
    from vllm.models.mistral.mistral_large5.amd import gfx950_token_mqa
    from vllm.models.mistral.mistral_large5.amd.sparse_mqa_gfx950 import (
        hip_sparse_mqa_fp8_fwd,
    )
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")
    torch.manual_seed(23)
    gfx950_token_mqa._zero_row()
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
        hip_sparse_mqa_fp8_fwd(
            q,
            rows.unsqueeze(1),
            indices.unsqueeze(1),
            1 / 16,
            topk_length=counts,
            out=expected,
        )
        args = (q, rows, positions, requests, table, page, page, 1 / 16, actual)
        gfx950_token_mqa.run(*args)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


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


def test_octave_selective_fp8_uses_decoder_block_indices():
    from vllm.config import CacheConfig, VllmConfig
    from vllm.transformers_utils.configs.mistral import MistralLarge5Config

    text = MistralLarge5Config(
        num_hidden_layers=3, hybrid_layer_pattern="M-*E*E", index_topk=2048
    )
    config = VllmConfig(
        cache_config=CacheConfig(cache_dtype="octave_k3v4"),
        additional_config={"octave_fp8_layers": [1]},
    )
    assert sparse_mqa_cache_config(config, text, 1).cache_dtype == "fp8_ds_mla"
    for idx in (2, None):  # Other target block and the draft model.
        assert sparse_mqa_cache_config(config, text, idx).cache_dtype == "octave_k3v4"
    config.additional_config = {"octave_fp8_layers": [0]}
    with pytest.raises(ValueError, match="octave_fp8_layers"):
        sparse_mqa_cache_config(config, text, 1)


_FORMATS = {
    "octave_k3v3_compact": rocm_octave.OctaveFormat.from_cache_dtype(
        "octave_k3v3_compact", 256, 0
    ),
    "octave_k4v4": rocm_octave.OctaveFormat.from_cache_dtype("octave_k4v4", 256, 0),
    "octave_k3v4": rocm_octave.OctaveFormat.from_cache_dtype("octave_k3v4", 256, 64),
}


def _octave_reference(q, cache, table, req, topk, fmt):
    page = cache.shape[2]
    out = torch.zeros_like(q, dtype=torch.float32)
    for i in range(len(q)):
        pos = topk[i][topk[i] >= 0].long()
        if not pos.numel():
            continue
        pages = table[req[i], pos // page]
        k, v = rocm_octave.reference_dequantize(cache[pages, :, pos % page], fmt)
        logits = q[i].float() @ k[:, 0].T * 256**-0.5
        out[i] = logits.softmax(-1) @ v[:, 0]
    return out


def _octave_layer(heads, topk, dtype):
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention import Attention

    config = VllmConfig(cache_config=CacheConfig(cache_dtype=dtype, block_size=64))
    with set_current_vllm_config(config):
        layer = Attention(
            heads,
            256,
            256**-0.5,
            num_kv_heads=1,
            cache_config=config.cache_config,
            attn_backend=MistralSparseMQABackend,
        )
    layer.register_buffer("topk_indices_buffer", topk, persistent=False)
    return layer, config


def test_octave_k4v4_matches_two_full_head_v_encodings():
    # K4V4 uses the original four-bit V quantizer independently for both halves.
    torch.manual_seed(47)
    kv = torch.randn(8, 2, 256, device="cuda", dtype=torch.bfloat16)
    kv[0].zero_()
    kv[1, 0, 17] = 256
    kv[2, 1, 127] = -128
    k, v = kv.split(1, 1)
    slots = torch.arange(len(k), device="cuda")
    cache = torch.zeros(1, 1, 64, 260, device="cuda", dtype=torch.uint8)
    layer, _ = _octave_layer(8, None, "octave_k4v4")
    layer.impl.do_kv_cache_update(layer, k, v, cache, slots)

    fmt = _FORMATS["octave_k3v4"]
    for part, x in enumerate((k, v)):
        ref = rocm_octave.reference_quantize(x, x, fmt)[:, 0]
        rows = cache[0, 0, : len(k)]
        start = 128 * part
        torch.testing.assert_close(
            rows[:, start : start + 128], ref[:, fmt.off_v : fmt.off_scales]
        )
        scale = fmt.off_scales + 2 * fmt.num_k_scales
        torch.testing.assert_close(
            rows[:, 256 + 2 * part : 258 + 2 * part], ref[:, scale : scale + 2]
        )


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("dtype", _FORMATS)
def test_octave_sparse_mqa_mixed(heads, dtype):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    fmt = _FORMATS[dtype]
    torch.manual_seed(41)
    lengths = [63, 64, 65, 2047, 2048, 2049]
    # Six decodes followed by a prefill that crosses a workspace chunk boundary.
    contexts = lengths + list(range(1985, 2050))
    n = len(contexts)
    topk = torch.full((n, 2048), -1, device="cuda", dtype=torch.int32)
    for i, length in enumerate(contexts):
        pos = torch.randperm(length, device="cuda", dtype=torch.int32)[:2048]
        topk[i, : len(pos)] = pos
    topk = topk.roll(19, dims=1)  # Include holes before live entries.
    layer, config = _octave_layer(heads, topk, dtype)
    spec = MistralSparseMQABackend.customize_spec(
        layer.get_kv_cache_config(config).spec
    )
    assert spec.page_size_bytes == 64 * fmt.slot_bytes
    table = torch.stack(
        [torch.randperm(68, device="cuda", dtype=torch.int32)[:34] for _ in range(7)]
    )[:, :33]
    backing = torch.zeros(68, 1, 71, fmt.slot_bytes, device="cuda", dtype=torch.uint8)
    cache = backing[:, :, :64]
    kv = torch.randn(68 * 64 + 1, 2, 256, device="cuda", dtype=torch.bfloat16)
    k, v = kv.split(1, 1)
    slots = torch.arange(len(k), device="cuda")
    slots[-1] = -1
    layer.impl.do_kv_cache_update(layer, k, v, cache, slots)
    packed = rocm_octave.reference_quantize(k[:64], v[:64], fmt)
    torch.testing.assert_close(cache[0, 0], packed[:, 0])
    assert not backing[:, :, 64:].count_nonzero().item()

    starts = torch.tensor([0, 1, 2, 3, 4, 5, 6, n], dtype=torch.int32)
    cm = CommonAttentionMetadata(
        query_start_loc=starts.cuda(),
        query_start_loc_cpu=starts,
        seq_lens=torch.tensor(lengths + [2049], device="cuda", dtype=torch.int32),
        num_reqs=7,
        num_actual_tokens=n,
        max_query_len=65,
        max_seq_len=2049,
        block_table_tensor=table,
        slot_mapping=slots[:n],
    )
    builder = SparseMQAMetadataBuilder(spec, [layer.layer_name], config, cache.device)
    md = builder.build(0, cm)
    assert md.num_decode_tokens == 6
    q = torch.randn(n, heads + 2, 256, device="cuda", dtype=torch.bfloat16)[:, :heads]
    out = layer.impl.forward(layer, q, k, v, cache, md, torch.empty_like(q))
    req = torch.arange(n, device="cuda").clamp_max(6)
    ref = _octave_reference(q, cache, table, req, topk, fmt)
    err = (out.float() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    assert err.max().item() < 0.02


@pytest.mark.parametrize("dtype", _FORMATS)
def test_octave_sparse_mqa_mtp_graph_replay(dtype):
    fmt = _FORMATS[dtype]
    torch.manual_seed(43)
    cache = torch.zeros(3, 1, 64, fmt.slot_bytes, device="cuda", dtype=torch.uint8)
    table = torch.tensor([[2, 0]], device="cuda", dtype=torch.int32)
    q = torch.randn(4, 16, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    req = torch.zeros(4, device="cuda", dtype=torch.int32)
    slots = torch.full((4,), -1, device="cuda", dtype=torch.int64)
    topk = torch.full((4, 2048), -1, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    layer, _ = _octave_layer(16, topk, dtype)
    md = SparseMQAMetadata(
        4,
        table,
        slots,
        req,
        torch.tensor([67], device="cuda", dtype=torch.int32),
        torch.tensor([0, 4], device="cuda", dtype=torch.int32),
        4,
    )

    def run():
        layer.impl.do_kv_cache_update(layer, k, v, cache, slots)
        layer.impl.forward(layer, q, k, v, cache, md, out)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for accepted in (3, 0, 2, 1):
        length = accepted + 1
        table[0, 1] = accepted % 2
        pos = torch.arange(63, 63 + length, device="cuda")
        slots.fill_(-1)
        topk.fill_(-1)
        slots[:length] = table[0, pos // 64] * 64 + pos % 64
        for i in range(length):
            topk[i, : i + 1] = pos[: i + 1]
        v.normal_()
        graph.replay()
        packed = rocm_octave.reference_quantize(k[:length], v[:length], fmt)
        torch.testing.assert_close(
            cache.view(-1, 1, fmt.slot_bytes)[slots[:length]], packed
        )
        ref = _octave_reference(q, cache, table, req, topk, fmt)
        assert (out.float() - ref).norm() < 0.02 * ref.norm()
        assert not out[length:].count_nonzero().item()


@pytest.mark.parametrize("dtype", _FORMATS)
def test_octave_sparse_mqa_wide_byte_offset(dtype):
    fmt = _FORMATS[dtype]
    torch.manual_seed(45)
    page = 64
    last = 2**31 // (fmt.slot_bytes * page) + 1
    cache = torch.empty(
        last + 1, 1, page, fmt.slot_bytes, device="cuda", dtype=torch.uint8
    )
    cache[0].zero_()
    table = torch.tensor([[last]], device="cuda", dtype=torch.int32)
    req = torch.zeros(2, device="cuda", dtype=torch.int32)
    topk = torch.full((2, 2048), -1, device="cuda", dtype=torch.int32)
    topk[:, 0] = 63
    slots = torch.tensor([last * page + 63], device="cuda")
    layer, _ = _octave_layer(8, topk, dtype)
    q = torch.randn(2, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    layer.impl.do_kv_cache_update(layer, k, v, cache, slots)
    md = SparseMQAMetadata(
        2,
        table,
        slots,
        req,
        torch.tensor([64], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        1,
    )
    out = layer.impl.forward(layer, q, k, v, cache, md, torch.empty_like(q))
    ref = _octave_reference(q, cache, table, req, topk, fmt)
    assert (out.float() - ref).norm() < 0.01 * ref.norm()
    assert not cache[0].count_nonzero().item()


@pytest.mark.parametrize(("tokens", "heads"), [(15, 16), (16, 16), (63, 8), (65, 8)])
def test_rdna_fp8_prefill_dispatch(monkeypatch, tokens, heads):
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as ops

    if not ops.GFX1151:
        pytest.skip("requires gfx1151")
    pytest.importorskip("flydsl")
    torch.manual_seed(112)
    q = torch.randn(tokens, heads + 1, 256, device="cuda", dtype=torch.bfloat16)[
        :, :heads
    ]
    kv = torch.empty(2, 64, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8)
    k = torch.randn(128, 256, device="cuda", dtype=q.dtype)
    write_fp8_rows(
        k, torch.randn_like(k), kv, torch.arange(128, device="cuda"), scale_floor=0.0
    )
    kv = kv.view(128, 1, FP8_ROW_BYTES)
    ids = torch.randint(-1, 128, (tokens, 1, 128), device="cuda", dtype=torch.int32)
    counts = torch.arange(tokens, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    fn = ops._flydsl_prefill()
    assert fn is not None
    used = []

    def record(*args):
        result = fn(*args)
        used.append(result is not None)
        return result

    monkeypatch.setattr(ops, "_flydsl_prefill", lambda: record)

    def run(splits):
        return ops.rdna_sparse_mqa_fp8_fwd(
            q, kv, ids, 0.0625, topk_length=counts, out=out, num_splits=splits
        )

    run(2)
    assert not any(used)
    actual = run(None)
    assert actual[0] is out
    assert any(used) == (tokens >= 16)
    monkeypatch.setattr(ops, "_flydsl_prefill", lambda: None)
    ref = ops.triton_sparse_mqa_fp8_fwd(q, kv, ids, 0.0625, topk_length=counts)
    torch.testing.assert_close(actual[0], ref[0], atol=0.032, rtol=0)
    for x, y in zip(actual[1:], ref[1:]):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("heads", [8, 16])
def test_rdna_prefill_wide_cache(heads):
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as ops

    if not ops.GFX1151:
        pytest.skip("requires gfx1151")
    pytest.importorskip("flydsl")
    fn = ops._flydsl_prefill()
    assert fn is not None
    torch.manual_seed(405)
    tokens = 65
    q = torch.randn(tokens, heads, 256, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(2, 64, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8)
    k = torch.randn(128, 256, device="cuda", dtype=q.dtype)
    write_fp8_rows(
        k, torch.randn_like(k), cache, torch.arange(128, device="cuda"), scale_floor=0.0
    )
    compact = cache.view(128, 1, FP8_ROW_BYTES)
    # Interleave compact rows on either side of both the signed and unsigned
    # 32-bit byte limits. Only these rows of the large cache need initialization.
    gap = (1 << 31) // FP8_ROW_BYTES + 1
    large = torch.empty(
        2 * gap + 128, 1, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8
    )
    rows = torch.arange(128, device="cuda")
    dest = rows + (rows % 3) * gap
    large[dest] = compact
    idx = torch.randint(0, 128, (tokens, 1, 128), device="cuda", dtype=torch.int32)
    wide_idx = dest[idx.long()].int()

    def run(kv, ids):
        out = fn(q, kv, ids, 0.0625, None, torch.empty_like(q), None)
        assert out is not None
        return out

    run(large, wide_idx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(large, wide_idx)
    for x in actual:
        x.fill_(torch.nan)
    q.normal_()
    graph.replay()
    ref = run(compact, idx)
    for a, b in zip(actual, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("tokens", "heads"), [(64, 16), (31, 8), (32, 8), (255, 8), (256, 8), (257, 8)]
)
def test_gfx1201_fp8_prefill_dispatch(monkeypatch, tokens, heads):
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as ops

    if not ops.rdna_decode.GFX1201:
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    torch.manual_seed(112)
    q = torch.randn(tokens, heads + 1, 256, device="cuda", dtype=torch.bfloat16)[
        :, :heads
    ]
    kv = torch.empty(2, 64, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8)
    k = torch.randn(128, 256, device="cuda", dtype=q.dtype)
    write_fp8_rows(
        k, torch.randn_like(k), kv, torch.arange(128, device="cuda"), scale_floor=0.0
    )
    kv = kv.view(128, 1, FP8_ROW_BYTES)
    ids = torch.randint(-1, 128, (tokens, 1, 128), device="cuda", dtype=torch.int32)
    counts = torch.arange(tokens, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    fn = ops._gfx1201_flydsl_prefill()
    assert fn is not None
    used = []

    def record(*args):
        result = fn(*args)
        used.append(result is not None)
        return result

    monkeypatch.setattr(ops, "_gfx1201_flydsl_prefill", lambda: record)

    def run(splits):
        return ops.gfx1201_sparse_mqa_fp8_fwd(
            q, kv, ids, 0.0625, topk_length=counts, out=out, num_splits=splits
        )

    run(2)
    assert not any(used)
    actual = run(None)
    assert actual[0] is out
    assert any(used) == ((ops.rdna_decode.INVARIANT or tokens >= 32) and heads == 8)
    monkeypatch.setattr(ops, "_gfx1201_flydsl_prefill", lambda: None)
    ref = ops.triton_sparse_mqa_fp8_fwd(q, kv, ids, 0.0625, topk_length=counts)
    torch.testing.assert_close(actual[0], ref[0], atol=0.032, rtol=0)
    for x, y in zip(actual[1:], ref[1:]):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


def test_gfx1201_prefill_wide_cache():
    heads = 8
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as ops

    if not ops.rdna_decode.GFX1201:
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    fn = ops._gfx1201_flydsl_prefill()
    assert fn is not None
    torch.manual_seed(405)
    tokens = 257
    q = torch.randn(tokens, heads, 256, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(2, 64, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8)
    k = torch.randn(128, 256, device="cuda", dtype=q.dtype)
    write_fp8_rows(
        k, torch.randn_like(k), cache, torch.arange(128, device="cuda"), scale_floor=0.0
    )
    compact = cache.view(128, 1, FP8_ROW_BYTES)
    # Interleave compact rows on either side of both the signed and unsigned
    # 32-bit byte limits. Only these rows of the large cache need initialization.
    gap = (1 << 31) // FP8_ROW_BYTES + 1
    large = torch.empty(
        2 * gap + 128, 1, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8
    )
    rows = torch.arange(128, device="cuda")
    dest = rows + (rows % 3) * gap
    large[dest] = compact
    idx = torch.randint(0, 128, (tokens, 1, 128), device="cuda", dtype=torch.int32)
    wide_idx = dest[idx.long()].int()

    def run(kv, ids):
        out = fn(q, kv, ids, 0.0625, None, torch.empty_like(q), None)
        assert out is not None
        return out

    run(large, wide_idx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(large, wide_idx)
    for x in actual:
        x.fill_(torch.nan)
    q.normal_()
    graph.replay()
    ref = run(compact, idx)
    for a, b in zip(actual, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_gfx1201_sparse_invariant_replay(monkeypatch):
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as ops

    if not ops.rdna_decode.GFX1201:
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    monkeypatch.setattr(ops.rdna_decode, "INVARIANT", True)
    torch.manual_seed(112)
    kv = torch.empty(32, 128, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8)
    k = torch.randn(4096, 256, device="cuda", dtype=torch.bfloat16)
    write_fp8_rows(k, torch.randn_like(k), kv, torch.arange(4096, device="cuda"))
    rows = kv.view(-1, 1, FP8_ROW_BYTES)
    q = torch.randn(257, 8, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(4096, (257, 1, 2048), device="cuda", dtype=torch.int32)
    lens = torch.randint(2049, (257,), device="cuda", dtype=torch.int32)
    lens[0], lens[1], lens[24] = 0, 2048, 1
    ids.masked_fill_(torch.arange(2048, device="cuda") >= lens[:, None, None], -1)

    def run(start, m):
        s = slice(start, start + m)
        return ops.gfx1201_sparse_mqa_fp8_fwd(
            q[s], rows, ids[s], 0.0625, topk_length=lens[s]
        )[0]

    ref = run(0, len(q))
    for m in (1, 4, 12, 24, 48, 49, 92):
        assert torch.equal(run(1, m), ref[1 : m + 1])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(1, 24)
    q.neg_()
    graph.replay()
    assert torch.equal(out, run(0, len(q))[1:25])
