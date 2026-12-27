# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.kernels.linear.mixed_precision import (
    rdna_int4_shortlist_gfx1151 as shortlist,
)
from vllm.platforms import current_platform


def _on_gfx1151():
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        return False
    from vllm.platforms.rocm import on_gfx1151

    return on_gfx1151()


gfx1151 = pytest.mark.skipif(not _on_gfx1151(), reason="needs gfx1151")


def _head(n, k, device="cpu"):
    """A random INT4 head in the RDNAHybridW4A16LinearKernel layout, and its rows."""
    g = torch.Generator(device).manual_seed(0)
    q = torch.randint(0, 16, (n, k), device=device, generator=g)
    zp = torch.randint(4, 12, (n, k // 32), device=device, generator=g)
    s = (torch.rand((n, k // 32), device=device, generator=g) * 1e-3 + 1e-3).bfloat16()
    shift = 4 * torch.arange(8, device=device)
    word = (q.view(n, -1, 8)[..., [0, 2, 4, 6, 1, 3, 5, 7]] << shift).sum(-1)
    w_zp = (zp.view(-1, 8, k // 32) << shift[:, None]).sum(1)
    w = ((q.view(n, -1, 32) - zp[..., None]) * s.float()[..., None]).view(n, k)
    return word.to(torch.int32).view(torch.int8), s, w_zp.to(torch.int32), w


def test_codes_rank_like_the_weights():
    n, k, columns = 2 * shortlist.SLOTS, 256, 128
    w_q, w_s, w_zp, w = _head(n, k)
    assert torch.equal(shortlist.dequantize_rows(w_q, w_s, w_zp, slice(8, 24)), w[8:24])
    dims, codes, scales = shortlist.build_codes(w_q, w_s, w_zp, columns=columns)
    assert torch.equal(dims, w.square().sum(0).topk(columns).indices.sort().values)
    row = torch.arange(n)
    pos = row % 2 * shortlist.SLOTS + row // 2
    c = (codes[:, pos].t()[..., None] >> (2 * torch.arange(16))) & 3
    level = ((c & 1) * 2 + 1) * (1 - (c & 2))
    kept = w[:, dims.long()]
    assert torch.equal(level.flatten(1) < 0, kept < 0)
    approx = level.flatten(1) * scales[pos][:, None]
    assert ((approx - kept).square().sum() / kept.square().sum()) < 0.2


def _layer(k):
    n = shortlist.SHAPE[0]
    w_q, w_s, w_zp, w = _head(n, k, "cuda")
    layer = torch.nn.Module()
    layer.quant_method = torch.nn.Module()
    layer.quant_method.kernel = type(
        "Kernel", (), {"_get_weight_params": lambda self, layer: (w_q, w_s, w_zp)}
    )()
    shortlist.attach(layer, w_q, w_s, w_zp)
    return layer, w


@gfx1151
def test_greedy_ids():
    n, k = shortlist.SHAPE
    layer, w = _layer(k)
    vocab = torch.randperm(4 * n, device="cuda")[:n].sort().values

    def pick(x):
        return shortlist.greedy_ids(layer, x, vocab)

    assert pick(torch.zeros((2, k), dtype=torch.bfloat16, device="cuda")) is None
    for r in (0, 1, 31, 32, 2047, 2048, 40000, n - 1):
        assert pick(w[r : r + 1].bfloat16()).item() == vocab[r]
    # Bad inputs still give a valid ID and leave the state clean.
    for bad in (float("nan"), float("inf"), 0.0, 3e38):
        x = torch.full((1, k), bad, dtype=torch.bfloat16, device="cuda")
        assert (vocab == pick(x)).any()
        assert layer.shortlist_key.item() == layer.shortlist_count.item() == 0
    assert pick(w[7:8].bfloat16()).item() == vocab[7]


@gfx1151
def test_top2_parts():
    n, k = shortlist.SHAPE
    layer, w = _layer(k)
    chunks = n // shortlist.SLOTS
    vocab = torch.arange(n, device="cuda")
    for r in (0, 33, 2048, n - 1):
        # x mixes two rows, so each ranks first in its own chunk.
        x = (w[r] + 0.9 * w[(r + 5) % n])[None].bfloat16()
        parts = shortlist.top2_parts(layer, x, vocab)
        assert parts is not None
        values, index = parts
        logits = x.float() @ w.float().T
        assert values.shape == (chunks, 3) and index.shape == (chunks, 2)
        assert torch.equal(
            index % chunks, torch.arange(chunks, device="cuda")[:, None].expand(-1, 2)
        )
        assert torch.allclose(values[:, :2], logits[0][index.long()], rtol=1e-4)
        assert (values[:, 0] >= values[:, 1]).all() and (values[:, 2] >= 1).all()
        flat = values[:, :2].flatten()
        assert set(index.flatten()[flat.topk(2).indices].tolist()) == {r, (r + 5) % n}
