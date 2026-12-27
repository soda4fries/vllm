# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token embedding of gfx950 TP2 in one launch, from a copy of the whole table.

The released path masks the token IDs, looks up this rank's half, clears the rows of
the other rank and adds both ranks. That sum is the row itself, with -0 turned into
+0, and zeros for an ID outside the vocabulary.
"""

import functools

import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

V, K = 262144, 3072


@triton.jit
def _lookup_triton(ids, table, out, V: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row).to(tl.int64)
    ok = (token >= 0) & (token < V)
    source = table + tl.where(ok, token, 0) * (K // 2)
    # Pairs of BF16 values as int32.
    for start in tl.static_range(0, K // 2, 512):
        col = start + tl.arange(0, 512)
        pair = tl.load(source + col)
        low, high = pair & 0xFFFF, pair & -65536
        low = tl.where(low == 0x8000, 0, low)
        high = tl.where(high == -(1 << 31), 0, high)
        tl.store(out + row * (K // 2) + col, tl.where(ok, low | high, 0))


@functools.cache
def _lookup():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops
    from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
    from flydsl.expr import range_constexpr

    from .gfx950_certified_head_fly import _buf, _first, _load, _smem

    @flyc.kernel(name="ml5_tp2_embed", known_block_size=[64, 1, 1])
    def kernel(p_ids: fx.Int64, p_table: fx.Int64, p_out: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        row = fx.Int64(_first(fx.Int32(fx.block_idx.x)))
        token = _smem(_buf(p_ids + row * 4, 4), fx.Int32(0), 1)
        ok = (token >= fx.Int32(0)) & (token < fx.Int32(V))
        source = ok.select(token, fx.Int32(0))

        def clear(pair):
            """Zeros for an unknown token, and +0 for each -0 of a pair of values."""
            pair = fx.Int32(pair)
            low, high = pair & fx.Int32(0xFFFF), pair & fx.Int32(-65536)
            low = (low == fx.Int32(0x8000)).select(fx.Int32(0), low)
            high = (high == fx.Int32(-(1 << 31))).select(fx.Int32(0), high)
            return ok.select(low | high, fx.Int32(0))

        rows = _buf(p_table + fx.Int64(source) * (K * 2), K * 2)
        outr = _buf(p_out + row * (K * 2), K * 2)
        for part in range_constexpr(K // 512):
            at = lane * fx.Int32(4) + fx.Int32(256 * part)
            pairs = _load(rows, at, 4, fx.Int32)
            clean = fx.Vector.from_elements(
                [clear(pairs[i]) for i in range(4)], fx.Int32
            )
            buffer_ops.buffer_store(clean, outr, at)

    @flyc.jit
    def launch(
        p_ids: fx.Int64,
        p_table: fx.Int64,
        p_out: fx.Int64,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_ids, p_table, p_out).launch(
            grid=(n, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


def lookup(ids: torch.Tensor, table: torch.Tensor, backend: str) -> torch.Tensor:
    """BF16 rows [n, K] of int32 `ids` [n]."""
    n = ids.numel()
    out = table.new_empty((n, K))
    if backend == "triton":
        pairs = table.view(torch.int32), out.view(torch.int32)
        _lookup_triton[(n,)](ids, *pairs, V, K, num_warps=16)
    else:
        from .gfx950_certified_head_fly import _go

        _go(_lookup(), ids, table, out, ints=(n,))
    return out


@torch.no_grad()
def attach(layer: torch.nn.Module) -> None:
    """Gather the table of a plain TP2 BF16 embedding, or refresh it in place."""
    w = getattr(layer, "weight", None)
    if (
        getattr(layer, "tp_size", 1) != 2
        or w is None
        or w.shape != (V // 2, K)
        or w.dtype != torch.bfloat16
        or layer.shard_indices.num_added_elements
    ):
        return
    table = getattr(layer, "ml5_table", None)
    if table is None:
        table = torch.empty(V, K, dtype=w.dtype, device=w.device)
    half = V // 2
    for a in range(0, half, 16384):
        both = tensor_model_parallel_all_gather(w.data[a : a + 16384], dim=0)
        for rank, rows in enumerate(both.chunk(2)):
            table[rank * half + a :][:16384] = rows
    mag = table.view(torch.int16) & 0x7FFF
    # The reduction may flush denormals and quiet NaNs. Every rank sees one table.
    if ((mag >= 0x7F80) | ((mag > 0) & (mag < 0x0080))).any():
        logger.warning("Special values in the embedding, keeping the released path")
        layer.ml5_table = None
        return
    layer.ml5_table = table
    logger.info(
        "gfx950 TP2 embedding (%s): %.1f MiB table",
        envs.VLLM_ROCM_ML5_TP2_EMBED,
        table.nbytes / 2**20,
    )


def embed(layer: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """`layer(ids)`, from the whole table when there is one."""
    table = getattr(layer, "ml5_table", None)
    if (
        table is None
        or ids.dtype != torch.int32
        or ids.ndim != 1
        or not ids.is_contiguous()
        or ids.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return layer(ids)
    return lookup(ids, table, envs.VLLM_ROCM_ML5_TP2_EMBED)
