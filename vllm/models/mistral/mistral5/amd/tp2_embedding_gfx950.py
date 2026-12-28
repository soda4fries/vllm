# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2 token embedding in one launch, from a copy of the whole table.

The vocab-parallel lookup masks the token IDs, looks up this rank's half,
clears the rows of the other rank and all-reduces. That sum is the row itself
with -0 turned into +0, and zeros for an ID outside the vocabulary, which this
lookup reproduces without the all-reduce.
"""

import functools

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)

logger = init_logger(__name__)

V, K = 262144, 3072


@functools.cache
def _lookup():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops
    from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
    from flydsl.expr import range_constexpr, rocdl

    def buf(addr, nbytes):
        return buffer_ops.create_buffer_resource_from_addr(
            addr, num_records_bytes=nbytes
        )

    @flyc.kernel(name="mistral5_tp2_embed", known_block_size=[64, 1, 1])
    def kernel(p_ids: fx.Int64, p_table: fx.Int64, p_out: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        block = fx.as_ir_value(fx.Int32(fx.block_idx.x))
        row = fx.Int64(rocdl.readfirstlane(block.type, block))
        ids = buf(p_ids + row * 4, 4)
        token = fx.Int32(
            buffer_ops.buffer_load(ids, fx.Int32(0), vec_width=1, is_scalar=True)
        )
        ok = (token >= fx.Int32(0)) & (token < fx.Int32(V))

        def clear(pair):
            """Zeros for an unknown token, and +0 for each -0 of a BF16 pair."""
            pair = fx.Int32(pair)
            low, high = pair & fx.Int32(0xFFFF), pair & fx.Int32(-65536)
            low = (low == fx.Int32(0x8000)).select(fx.Int32(0), low)
            high = (high == fx.Int32(-(1 << 31))).select(fx.Int32(0), high)
            return ok.select(low | high, fx.Int32(0))

        rows = buf(p_table + fx.Int64(ok.select(token, fx.Int32(0))) * (K * 2), K * 2)
        outr = buf(p_out + row * (K * 2), K * 2)
        for part in range_constexpr(K // 512):
            at = lane * fx.Int32(4) + fx.Int32(256 * part)
            pairs = fx.Vector(
                buffer_ops.buffer_load(rows, at, vec_width=4, dtype=fx.Int32)
            )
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


def lookup(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """BF16 rows [n, K] of int32 `ids` [n]."""
    import flydsl.expr as fx

    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    out = table.new_empty((ids.numel(), K))
    _run_compiled(
        _lookup(),
        *(fx.Int64(t.data_ptr()) for t in (ids, table, out)),
        fx.Int32(ids.numel()),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


@torch.no_grad()
def attach(layer: VocabParallelEmbedding) -> None:
    """Gather the table of a plain TP2 BF16 embedding, or refresh it in place."""
    w = layer.weight
    if (
        layer.tp_size != 2
        or w.shape != (V // 2, K)
        or w.dtype != torch.bfloat16
        or layer.shard_indices.num_added_elements
    ):
        return
    table = getattr(layer, "full_table", None)
    if table is None:
        table = torch.empty(V, K, dtype=w.dtype, device=w.device)
    half = V // 2
    for a in range(0, half, 16384):
        both = tensor_model_parallel_all_gather(w.data[a : a + 16384], dim=0)
        for rank, rows in enumerate(both.chunk(2)):
            table[rank * half + a :][:16384] = rows
    mag = table.view(torch.int16) & 0x7FFF
    # The all-reduce may flush subnormals and quiet NaNs. Every rank sees one table.
    if ((mag >= 0x7F80) | ((mag > 0) & (mag < 0x0080))).any():
        logger.warning("Special values in the embedding, keeping the TP lookup")
        layer.full_table = None
        return
    layer.full_table = table


def embed(layer: VocabParallelEmbedding, ids: torch.Tensor) -> torch.Tensor:
    """`layer(ids)`, from the whole table when there is one."""
    table = getattr(layer, "full_table", None)
    if (
        table is None
        or ids.dtype != torch.int32
        or ids.ndim != 1
        or not ids.is_contiguous()
        or ids.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return layer(ids)
    return lookup(ids, table)
