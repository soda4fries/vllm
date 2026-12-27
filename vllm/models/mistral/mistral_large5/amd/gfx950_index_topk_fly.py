# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-2048 of rows of up to 16384 keys on gfx950, in index order.

AITER's stable decode top-k returns the selected keys by ascending index, with
equal scores taken from the lowest index. So a row needs one threshold and one
ordered compaction. A histogram between the row's extremes isolates the bin of
the 2048th key, and only that bin's few keys are compared with each other.
Longer rows and scores a linear histogram cannot separate take AITER's body.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.kernels_common import atomic_add_i32
from aiter.ops.flydsl.kernels.topk.radix_topk_one_block import (
    build_radix_topk_one_block_body,
)
from aiter.ops.flydsl.kernels.topk.topk_common import (
    _f32_to_ord,
    _warp_inclusive_prefix_i32,
)
from aiter.ops.flydsl.kernels.topk.topk_launch import run_topk_launcher
from flydsl._mlir.dialects import arith
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .gdp_flydsl import _xshfl
from .sparse_mqa_fp8_prefill_gfx950 import (
    _gload_v4i32,
    _gptr,
    _permlane16_swap,
    _permlane32_swap,
)

TOPK = 2048
THREADS, WAVES = 1024, 16
CHUNKS = 4  # four keys each per thread
BINS = 2048
CANDIDATES = 512
LEAST = -(1 << 31)
BIN, BEFORE, AFTER, COUNT, KEY, INDEX, DONE = range(7)


def _ord_to_f32(key):
    return (key ^ ((key >> 31) & fx.Int32(0x7FFFFFFF))).bitcast(fx.Float32)


def _put(view, at, value):
    # The tracer takes a subscript store under a dynamic branch as a rebinding.
    view[at] = value


def _max(a, b):
    return (a > b).select(a, b)


def _wave_max(x):
    for offset in (1, 2, 4, 8):
        x = _max(x, _xshfl(x.bitcast(fx.Float32), offset).bitcast(fx.Int32))
    return _max(*_permlane32_swap(_max(*_permlane16_swap(x))))


@functools.cache
def _build():
    aiter_storage, aiter_body = build_radix_topk_one_block_body(
        TOPK, THREADS, False, True, False, wave_size=64, arch="gfx950"
    )

    @fx.struct
    class Lds:
        bins: fx.Array[fx.Int32, BINS + 64, 16]  # a bin per lane for padding
        keys: fx.Array[fx.Int32, CANDIDATES, 16]
        places: fx.Array[fx.Int32, CANDIDATES, 16]
        waves: fx.Array[fx.Int32, 2 * WAVES, 16]
        state: fx.Array[fx.Int32, 8, 16]

    @flyc.kernel(name="ml5_index_topk", known_block_size=[THREADS, 1, 1])
    def kernel(logits: fx.Tensor, lens: fx.Tensor, topk: fx.Tensor, width: fx.Int32):
        row, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        lane, wave = tid & 63, tid >> 6
        zero, one = fx.Int32(0), fx.Int32(1)
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Lds).peek()
        spare = allocator.allocate(aiter_storage)
        bins = lds.bins.view(fx.make_layout(BINS + 64, 1))
        keys = lds.keys.view(fx.make_layout(CANDIDATES, 1))
        places = lds.places.view(fx.make_layout(CANDIDATES, 1))
        waves = lds.waves.view(fx.make_layout(2 * WAVES, 1))
        state = lds.state.view(fx.make_layout(8, 1))
        scores, chosen = fx.slice(logits, (row, None)), fx.slice(topk, (row, None))
        source = fx.Int64(fx.ptrtoint(fx.get_iter(scores)))
        out = fx.Int64(fx.ptrtoint(fx.get_iter(chosen)))
        size = lens[row]
        size = (size > width).select(width, size)

        def word(i):
            return state[fx.Int32(i)]

        def before_me(mine):
            """Sum of `mine` over all lower threads. Contains one barrier."""
            running = _warp_inclusive_prefix_i32(mine, lane, 64)
            if lane == 63:
                _put(waves, wave, running)
            fx.barrier()
            for w in range_constexpr(WAVES - 1):
                running = running + (wave > w).select(waves[fx.Int32(w)], zero)
            return running - mine

        def separate(held):
            """Find the last selected key in bins of equal width. The map from a
            score to its bin is monotonic."""
            high = low = fx.Int32(LEAST)
            for _, key, _, live in held:
                high = _max(high, live.select(key, fx.Int32(LEAST)))
                low = _max(low, live.select(~key, fx.Int32(LEAST)))
            high, low = _wave_max(high), _wave_max(low)
            if lane < 2:
                _put(waves, wave + lane * WAVES, (lane == 0).select(high, low))
            fx.barrier()
            for w in range_constexpr(WAVES):
                high = _max(high, waves[fx.Int32(w)])
                low = _max(low, waves[fx.Int32(w + WAVES)])
            floor = _ord_to_f32(~low)
            reach = _ord_to_f32(high) - floor
            step = fx.Float32(BINS - 1.0) / reach
            # False for infinite and NaN scores too.
            if (reach > 1e-30) & (reach < 1e30):
                slots = []
                for score, _, _, live in held:
                    x = fx.Float32(live.select(score, floor)) - floor
                    b = fx.Int32(arith.fptosi(T.i32, fx.as_ir_value(x * step)))
                    slots.append(fx.Int32(live.select(b, BINS + lane)))
                    atomic_add_i32(bins, one, slots[-1], "workgroup")
                fx.barrier()
                mine = [BINS - 1 - tid * (BINS // THREADS) - i for i in range(2)]
                counts = [bins[b] for b in mine]
                at = before_me(counts[0] + counts[1])
                for b, c in zip(mine, counts):
                    if (at < TOPK) & (at + c >= TOPK):
                        _put(state, fx.Int32(BIN), b)
                        _put(state, fx.Int32(BEFORE), at)
                        _put(state, fx.Int32(AFTER), at + c)
                    at = at + c
                fx.barrier()
                last, before = word(BIN), word(BEFORE)
                count = word(AFTER) - before
                if count <= CANDIDATES:
                    for b, (_, key, index, _) in zip(slots, held):
                        if b == last:
                            to = atomic_add_i32(
                                state, one, fx.Int32(COUNT), "workgroup"
                            )
                            _put(keys, to, key)
                            _put(places, to, index)
                    fx.barrier()
                    if tid < count:
                        key, index, rank = keys[tid], places[tid], before
                        for other in range(zero, count, one):
                            k, i = keys[other], places[other]
                            first = (k > key) | ((k == key) & (i < index))
                            rank = rank + first.select(one, zero)
                        if rank == TOPK - 1:
                            _put(state, fx.Int32(KEY), key)
                            _put(state, fx.Int32(INDEX), index)
                            _put(state, fx.Int32(DONE), one)
            fx.barrier()

        def compact(held):
            """Store the selected indices in order."""
            last, at = word(KEY), word(INDEX)
            taken = [
                live & ((key > last) | ((key == last) & (index <= at)))
                for _, key, index, live in held
            ]
            mine = zero
            for t in taken:
                mine = mine + t.select(one, zero)
            to = before_me(mine)
            for t, (_, _, index, _) in zip(taken, held):
                if t:
                    fx.ptr_store(index, _gptr(out + fx.Int64(to) * 4, T.i32, 4))
                to = to + t.select(one, zero)

        def select(chunks):
            held = []
            for j in range_constexpr(CHUNKS):
                mine = j < chunks
                chunk = tid * chunks + mine.select(fx.Int32(j), zero)
                words = _gload_v4i32(source + fx.Int64(chunk) * 16)
                for i in range_constexpr(4):
                    score = fx.Int32(words[i]).bitcast(fx.Float32)
                    index = chunk * 4 + i
                    held.append(
                        (score, _f32_to_ord(score), index, mine & (index < size))
                    )
            separate(held)
            if word(DONE) != 0:
                compact(held)

        if size <= TOPK:
            if tid < TOPK // 4:
                index = [tid * 4 + i for i in range(4)]
                words = [(i < size).select(i, fx.Int32(-1)) for i in index]
                fx.ptr_store(
                    Vec.from_elements(words, fx.Int32),
                    _gptr(out + fx.Int64(tid) * 16, T.i32, 16),
                )
        else:
            if tid < 8:
                state[tid] = zero
            for i in range_constexpr(BINS // THREADS):
                bins[tid + i * THREADS] = zero
            # Each thread owns a run of neighbouring keys, so threads are in order.
            chunks = (size + 4 * THREADS - 1) // (4 * THREADS)
            if chunks <= CHUNKS:
                select(chunks)
            else:
                fx.barrier()
            if word(DONE) == 0:
                aiter_body(spare, fx.get_iter(scores), size, chosen, chosen, zero)

    @flyc.jit
    def launch(
        logits: fx.Tensor,
        lens: fx.Tensor,
        topk: fx.Tensor,
        width: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(logits, lens, topk, width).launch(
            grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch


def index_topk(logits: torch.Tensor, lens: torch.Tensor, topk: torch.Tensor) -> None:
    """AITER's stable top_k_per_row_decode for k = 2048 and one length per row."""
    rows, width = logits.shape
    assert topk.shape == (rows, TOPK) and topk.stride() == (TOPK, 1)
    assert lens.shape == (rows,) and lens.dtype == topk.dtype == torch.int32
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert logits.stride(0) % 4 == width % 4 == 0
    stream = torch.cuda.current_stream(logits.device)
    run_topk_launcher(_build(), logits, lens, topk, width, rows, stream)
