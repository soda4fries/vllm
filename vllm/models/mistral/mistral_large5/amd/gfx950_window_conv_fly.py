# SPDX-License-Identifier: Apache-2.0
"""Single-wave GDP convolution. Each lane owns a pair of channels."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector

from .gfx950_gdp_fused import (
    _bf16_hi_f32,
    _bf16_lo_f32,
    _cvt_pk_bf16_i32,
    _silu_triton,
)


def _ptr(addr):
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr)


def _unpack(word):
    return _bf16_lo_f32(word), _bf16_hi_f32(word)


def _filter(window, weights):
    # The released Triton path rounds each BF16 product before FP32 addition.
    lo, hi = fx.Float32(0.0), fx.Float32(0.0)
    for val, pair in zip(window, weights):
        x, y = _unpack(val)
        u, v = _unpack(_cvt_pk_bf16_i32(x * pair[0], y * pair[1]))
        lo, hi = lo + u, hi + v
    return _cvt_pk_bf16_i32(_silu_triton(lo), _silu_triton(hi))


@functools.cache
def build(steps, dim, x_stride, slot_stride):
    pitch = dim // 2

    @flyc.kernel(name=f"ml5_window_conv_t{steps}", known_block_size=[64, 1, 1])
    def kernel(
        x: fx.Int64,
        w: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        out: fx.Int64,
    ):
        seq = fx.Int32(fx.block_idx.y)
        col = fx.Int32(fx.block_idx.x) * 64 + fx.Int32(fx.thread_idx.x)
        slot = fx.Int32(fx.ptr_load(_ptr(slots) + seq * steps))
        start = fx.Int32(fx.ptr_load(_ptr(starts) + seq))
        length = fx.Int32(fx.ptr_load(_ptr(starts) + seq + 1)) - start
        if (slot > 0) & (length > 0):
            offset = fx.Int32(fx.ptr_load(_ptr(accepted) + seq)) - 1
            base = _ptr(state) + fx.Int64(slot) * (slot_stride // 2) + col
            raw = Vector(fx.ptr_load(_ptr(w) + col * 4, result_type=T.vec(4, T.i32)))
            pairs = [_unpack(raw[i]) for i in range(4)]
            weights = [
                (pairs[i // 2][i % 2], pairs[2 + i // 2][i % 2]) for i in range(4)
            ]
            history = [
                fx.Int32(fx.ptr_load(base + (offset + i) * pitch)) for i in range(3)
            ]
            vals = [
                fx.Int32(
                    fx.ptr_load(
                        _ptr(x)
                        + (start + (length > t).select(fx.Int32(t), fx.Int32(0)))
                        * (x_stride // 2)
                        + col
                    )
                )
                for t in range(steps)
            ]
            inputs = history + vals
            fx.ptr_store(history[1], base)
            fx.ptr_store(history[2], base + pitch)
            for t in range_constexpr(steps):
                if length > t:
                    fx.ptr_store(vals[t], base + (2 + t) * pitch)
                    y = _filter(inputs[t : t + 4], weights)
                    fx.ptr_store(y, _ptr(out) + (start + t) * pitch + col)

    @flyc.jit
    def launch(
        x: fx.Int64,
        w: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        out: fx.Int64,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, w, state, slots, starts, accepted, out).launch(
            grid=(pitch // 64, n), block=(64,), stream=stream
        )

    return launch
