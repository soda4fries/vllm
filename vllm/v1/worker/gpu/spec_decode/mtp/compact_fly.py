# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-wave gfx1201 twin of the compact MTP3 Gumbel tile."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import math, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import _load_elem, _store
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def _mix(h, k):
    k = k * fx.Uint32(0xCC9E2D51)
    k = ((k << 15) | (k >> 17)) * fx.Uint32(0x1B873593)
    h = h ^ k
    return ((h << 13) | (h >> 19)) * fx.Uint32(5) + fx.Uint32(0xE6546B64)


def _noise(prefix, token):
    # Same target-ID Murmur3 stream and small-u series as gumbel.py.
    h = _mix(prefix, token.to(fx.Uint32)) ^ fx.Uint32(16)
    h = (h ^ (h >> 16)) * fx.Uint32(0x85EBCA6B)
    h = (h ^ (h >> 13)) * fx.Uint32(0xC2B2AE35)
    h = h ^ (h >> 16)
    hi = (h >> 16).to(fx.Float32)
    lo = (h & fx.Uint32(65535)).to(fx.Float32)
    u = hi * (2.0**-16) + (lo + 0.5) * (2.0**-32)
    poly = fx.Float32(0.125)
    for j in range_constexpr(7):
        poly = fx.Float32(1.0 / (7 - j)) + u * poly
    v = fx.Float32(1.0) - u
    floor = fx.Float32(2.0**-24)
    direct = math.log((v < floor).select(floor, v))
    return -math.log((u < 0.25).select(u * poly, -direct))


def _best(a, i, b, j):
    take = (a > b) | ((a == b) & (i < j))
    return take.select(a, b), take.select(i, j)


@functools.cache
def _build(rows, slots):
    @flyc.kernel(known_block_size=[32, 1, 1])
    def propose(
        x: fx.Tensor,
        ids: fx.Tensor,
        mapping: fx.Tensor,
        temp: fx.Tensor,
        seeds: fx.Tensor,
        pos: fx.Tensor,
        step: fx.Tensor,
        cache: fx.Tensor,
        winners: fx.Tensor,
        maxima: fx.Tensor,
    ):
        xp, ip, mp, tp, sp, pp, cp, out, wp, vp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (x, ids, mapping, temp, seeds, pos, step, cache, winners, maxima)
        ]
        row, tile, lane = fx.block_idx.y, fx.block_idx.x, fx.thread_idx.x
        req = _load_elem(mp, row, fx.Int64).to(fx.Int32)
        valid = req >= 0
        safe = valid.select(req, fx.Int32(0))
        col = _load_elem(cp, fx.Int32(0), fx.Int64).to(fx.Int32)
        t = valid.select(_load_elem(tp, safe, fx.Float32), fx.Float32(0.0))
        seed = _load_elem(sp, safe, fx.Int64)
        p = _load_elem(pp, row, fx.Int64).to(fx.Uint32)
        h = _mix(fx.Uint32(0), seed.to(fx.Uint32))
        h = _mix(h, (seed >> 32).to(fx.Uint32) ^ col.to(fx.Uint32))
        h = _mix(h, p + fx.Uint32(1 << 30))
        value, winner = fx.Float32(-float("inf")), fx.Int32(262144)
        for j in range_constexpr(8):
            off = tile * 256 + lane + j * 32
            token = _load_elem(ip, off, fx.Int32)
            raw = _load_elem(xp, row * 65536 + off, fx.BFloat16)
            if valid:
                _store(out, (req * 3 + col) * 65536 + off, raw, fx.BFloat16)
            logit = raw.to(fx.Float32)
            score = (t == 0.0).select(logit, logit / t + _noise(h, token))
            value, winner = _best(value, winner, score, token)
        for j in range_constexpr(5):
            value, winner = _best(
                value,
                winner,
                value.shuffle_xor(1 << j, 32),
                winner.shuffle_xor(1 << j, 32),
            )
        if lane == 0:
            _store(wp, row * 256 + tile, winner, fx.Int32)
            _store(vp, row * 256 + tile, value, fx.Float32)

    @flyc.jit
    def run(
        x: fx.Tensor,
        ids: fx.Tensor,
        mapping: fx.Tensor,
        temp: fx.Tensor,
        seeds: fx.Tensor,
        pos: fx.Tensor,
        step: fx.Tensor,
        cache: fx.Tensor,
        winners: fx.Tensor,
        maxima: fx.Tensor,
        stream: fx.Stream,
    ):
        propose(x, ids, mapping, temp, seeds, pos, step, cache, winners, maxima).launch(
            grid=(256, rows, 1), block=(32, 1, 1), stream=stream
        )

    return run


def launch(*args):
    _run_compiled(
        _build(args[0].shape[0], args[7].shape[0]),
        *(x.view(-1) for x in args),
        torch.cuda.current_stream(),
    )
