# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R9700 greedy target head. Keep original WMMA tiles and stagger."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _dot2_bf16,
    _load_elem,
    _raw_load_i32,
    _raw_load_v4i32,
    _store,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import _wmma_bf16
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


# Adapted from exp/acceptance-gate's gfx1151 INT4 proxy.
@functools.cache
def build_int5_proxy_gemv(M: int, N: int, K: int):
    """FP32 x . p for BF16 x and INT5 rows p (q + 16 in sequential
    nibbles plus a fifth bit plane, one BF16 scale per 32 columns).
    Each wave scores one row. Each lane owns K // 1024 groups.
    Codes become exact BF16 pairs, so each
    pair of columns is one fdot2 against the raw BF16 x pair."""
    ROWS = 4
    J = K // 1024

    @flyc.kernel
    def proxy_gemv(
        a: fx.Tensor,
        codes: fx.Tensor,
        plane: fx.Tensor,
        scales: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, cp, hp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, codes, plane, scales, y)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        row = fx.block_idx.x * ROWS + tid // 32
        words = [
            _raw_load_v4i32(
                cp, (row * (K // 8) + j * 128 + lane * 4) * 4, 0, _NT_LOAD_AUX
            )
            for j in range_constexpr(J)
        ]
        high = [
            _load_elem(hp, row * (K // 32) + j * 32 + lane, fx.Int32)
            for j in range_constexpr(J)
        ]
        sc = [
            _load_elem(sp, row * (K // 32) + j * 32 + lane, fx.BFloat16).to(fx.Float32)
            for j in range_constexpr(J)
        ]
        fx.rocdl.sched_barrier(0)
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        for j in range_constexpr(J):
            inner = fx.make_rmem_tensor(M, fx.Float32)
            inner.fill(0)
            for t in range_constexpr(4):
                w = words[j][t]
                # q + 16 in [0, 31] as the low mantissa of 128.0 (0x4300 BF16):
                # subtracting 144.0 gives q exactly; then keep the BF16 halves.
                f = [
                    (
                        (((w >> (4 * i)) & 15) << 16)
                        | (((high[j] >> (8 * t + i)) & 1) << 20)
                        | 0x43000000
                    ).bitcast(fx.Float32)
                    - fx.Float32(144.0)
                    for i in range_constexpr(8)
                ]
                pairs = [
                    ((f[2 * p].bitcast(fx.Int32) >> 16) & 0xFFFF)
                    | (f[2 * p + 1].bitcast(fx.Int32) & -65536)
                    for p in range_constexpr(4)
                ]
                for m in range_constexpr(M):
                    xv = _raw_load_v4i32(
                        xp, (lane * 32 + t * 8) * 2, m * K * 2 + j * 2048
                    )
                    v = inner[m]
                    for p in range_constexpr(4):
                        v = _dot2_bf16(pairs[p], xv[p], v)
                    inner[m] = v
            for m in range_constexpr(M):
                accs[m] = accs[m] + sc[j] * inner[m]
        for m in range_constexpr(M):
            v = accs[m]
            for b in range_constexpr(5):
                v = v + v.shuffle_xor(16 >> b, 32)
            if lane == 0:
                _store(yp, m * N + row, v, fx.Float32)

    @flyc.jit
    def run(
        a: fx.Tensor,
        codes: fx.Tensor,
        plane: fx.Tensor,
        scales: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        proxy_gemv(a, codes, plane, scales, y).launch(
            grid=(N // ROWS,), block=(32 * ROWS,), stream=stream
        )

    return functools.partial(_run_compiled, run)


@functools.cache
def build_rescore(M: int, N: int, K: int, MX8: bool, SEED: bool):
    """One wave per original tile. M seeds yield M scalar thresholds.
    In the second pass the tile mask also covers the all-rows fallback.
    BF16 reads the dense escape backing of the verified lossless pack.
    MX8 decodes the packed bytes directly, including during fallback.
    """
    assert 1 <= M <= 4 and N % 16 == 0 and K == 3072
    if MX8:
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import (
            _bf16_pairs_cvt,
        )

    grid = M if SEED else N // 16

    @flyc.kernel
    def rescore(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, ids: fx.Tensor, y: fx.Tensor):
        xp, wp, sp, ip, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, ids, y)
        ]
        pid = fx.block_idx.x
        key = _load_elem(ip, pid, fx.Int32)
        if const_expr(SEED):
            tile = key // 16
            live = key >= 0
        else:
            tile = pid
            live = key != 0
        if live:
            lane = fx.thread_idx.x
            cc = lane % 16
            half = lane // 16
            row = tile * 16 + cc
            acc = fx.make_rmem_tensor(8, fx.Float32)
            acc.fill(0)
            for step in range(24):
                si = step + tile % 24
                start = (si >= 24).select(si - 24, si) * 128
                xbase = ((cc % M) * K + start + half * 8) * 2
                wbase = row * K + start + half * 8
                xv = [_raw_load_v4i32(xp, xbase, j * 32) for j in range_constexpr(8)]
                if const_expr(MX8):
                    words = [
                        _raw_load_i32(wp, wbase, j * 16, 0, 2)
                        for j in range_constexpr(8)
                    ]
                    sb = [
                        _load_elem(sp, (row * K + start) // 32 + j, fx.Uint8)
                        for j in range_constexpr(4)
                    ]
                else:
                    weights = [
                        _raw_load_v4i32(wp, wbase * 2, j * 32)
                        for j in range_constexpr(8)
                    ]
                for j in range_constexpr(8):
                    if const_expr(MX8):
                        scale = (sb[j // 2].to(fx.Int32) << 23).bitcast(fx.Float32)
                        lo, hi = _bf16_pairs_cvt(words[j][0], scale)
                        lo1, hi1 = _bf16_pairs_cvt(words[j][1], scale)
                        b = fx.Vector.from_elements([lo, hi, lo1, hi1], fx.Int32)
                    else:
                        b = weights[j]
                    acc.store(_wmma_bf16(xv[j], b, acc.load()))
            for m in range_constexpr(M):
                if const_expr(SEED):
                    if (lane == key % 16) & (pid == m):
                        _store(yp, pid, acc[m], fx.Float32)
                else:
                    if half == 0:
                        _store(yp, m * N + row, acc[m], fx.Float32)

    @flyc.jit
    def run(
        x: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        ids: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        rescore(x, w, s, ids, y).launch(grid=(grid,), block=(32,), stream=stream)

    return functools.partial(_run_compiled, run)
