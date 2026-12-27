# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL kernels of gfx950_certified_head.

In launch order: query digits, INT4 proxy, seed, filter, rescore. At TP2 also the top
row of each rank and the merged logits.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.distributed import tensor_model_parallel_all_gather

K = 3072
GROUPS = K // 32
ROWS = 64  # rows per wave
REC = 36  # dwords per K group: four queries of two 4-dword digits, four scales
CLASSES = 16  # start columns of the deployed K chain, by 256-row tile
TURN = 64  # waves per class
PARTS = 64  # waves per query in _top
LIM = 119  # largest |16 * d1 + d0| with both digits in [-8, 7]
INF = float("inf")


def _intr(name, ty, *args):
    return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])


def _f32(name, *args):
    return fx.Float32(_intr(name, T.f32, *(fx.Float32(a) for a in args)))


def _i32(name, *args):
    return fx.Int32(_intr(name, T.i32, *args))


def _first(v):
    v = fx.as_ir_value(v)
    return rocdl.readfirstlane(v.type, v)


def _readlane(v, lane):
    return _i32("llvm.amdgcn.readlane.i32", v, lane)


def _dpp(v, ctrl):
    c = (fx.Int32(ctrl), fx.Int32(15), fx.Int32(15), fx.Boolean(True))
    return _i32("llvm.amdgcn.update.dpp.i32", v, v, *c)


def _fbits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _buf(addr, nbytes):
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _load(rsrc, off, n, dtype, **kw):
    v = buffer_ops.buffer_load(rsrc, off, vec_width=n, dtype=dtype, **kw)
    return dtype(v) if n == 1 else fx.Vector(v)


def _smem(rsrc, off, n):
    v = buffer_ops.buffer_load(rsrc, off, vec_width=n, is_scalar=True)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _wave_max(keys, tags):
    """(largest key, its tag) over the 64 lanes, first lane on ties, uniform."""
    top = keys
    for ctrl in (0xB1, 0x4E, 0x141, 0x140):
        top = _i32("llvm.smax.i32", _dpp(top, ctrl), top)
    row = [_readlane(top, fx.Int32(16 * i)) for i in range(4)]
    top = _i32(
        "llvm.smax.i32",
        _i32("llvm.smax.i32", row[0], row[1]),
        _i32("llvm.smax.i32", row[2], row[3]),
    )
    hits = _intr("llvm.amdgcn.ballot.i64", T.i64, keys == top)
    win = _intr("llvm.cttz.i64", T.i64, hits, fx.Boolean(False))
    return top, _readlane(tags, fx.Int64(win).to(fx.Int32) & fx.Int32(63))


def _order_key(x):
    """Signed integers in float order."""
    b = _fbits(x)
    return b ^ (b >> fx.Int32(31)).shrui(fx.Int32(1))


@functools.cache
def _prep():
    """Two signed INT4 digits per activation, one scale per 32 columns, squared norms.

    One wave per 1024 columns of a query. Each lane owns half a group.
    """

    @flyc.kernel(name="ml5_cert_prep", known_block_size=[64, 1, 1])
    def kernel(p_x: fx.Int64, p_rec: fx.Int64, p_nrm: fx.Int64, m: fx.Int32):
        lane = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        q, part = bid // fx.Int32(3), bid % fx.Int32(3)
        xr = _buf(p_x + fx.Int64(q) * (K * 2), K * 2)
        rr = _buf(p_rec, GROUPS * REC * 4)
        col = part * fx.Int32(1024) + lane * fx.Int32(16)
        words = [
            _load(xr, col // fx.Int32(2) + fx.Int32(4 * i), 4, fx.Int32)
            for i in range(2)
        ]
        x = []
        for i in range_constexpr(8):
            w = fx.Int32(words[i // 4][i % 4])
            x += [
                (w << fx.Int32(16)).bitcast(fx.Float32),
                (w & fx.Int32(-65536)).bitcast(fx.Float32),
            ]
        top = fx.Float32(0.0)
        for v in x:
            top = _f32("llvm.maxnum.f32", top, _f32("llvm.fabs.f32", v))
        top = _f32("llvm.maxnum.f32", top, _dpp(_fbits(top), 0xB1).bitcast(fx.Float32))
        live = top > fx.Float32(0.0)
        inv = fx.Float32(float(LIM)) * _f32("llvm.amdgcn.rcp.f32", top)
        inv = live.select(inv, fx.Float32(0.0))
        scale = live.select(top * fx.Float32(1.0 / LIM), fx.Float32(0.0))
        dig = [fx.Int32(0)] * 4
        ss = dd = fx.Float32(0.0)
        for i in range_constexpr(16):
            v = _f32("llvm.rint.f32", x[i] * inv)
            v = _f32("llvm.maxnum.f32", v, fx.Float32(-float(LIM)))
            v = _f32("llvm.minnum.f32", v, fx.Float32(float(LIM)))
            r = _f32("llvm.fma.f32", -v, scale, x[i])
            ss = _f32("llvm.fma.f32", x[i], x[i], ss)
            dd = _f32("llvm.fma.f32", r, r, dd)
            n = v.to(fx.Int32) + fx.Int32(8)
            sh = fx.Int32(4 * (i % 8))
            low = ((n & fx.Int32(15)) - fx.Int32(8)) & fx.Int32(15)
            high = (n >> fx.Int32(4)) & fx.Int32(15)
            dig[i // 8] = dig[i // 8] | (low << sh)
            dig[2 + i // 8] = dig[2 + i // 8] | (high << sh)
        g, half = col // fx.Int32(32), lane % fx.Int32(2)
        at = g * fx.Int32(REC) + q * fx.Int32(8) + half * fx.Int32(2)
        for d in range_constexpr(2):
            pair = fx.Vector.from_elements([dig[2 * d], dig[2 * d + 1]], fx.Int32)
            buffer_ops.buffer_store(pair, rr, at + fx.Int32(4 * d))
        buffer_ops.buffer_store(
            scale,
            rr,
            g * fx.Int32(REC) + fx.Int32(32) + q,
            mask=half == fx.Int32(0),
        )
        for v, slot in ((ss, 0), (dd, 1)):
            for ctrl in (0xB1, 0x4E, 0x141, 0x140):
                v = v + _dpp(_fbits(v), ctrl).bitcast(fx.Float32)
            row = [_readlane(_fbits(v), fx.Int32(16 * i)) for i in range(4)]
            row = [r.bitcast(fx.Float32) for r in row]
            total = (row[0] + row[1]) + (row[2] + row[3])
            buffer_ops.buffer_store(
                total,
                _buf(p_nrm, 4 * 6 * 4),
                q * fx.Int32(6) + part * fx.Int32(2) + fx.Int32(slot),
                mask=lane == fx.Int32(0),
            )

    @flyc.jit
    def launch(
        p_x: fx.Int64, p_rec: fx.Int64, p_nrm: fx.Int64, m: fx.Int32, stream: fx.Stream
    ):
        kernel(p_x, p_rec, p_nrm, m).launch(
            grid=(m * fx.Int32(3), 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _proxy(M: int, V: int, SLOTS: int = 4):
    """Proxy scores of 64 rows per wave. Rows are lanes, x digits are SGPRs.

    A rolled loop over SLOTS groups keeps the code small: every CU runs it once,
    so straight-line code would pay for each instruction cache miss.
    """
    BLOCKS = V // ROWS

    @flyc.kernel(name=f"ml5_cert_proxy_m{M}", known_block_size=[256, 1, 1])
    def kernel(
        p_codes: fx.Int64,
        p_scales: fx.Int64,
        p_rec: fx.Int64,
        p_a: fx.Int64,
        p_best: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wid = fx.Int32(_first(tid // fx.Int32(64)))
        lane = tid % fx.Int32(64)
        block = fx.Int32(_first(fx.Int32(fx.block_idx.x))) * fx.Int32(4) + wid
        block = fx.Int32(_first(block))
        cr = _buf(p_codes + fx.Int64(block) * (ROWS * K // 2), ROWS * K // 2)
        sr = _buf(p_scales + fx.Int64(block) * (ROWS * GROUPS * 2), ROWS * GROUPS * 2)
        rr = _buf(p_rec, GROUPS * REC * 4)
        code = fx.make_rmem_tensor(4 * SLOTS, fx.Int32)
        scale = fx.make_rmem_tensor(SLOTS // 2, fx.Int32)
        acc = fx.make_rmem_tensor(M, fx.Float32)

        def codes(g, first):
            # Past the end of the block the buffer returns 0.
            off = (first + fx.Int32(g)) * fx.Int32(1024)
            return _load(cr, lane * fx.Int32(4), 4, fx.Int32, soffset_bytes=off)

        def scales(g, first):
            """Two dwords per lane hold the scales of four groups."""
            pair = (first + fx.Int32(g)) >> fx.Int32(1)
            at = lane * fx.Int32(2) + (pair & fx.Int32(1))
            off = (pair >> fx.Int32(1)) * fx.Int32(512)
            return _load(sr, at, 1, fx.Int32, soffset_bytes=off)

        for g in range_constexpr(SLOTS):
            v = codes(g, fx.Int32(0))
            for t in range_constexpr(4):
                code[4 * g + t] = fx.Int32(v[t])
            if const_expr(g % 2 == 0):
                scale[g // 2] = scales(g, fx.Int32(0))
        for q in range_constexpr(M):
            acc[q] = fx.Float32(0.0)
        for i in range(GROUPS // SLOTS):
            first = fx.Int32(i) * fx.Int32(SLOTS)
            for g in range_constexpr(SLOTS):
                at = (first + fx.Int32(g)) * fx.Int32(REC)
                sw = scale[g // 2]
                if const_expr(g % 2 == 0):
                    sw = sw << fx.Int32(16)
                else:
                    sw = sw & fx.Int32(-65536)
                sw = sw.bitcast(fx.Float32)
                for q in range_constexpr(M):
                    dig = _smem(rr, at + fx.Int32(8 * q), 8)
                    sx = _smem(rr, at + fx.Int32(32 + q), 1).bitcast(fx.Float32)
                    total = fx.Int32(0)
                    for t in range_constexpr(8):
                        # The high digits first, then 16 * high + low.
                        if const_expr(t == 4):
                            total = total << fx.Int32(4)
                        total = _i32(
                            "llvm.amdgcn.sdot8",
                            code[4 * g + t % 4],
                            fx.Int32(dig[(t + 4) % 8]),
                            total,
                            fx.Boolean(False),
                        )
                    acc[q] = _f32("llvm.fma.f32", total.to(fx.Float32), sw * sx, acc[q])
                # Refill the slot. A scale dword is free after its second group.
                v = codes(g, first + fx.Int32(SLOTS))
                for t in range_constexpr(4):
                    code[4 * g + t] = fx.Int32(v[t])
                if const_expr(g % 2 == 1):
                    scale[g // 2] = scales(g, first + fx.Int32(SLOTS))
                rocdl.sched_barrier(0)
        row = block * fx.Int32(ROWS) + lane
        ar = _buf(p_a, M * V * 4)
        br = _buf(p_best, M * BLOCKS * 8)
        for q in range_constexpr(M):
            v = acc[q]
            buffer_ops.buffer_store(v, ar, fx.Int32(q * V) + row)
            key, tag = _wave_max(_order_key(v), row)
            pair = fx.Vector.from_elements([key, tag], fx.Int32)
            buffer_ops.buffer_store(
                pair,
                br,
                (fx.Int32(q * BLOCKS) + block) * fx.Int32(2),
                mask=lane == fx.Int32(0),
            )

    @flyc.jit
    def launch(
        p_codes: fx.Int64,
        p_scales: fx.Int64,
        p_rec: fx.Int64,
        p_a: fx.Int64,
        p_best: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_codes, p_scales, p_rec, p_a, p_best).launch(
            grid=(BLOCKS // 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


UNITS = 12  # runs of 128 columns loaded ahead
PHASES = K // 128 // UNITS


def _chain(xr, wr, rows, lane, M):
    """Operands of _phase for 16 rows of one 256-row tile class and M queries.

    The hipBLASLt solution of the released head (BF16 in, FP32 out, 1 to 4 rows)
    adds K in one chain of K = 32 MFMA steps. Tile t starts at K = 128 * (t % 16).
    """
    r, g = lane & fx.Int32(15), lane >> fx.Int32(4)
    row = rows[0]
    for i in range(1, 16):
        row = (r == fx.Int32(i)).select(rows[i], row)
    x0 = r * fx.Int32(K // 2) + g * fx.Int32(4)
    w0 = row * fx.Int32(K // 2) + g * fx.Int32(4)
    start = fx.Int32(_first((rows[0] >> fx.Int32(8)) & fx.Int32(15)))
    return xr, wr, x0, w0, r < fx.Int32(M), start


def _phase(ops, i, acc):
    """Load UNITS runs of columns, then add them to `acc`.

    acc[j] at lane 16 * g + m is the score of query m and row 4 * g + j.
    """
    xr, wr, x0, w0, live, start = ops
    ab = []
    for u in range(UNITS):
        unit = start + fx.Int32(i) * fx.Int32(UNITS) + fx.Int32(u)
        unit = (unit >= fx.Int32(K // 128)).select(unit - fx.Int32(K // 128), unit)
        off = unit * fx.Int32(256)
        for s in range(4):
            to = fx.Int32(16 * s)
            b = _load(wr, w0 + to, 4, fx.Int32, soffset_bytes=off)
            a = _load(xr, x0 + to, 4, fx.Int32, soffset_bytes=off, mask=live)
            ab.append([llvm.bitcast(T.bf16x8, fx.as_ir_value(v)) for v in (b, a)])
    rocdl.sched_barrier(0)
    for b, a in ab:
        args = [b, a, fx.as_ir_value(acc), 0, 0, 0]
        acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, args))
    return acc


@functools.cache
def _seed(M: int, V: int):
    """Exact score of each query's best proxy row, the bound terms, empty lists."""
    BLOCKS = V // ROWS

    @flyc.kernel(name=f"ml5_cert_seed_m{M}", known_block_size=[64, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_best: fx.Int64,
        p_nrm: fx.Int64,
        p_valid: fx.Int64,
        p_mask: fx.Int64,
        p_ctl: fx.Int64,
        p_count: fx.Int64,
    ):
        q = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        lane = fx.Int32(fx.thread_idx.x)
        br = _buf(p_best + fx.Int64(q) * (BLOCKS * 8), BLOCKS * 8)
        key, tag = fx.Int32(-(1 << 31)), fx.Int32(0)
        # FlyDSL rewrites this loop and accepts an unroll hint.
        for i in range(BLOCKS // 2048, unroll=1):  # ty: ignore[no-matching-overload]
            # Load first, then compare: the loads overlap.
            at = lane * fx.Int32(4) + fx.Int32(i) * fx.Int32(4096)
            pairs = [_load(br, at + fx.Int32(256 * h), 4, fx.Int32) for h in range(16)]
            rocdl.sched_barrier(0)
            for v in pairs:
                for j in range_constexpr(2):
                    k, t = fx.Int32(v[2 * j]), fx.Int32(v[2 * j + 1])
                    up = k > key
                    key, tag = up.select(k, key), up.select(t, tag)
        _, row = _wave_max(key, tag)
        row = row & fx.Int32(V - 1)
        nr = _buf(p_nrm + fx.Int64(q) * 24, 24)
        n = [_smem(nr, fx.Int32(i), 1).bitcast(fx.Float32) for i in range(6)]
        ss, dd = (n[0] + n[2]) + n[4], (n[1] + n[3]) + n[5]
        grow = fx.Float32(1.0 + 2.0**-9)
        xn = _f32("llvm.amdgcn.sqrt.f32", ss) * grow
        dx = _f32("llvm.amdgcn.sqrt.f32", dd) * grow + fx.Float32(2.0**-60)
        xr, wr = _buf(p_x, M * K * 2), _buf(p_w, V * K * 2)
        xr, wr, x0, w0, live, start = _chain(xr, wr, [row] * 16, lane, M)
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range(PHASES):
            acc = _phase((xr, wr, x0, w0, live, start), i, acc)
        thr = _readlane(_fbits(acc[0]), q).bitcast(fx.Float32)
        valid = _smem(_buf(p_valid, 4), fx.Int32(0), 1)
        ok = (xn >= fx.Float32(2.0**-24)) & (xn <= fx.Float32(2.0**48))
        ok = ok & (_f32("llvm.fabs.f32", thr) < fx.Float32(INF))
        ok = ok & (valid != fx.Int32(0))
        # A grammar may forbid the seed. Then its score bounds nothing.
        at = q * fx.Int32(V // 32) + (row >> fx.Int32(5))
        word = _smem(_buf(p_mask, M * V // 8), at, 1)
        ok = ok & (((word >> (row & fx.Int32(31))) & fx.Int32(1)) != fx.Int32(0))
        out = [
            ok.select(thr, fx.Float32(-INF)),
            ok.select(xn, fx.Float32(0.0)),
            ok.select(dx, fx.Float32(0.0)),
            fx.Float32(0.0),
        ]
        buffer_ops.buffer_store(
            fx.Vector.from_elements(out, fx.Float32),
            _buf(p_ctl, M * 16),
            q * fx.Int32(4),
            mask=lane == fx.Int32(0),
        )
        buffer_ops.buffer_store(
            fx.Int32(0),
            _buf(p_count, CLASSES * 4),
            lane,
            mask=(q == fx.Int32(0)) & (lane < fx.Int32(CLASSES)),
        )

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_best: fx.Int64,
        p_nrm: fx.Int64,
        p_valid: fx.Int64,
        p_mask: fx.Int64,
        p_ctl: fx.Int64,
        p_count: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_x, p_w, p_best, p_nrm, p_valid, p_mask, p_ctl, p_count).launch(
            grid=(M, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _filter(M: int, V: int, RANK: int | None = None):
    """-inf everywhere, and the rows that can still win to the list of their class.

    With a RANK, p_ctl holds the terms of both ranks, and a row must reach the larger
    threshold. A rank without bound terms of its own drops nothing.
    """

    @flyc.kernel(name=f"ml5_cert_filter_m{M}", known_block_size=[64, 1, 1])
    def kernel(
        p_a: fx.Int64,
        p_rad: fx.Int64,
        p_ctl: fx.Int64,
        p_count: fx.Int64,
        p_list: fx.Int64,
        p_out: fx.Int64,
    ):
        # One wave owns a 256-row tile, so its survivors share a class.
        lane = fx.Int32(fx.thread_idx.x)
        tile = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        row = (tile * fx.Int32(64) + lane) * fx.Int32(4)
        ar, outr = _buf(p_a, M * V * 4), _buf(p_out, M * V * 4)
        radr, ctl = _buf(p_rad, V * 8), _buf(p_ctl, M * (16 if RANK is None else 32))
        mine = 4 * M * (RANK or 0)
        a = [_load(ar, fx.Int32(q * V) + row, 4, fx.Float32) for q in range(M)]
        # The four |w - p| terms of a lane, then its four |p| terms.
        rad = [_load(radr, fx.Int32(i * V) + row, 4, fx.Float32) for i in range(2)]
        lose = [fx.Boolean(True)] * 4
        for q in range_constexpr(M):
            thr, xn, dx = (
                _smem(ctl, fx.Int32(mine + 4 * q + i), 1).bitcast(fx.Float32)
                for i in range(3)
            )
            if const_expr(RANK is not None):
                peer = _smem(ctl, fx.Int32(4 * M - mine + 4 * q), 1).bitcast(fx.Float32)
                peer = _f32("llvm.maxnum.f32", thr, peer)
                thr = (xn > fx.Float32(0.0)).select(peer, thr)
            for j in range_constexpr(4):
                hi = _f32(
                    "llvm.fma.f32", xn, fx.Float32(rad[0][j]), fx.Float32(a[q][j])
                )
                hi = _f32("llvm.fma.f32", dx, fx.Float32(rad[1][j]), hi)
                slack = _f32("llvm.fabs.f32", hi) * fx.Float32(2.0**-20)
                hi = hi + (slack + fx.Float32(1e-37))
                lose[j] = lose[j] & (hi < thr)
        # _rescore overwrites the survivors in the next launch.
        fill = fx.Vector.filled(4, -INF, fx.Float32)
        for q in range_constexpr(M):
            buffer_ops.buffer_store(fill, outr, fx.Int32(q * V) + row)
        keep = [v == fx.Boolean(False) for v in lose]
        left = [fx.Int64(_intr("llvm.amdgcn.ballot.i64", T.i64, v)) for v in keep]
        if (left[0] | left[1]) | (left[2] | left[3]) != fx.Int64(0):
            cls = tile & fx.Int32(CLASSES - 1)
            n = [fx.Int64(_intr("llvm.ctpop.i64", T.i64, v)).to(fx.Int32) for v in left]
            base = fx.Int32(0)
            if lane == fx.Int32(0):
                ptr = fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                    p_count + fx.Int64(cls) * 4,
                )
                base = fx.Int32(fx.llvm.atomic_add(ptr, n[0] + n[1] + n[2] + n[3]))
            at = cls * fx.Int32(V // CLASSES) + fx.Int32(_first(base))
            for j in range_constexpr(4):
                lo, hi = left[j].to(fx.Int32), (left[j] >> fx.Int64(32)).to(fx.Int32)
                rank = _i32("llvm.amdgcn.mbcnt.lo", lo, fx.Int32(0))
                rank = _i32("llvm.amdgcn.mbcnt.hi", hi, rank)
                buffer_ops.buffer_store(
                    row + fx.Int32(j), _buf(p_list, V * 4), at + rank, mask=keep[j]
                )
                at = at + n[j]

    @flyc.jit
    def launch(
        p_a: fx.Int64,
        p_rad: fx.Int64,
        p_ctl: fx.Int64,
        p_count: fx.Int64,
        p_list: fx.Int64,
        p_out: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_a, p_rad, p_ctl, p_count, p_list, p_out).launch(
            grid=(V // 256, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _rescore(M: int, V: int):
    """Deployed scores of the listed rows, 16 rows of one class per wave and turn.

    There is no survivor limit. An invalid query lists every row, and the
    result is the full head.
    """

    @flyc.kernel(name=f"ml5_cert_rescore_m{M}", known_block_size=[64, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_count: fx.Int64,
        p_list: fx.Int64,
        p_out: fx.Int64,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        cls = bid % fx.Int32(CLASSES)
        at = bid // fx.Int32(CLASSES) * fx.Int32(16)
        count = _smem(_buf(p_count, CLASSES * 4), cls, 1)
        listed = _buf(p_list + fx.Int64(cls) * (V // CLASSES * 4), V // CLASSES * 4)
        xr, wr = _buf(p_x, M * K * 2), _buf(p_w, V * K * 2)
        outr = _buf(p_out, M * V * 4)
        r, g = lane & fx.Int32(15), lane >> fx.Int32(4)
        while at < count:
            ids = _smem(listed, at, 16)
            rows = [fx.Int32(ids[0])]
            for i in range_constexpr(15):
                # A short batch repeats its first row.
                has = at + fx.Int32(i + 1) < count
                rows.append(has.select(fx.Int32(ids[i + 1]), rows[0]))
            _, _, x0, w0, live, start = _chain(xr, wr, rows, lane, M)
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range(PHASES):
                acc = _phase((xr, wr, x0, w0, live, start), i, acc)
            for j in range_constexpr(4):
                to = rows[j]
                for h in range_constexpr(3):
                    to = (g == fx.Int32(h + 1)).select(rows[4 * h + 4 + j], to)
                buffer_ops.buffer_store(
                    fx.Float32(acc[j]), outr, r * fx.Int32(V) + to, mask=live
                )
            at = at + fx.Int32(16 * TURN)

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_count: fx.Int64,
        p_list: fx.Int64,
        p_out: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_x, p_w, p_count, p_list, p_out).launch(
            grid=(CLASSES * TURN, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _top(M: int, V: int, RANK: int):
    """Order key and token ID of the best allowed row in each of PARTS runs of rows."""
    assert V == PARTS * 64 * 32

    @flyc.kernel(name=f"ml5_cert_top_m{M}", known_block_size=[256, 1, 1])
    def kernel(p_out: fx.Int64, p_mask: fx.Int64, p_top: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        block = fx.Int32(_first(fx.Int32(fx.block_idx.x))) * fx.Int32(4)
        wave = fx.Int32(_first(block + tid // fx.Int32(64)))
        # A lane owns the 32 rows of one mask word. Queries follow each other.
        word = wave * fx.Int32(64) + lane
        outr, maskr = _buf(p_out, M * V * 4), _buf(p_mask, M * V // 8)
        scores = [
            _load(outr, word * fx.Int32(32) + fx.Int32(4 * i), 4, fx.Float32)
            for i in range(8)
        ]
        allowed = _load(maskr, word, 1, fx.Int32)
        key, tag = fx.Int32(-(1 << 31)), fx.Int32(0)
        for j in range_constexpr(32):
            v = fx.Float32(scores[j // 4][j % 4])
            k = _order_key((v == v).select(v, fx.Float32(-INF)))
            k = (k == fx.Int32(-1)).select(fx.Int32(0), k)  # -0 ties 0
            on = ((allowed >> fx.Int32(j)) & fx.Int32(1)) != fx.Int32(0)
            up = on & (k > key)
            key, tag = up.select(k, key), up.select(fx.Int32(j), tag)
        row = (word & fx.Int32(PARTS * 64 - 1)) * fx.Int32(32) + tag
        key, row = _wave_max(key, row)
        buffer_ops.buffer_store(
            fx.Vector.from_elements([key, row + fx.Int32(RANK * V)], fx.Int32),
            _buf(p_top, M * PARTS * 8),
            wave * fx.Int32(2),
            mask=lane == fx.Int32(0),
        )

    @flyc.jit
    def launch(p_out: fx.Int64, p_mask: fx.Int64, p_top: fx.Int64, stream: fx.Stream):
        kernel(p_out, p_mask, p_top).launch(
            grid=(M * PARTS // 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _merge(M: int, V: int):
    """Logits of the whole vocabulary: the best row of both ranks, -inf elsewhere."""

    @flyc.kernel(name=f"ml5_cert_merge_m{M}", known_block_size=[64, 1, 1])
    def kernel(p_tops: fx.Int64, p_out: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(_first(fx.Int32(fx.block_idx.x)))
        q, run = bid // fx.Int32(V // 1024), bid % fx.Int32(V // 1024)
        tops = _buf(p_tops, 2 * M * PARTS * 8)
        best = []
        for r in range_constexpr(2):
            at = (fx.Int32(r * M) + q) * fx.Int32(2 * PARTS) + lane * fx.Int32(2)
            pair = _load(tops, at, 2, fx.Int32)
            best.append(_wave_max(fx.Int32(pair[0]), fx.Int32(pair[1])))
        up = best[1][0] > best[0][0]
        key, won = (up.select(b, a) for a, b in zip(*best, strict=True))
        score = (key ^ (key >> fx.Int32(31)).shrui(fx.Int32(1))).bitcast(fx.Float32)
        outr = _buf(p_out, M * V * 4)
        for i in range_constexpr(4):
            row = run * fx.Int32(1024) + fx.Int32(256 * i) + lane * fx.Int32(4)
            v = [
                (row + fx.Int32(j) == won).select(score, fx.Float32(-INF))
                for j in range(4)
            ]
            buffer_ops.buffer_store(
                fx.Vector.from_elements(v, fx.Float32), outr, q * fx.Int32(V) + row
            )

    @flyc.jit
    def launch(p_tops: fx.Int64, p_out: fx.Int64, stream: fx.Stream):
        kernel(p_tops, p_out).launch(
            grid=(M * V // 1024, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


def _go(fn, *tensors, ints=()):
    _run_compiled(
        fn,
        *(fx.Int64(t.data_ptr()) for t in tensors),
        *(fx.Int32(i) for i in ints),
        fx.Stream(torch.cuda.current_stream()),
    )


def proxy_scores(x, codes, scales):
    """(records, squared norms, proxy scores, best row per block) of BF16 `x`."""
    m, blocks = x.shape[0], len(codes)
    rec = x.new_empty((GROUPS, REC), dtype=torch.int32)
    nrm = x.new_empty((4, 6), dtype=torch.float32)
    a = x.new_empty((m, blocks * ROWS), dtype=torch.float32)
    best = x.new_empty((m, blocks, 2), dtype=torch.int32)
    _go(_prep(), x, rec, nrm, ints=(m,))
    _go(_proxy(m, blocks * ROWS), codes, scales, rec, a, best)
    return rec, nrm, a, best


def certified_logits(x, w, codes, scales, radius, valid, mask, out=None, rank=None):
    m, v = len(x), len(w)
    _, nrm, a, best = proxy_scores(x, codes, scales)
    ctl = x.new_empty((m, 4), dtype=torch.float32)
    out = x.new_empty((m, v), dtype=torch.float32) if out is None else out
    count = x.new_empty(CLASSES, dtype=torch.int32)
    listed = x.new_empty(v, dtype=torch.int32)
    _go(_seed(m, v), x, w, best, nrm, valid, mask, ctl, count)
    if rank is not None:
        ctl = tensor_model_parallel_all_gather(ctl, dim=0)
    _go(_filter(m, v, rank), a, radius, ctl, count, listed, out)
    _go(_rescore(m, v), x, w, count, listed, out)
    return out, ctl


def merge(scores, mask, rank, out):
    """Logits [m, 2 v] with the best allowed row of both ranks' `scores` [m, v]."""
    m, v = scores.shape
    top = scores.new_empty((m, PARTS, 2))
    _go(_top(m, v, rank), scores, mask, top)
    _go(_merge(m, 2 * v), tensor_model_parallel_all_gather(top, dim=0), out)
