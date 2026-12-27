# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One speculative GDP window on gfx1151 in the format of `rdna_gdp_statelog`.

`rdna_decode._gdp_step` gives every four value rows a workgroup, which normalizes the
keys of its head again and reduces each row across 32 lanes. Here a workgroup owns 32
rows. It normalizes a key or query once, shares it through LDS, and carries each state
row in eight lanes of sixteen elements. Reduction trees, multiply-add pattern and gate
math are those of the released kernel, so the bits are too:
    row . key     fma(p0, p1) + fma(p2, p3) over neighbours, then K / 32 pairs, K / 4,
                  K / 8, K / 16 and last the two halves
    softplus      `where(dt > 20, dt, log1p(exp(dt)))` with ocml's log1p
    exp, sqrt     the hardware instructions, exp shifted by 2**64 below 2**-126

With RUNNER_UP the last of three or four rows starts from the state after its parent
(see `runner_up.hidden`), and accepted rows replay in the order that `mode` lists.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from . import runner_up
from .flydsl_moe_common_gfx1151 import _raw_load_i32, _raw_store_v4i32
from .rdna_mxfp4_flydsl import _raw_load_v2i32, _raw_load_v4i32, _store
from .rdna_mxfp4_zskip_gfx1151 import _raw_load_u16_as_i32

logger = init_logger(__name__)

_LOG2E = 1.4426950408889634
_LN2_HI = 0.6931471824645996  # 0x3f317218
_LN2_LO = -1.9046542121259336e-09  # 0xb102e308
_INF = float("inf")
# slc | dlc: a state is read and written once per window, so keep it out of the MALL.
_STREAM = 6


def _fma(a, b, c):
    a, b, c = (fx.Float32(v).ir_value() for v in (a, b, c))
    return fx.Float32(fmath.fma(a, b, c))


def _unary(name, x, out=fx.Float32):
    return out(llvm.call_intrinsic(out.ir_type, name, [x.ir_value()], [], []))


def _ldexp(x, e):
    args = [x.ir_value(), e.ir_value()]
    return fx.Float32(
        llvm.call_intrinsic(fx.Float32.ir_type, "llvm.ldexp.f32.i32", args, [], [])
    )


def _exp_parts(x, scale=_LOG2E):
    """`exp(x)` as the hardware result and the power of two it is still off by."""
    low = x * fx.Float32(scale) < fx.Float32(-126.0)
    e = _fma(x, scale, low.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = _unary("llvm.amdgcn.exp2.f32", e)
    return e, low.select(fx.Float32(2.0**-64), fx.Float32(1.0))


def _exp(x, scale=_LOG2E):
    e, shift = _exp_parts(x, scale)
    return e * shift


def _sigmoid(x):
    return fx.Float32(1.0) / _fma(*_exp_parts(x, -_LOG2E), 1.0)


def _softplus(dt):
    one = fx.Float32(1.0)
    e, shift = _exp_parts(dt)
    y = e * shift
    # x = 1 + y with its rounding error c, scaled into [2/3, 4/3) by 2**-k
    x = _fma(e, shift, 1.0)
    t = x - one
    c = ((t - x) + one) + _fma(e, shift, -t)
    k = _unary("llvm.amdgcn.frexp.exp.i32.f32", x, fx.Int32)
    small = _unary("llvm.amdgcn.frexp.mant.f32", x) < fx.Float32(0.6666666865348816)
    k = small.select(k - 1, k)
    m, c = _ldexp(x, -k), _ldexp(c, -k)
    # (m - 1 + c) / (m + 1 + c) in double floats
    dh, nh = m + one, m - one
    dl = c + (m - (dh - one))
    nl = c + (m - (nh + one))
    d, n = dh + dl, nh + nl
    dl = dl + (dh - d)
    nl = nl + (nh - n)
    r = _unary("llvm.amdgcn.rcp.f32", d)

    def subtract(hi, lo, q):
        """(hi, lo) - q * (d, dl)"""
        p = d * q
        err = _fma(q, dl, _fma(q, d, -p))
        s = _fma(d, q, err)
        rest = hi - s
        lo = lo + ((hi - rest) - s)
        return rest, (_fma(-d, q, s) - err) + lo

    q0 = n * r
    hi, lo = subtract(n, nl, q0)
    rem = hi + lo
    q1 = r * rem
    lo = lo + (hi - rem)
    hi, lo = subtract(rem, lo, q1)
    q = _fma(n, r, q1)
    tail = _fma(r, rem, -_fma(-n, r, q))
    tail = _fma(r, hi + lo, tail)
    s = q + tail
    tail = tail - (s - q)
    # log = 2 s + s**3 P(s**2)
    z = s * s
    poly = _fma(z, _fma(z, 0.30357110500335693, 0.39957913756370544), 0.666669487953186)
    cube = s * z
    lh = _fma(s, 2.0, cube * poly)
    ll = _fma(tail, 2.0, _fma(cube, poly, -_fma(s, -2.0, lh)))
    log = lh + ll
    ll = ll - (log - lh)
    # + k ln 2
    kf = k.to(fx.Float32)
    kl = _fma(kf, _LN2_LO, _fma(kf, _LN2_HI, kf * fx.Float32(-_LN2_HI)))
    kh = _fma(kf, _LN2_HI, kl)
    hi = kh + log
    t = hi - kh
    lo = (log - t) + (kh - (hi - t))
    kl = kl - _fma(kf, -_LN2_HI, kh)
    u = kl + ll
    t = u - kl
    lo = u + lo
    total = hi + lo
    ll = (ll - t) + (kl - (u - t))
    out = total + (ll + (lo - (total - hi)))
    out = (y == fx.Float32(_INF)).select(fx.Float32(_INF), out)
    tiny = y.bitcast(fx.Int32) & 0x7FFFFFFF
    out = (tiny < 0x33800000).select(y, out)
    return (dt > fx.Float32(20.0)).select(dt, out)


def _swap(v, mask: int):
    """The value of lane `lane ^ mask`, mask 1, 2 or 4."""
    i32 = ir.IntegerType.get_signless(32)
    lanes = sum((lane ^ mask) << (3 * lane) for lane in range(8))
    imm = llvm.mlir_constant(ir.IntegerAttr.get(i32, lanes))
    x = v.bitcast(fx.Int32).ir_value()
    x = llvm.call_intrinsic(i32, "llvm.amdgcn.mov.dpp8.i32", [x, imm], [], [])
    return fx.Int32(x).bitcast(fx.Float32)


def _sum8(v):
    for mask in (4, 2, 1):
        v = v + _swap(v, mask)
    return v


def _dot4(a, b):
    return _fma(a[0], b[0], a[1] * b[1]) + _fma(a[2], b[2], a[3] * b[3])


def _row_dot(a, b):
    g = [_dot4(a[i : i + 4], b[i : i + 4]) for i in range(0, 16, 4)]
    return _sum8(g[0] + g[1]) + _sum8(g[2] + g[3])


def _bf16_pair(word):
    high = word & (0xFFFF0000 - (1 << 32))
    return [(word << 16).bitcast(fx.Float32), high.bitcast(fx.Float32)]


@functools.cache
def _build(H, TS, ROWS, LISTED, BRANCH, stride_x, stride_g, stride_state):
    LOG = TS - 1
    W, NVB = 8, 2  # waves of four rows, workgroups per head
    SLOT = H * 64 * 128
    # LDS: replayed keys, then [row][3 keys, query], then [row][decay, 3 betas]
    REPLAYED, NEW = 3 * LOG, 4 * ROWS
    SCALARS = (REPLAYED + NEW) * 128
    assert NEW <= 32

    @flyc.kernel
    def gdp_window_log_gfx1151(
        qkv: fx.Tensor,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        modes: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        hidden: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
    ):
        qp, gp, ap, bp, mp, sp, op, tp, cp, hp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                qkv,
                gates,
                a_log,
                dt_bias,
                modes,
                slots,
                out,
                starts,
                accepted,
                hidden,
            )
        ]
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, SCALARS + NEW, 16])
        shared = lds.peek().ptr
        v4i32 = fx.Vector.make_type(4, fx.Int32)

        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        rl = lane % 8
        h = fx.block_idx.x // NVB
        seq = fx.block_idx.y
        first_tile = fx.block_idx.x % NVB * W
        tile = first_tile + wave
        value_row = tile * 4 + lane // 8

        live = fx.rocdl.s_buffer_load(tp, nseq)
        start = fx.rocdl.s_buffer_load(tp, seq)
        length = fx.rocdl.s_buffer_load(tp, seq + 1) - start
        acc = fx.rocdl.s_buffer_load(cp, seq) - 1
        slot0 = fx.rocdl.s_buffer_load(sp, seq * stride_slot)
        slot1 = fx.rocdl.s_buffer_load(sp, seq * stride_slot + stride_step)
        slot_acc = fx.rocdl.s_buffer_load(sp, seq * stride_slot + acc * stride_step)
        zero16 = fx.Float32(0.0).to(fx.BFloat16)

        # Speculative windows are packed. Graph padding owns no state slots.
        for row in range(live + seq, tokens, nseq):
            if rl == 0:
                _store(op, (row * H + h) * 64 + value_row, zero16, fx.BFloat16)
        if (length > 0) & (slot_acc <= 0):
            for row in range(start, start + length, fx.Int32(1)):
                if rl == 0:
                    _store(op, (row * H + h) * 64 + value_row, zero16, fx.BFloat16)

        def slot_buffer(slot):
            view = fx.make_view(
                fx.get_iter(state) + fx.Int64(slot) * stride_state,
                fx.make_layout(SLOT, 1),
            )
            return fx.get_iter(fx.rocdl.make_buffer_tensor(view, max_size=False))

        if (length > 0) & (slot_acc > 0):
            mode = fx.rocdl.s_buffer_load(mp, (slot0 * H + h) * 16 + first_tile)
            order = mode
            if const_expr(LISTED):
                mode = mode & 3
            whole = mode == fx.Int32(0)
            replays = whole.select(fx.Int32(0), acc)
            old = whole.select(fx.Int32(0), (mode - 1) * LOG)
            next_mode = (mode == fx.Int32(1)).select(fx.Int32(2), fx.Int32(1))
            new = (next_mode - 1) * LOG
            source = slot_buffer(whole.select(slot_acc, slot0))
            anchor, log = slot_buffer(slot0), slot_buffer(slot1)

            own = (h * 16 + tile) * 512

            def replayed(place):
                return ((order >> (2 + 2 * place)) & 3) ^ place if LISTED else place

            def key_at(vector):
                return (h * 16 + vector % 16) * 512 + 128 + vector // 16 * 128

            def state_at(m):
                return ((h * 64 + value_row) * 128 + 32 * m + 4 * rl) * 4

            # Request everything the recurrence needs before the barrier.
            loaded = [
                _raw_load_v4i32(source, state_at(m), 0, _STREAM) for m in range(4)
            ]
            old_decay = [
                _raw_load_i32(log, (own + LOG * 24 + old + replayed(r)) * 4, 0, 0)
                for r in range(LOG)
            ]
            old_delta = [
                [
                    _raw_load_i32(
                        log,
                        (own + (old + replayed(r)) * 12 + j * 4 + lane // 8) * 4,
                        0,
                        0,
                    )
                    for j in range(3)
                ]
                for r in range(LOG)
            ]
            values = [
                [
                    _raw_load_u16_as_i32(
                        qp,
                        (start + t) * (stride_x * 2)
                        + (H * 512 + (h * 3 + j) * 64 + value_row) * 2,
                    )
                    for j in range(3)
                ]
                for t in range(ROWS)
            ]

            # A wave prepares one vector per turn, four neighbours in each lane.
            for turn in range_constexpr(-(-REPLAYED // W)):
                vector = turn * W + wave
                if (vector < REPLAYED) & (vector // 3 < replays):
                    at = vector
                    if const_expr(LISTED):
                        at = 3 * replayed(vector // 3) + vector % 3
                    v = _raw_load_v4i32(log, (key_at(old * 3 + at) + lane * 4) * 4)
                    fx.ptr_store(v, shared + (vector * 128 + lane * 4))
            for turn in range_constexpr(-(-NEW // W)):
                vector = turn * W + wave
                t, j = vector // 4, vector % 4
                if (vector < NEW) & (t < length):
                    column = (j == 3).select(h * 128, (H + h * 3 + j) * 128)
                    pair = _raw_load_v2i32(
                        qp, ((start + t) * stride_x + column + lane * 4) * 2
                    )
                    x = _bf16_pair(pair[0]) + _bf16_pair(pair[1])
                    norm = _dot4(x, x)
                    norm = norm + norm.shuffle_xor(8, 32)
                    norm = _sum8(norm)
                    norm = norm + norm.shuffle_xor(16, 32)
                    norm = _unary("llvm.amdgcn.sqrt.f32", norm + fx.Float32(1.0e-6))
                    x = [v / norm for v in x]
                    scaled = [v * fx.Float32(128.0**-0.5) for v in x]
                    x = [(j == 3).select(b, a) for a, b in zip(x, scaled)]
                    word = fx.Vector.from_elements(
                        [v.bitcast(fx.Int32) for v in x], fx.Int32
                    )
                    fx.ptr_store(word, shared + ((REPLAYED + vector) * 128 + lane * 4))
            if tid < NEW:
                t, j = tid // 4, tid % 4
                if t < length:
                    at = (start + t) * stride_g + (j == 0).select(h, H + h * 3 + j - 1)
                    g = (_raw_load_u16_as_i32(gp, at * 2) << 16).bitcast(fx.Float32)
                    if j == 0:
                        bias = _raw_load_i32(bp, h * 4, 0, 0).bitcast(fx.Float32)
                        rate = _raw_load_i32(ap, h * 4, 0, 0).bitcast(fx.Float32)
                        decay = _exp(_softplus(bias + g) * _exp(rate), -_LOG2E)
                        fx.ptr_store(decay.bitcast(fx.Int32), shared + (SCALARS + tid))
                    else:
                        beta = _sigmoid(g)
                        fx.ptr_store(beta.bitcast(fx.Int32), shared + (SCALARS + tid))
            fx.barrier(
                address_spaces=ir.ArrayAttr.get(
                    [ir.Attribute.parse("#gpu.address_space<workgroup>")]
                ),
                scope=gpu.BarrierScope.Workgroup,
            )

            def shared_vector(vector):
                words = [
                    fx.ptr_load(
                        shared + (vector * 128 + 32 * m + 4 * rl), result_type=v4i32
                    )
                    for m in range(4)
                ]
                return [w[e].bitcast(fx.Float32) for w in words for e in range(4)]

            st = fx.make_rmem_tensor(16, fx.Float32)
            for e in range_constexpr(16):
                st[e] = loaded[e // 4][e % 4].bitcast(fx.Float32)
            for r in range_constexpr(LOG):
                if fx.Int32(r) < replays:
                    decay = old_decay[r].bitcast(fx.Float32)
                    s = [st[e] * decay for e in range(16)]
                    for j in range_constexpr(3):
                        key = shared_vector(3 * r + j)
                        delta = old_delta[r][j].bitcast(fx.Float32)
                        s = [_fma(delta, key[e], s[e]) for e in range(16)]
                    for e in range_constexpr(16):
                        st[e] = s[e]

            # The state after the runner-up's parent. -1: the last row has none.
            kept, parent = st, fx.Int32(-1)
            if const_expr(BRANCH):
                hide = fx.rocdl.s_buffer_load(hp, fx.Int32(0))
                parent = (hide > 0).select(ROWS - 2 - hide, parent)
                kept = fx.make_rmem_tensor(16, fx.Float32)
                for e in range_constexpr(16):
                    kept[e] = st[e]

            for t in range_constexpr(ROWS):
                if const_expr(BRANCH and t == ROWS - 1):
                    for e in range_constexpr(16):
                        st[e] = (parent >= 0).select(kept[e], st[e])
                if fx.Int32(t) < length:
                    vectors = [shared_vector(REPLAYED + 4 * t + j) for j in range(4)]
                    decay, *betas = [
                        fx.ptr_load(shared + (SCALARS + 4 * t + j)).bitcast(fx.Float32)
                        for j in range(4)
                    ]
                    s = [st[e] * decay for e in range(16)]
                    deltas = []
                    for j in range_constexpr(3):
                        value = (values[t][j] << 16).bitcast(fx.Float32)
                        delta = (value - _row_dot(s, vectors[j])) * betas[j]
                        s = [_fma(delta, vectors[j][e], s[e]) for e in range(16)]
                        deltas.append(delta)
                    y = _row_dot(s, vectors[3]).to(fx.BFloat16)
                    if rl == 0:
                        at = ((start + t) * H + h) * 64 + value_row
                        _store(op, at, y, fx.BFloat16)
                    for e in range_constexpr(16):
                        st[e] = s[e]
                    if const_expr(BRANCH and t < ROWS - 2):
                        for e in range_constexpr(16):
                            kept[e] = (parent == t).select(s[e], kept[e])
                    if const_expr(t == 0):
                        for m in range_constexpr(4):
                            word = fx.Vector.from_elements(
                                [v.bitcast(fx.Int32) for v in s[4 * m : 4 * m + 4]],
                                fx.Int32,
                            )
                            _raw_store_v4i32(anchor, state_at(m), word, _STREAM)
                    else:
                        if slot1 > 0:
                            entry = new + t - 1
                            if rl == 0:
                                for j in range_constexpr(3):
                                    at = own + entry * 12 + j * 4 + lane // 8
                                    _store(log, at, deltas[j], fx.Float32)
                            if lane == 0:
                                _store(log, own + LOG * 24 + entry, decay, fx.Float32)
                            for j in range_constexpr(3):
                                if (entry * 3 + j) % 16 == tile:
                                    vector = REPLAYED + 4 * t + j
                                    word = fx.ptr_load(
                                        shared + (vector * 128 + lane * 4),
                                        result_type=v4i32,
                                    )
                                    at = key_at(entry * 3 + j) + lane * 4
                                    _raw_store_v4i32(log, at * 4, word, 0)
            if lane == 0:
                _store(mp, (slot0 * H + h) * 16 + tile, next_mode, fx.Int32)

    @flyc.jit
    def run(
        qkv: fx.Tensor,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        modes: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        hidden: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_window_log_gfx1151(
            qkv,
            gates,
            a_log,
            dt_bias,
            state,
            modes,
            slots,
            out,
            starts,
            accepted,
            hidden,
            nseq,
            tokens,
            stride_slot,
            stride_step,
        ).launch(grid=(H * NVB, nseq), block=(32 * W,), stream=stream)

    return functools.partial(_run_compiled, run)


def gdp_step_log(
    qkv, gates, a_log, dt_bias, state, mode, slots, output, starts, accepted
) -> None:
    """`rdna_decode.gdp_step` for speculative windows, bit for bit."""
    width = rows = slots.size(1)
    if envs.VLLM_ROCM_ML5_GFX1151_ADAPT_ROWS and slots.size(0) == 1:
        rows = min(width, max(2, qkv.size(0)))
    listed = envs.VLLM_ROCM_ML5_GFX1151_RUNNER_UP
    logger.info_once("gfx1151 GDP state log serves windows of %d rows", rows)
    run = _build(
        a_log.numel(),
        width,
        rows,
        listed,
        listed and slots.size(0) == 1 and rows in runner_up.ROWS,
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
    )

    def flat(t):
        """Raw buffers address elements, so a strided tensor may pass as a flat one."""
        size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
        return t.as_strided((size,), (1,))

    run(
        flat(qkv),
        flat(gates),
        a_log,
        dt_bias,
        flat(state),
        mode.view(-1),
        flat(slots),
        output.view(-1),
        starts,
        accepted,
        runner_up.hidden(),
        slots.size(0),
        qkv.size(0),
        slots.stride(0),
        slots.stride(1),
        torch.cuda.current_stream(),
    )
