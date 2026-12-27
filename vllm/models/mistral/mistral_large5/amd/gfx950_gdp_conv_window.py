# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP convolution and verify window in one launch on gfx950.

Equals `causal_conv1d_update` (width 4, SiLU, speculative windows) followed by
`gdp_flydsl.gdp_step_window`, bit for bit. One block owns all 64 value rows of
a head, so no other block reads the convolution channels whose cache it shifts.
Every history value is consumed before the barrier and written after it.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector

from .gdp_flydsl import (
    _QSCALE,
    _div_rn,
    _exp,
    _f32_intr,
    _load_vec,
    _red,
    _rowdot,
    _sigmoid,
    _softplus,
    _store_vec,
)
from .gfx950_gdp_fused import (
    _bf16_hi_f32,
    _bf16_lo_f32,
    _cvt_pk_bf16_i32,
    _silu_triton,
)

LPR = 8  # lanes per state row


def _ptr(addr, elem, alignment):
    return fx.inttoptr(
        fx.PointerType.get(elem, fx.AddressSpace.Global, alignment), addr
    )


def _conv(cols, taps):
    """SiLU of the width-4 filter, BF16-rounded, for a pair of channels."""
    lo, hi = fx.Float32(0.0), fx.Float32(0.0)
    for c, w in zip(cols, taps):
        p = _cvt_pk_bf16_i32(
            _bf16_lo_f32(c) * _bf16_lo_f32(w), _bf16_hi_f32(c) * _bf16_hi_f32(w)
        )
        lo, hi = lo + _bf16_lo_f32(p), hi + _bf16_hi_f32(p)
    return _cvt_pk_bf16_i32(_silu_triton(lo), _silu_triton(hi))


@functools.lru_cache(maxsize=256)
def _build(H, TS, P, W, stride_x, stride_g, stride_state, stride_conv):
    VITER = 64 // (8 * W)  # state rows per lane group
    M = 32 // LPR
    BLOCK = 64 * W
    SLOT_ELEMS = H * 64 * 128
    D = H * (128 * 4 + 64 * 3)
    NV = 4 * TS
    ROUNDS = -(-NV // (2 * W))
    VROUNDS = -(-3 * TS // LPR)
    SC_OFF = NV * 128
    V_OFF = SC_OFF + NV + 4
    assert W * 8 * VITER == 64 and NV <= BLOCK

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, V_OFF + 3 * TS * 64 + 4, 16]

    @flyc.kernel(name=f"ml5_gdp_conv_window_t{TS}_w{W}", known_block_size=[BLOCK, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_conv: fx.Int64,
        p_taps: fx.Int64,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
        out_elems: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        h = fx.Int32(fx.block_idx.x)
        seq = fx.Int32(fx.block_idx.y)
        lane = tid % 64
        hw = tid // 32
        d0 = lane % 32 * 4
        rl = lane % LPR
        lead = rl == 0
        rows = [i * (8 * W) + tid // LPR for i in range(VITER)]
        e0 = rl * 4
        xs = fx.SharedAllocator().allocate(Smem).peek().work.ptr
        v4f = Vector.make_type(4, fx.Float32)

        live = fx.Int32(starts[nseq])
        start = fx.Int32(starts[seq])
        length = fx.Int32(starts[seq + 1]) - start
        acc = fx.Int32(accepted[seq])
        sl = [fx.Int32(slots[seq * stride_slot + j * stride_step]) for j in range(TS)]
        slot0 = sl[0]
        for j in range_constexpr(1, TS):
            slot0 = (acc == j + 1).select(sl[j], slot0)
        has = (length > 0) & (slot0 > 0)
        conv_live = (length > 0) & (sl[0] > 0)
        conv_base = p_conv + fx.Int64(conv_live.select(sl[0], 0)) * (stride_conv * 2)
        # Padded windows may hold no accepted count; keep their reads in bounds.
        first = (acc > 1).select(acc, fx.Int32(1))
        first = (first < TS).select(first, fx.Int32(TS)) + 2

        gb = fx.rocdl.make_buffer_tensor(gates, max_size=False)
        ob = fx.rocdl.make_buffer_tensor(out, max_size=False)

        def column(u, chan):
            """Address of column u of the window: u < 0 is accepted history."""
            row = start + u
            row = (row < tokens).select(row, tokens - 1)
            row = (row > 0).select(row, fx.Int32(0))
            new = p_x + (fx.Int64(row) * stride_x + fx.Int64(chan)) * 2
            old = conv_base + (fx.Int64(first + u) * D + fx.Int64(chan)) * 2
            return (u >= 0).select(new, old)

        def shifted(t, u):
            """Whether the owner of token t writes column u back to the cache."""
            last = (t == TS - 1) & (u >= -2)
            early = (t == 1) & (u >= -2) & (u < TS - 4)
            keep = (last | early) if TS > 2 else last
            return conv_live & keep & (u < length)

        def cache(u, chan):
            return conv_base + (fx.Int64(u + 2) * D + fx.Int64(chan)) * 2

        # Half-wave hw owns vectors hw, hw + 2W, ... (token * 4 + j, j == 3: query).
        vids = [hw + r * (2 * W) for r in range(ROUNDS)]
        qk = []
        for r in range_constexpr(ROUNDS):
            vid = (vids[r] < NV).select(vids[r], fx.Int32(NV - 1))
            t, j = vid // 4, vid % 4
            chan = (j == 3).select(h * 128, (H + h * 3 + j) * 128) + d0
            cols = [
                Vector(
                    fx.ptr_load(
                        _ptr(column(t - 3 + i, chan), T.i32, 8),
                        result_type=T.vec(2, T.i32),
                    )
                )
                for i in range(4)
            ]
            taps = [
                Vector(
                    fx.ptr_load(
                        _ptr(p_taps + fx.Int64(chan * 8 + 16 * i), T.i32, 16),
                        result_type=T.vec(4, T.i32),
                    )
                )
                for i in range(2)
            ]
            qk.append((vids[r] < NV, t, j, chan, cols, taps))
        # Lane rl of a state row owns its values rl, rl + 8, ... (token * 3 + j).
        val = []
        for i in range_constexpr(VITER):
            for r in range_constexpr(VROUNDS):
                raw = rl + r * LPR
                idx = (raw < 3 * TS).select(raw, fx.Int32(3 * TS - 1))
                t, j = idx // 3, idx % 3
                chan = H * 512 + (h * 3 + j) * 64 + rows[i]
                cols = [
                    fx.Int32(
                        fx.Uint16(fx.ptr_load(_ptr(column(t - 3 + c, chan), T.i16, 2)))
                    )
                    for c in range(4)
                ]
                taps = Vector(
                    fx.ptr_load(
                        _ptr(p_taps + fx.Int64(chan * 8), T.i32, 8),
                        result_type=T.vec(2, T.i32),
                    )
                )
                val.append((raw < 3 * TS, t, idx, rows[i], chan, cols, taps))

        st_t, st_j = tid // 4, tid % 4
        goff = (st_j == 0).select(h, H + h * 3 + st_j - 1)
        graw = _load_vec(gb, (start + st_t) * stride_g + goff, 1, fx.BFloat16)
        log_a, bias = fx.Float32(a_log[h]), fx.Float32(dt_bias[h])

        sbase = h * (64 * 128) + e0
        s0b = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(state) + fx.Int64(has.select(slot0, 0)) * stride_state,
                fx.make_layout(SLOT_ELEMS, 1),
            ),
            max_size=False,
        )
        st = []
        for i in range_constexpr(VITER):
            row_st = []
            for m in range_constexpr(M):
                off = has.select(sbase + rows[i] * 128 + 4 * LPR * m, SLOT_ELEMS)
                v4 = _load_vec(s0b, off, 4, fx.Float32)
                row_st += [fx.Float32(v4[e]) for e in range(4)]
            st.append(row_st)

        for p in range_constexpr(P):
            prow = live + seq + p * nseq
            pz = (prow < tokens) & lead
            for i in range_constexpr(VITER):
                off = pz.select(prow * (H * 64) + h * 64 + rows[i], out_elems)
                _store_vec(
                    ob,
                    off,
                    Vector.from_elements([fx.BFloat16(0.0)], fx.BFloat16),
                    fx.BFloat16,
                )

        for r in range_constexpr(ROUNDS):
            ok, t, j, chan, cols, taps = qk[r]
            # taps hold four BF16 filter weights per channel: transpose to pairs.
            w = [
                fx.Int32(taps[c // 2][c % 2 * 2 + i]) for c in range(4) for i in (0, 1)
            ]
            kf = []
            for pair in range_constexpr(2):
                a0, a1, b0, b1 = w[4 * pair : 4 * pair + 4]
                lo16, hi16 = fx.Int32(0xFFFF), fx.Int32(-65536)
                tp = [
                    (a0 & lo16) | (b0 << fx.Int32(16)),
                    a0.shrui(fx.Int32(16)) | (b0 & hi16),
                    (a1 & lo16) | (b1 << fx.Int32(16)),
                    a1.shrui(fx.Int32(16)) | (b1 & hi16),
                ]
                y = _conv([fx.Int32(c[pair]) for c in cols], tp)
                kf += [_bf16_lo_f32(y), _bf16_hi_f32(y)]
            # From here on the released window kernel's normalisation.
            sq = [
                _f32_intr("llvm.arithmetic.fence.f32", kf[e] * kf[e]) for e in range(4)
            ]
            ssum = _red(
                _red(sq[0] + sq[1], (4, 2, 1)) + _red(sq[2] + sq[3], (4, 2, 1)), (8, 16)
            )
            rn = _f32_intr("llvm.amdgcn.sqrt.f32", ssum + fx.Float32(1.0e-6))
            rr = fx.Float32(1.0) / rn
            nv = []
            for e in range_constexpr(4):
                x = fx.Float32(_div_rn(kf[e], rn, rr))
                nv.append((j == 3).select(x * fx.Float32(_QSCALE), x))
            fx.ptr_store(
                Vector.from_elements(nv, fx.Float32),
                xs + ok.select(vids[r] * 128 + d0, SC_OFF + NV),
            )
        for ok, _, idx, row, _, cols, taps in val:
            w0, w1 = fx.Int32(taps[0]), fx.Int32(taps[1])
            sh = fx.Int32(16)
            y = _conv(cols, [w0, w0.shrui(sh), w1, w1.shrui(sh)])
            fx.ptr_store(
                _bf16_lo_f32(y),
                xs + ok.select(V_OFF + idx * 64 + row, V_OFF + 3 * TS * 64),
            )
        if tid < 64:
            gval = fx.Float32(graw[0].to(fx.Float32))
            sp = _softplus(gval + bias)
            decay = _exp(-_exp(log_a) * sp)
            scal = (st_j == 0).select(decay, _sigmoid(gval))
            if tid < NV:
                fx.ptr_store(scal, xs + (SC_OFF + tid))
        fx.gpu.barrier()

        # Shift the convolution cache: every reader is past the barrier.
        for r in range_constexpr(ROUNDS):
            ok, t, _, chan, cols, _ = qk[r]
            for i in range_constexpr(4):
                u = t - 3 + i
                if ok & shifted(t, u):
                    fx.ptr_store(cols[i], _ptr(cache(u, chan), T.i32, 8))
        for ok, t, _, _, chan, cols, _ in val:
            for i in range_constexpr(4):
                u = t - 3 + i
                if ok & shifted(t, u):
                    fx.ptr_store(cols[i].to(fx.Int16), _ptr(cache(u, chan), T.i16, 2))

        def shared(off):
            return [
                fx.Float32(x)
                for m in range(M)
                for x in fx.ptr_load(xs + (off + 4 * LPR * m + e0), result_type=v4f)
            ]

        for t in range_constexpr(TS):
            kn = [shared((t * 4 + j) * 128) for j in range(3)]
            qs = shared((t * 4 + 3) * 128)
            decay_t = fx.Float32(fx.ptr_load(xs + (SC_OFF + t * 4)))
            beta = [
                fx.Float32(fx.ptr_load(xs + (SC_OFF + t * 4 + 1 + j))) for j in range(3)
            ]
            wst = has & (length > t) & (sl[t] > 0)
            stb = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.get_iter(state) + fx.Int64(wst.select(sl[t], 0)) * stride_state,
                    fx.make_layout(SLOT_ELEMS, 1),
                ),
                max_size=False,
            )
            wout = (length > t) & lead
            for i in range_constexpr(VITER):
                s = [st[i][e] * decay_t for e in range(4 * M)]
                for j in range_constexpr(3):
                    dot = _rowdot(s, kn[j])
                    vv = fx.Float32(
                        fx.ptr_load(xs + (V_OFF + (t * 3 + j) * 64 + rows[i]))
                    )
                    delta = (vv - dot) * beta[j]
                    s = [
                        fx.Float32(fmath.fma(delta, kn[j][e], s[e]))
                        for e in range(4 * M)
                    ]
                st[i] = s
                for m in range_constexpr(M):
                    _store_vec(
                        stb,
                        wst.select(sbase + rows[i] * 128 + 4 * LPR * m, SLOT_ELEMS),
                        Vector.from_elements(s[4 * m : 4 * m + 4], fx.Float32),
                        fx.Float32,
                    )
                o = has.select(_rowdot(s, qs), fx.Float32(0.0))
                off = wout.select((start + t) * (H * 64) + h * 64 + rows[i], out_elems)
                _store_vec(
                    ob,
                    off,
                    Vector.from_elements([o.to(fx.BFloat16)], fx.BFloat16),
                    fx.BFloat16,
                )

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_conv: fx.Int64,
        p_taps: fx.Int64,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
        out_elems: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x,
            p_conv,
            p_taps,
            gates,
            a_log,
            dt_bias,
            state,
            slots,
            out,
            starts,
            accepted,
            nseq,
            tokens,
            stride_slot,
            stride_step,
            out_elems,
        ).launch(grid=(H, nseq), block=(BLOCK,), stream=stream)

    return launch


@functools.cache
def report(rows: int, steps: int) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info("ML5 GDP conv+window M%d steps=%d", rows, steps)


def supported(x, conv, taps, gates, state, slots, starts, accepted, out) -> bool:
    if accepted is None or x.shape[1] != taps.shape[0] or slots.shape[0] == 0:
        return False
    d, steps = x.shape[1], slots.shape[1]
    bf16 = (x, conv, taps, gates, out)
    return (
        d % (128 * 4 + 64 * 3) == 0
        and 1 < steps <= 4
        and taps.shape == (d, 4)
        and x.stride(1) == 1
        and conv.shape[1:] == (d, steps + 2)
        and conv.stride()[1:] == (1, d)
        and state.stride()[1:] == (64 * 128, 128, 1)
        and state.dtype == torch.float32
        and all(a.dtype == torch.bfloat16 for a in bf16)
        and all(a.data_ptr() % 16 == 0 for a in (x, conv, taps))
        and x.stride(0) % 4 == conv.stride(0) % 4 == 0
        and all(a.is_contiguous() for a in (taps, gates, slots, out))
    )


def run(
    x,
    conv,
    taps,
    gates,
    a_log,
    dt_bias,
    state,
    slots,
    out,
    starts,
    accepted,
    w=0,
):
    heads, nseq, tokens = a_log.numel(), slots.shape[0], x.shape[0]
    launch = _build(
        heads,
        slots.shape[1],
        -(-tokens // nseq),
        w or (4 if tokens >= 48 else 8),
        x.stride(0),
        gates.stride(0),
        state.stride(0),
        conv.stride(0),
    )
    args = (
        gates.view(-1),
        a_log,
        dt_bias,
        state,
        slots.view(-1),
        out.view(-1),
        starts,
        accepted,
    )
    key = (x.device.index, tuple((t.dtype, t.ndim, t.stride().index(1)) for t in args))
    # Same contraction mode as the released window kernel and Triton.
    with CompilationContext.compile_hints({"fastmath": "contract"}):
        _run_compiled(
            launch,
            *(fx.Int64(t.data_ptr()) for t in (x, conv, taps)),
            *args,
            fx.Int32(nseq),
            fx.Int32(tokens),
            fx.Int32(slots.stride(0)),
            fx.Int32(slots.stride(1)),
            fx.Int32(out.numel()),
            fx.Stream(torch.cuda.current_stream(x.device)),
            specialization_key=key,
        )
    return out
