# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused gfx950 sparse-MQA decode. One workgroup owns a token and half its value dims.

The released path runs an index remap, two split kernels per token with eight
waves each, and a merge. All softmax terms of that reduction tree depend on the
keys alone, and each 16 x 16 MFMA tile is independent of the others. So one
workgroup scores every key, evaluates the same tree in LDS, then accumulates V
with one 16-dim tile per wave. The operations and their order are unchanged.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .sparse_mqa_fp8_prefill_gfx950 import (
    _as_f32,
    _ballot64,
    _bits_f32,
    _bpermute_i32,
    _cvt_fp8_pair_pow2,
    _ds_read_tr16_v4bf16,
    _fma_f32,
    _gload_i32,
    _gload_v4i32,
    _gstore_v2i32,
    _ieee_div_f32,
    _lds_load_f32,
    _lds_load_v4f32,
    _lds_ptr,
    _lds_store_v4f32,
    _lds_store_v4i32,
    _maxnum_f32,
    _mfma_16x16x32_bf16,
    _pk_bf16_hw,
    _v4i32_to_bf16x8,
)

TOPK, HEADS, WAVES, ROW = 2048, 16, 8, 528
SPLITS, STREAMS, STEPS = 2, 8, 4
BLOCKS, BLOCK = TOPK // 32, 32
SPLIT_BLOCKS = BLOCKS // SPLITS
NEG_INF = 0xFF800000 - (1 << 32)
K_AHEAD = 3
LN2, LOG2E = 0.69314718055994530942, 1.44269504088896340736
# DPP controls
SHR, ROR, QUAD_X1, QUAD_X2, HALF_MIRROR = 0x110, 0x120, 0xB1, 0x4E, 0x141

# LDS bytes. The logits of a block use its P slot and the value buffers until P
# replaces them.
V_BUF = 32768
L_P = 0
L_V = L_P + BLOCKS * 1024
L_ROWS = L_V + 2 * V_BUF
L_SCALE = L_ROWS + TOPK * 4
L_MAX = L_SCALE + BLOCKS * 128
L_SUM = L_MAX + BLOCKS * 64
L_RESCALE = L_SUM + BLOCKS * 64
L_STREAM = L_RESCALE + BLOCKS * 64
L_FINAL = L_STREAM + SPLITS * STREAMS * HEADS * 8
L_COUNT = L_FINAL + HEADS * 32
L_SMALL = L_COUNT + 48  # After the wave counts and the spare word, 16-byte aligned.
LDS_BYTES = L_SMALL + WAVES * 4


def _call(ty, name, *args):
    vals = [a if isinstance(a, ir.Value) else fx.as_ir_value(a) for a in args]
    return llvm.call_intrinsic(ty, name, vals, [], [])


def _f32(name, x):
    return fx.Float32(_call(T.f32, f"llvm.{name}.f32", fx.Float32(x)))


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(x))))


def _swap(width, a, b):
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    off = fx.Boolean(False)
    st = _call(
        pair, f"llvm.amdgcn.permlane{width}.swap", _bits_f32(a), _bits_f32(b), off, off
    )
    return [_as_f32(fx.Int32(llvm.extractvalue(T.i32, st, [i]))) for i in range(2)]


def _sum(width, a, b):
    x, y = _swap(width, a, b)
    return x + y


def _max(width, a):
    return _maxnum_f32(*_swap(width, a, a))


def _pick(lane, x):
    return _as_f32(_bpermute_i32(lane, _bits_f32(x)))


def _dpp(x, ctrl, old=None):
    """Move inside rows of 16 lanes. Lanes without a source take `old`."""
    src = _bits_f32(x)
    old = src if old is None else _bits_f32(old)
    consts = (fx.Int32(ctrl), fx.Int32(15), fx.Int32(15), fx.Boolean(False))
    return _as_f32(
        fx.Int32(_call(T.i32, "llvm.amdgcn.update.dpp.i32", old, src, *consts))
    )


def _gload_v2f32(addr):
    ptr = fx.inttoptr(fx.PointerType.get(T.f32, fx.AddressSpace.Global, 8), addr)
    return Vec(fx.ptr_load(ptr, result_type=T.vec(2, T.f32)))


def _lds_i32(addr):
    return fx.Int32(fx.ptr_load(_lds_ptr(addr, T.i32, 4)))


def _lds_load_v4i32(addr):
    return Vec(fx.ptr_load(_lds_ptr(addr, T.i32, 16), result_type=T.vec(4, T.i32)))


def _lds_put(val, addr):
    ty = T.i32 if isinstance(val, fx.Int32) else T.f32
    fx.ptr_store(val, _lds_ptr(addr, ty, 4))


def _lds_read_tr8(addr):
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(addr)))
    return Vec(rocdl.ds_read_tr8_b64(T.vec(2, T.i32), p).result)


def _fp8x8(lo, hi, scale):
    halves = [
        _cvt_fp8_pair_pow2(w, scale, sel) for w in (lo, hi) for sel in (False, True)
    ]
    return _v4i32_to_bf16x8(Vec.from_elements(halves, fx.Int32))


def _fp8x8_by_key(lo, hi, scales):
    """Convert eight keys of one dim, one scale per key, as the released path does."""
    pairs = []
    for i in range(4):
        w, sel = (lo, hi)[i // 2], bool(i % 2)
        a, b = (_cvt_fp8_pair_pow2(w, scales[2 * i + e], sel) for e in range(2))
        pairs.append((a & fx.Int32(0xFFFF)) | (b & fx.Int32(-65536)))
    return _v4i32_to_bf16x8(Vec.from_elements(pairs, fx.Int32))


def _pack8(x):
    pairs = [_pk_bf16_hw(x[i], x[i + 1]) for i in range(0, 8, 2)]
    return Vec.from_elements(pairs, fx.Int32)


def _bf16_values(words):
    vals = []
    for i in range(4):
        w = fx.Int32(words[i])
        vals += [_as_f32(w << 16), _as_f32(w & fx.Int32(-65536))]
    return vals


def _launch_ids():
    # The four workgroups of adjacent verify rows share the L2 of one XCD.
    wg = fx.Int32(fx.block_idx.x)
    local = wg >> 3
    return ((local >> 2) * 8 + (wg & 7)) * 2 + ((local >> 1) & 1), local & 1


def _query_slot(l_query, head, piece):
    return l_query + head * 512 + (piece ^ head) * 16


def _remap(ptrs, dims, ids, l_rows, l_count, l_query, cache):
    """Page lookup and stable compaction of a token's top-k rows into LDS.

    The query goes to LDS too: eight waves would each pull all of it through L1.
    """
    q, q_token, q_head, topk, requests, table = ptrs
    topk_stride, table_stride, table_width, page_size, page_stride = dims
    tok64, tid, wave = ids
    entry = _gload_v4i32(topk + (tok64 * topk_stride + tid * 4) * 4)
    head, piece = tid >> 5, tid & 31
    words = _gload_v4i32(q + (tok64 * q_token + head * q_head + piece * 8) * 2)
    request = _gload_i32(requests + tok64 * 4)
    pages = table + fx.Int64(request) * table_stride * 4
    rows, valid, before = [], [], []
    mine, below, total = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    for i in range(4):
        pos = fx.Int32(entry[i])
        page = fx.Int32(arith.divui(fx.as_ir_value(pos), fx.as_ir_value(page_size)))
        ok = (pos >= 0) & (page < table_width)
        base = _gload_i32(pages + fx.Int64(ok.select(page, fx.Int32(0))) * 4)
        rows.append(base * page_stride + pos - page * page_size)
        valid.append(ok)
        before.append(mine)
        mine = mine + ok.select(fx.Int32(1), fx.Int32(0))
        mask = _ballot64(ok)
        lo, hi = fx.Int32(mask), fx.Int32(mask >> 32)
        below = fx.Int32(_call(T.i32, "llvm.amdgcn.mbcnt.lo", lo, below))
        below = fx.Int32(_call(T.i32, "llvm.amdgcn.mbcnt.hi", hi, below))
        for w in (lo, hi):
            total = total + fx.Int32(_call(T.i32, "llvm.ctpop.i32", w))
    _lds_put(total, l_count + wave * 4)
    _lds_store_v4i32(words, _query_slot(l_query, head, piece))
    fx.barrier()
    count, base = fx.Int32(0), fx.Int32(0)
    for w in range(WAVES):
        c = _lds_i32(l_count + w * 4)
        count = count + c
        base = base + (wave > w).select(c, fx.Int32(0))
    count = _uniform(count)
    for i in range(4):
        # Invalid entries go to a spare word.
        at = l_rows + (base + below + before[i]) * 4
        _lds_put(rows[i], valid[i].select(at, l_count + WAVES * 4))
    fx.barrier()
    kv, num_rows, zeros, row_bytes = cache

    def row_addr(pos):
        r = _lds_i32(l_rows + pos * 4)
        ok = (pos < count) & (r >= 0) & (fx.Int64(r) < num_rows)
        return ok.select(kv + fx.Int64(r) * row_bytes, zeros)

    return count, row_addr


def _running_max(l_max, l_rescale, lane, wave, count, streams, exp2):
    """Running maximum through each block of a split and the stream rescales.

    A lane owns one block of two heads. Rescales go to `[stream][head][step]`.
    """
    neg_inf = _as_f32(fx.Int32(NEG_INF))
    at = lane & (SPLIT_BLOCKS - 1)
    stream, step = (lane >> 5) * streams + at % streams, at // streams
    cell = l_max + lane * 64 + wave * 8
    tops = [
        (lane * BLOCK < count).select(_lds_load_f32(cell + i * 4), neg_inf)
        for i in range(2)
    ]
    for d in (1, 2, 4, 8):
        tops = [_maxnum_f32(m, _dpp(m, SHR + d, neg_inf)) for m in tops]
    ends = [_pick((lane & 32) + 15, m) for m in tops]
    tops = [_maxnum_f32(m, (at >= 16).select(e, neg_inf)) for m, e in zip(tops, ends)]
    prevs = [_pick((lane - streams) & 63, m) for m in tops]
    steps = SPLIT_BLOCKS // streams
    for i in range(2):
        m, prev = tops[i], (at >= streams).select(prevs[i], neg_inf)
        safe = (m == neg_inf).select(fx.Float32(0.0), m)
        _lds_put(m, cell + i * 4)
        row = (stream * HEADS + wave * 2 + i) * steps + step
        _lds_put(_f32(exp2, prev - safe), l_rescale + row * 4)


def _launcher(kernel):
    @flyc.jit
    def launch(
        q: fx.Int64,
        kv: fx.Int64,
        topk: fx.Int64,
        requests: fx.Int64,
        table: fx.Int64,
        out: fx.Int64,
        zeros: fx.Int64,
        num_rows: fx.Int64,
        q_token: fx.Int32,
        q_head: fx.Int32,
        out_token: fx.Int32,
        out_head: fx.Int32,
        topk_stride: fx.Int32,
        table_stride: fx.Int32,
        table_width: fx.Int32,
        page_size: fx.Int32,
        page_stride: fx.Int32,
        tokens: fx.Int32,
        scale: fx.Float32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            kv,
            topk,
            requests,
            table,
            out,
            zeros,
            num_rows,
            q_token,
            q_head,
            out_token,
            out_head,
            topk_stride,
            table_stride,
            table_width,
            page_size,
            page_stride,
            tokens,
            scale,
        ).launch(grid=(groups,), block=(WAVES * 64,), stream=stream)

    return launch


@functools.cache
def _fp8_launch():
    @fx.struct
    class Lds:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(name="ml5_token_mqa_fp8", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        q: fx.Int64,
        kv: fx.Int64,
        topk: fx.Int64,
        requests: fx.Int64,
        table: fx.Int64,
        out: fx.Int64,
        zeros: fx.Int64,
        num_rows: fx.Int64,
        q_token: fx.Int32,
        q_head: fx.Int32,
        out_token: fx.Int32,
        out_head: fx.Int32,
        topk_stride: fx.Int32,
        table_stride: fx.Int32,
        table_width: fx.Int32,
        page_size: fx.Int32,
        page_stride: fx.Int32,
        tokens: fx.Int32,
        scale: fx.Float32,
    ):
        token, half = _launch_ids()
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Lds).peek().raw.ptr))
        if token < tokens:
            tid = fx.Int32(fx.thread_idx.x)
            wave = _uniform(tid >> 6)
            lane, col, grp = tid & 63, tid & 15, (tid >> 4) & 3
            tok64 = fx.Int64(token)
            neg_inf, zero = _as_f32(fx.Int32(NEG_INF)), fx.Float32(0.0)
            one = fx.Float32(1.0)

            count, row_addr = _remap(
                (q, q_token, q_head, topk, requests, table),
                (topk_stride, table_stride, table_width, page_size, page_stride),
                (tok64, tid, wave),
                lds + L_ROWS,
                lds + L_COUNT,
                lds + L_SUM,
                (kv, num_rows, zeros, ROW),
            )

            # Steps of each split. Its eight streams take every eighth block. A round
            # stages up to eight blocks: 8 streams of one step, 4 of two, else 2.
            first = (count < 1024).select(count, fx.Int32(1024))
            rest = (count > 1024).select(count - 1024, fx.Int32(0))
            steps = [(first + 255) >> 8, (rest + 255) >> 8]
            pairs2 = (fx.Int32(2), fx.Int32(1))
            log_width = [
                (s < 2).select(fx.Int32(3), (s == 2).select(*pairs2)) for s in steps
            ]

            def round_live(r):
                ns, k = steps[r // 4], log_width[r // 4]
                return (ns > 0) & (((r % 4) << k) < STREAMS)

            # FP8 V of half the dims, 16 bytes per lane.
            def load_values(r):
                k = log_width[r // 4]
                stream = (fx.Int32(r % 4) << k) + (wave & ((fx.Int32(1) << k) - 1))
                block = (r // 4) * SPLIT_BLOCKS + (wave >> k) * STREAMS + stream
                words = fx.make_rmem_tensor(16, fx.Int32)
                words.fill(0)
                if round_live(r) & (block * BLOCK < count):
                    for g in range_constexpr(4):
                        src = row_addr(block * BLOCK + g * 8 + (lane & 7))
                        off = 256 + half * 128 + ((lane >> 3) ^ g) * 16
                        word = _gload_v4i32(src + fx.Int64(off))
                        for i in range_constexpr(4):
                            words[g * 4 + i] = fx.Int32(word[i])
                return words

            def put_values(r):
                for g in range_constexpr(4):
                    at = L_V + (r & 1) * V_BUF + wave * 4096 + g * 1024 + lane * 16
                    word = [held[r][g * 4 + i] for i in range(4)]
                    _lds_store_v4i32(Vec.from_elements(word, fx.Int32), lds + at)

            # The released MFMA chain takes dims in units of 8 with this order.
            query = [
                _v4i32_to_bf16x8(
                    _lds_load_v4i32(
                        _query_slot(lds + L_SUM, col, i // 2 * 8 + grp * 2 + i % 2)
                    )
                )
                for i in range(8)
            ]

            # K pass. A lane scores eight keys per block for its head, four at a time.
            # Each half block loads K_AHEAD halves before its use.
            key0 = (col >> 2) * 8 + (col & 3)
            halves = [fx.make_rmem_tensor(16, fx.Int32) for _ in range(16)]
            scales = [fx.make_rmem_tensor(3, fx.Float32) for _ in range(16)]

            def load_keys(u):
                to, scale_to = halves[u], scales[u]
                block = u // 2 * WAVES + wave
                if block * BLOCK < count:
                    src = row_addr(block * BLOCK + key0 + u % 2 * 4)
                    for i in range_constexpr(4):
                        word = _gload_v4i32(src + fx.Int64(i * 64 + grp * 16))
                        for e in range_constexpr(4):
                            to[i * 4 + e] = fx.Int32(word[e])
                    s = _gload_v2f32(src + 512)
                    scale_to[0] = fx.Float32(s[0])
                    scale_to[1] = fx.Float32(s[1])
                    scale_to[2] = _as_f32(_gload_i32(src + fx.Int64(520 + half * 4)))

            held = {}
            for u in range_constexpr(K_AHEAD):
                load_keys(u)
            for j in range_constexpr(8):
                # Issue blocks on a full queue, so V follows the usual last K loads.
                if const_expr(j in (4, 5)):
                    for r in range_constexpr(2 * j - 8, 2 * j - 6):
                        held[r] = load_values(r)
                block = j * WAVES + wave
                if steps[j // 4] > j % 4:
                    peak = fx.make_rmem_tensor(1, fx.Float32)
                    peak[0] = neg_inf
                    if block * BLOCK < count:
                        dots = []
                        for h in range_constexpr(2):
                            k, sk = halves[2 * j + h], scales[2 * j + h]
                            acc = Vec.filled(4, zero, fx.Float32)
                            for i in range_constexpr(8):
                                key = _fp8x8(k[i * 2], k[i * 2 + 1], sk[i // 4])
                                acc = _mfma_16x16x32_bf16(key, query[i], acc)
                            for i in range_constexpr(4):
                                known = block * BLOCK + grp * 8 + h * 4 + i < count
                                dots.append(known.select(fx.Float32(acc[i]), neg_inf))
                            if grp == 0:
                                _lds_put(
                                    sk[2] * fx.Float32(2.0**100),
                                    lds + L_SCALE + block * 128 + (key0 + h * 4) * 4,
                                )
                            if const_expr(2 * j + h + K_AHEAD < 16):
                                load_keys(2 * j + h + K_AHEAD)
                        best = dots[0]
                        for i in range_constexpr(1, 8):
                            best = _maxnum_f32(best, dots[i])
                        peak[0] = _max(32, _max(16, best)) * scale
                        for h in range_constexpr(2):
                            _lds_store_v4f32(
                                Vec.from_elements(dots[4 * h : 4 * h + 4], fx.Float32),
                                lds + (L_V if h else L_P) + block * 1024 + lane * 16,
                            )
                    if grp == 0:
                        _lds_put(peak[0], lds + L_MAX + block * 64 + col * 4)
            fx.barrier()

            _running_max(
                lds + L_MAX, lds + L_RESCALE, lane, wave, count, STREAMS, "exp2"
            )
            fx.barrier()

            # P with the value scale times 2^100, and its sum in the released order.
            def read_block(j):
                block = j * WAVES + wave
                logit = [
                    _lds_load_v4f32(lds + base + block * 1024 + lane * 16)
                    for base in (L_P, L_V)
                ]
                f = [
                    _lds_load_v4f32(lds + L_SCALE + block * 128 + grp * 32 + h * 16)
                    for h in range(2)
                ]
                return logit, f, _lds_load_f32(lds + L_MAX + block * 64 + col * 4)

            # MFMA aligns its products by operand exponents, and a subnormal BF16
            # weight keeps the smallest one. Moving a scale into such a weight can
            # change the rounding. Those tiles keep P and V as released.
            small = fx.make_rmem_tensor(1, fx.Int32)
            small[0] = fx.Int32(0)
            ahead = read_block(0)
            for j in range_constexpr(8):
                logit, f, m = ahead
                if const_expr(j < 7):
                    ahead = read_block(j + 1)
                if const_expr(j < 4):
                    held[j + 4] = load_values(j + 4)
                block, split = j * WAVES + wave, j // 4
                if steps[split] > j % 4:
                    prob = fx.make_rmem_tensor(8, fx.Float32)
                    scaled = fx.make_rmem_tensor(8, fx.Float32)
                    prob.fill(0)
                    scaled.fill(0)
                    if block * BLOCK < count:
                        safe = (m == neg_inf).select(zero, m)
                        x = [
                            _fma_f32(scale, logit[i // 4][i % 4], -safe)
                            for i in range(8)
                        ]
                        low = x[0]
                        for i in range_constexpr(1, 8):
                            low = -_maxnum_f32(-low, -x[i])
                        if _ballot64(low < fx.Float32(-126.0)) != fx.Int64(0):
                            exact = [_f32("exp2", v) for v in x]
                            words = _bf16_values(_pack8(exact))
                            # Masked keys are at -inf and give a plain zero.
                            tiny = fx.Boolean(False)
                            for i in range_constexpr(8):
                                tiny = tiny | (
                                    (words[i] > zero)
                                    & (words[i] < fx.Float32(2.0**-126))
                                )
                            keep = _ballot64(tiny) != fx.Int64(0)
                            small[0] = fx.Int32(small[0]) | keep.select(
                                fx.Int32(1 << j), fx.Int32(0)
                            )
                            for i in range_constexpr(8):
                                prob[i] = exact[i]
                                scaled[i] = words[i] * keep.select(
                                    one, f[i // 4][i % 4]
                                )
                        else:
                            fast = [_f32("amdgcn.exp2", v) for v in x]
                            for i in range_constexpr(8):
                                prob[i] = fast[i]
                                scaled[i] = fast[i] * f[i // 4][i % 4]
                    pr = [prob[i] for i in range(8)]
                    pr = [_sum(32, pr[i], pr[i + 1]) for i in range(0, 8, 2)]
                    s = _sum(16, pr[0], pr[1]) + _sum(16, pr[2], pr[3])
                    s = _sum(16, s, s)
                    s = _sum(32, s, s)
                    _lds_store_v4i32(
                        _pack8([scaled[i] for i in range(8)]),
                        lds + L_P + block * 1024 + lane * 16,
                    )
                    if grp == 0:
                        st = split * STREAMS + wave
                        _lds_put(s, lds + L_SUM + (st * HEADS + col) * 16 + (j % 4) * 4)
            if lane == 0:
                _lds_put(fx.Int32(small[0]), lds + L_SMALL + wave * 4)
            fx.barrier()
            put_values(0)
            put_values(1)

            # Stream totals and both levels of merge weights for two heads per wave.
            if grp < 2:
                head, part, w = wave * 2 + grp, col >> 3, col & 7
                ns = (part == 0).select(steps[0], steps[1])
                cell = (col * HEADS + head) * 16
                rescale = _lds_load_v4f32(lds + L_RESCALE + cell)
                sums = _lds_load_v4f32(lds + L_SUM + cell)
                tot = zero
                for n in range_constexpr(STEPS):
                    nxt = _fma_f32(tot, rescale[n], sums[n])
                    tot = (ns > n).select(nxt, tot)
                last = (ns > 0).select(ns - 1, fx.Int32(0)) * STREAMS + w
                m = _lds_load_f32(
                    lds + L_MAX + (part * SPLIT_BLOCKS + last) * 64 + head * 4
                )
                some = (tot > zero) & (ns > 0)
                den = some.select(tot, one)
                ln2 = fx.Float32(LN2)
                lse = some.select((m + _f32("log2", den)) * ln2, neg_inf)
                top = lse
                for ctrl in (QUAD_X1, QUAD_X2, HALF_MIRROR):
                    top = _maxnum_f32(top, _dpp(top, ctrl))
                live = top != neg_inf
                weight = _f32("exp", lse - live.select(top, zero))
                # Serial sum over the eight streams, as released.
                acc = weight
                for i in range_constexpr(STREAMS - 1):
                    acc = (w > i).select(_dpp(acc, SHR + 1, zero) + weight, acc)
                acc = _pick((lane & 56) + 7, acc)
                inv = live.select(_ieee_div_f32(one, live.select(acc, one)), zero)
                mid = live.select(top + _f32("log", live.select(acc, one)), neg_inf)
                top = _maxnum_f32(mid, _dpp(mid, ROR + 8))
                live = top != neg_inf
                merge = _f32("exp", mid - live.select(top, zero))
                acc = merge + _dpp(merge, ROR + 8)
                norm = live.select(_ieee_div_f32(one, live.select(acc, one)), zero)
                cell = lds + L_STREAM + (col * HEADS + head) * 8
                _lds_put(_ieee_div_f32(one, den), cell)
                _lds_put(weight, cell + 4)
                if w == 0:
                    _lds_put(inv, lds + L_FINAL + head * 32 + part * 8)
                    _lds_put(merge, lds + L_FINAL + head * 32 + part * 8 + 4)
                if col == 0:
                    _lds_put(norm, lds + L_FINAL + head * 32 + 16)
            fx.barrier()

            # V pass. This wave owns 16 dims, a lane four of them for its head.
            final = _lds_load_v4f32(lds + L_FINAL + col * 32)
            norm = _lds_load_f32(lds + L_FINAL + col * 32 + 16)
            mix = fx.make_rmem_tensor(4, fx.Float32)
            res = fx.make_rmem_tensor(4, fx.Float32)
            mix.fill(0)
            res.fill(0)
            down = fx.Float32(2.0**-100)

            masks = [_lds_load_v4i32(lds + L_SMALL + i * 16) for i in range(2)]
            any_small = fx.Int32(0)
            for i in range_constexpr(8):
                any_small = any_small | fx.Int32(masks[i // 4][i % 4])
            any_small = _uniform(any_small)
            small_acc = fx.make_rmem_tensor(4, fx.Float32)

            def small_tile(r, at, n, head_acc):
                """One tile of a token that has subnormal weights. `at` is a stream."""
                part, k = r // 4, log_width[r // 4]
                buf = L_V + (r & 1) * V_BUF
                staged = (at & ((fx.Int32(1) << k) - 1)) + (n << k)
                val = _lds_read_tr8(
                    lds
                    + buf
                    + staged * 4096
                    + grp * 1024
                    + (wave ^ grp) * 128
                    + col * 8
                )
                tile = part * SPLIT_BLOCKS + n * STREAMS + at
                weights = _lds_load_v4i32(lds + L_P + tile * 1024 + lane * 16)
                moved = [
                    _lds_load_v4f32(lds + L_SCALE + tile * 128 + grp * 32 + h * 16)
                    for h in range(2)
                ]
                hit = ((_lds_i32(lds + L_SMALL + at * 4) >> (part * 4 + n)) & 1) != 0
                by_key = [
                    hit.select(fx.Float32(moved[i // 4][i % 4]) * down, down)
                    for i in range(8)
                ]
                cell = L_RESCALE + ((part * STREAMS + at) * HEADS + col) * 16 + n * 4
                step = _lds_load_f32(lds + cell)
                return _mfma_16x16x32_bf16(
                    _fp8x8_by_key(val[0], val[1], by_key),
                    _v4i32_to_bf16x8(weights),
                    Vec.from_elements(
                        [fx.Float32(head_acc[i]) * step for i in range(4)], fx.Float32
                    ),
                )

            def run_round_small(r, total, head_acc):
                # The tree of run_round, one tile at a time.
                first_stream = fx.Int32(r % 4) << log_width[r // 4]
                for o_iv in range(fx.Int32(1) << log_width[r // 4]):
                    at = first_stream + fx.Int32(o_iv)
                    head_acc.fill(0)
                    for n_iv in range(steps[r // 4]):
                        new = small_tile(r, at, fx.Int32(n_iv), head_acc)
                        for i in range_constexpr(4):
                            head_acc[i] = fx.Float32(new[i])
                    cell = lds + L_STREAM + ((r // 4 * STREAMS + at) * HEADS + col) * 8
                    share, weight = _lds_load_f32(cell), _lds_load_f32(cell + 4)
                    for i in range_constexpr(4):
                        total[i] = _fma_f32(
                            fx.Float32(head_acc[i]) * share, weight, total[i]
                        )

            def run_round(r, ns):
                # Straight-line body for one step count: all LDS reads go first.
                part, per = r // 4, {1: 8, 2: 4}.get(ns, 2)
                reads = []
                for o in range_constexpr(per):
                    w = r % 4 * per + o
                    st = part * STREAMS + w
                    tiles = []
                    for n in range_constexpr(ns):
                        slot = L_V + (r & 1) * V_BUF + (o + per * n) * 4096
                        slot = lds + slot + grp * 1024 + (wave ^ grp) * 128 + col * 8
                        at = L_P + (part * SPLIT_BLOCKS + n * STREAMS + w) * 1024
                        tiles.append(
                            (_lds_load_v4i32(lds + at + lane * 16), _lds_read_tr8(slot))
                        )
                    rescale = _lds_load_v4f32(lds + L_RESCALE + (st * HEADS + col) * 16)
                    cell = lds + L_STREAM + (st * HEADS + col) * 8
                    reads.append(
                        (tiles, rescale, _lds_load_f32(cell), _lds_load_f32(cell + 4))
                    )
                accs = [Vec.filled(4, zero, fx.Float32) for _ in range(per)]
                for n in range_constexpr(ns):
                    for o in range_constexpr(per):
                        p, v = reads[o][0][n]
                        old = accs[o]
                        if const_expr(n > 0):
                            old = Vec.from_elements(
                                [fx.Float32(old[i]) * reads[o][1][n] for i in range(4)],
                                fx.Float32,
                            )
                        accs[o] = _mfma_16x16x32_bf16(
                            _fp8x8(v[0], v[1], down), _v4i32_to_bf16x8(p), old
                        )
                for o in range_constexpr(per):
                    _, _, inv, weight = reads[o]
                    for i in range_constexpr(4):
                        mix[i] = _fma_f32(fx.Float32(accs[o][i]) * inv, weight, mix[i])

            for r in range_constexpr(8):
                if round_live(r):
                    if const_expr(0 < r < 7):
                        put_values(r + 1)
                    if any_small != 0:
                        run_round_small(r, mix, small_acc)
                    else:
                        for ns in range_constexpr({0: 1, 1: 2}.get(r % 4, 3), 5):
                            if steps[r // 4] == ns:
                                run_round(r, ns)
                    fx.barrier()
                if const_expr(r % 4 == 3):
                    for i in range_constexpr(4):
                        res[i] = _fma_f32(
                            mix[i] * final[r // 4 * 2], final[r // 4 * 2 + 1], res[i]
                        )
                        mix[i] = zero
            vals = [res[i] * norm for i in range(4)]
            dim = half * 128 + wave * 16 + grp * 4
            _gstore_v2i32(
                Vec.from_elements(
                    [_pk_bf16_hw(vals[0], vals[1]), _pk_bf16_hw(vals[2], vals[3])],
                    fx.Int32,
                ),
                out + (tok64 * out_token + col * out_head + dim) * 2,
            )

    return _launcher(kernel)


# BF16 rows: one stream of 32 steps per split, keys and dims in natural order.
V_AHEAD = 6
B_SUM = L_ROWS + TOPK * 4
B_RESCALE = B_SUM + BLOCKS * 64
B_MAX = B_RESCALE + BLOCKS * 64
B_FINAL = B_MAX + BLOCKS * 64
B_COUNT = B_FINAL + HEADS * 32


def _exp_split(x):
    """Exponential of a nonpositive value as the released split merge computes it."""
    log2e, zero = fx.Float32(LOG2E), fx.Float32(0.0)
    low = x * log2e < fx.Float32(-126.0)
    y = _fma_f32(x, log2e, low.select(fx.Float32(64.0), zero))
    shift = low.select(fx.Int32(-64), fx.Int32(0))
    e = _f32("amdgcn.exp2", y)
    return fx.Float32(_call(T.f32, "llvm.ldexp.f32.i32", e, shift))


@functools.cache
def _bf16_launch():
    @fx.struct
    class Lds:
        raw: fx.Array[fx.Uint8, B_COUNT + (WAVES + 1) * 4, 16]

    @flyc.kernel(name="ml5_token_mqa_bf16", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        q: fx.Int64,
        kv: fx.Int64,
        topk: fx.Int64,
        requests: fx.Int64,
        table: fx.Int64,
        out: fx.Int64,
        zeros: fx.Int64,
        num_rows: fx.Int64,
        q_token: fx.Int32,
        q_head: fx.Int32,
        out_token: fx.Int32,
        out_head: fx.Int32,
        topk_stride: fx.Int32,
        table_stride: fx.Int32,
        table_width: fx.Int32,
        page_size: fx.Int32,
        page_stride: fx.Int32,
        tokens: fx.Int32,
        scale: fx.Float32,
    ):
        token, half = _launch_ids()
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Lds).peek().raw.ptr))
        if token < tokens:
            tid = fx.Int32(fx.thread_idx.x)
            wave = _uniform(tid >> 6)
            lane, col, grp = tid & 63, tid & 15, (tid >> 4) & 3
            tok64 = fx.Int64(token)
            neg_inf, zero = _as_f32(fx.Int32(NEG_INF)), fx.Float32(0.0)
            one = fx.Float32(1.0)
            count, row_addr = _remap(
                (q, q_token, q_head, topk, requests, table),
                (topk_stride, table_stride, table_width, page_size, page_stride),
                (tok64, tid, wave),
                lds + L_ROWS,
                lds + B_COUNT,
                lds + B_SUM,
                (kv, num_rows, zeros, 1024),
            )
            first = (count < 1024).select(count, fx.Int32(1024))
            rest = (count > 1024).select(count - 1024, fx.Int32(0))
            blocks = [(first + 31) >> 5, (rest + 31) >> 5]

            # K pass. A lane scores eight keys per block for its head.
            query = [
                _v4i32_to_bf16x8(
                    _lds_load_v4i32(_query_slot(lds + B_SUM, col, i * 4 + grp))
                )
                for i in range(8)
            ]
            words = [fx.make_rmem_tensor(32, fx.Int32) for _ in range(16)]

            def load_keys(u):
                to, block = words[u], u // 2 * WAVES + wave
                if block * BLOCK < count:
                    src = row_addr(block * BLOCK + u % 2 * 16 + col)
                    for i in range_constexpr(8):
                        word = _gload_v4i32(src + fx.Int64(i * 64 + grp * 16))
                        for e in range_constexpr(4):
                            to[i * 4 + e] = fx.Int32(word[e])

            for u in range_constexpr(K_AHEAD):
                load_keys(u)
            for j in range_constexpr(8):
                block = j * WAVES + wave
                if block * BLOCK < count:
                    dots = []
                    for h in range_constexpr(2):
                        k = words[2 * j + h]
                        acc = Vec.filled(4, zero, fx.Float32)
                        for i in range_constexpr(8):
                            key = Vec.from_elements(
                                [k[i * 4 + e] for e in range(4)], fx.Int32
                            )
                            acc = _mfma_16x16x32_bf16(
                                _v4i32_to_bf16x8(key), query[i], acc
                            )
                        for i in range_constexpr(4):
                            known = block * BLOCK + h * 16 + grp * 4 + i < count
                            logit = fx.Float32(acc[i]) * scale
                            dots.append(known.select(logit, neg_inf))
                        if const_expr(2 * j + h + K_AHEAD < 16):
                            load_keys(2 * j + h + K_AHEAD)
                    best = dots[0]
                    for i in range_constexpr(1, 8):
                        best = _maxnum_f32(best, dots[i])
                    best = _max(32, _max(16, best))
                    for h in range_constexpr(2):
                        _lds_store_v4f32(
                            Vec.from_elements(dots[4 * h : 4 * h + 4], fx.Float32),
                            lds + (L_V if h else L_P) + block * 1024 + lane * 16,
                        )
                    if grp == 0:
                        _lds_put(best, lds + B_MAX + block * 64 + col * 4)

            # V of half the dims. A round stages four blocks, a wave half a block.
            held = [fx.make_rmem_tensor(16, fx.Int32) for _ in range(16)]

            def round_block(r):
                return (r // 8) * SPLIT_BLOCKS + r % 8 * 4 + (wave >> 1)

            def load_values(r):
                words = held[r]
                if round_block(r) * BLOCK < count:
                    for i in range_constexpr(4):
                        key = (wave & 1) * 16 + i * 4 + (lane >> 4)
                        src = row_addr(round_block(r) * BLOCK + key)
                        off = 512 + half * 256 + (lane & 15) * 16
                        word = _gload_v4i32(src + fx.Int64(off))
                        for e in range_constexpr(4):
                            words[i * 4 + e] = fx.Int32(word[e])

            def put_values(r):
                words = held[r]
                if round_block(r) * BLOCK < count:
                    for i in range_constexpr(4):
                        key = (wave & 1) * 16 + i * 4 + (lane >> 4)
                        tile = ((lane & 15) >> 1) ^ (key & 7)
                        at = L_V + (r & 1) * V_BUF + (wave >> 1) * 8192
                        word = [words[i * 4 + e] for e in range(4)]
                        _lds_store_v4i32(
                            Vec.from_elements(word, fx.Int32),
                            lds + at + key * 256 + tile * 32 + (lane & 1) * 16,
                        )

            for r in range_constexpr(V_AHEAD):
                load_values(r)
            fx.barrier()
            _running_max(
                lds + B_MAX, lds + B_RESCALE, lane, wave, count, 1, "amdgcn.exp2"
            )
            fx.barrier()

            # P and its sum in the released order.
            for j in range_constexpr(8):
                block = j * WAVES + wave
                if block * BLOCK < count:
                    slot = block * 1024 + lane * 16
                    logit = [_lds_load_v4f32(lds + base + slot) for base in (L_P, L_V)]
                    m = _lds_load_f32(lds + B_MAX + block * 64 + col * 4)
                    safe = (m == neg_inf).select(zero, m)
                    pr = [
                        _f32("amdgcn.exp2", logit[i // 4][i % 4] - safe)
                        for i in range(8)
                    ]
                    s = ((pr[0] + pr[2]) + (pr[4] + pr[6])) + (
                        (pr[1] + pr[3]) + (pr[5] + pr[7])
                    )
                    s = _sum(32, s, s)
                    s = _sum(16, s, s)
                    _lds_store_v4i32(_pack8(pr), lds + L_P + slot)
                    if grp == 0:
                        row = (j // 4 * HEADS + col) * 32 + j % 4 * WAVES + wave
                        _lds_put(s, lds + B_SUM + row * 4)
            fx.barrier()
            put_values(0)
            put_values(1)

            # Split totals and merge weights. Lanes hold (head, split) pairs.
            part, head = lane & 1, wave * 2 + ((lane >> 1) & 1)
            nb = (part == 0).select(blocks[0], blocks[1])
            row = (part * HEADS + head) * 128
            tot = zero
            for i in range_constexpr(8):
                rescale = _lds_load_v4f32(lds + B_RESCALE + row + i * 16)
                sums = _lds_load_v4f32(lds + B_SUM + row + i * 16)
                for n in range_constexpr(4):
                    nxt = _fma_f32(tot, rescale[n], sums[n])
                    tot = (nb > i * 4 + n).select(nxt, tot)
            last = part * SPLIT_BLOCKS + (nb > 0).select(nb - 1, fx.Int32(0))
            m = _lds_load_f32(lds + B_MAX + last * 64 + head * 4)
            den = (tot > zero).select(tot, one)
            lse = (nb > 0).select(m, neg_inf) + _f32("log2", den)
            lse = lse * fx.Float32(LN2)
            top = _maxnum_f32(lse, _dpp(lse, QUAD_X1))
            live = top != neg_inf
            weight = _exp_split(lse - live.select(top, zero))
            norm = live.select(weight + _dpp(weight, QUAD_X1), one)
            cell = lds + B_FINAL + head * 32
            _lds_put(den, cell + part * 8)
            _lds_put(weight, cell + part * 8 + 4)
            _lds_put(norm, cell + 16 + part * 4)
            fx.barrier()

            # V pass. This wave owns 16 dims, a lane four of them for its head.
            final = _lds_load_v4f32(lds + B_FINAL + col * 32)
            norm = _lds_load_f32(lds + B_FINAL + col * 32 + 16)
            acc = fx.make_rmem_tensor(4, fx.Float32)
            mix = fx.make_rmem_tensor(4, fx.Float32)
            acc.fill(0)
            mix.fill(0)

            def run_round(r, ns):
                part, step = r // 8, r % 8 * 4
                reads = []
                for n in range_constexpr(ns):
                    slot = lds + L_V + (r & 1) * V_BUF + n * 8192
                    halves = []
                    for h in range_constexpr(2):
                        key = h * 16 + grp * 4 + (col >> 2)
                        tile = wave ^ (key & 7)
                        at = slot + key * 256 + tile * 32 + (col & 3) * 8
                        halves.append(_ds_read_tr16_v4bf16(at))
                    at = L_P + (part * SPLIT_BLOCKS + step + n) * 1024 + lane * 16
                    reads.append((_lds_load_v4i32(lds + at), halves))
                row = (part * HEADS + col) * 128 + step * 4
                rescale = _lds_load_v4f32(lds + B_RESCALE + row)
                old = [acc[i] for i in range(4)]
                for n in range_constexpr(ns):
                    p, (a, b) = reads[n]
                    val = Vec.from_elements([a[0], a[1], b[0], b[1]], fx.Int32)
                    old = [fx.Float32(old[i]) * rescale[n] for i in range(4)]
                    old = _mfma_16x16x32_bf16(
                        _v4i32_to_bf16x8(val),
                        _v4i32_to_bf16x8(p),
                        Vec.from_elements(old, fx.Float32),
                    )
                for i in range_constexpr(4):
                    acc[i] = fx.Float32(old[i])

            for r in range_constexpr(16):
                left = blocks[r // 8] - r % 8 * 4
                if left > 0:
                    if const_expr(r + V_AHEAD < 16):
                        load_values(r + V_AHEAD)
                    if const_expr(0 < r < 15):
                        put_values(r + 1)
                    for ns in range_constexpr(1, 5):
                        if (left == ns) if const_expr(ns < 4) else (left >= ns):
                            run_round(r, ns)
                    fx.barrier()
                if const_expr(r % 8 == 7):
                    for i in range_constexpr(4):
                        share = _ieee_div_f32(acc[i], final[r // 8 * 2])
                        share = share * final[r // 8 * 2 + 1]
                        mix[i] = share if const_expr(r == 7) else mix[i] + share
                        acc[i] = zero
            vals = [_ieee_div_f32(mix[i], norm) for i in range(4)]
            dim = half * 128 + wave * 16 + grp * 4
            _gstore_v2i32(
                Vec.from_elements(
                    [_pk_bf16_hw(vals[0], vals[1]), _pk_bf16_hw(vals[2], vals[3])],
                    fx.Int32,
                ),
                out + (tok64 * out_token + col * out_head + dim) * 2,
            )

    return _launcher(kernel)


def build(fp8: bool):
    return _fp8_launch() if fp8 else _bf16_launch()
