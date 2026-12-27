# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy MTP draft pick over the full vocabulary on gfx950: shortlist, then rescore.

The FP8 draft head reads 0.8 GB for every drafted token. A two-bit copy of its
strongest columns ranks all rows from 101 MB, and the FP8 rows themselves rescore
the best two of every 64. The copy is derived at load. A row that the shortlist
misses costs a draft and never changes the output.

A weight code c in 0..3 stands for the level 2c - 3. The input becomes BITS bit
planes q with x = low + step * q, so a row's score needs only the popcounts of
its two code planes against the input planes:

    sum (2c - 3) x = step * (2 sum c q - 3 sum q) + low * sum (2c - 3)

Launches: `_planes` (input), `_scan` (rank and rescore), `_finish` (argmax). At TP2
each rank scans its own rows, and the ranks gather the wave winners before `_finish`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from flydsl.expr import const_expr, range_constexpr, rocdl

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd.gfx950_certified_head_fly import (
    _buf,
    _dpp,
    _f32,
    _fbits,
    _first,
    _go,
    _i32,
    _load,
    _order_key,
    _readlane,
    _smem,
    _wave_max,
)

logger = init_logger(__name__)

V, K = 262144, 3072
WAVES = V // 64  # wave w ranks rows w, w + WAVES, ... Half of them per TP2 rank.
COLUMNS = 1536
BITS = 6
TOP = 2  # rows of each wave that the FP8 head rescores
REC = 8  # dwords per group of 32 kept columns: BITS planes, padding
# Best threshold of a uniform four-level quantizer of a Gaussian, over the mean
# absolute weight.
SPLIT = 1.24


@torch.no_grad()
def build_codes(weight: torch.Tensor, scale: torch.Tensor, columns: int = COLUMNS):
    """Kept columns, codes [WAVES, columns / 64, 64, 4] and row terms [WAVES, 64, 2].

    `weight` is FP8 [V, K] with one scale per row. A lane loads four dwords: the
    low and high code planes of two groups of 32 columns.
    """
    dev, step = weight.device, len(weight) // 64
    rows = lambda a: weight[a : a + step].float() * scale[a : a + step].float()
    energy = sum(rows(a).square().sum(0) for a in range(0, len(weight), step))
    dims = energy.topk(columns).indices.sort().values
    codes = torch.empty((step, columns // 64, 64, 4), dtype=torch.int32, device=dev)
    terms = torch.empty((step, 64, 2), dtype=torch.float32, device=dev)
    bit = torch.arange(32, device=dev)
    for lane in range(64):  # rows lane * step .. + step, one per wave
        w = rows(lane * step)[:, dims]
        big = w.abs() > SPLIT * w.abs().mean(1, keepdim=True)
        c = torch.where(w < 0, 1 - big.long(), 2 + big.long())
        level = (2 * c - 3).float()
        s = (w * level).sum(1) / level.square().sum(1).clamp(min=1)
        c = c.view(step, columns // 64, 2, 32)
        planes = torch.stack(((c & 1) << bit, (c >> 1) << bit), 3).sum(-1)
        codes[:, :, lane] = planes.flatten(2).to(torch.int32)
        terms[:, lane, 0], terms[:, lane, 1] = s, s * level.sum(1)
    return dims.to(torch.int32), codes, terms


@functools.cache
def _planes(COLS: int):
    """Bit planes of the kept inputs, then step, low and sum q. One lane per group."""
    G = COLS // 32

    @flyc.kernel(name=f"ml5_draft_planes_{COLS}", known_block_size=[64, 1, 1])
    def kernel(p_x: fx.Int64, p_dims: fx.Int64, p_rec: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        dr, xr = _buf(p_dims, COLS * 4), _buf(p_x, K * 2)
        rr = _buf(p_rec, (G + 1) * REC * 4)
        live = lane < fx.Int32(G)
        g = live.select(lane, fx.Int32(0))
        at = [
            _load(dr, g * fx.Int32(32) + fx.Int32(4 * i), 4, fx.Int32) for i in range(8)
        ]
        x = [
            _load(xr, fx.Int32(at[i // 4][i % 4]), 1, fx.BFloat16).to(fx.Float32)
            for i in range_constexpr(32)
        ]
        low, high = x[0], x[0]
        for v in x[1:]:
            low = _f32("llvm.minnum.f32", low, v)
            high = _f32("llvm.maxnum.f32", high, v)
        for ctrl in (0xB1, 0x4E, 0x141, 0x140):
            low = _f32(
                "llvm.minnum.f32", low, _dpp(_fbits(low), ctrl).bitcast(fx.Float32)
            )
            high = _f32(
                "llvm.maxnum.f32", high, _dpp(_fbits(high), ctrl).bitcast(fx.Float32)
            )
        ends = []
        for v, name in ((low, "llvm.minnum.f32"), (high, "llvm.maxnum.f32")):
            row = [
                _readlane(_fbits(v), fx.Int32(16 * i)).bitcast(fx.Float32)
                for i in range(4)
            ]
            ends.append(
                _f32(name, _f32(name, row[0], row[1]), _f32(name, row[2], row[3]))
            )
        low, high = ends
        top = fx.Float32(2.0**BITS - 1)
        step = (high - low) * fx.Float32(1.0 / (2.0**BITS - 1))
        inv = (step > fx.Float32(0.0)).select(
            _f32("llvm.amdgcn.rcp.f32", step), fx.Float32(0.0)
        )
        word, total = [fx.Int32(0)] * BITS, fx.Int32(0)
        for i in range_constexpr(32):
            q = _f32("llvm.rint.f32", (x[i] - low) * inv)
            q = _f32(
                "llvm.minnum.f32", _f32("llvm.maxnum.f32", q, fx.Float32(0.0)), top
            )
            n = q.to(fx.Int32)
            total = total + n
            for b in range_constexpr(BITS):
                word[b] = word[b] | (((n >> fx.Int32(b)) & fx.Int32(1)) << fx.Int32(i))
        for h in range_constexpr(2):
            part = [
                word[4 * h + j] if 4 * h + j < BITS else fx.Int32(0) for j in range(4)
            ]
            buffer_ops.buffer_store(
                fx.Vector.from_elements(part, fx.Int32),
                rr,
                g * fx.Int32(REC) + fx.Int32(4 * h),
                mask=live,
            )
        total = live.select(total, fx.Int32(0))
        for ctrl in (0xB1, 0x4E, 0x141, 0x140):
            total = total + _dpp(total, ctrl)
        row = [_readlane(total, fx.Int32(16 * i)) for i in range(4)]
        total = (row[0] + row[1]) + (row[2] + row[3])
        tail = [_fbits(step), _fbits(low), total, fx.Int32(0)]
        buffer_ops.buffer_store(
            fx.Vector.from_elements(tail, fx.Int32),
            rr,
            fx.Int32(G * REC),
            mask=lane == fx.Int32(0),
        )

    @flyc.jit
    def launch(p_x: fx.Int64, p_dims: fx.Int64, p_rec: fx.Int64, stream: fx.Stream):
        kernel(p_x, p_dims, p_rec).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _scan(COLS: int, WAVES: int = WAVES, FIRST: int = 0, SLOTS: int = 4):
    """Rank 64 rows per wave, one per lane, and rescore the best TOP of them.

    The head holds rows FIRST .. FIRST + 64 * WAVES of the vocabulary.
    """
    LOADS = COLS // 64
    assert LOADS % SLOTS == 0

    @flyc.kernel(name=f"ml5_draft_scan_{COLS}", known_block_size=[256, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_codes: fx.Int64,
        p_terms: fx.Int64,
        p_rec: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_best: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        block = fx.Int32(_first(fx.Int32(fx.block_idx.x))) * fx.Int32(4)
        wave = fx.Int32(_first(block + tid // fx.Int32(64)))
        size = LOADS * 64 * 16
        cr = _buf(p_codes + fx.Int64(wave) * size, size)
        rr = _buf(p_rec, (COLS // 32 + 1) * REC * 4)
        code = fx.make_rmem_tensor(4 * SLOTS, fx.Int32)
        acc = fx.make_rmem_tensor(2 * BITS, fx.Int32)

        def codes(i):
            # Past the end of the block the buffer returns 0.
            return _load(
                cr, lane * fx.Int32(4), 4, fx.Int32, soffset_bytes=i * fx.Int32(1024)
            )

        for u in range_constexpr(SLOTS):
            v = codes(fx.Int32(u))
            for t in range_constexpr(4):
                code[4 * u + t] = fx.Int32(v[t])
        for b in range_constexpr(2 * BITS):
            acc[b] = fx.Int32(0)
        for i in range(LOADS // SLOTS):
            first = fx.Int32(i) * fx.Int32(SLOTS)
            for u in range_constexpr(SLOTS):
                for h in range_constexpr(2):
                    group = (first + fx.Int32(u)) * fx.Int32(2) + fx.Int32(h)
                    at = group * fx.Int32(REC)
                    half = [_smem(rr, at + fx.Int32(4 * n), 4) for n in range(2)]
                    plane = [half[b // 4][b % 4] for b in range(BITS)]
                    for b in range_constexpr(BITS):
                        for t in range_constexpr(2):
                            both = code[4 * u + 2 * h + t] & fx.Int32(plane[b])
                            acc[2 * b + t] = acc[2 * b + t] + _i32(
                                "llvm.ctpop.i32", both
                            )
                v = codes(first + fx.Int32(u + SLOTS))
                for t in range_constexpr(4):
                    code[4 * u + t] = fx.Int32(v[t])
                rocdl.sched_barrier(0)
        total = fx.Int32(0)
        for b in range_constexpr(BITS):
            total = total + (
                (acc[2 * b] + (acc[2 * b + 1] << fx.Int32(1))) << fx.Int32(b)
            )
        tail = _smem(rr, fx.Int32(COLS // 32 * REC), 4)
        step, low = (
            fx.Int32(tail[0]).bitcast(fx.Float32),
            fx.Int32(tail[1]).bitcast(fx.Float32),
        )
        term = _load(
            _buf(p_terms + fx.Int64(wave) * 512, 512), lane * fx.Int32(2), 2, fx.Float32
        )
        dot = (total * fx.Int32(2) - fx.Int32(tail[2]) * fx.Int32(3)).to(fx.Float32)
        score = _f32(
            "llvm.fma.f32", dot * step, fx.Float32(term[0]), low * fx.Float32(term[1])
        )
        score = (score == score).select(score, fx.Float32(float("-inf")))
        key = _order_key(score)

        # The FP8 rows of the best lanes, against the unquantized input.
        xr = _buf(p_x, K * 2)
        xs = [
            _load(xr, lane * fx.Int32(8) + fx.Int32(512 * b + 4 * j), 4, fx.Int32)
            for b in range_constexpr(K // 1024)
            for j in range_constexpr(2)
        ]
        rows = []
        for _ in range_constexpr(TOP):
            _, won = _wave_max(key, lane)
            rows.append(wave + won * fx.Int32(WAVES))
            key = (lane == won).select(fx.Int32(-(1 << 31)), key)
        ws = [
            [
                _load(
                    _buf(p_w + fx.Int64(row) * K, K),
                    lane * fx.Int32(4) + fx.Int32(256 * b),
                    4,
                    fx.Int32,
                )
                for b in range_constexpr(K // 1024)
            ]
            for row in rows
        ]
        rocdl.sched_barrier(0)
        best, tag = fx.Float32(float("-inf")), rows[0]
        for r in range_constexpr(TOP):
            total = fx.Float32(0.0)
            for b in range_constexpr(K // 1024):
                for j in range_constexpr(8):
                    w = fx.Int32(ws[r][b][j // 2])
                    xv = fx.Int32(xs[2 * b + j // 4][j % 4])
                    for h in range_constexpr(2):
                        byte = (w >> fx.Int32(16 * (j % 2) + 8 * h)) & fx.Int32(255)
                        # E4M3 to FP32: rebias through a product, exact for denormals.
                        mag = ((byte & fx.Int32(127)) << fx.Int32(20)) + fx.Int32(
                            60 << 23
                        )
                        mag = mag.bitcast(fx.Float32) * fx.Float32(2.0**60)
                        small = (byte & fx.Int32(7)).to(fx.Float32) * fx.Float32(
                            2.0**-9
                        )
                        mag = ((byte & fx.Int32(120)) == fx.Int32(0)).select(small, mag)
                        neg = (byte & fx.Int32(128)) != fx.Int32(0)
                        wf = neg.select(-mag, mag)
                        xf = (
                            (xv << fx.Int32(16))
                            if const_expr(h == 0)
                            else (xv & fx.Int32(-65536))
                        )
                        total = _f32("llvm.fma.f32", wf, xf.bitcast(fx.Float32), total)
            for ctrl in (0xB1, 0x4E, 0x141, 0x140):
                total = total + _dpp(_fbits(total), ctrl).bitcast(fx.Float32)
            part = [
                _readlane(_fbits(total), fx.Int32(16 * i)).bitcast(fx.Float32)
                for i in range(4)
            ]
            total = (part[0] + part[1]) + (part[2] + part[3])
            total = total * _smem(_buf(p_s, WAVES * 256), rows[r], 1).bitcast(
                fx.Float32
            )
            total = (total == total).select(total, fx.Float32(float("-inf")))
            up = total > best
            best, tag = up.select(total, best), up.select(rows[r], tag)
        buffer_ops.buffer_store(
            fx.Vector.from_elements(
                [_order_key(best), tag + fx.Int32(FIRST)], fx.Int32
            ),
            _buf(p_best, WAVES * 8),
            wave * fx.Int32(2),
            mask=lane == fx.Int32(0),
        )

    @flyc.jit
    def launch(
        p_x: fx.Int64,
        p_codes: fx.Int64,
        p_terms: fx.Int64,
        p_rec: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_best: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(p_x, p_codes, p_terms, p_rec, p_w, p_s, p_best).launch(
            grid=(WAVES // 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
def _finish():
    """The row with the largest rescored value, as an int64 token ID."""

    @flyc.kernel(name="ml5_draft_finish", known_block_size=[64, 1, 1])
    def kernel(p_best: fx.Int64, p_out: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        br = _buf(p_best, WAVES * 8)
        key, tag = fx.Int32(-(1 << 31)), fx.Int32(0)
        for i in range(2, unroll=1):  # ty: ignore[no-matching-overload]
            at = lane * fx.Int32(4) + fx.Int32(i) * fx.Int32(4096)
            pairs = [_load(br, at + fx.Int32(256 * h), 4, fx.Int32) for h in range(16)]
            rocdl.sched_barrier(0)
            for v in pairs:
                for j in range_constexpr(2):
                    k, t = fx.Int32(v[2 * j]), fx.Int32(v[2 * j + 1])
                    up = k > key
                    key, tag = up.select(k, key), up.select(t, tag)
        _, row = _wave_max(key, tag)
        buffer_ops.buffer_store(
            fx.Vector.from_elements([row, fx.Int32(0)], fx.Int32),
            _buf(p_out, 8),
            fx.Int32(0),
            mask=lane == fx.Int32(0),
        )

    @flyc.jit
    def launch(p_best: fx.Int64, p_out: fx.Int64, stream: fx.Stream):
        kernel(p_best, p_out).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch.compile_hints = PRELOAD_HINTS
    return launch


def pick(x, dims, codes, terms, weight, scale, first=0):
    """Token ID [1] of the best row for one BF16 state [1, K]."""
    cols, waves = dims.numel(), len(codes)
    rec = x.new_empty((cols // 32 + 1) * REC, dtype=torch.int32)
    best = x.new_empty((waves, 2), dtype=torch.int32)
    out = x.new_empty(1, dtype=torch.int64)
    _go(_planes(cols), x, dims, rec)
    _go(_scan(cols, waves, first), x, codes, terms, rec, weight, scale, best)
    if waves < WAVES:
        best = tensor_model_parallel_all_gather(best.view(torch.float32), dim=0)
    _go(_finish(), best, out)
    return out


def attach(layer: torch.nn.Module) -> None:
    """Register the shortlist of an FP8 vocabulary head as buffers of `layer`.

    `refresh_quantized_lm_heads` copies buffers in place, so a weight reload
    updates the shortlist that captured graphs read.
    """
    weight, scale = layer.weight.t(), layer.weight_scale
    tp = getattr(layer, "tp_size", 1)
    if (
        tp > (2 if envs.VLLM_ROCM_ML5_TP2_ASSIST else 1)
        or weight.shape != (V // tp, K)
        or weight.dtype != torch.float8_e4m3fn
        or scale.numel() != V // tp
        or not weight.is_contiguous()
    ):
        return
    tensors = build_codes(weight, scale.view(-1, 1))
    for name, tensor in zip(("columns", "codes", "terms"), tensors, strict=True):
        layer.register_buffer(f"shortlist_{name}", tensor, persistent=False)
    logger.info_once(
        "gfx950 draft shortlist: %d of %d columns in two bits, %.1f MiB",
        COLUMNS,
        K,
        sum(t.nbytes for t in tensors) / 2**20,
    )


def greedy_ids(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """The best row for one state [1, K], or None without a shortlist for it."""
    codes = getattr(layer, "shortlist_codes", None)
    if codes is None or x.shape != (1, K) or x.dtype != torch.bfloat16:
        return None
    return pick(
        x.contiguous(),
        layer.shortlist_columns,
        codes,
        layer.shortlist_terms,
        layer.weight.t(),
        layer.weight_scale,
        layer.tp_rank * V // 2 if len(codes) < WAVES else 0,
    )
