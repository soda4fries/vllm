# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MXFP8 W8A16 projections for gfx950 (GDP input pair, FP32 head).

Weights stay packed: ``W`` is ``[N, K]`` uint8 E4M3FN bytes and ``S`` is
``[N, K/32]`` uint8 E8M0 exponents (``0 -> 2^-127``, ``s -> 2^(s-127)``,
255 rejected at load). Activations are BF16 and are never quantized. There is
no expanded-weight fallback: a shape or dtype outside the contract raises.

``lane`` kernel (M <= 4 by default): E4M3 words become exact BF16 pairs with
their scale (v_cvt_scalef32_pk_bf16_fp8) and are chained with
v_dot2_f32_bf16 into one FP32 accumulator per (row, lane) in K order, then
summed across lanes. Its launch configuration is fixed per shape, never per
M, so a token's row has the same bits at every M (AR vs MTP verify).

``block`` kernel (M >= 12): exact BF16 dequant of [BN, 32*G] tiles and MFMA
accumulation in K order, no split-K. Both kernels are deterministic and
graph-capturable; neither reproduces a CPU summation order bit for bit.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

MX_BLOCK = 32
GFX950_XCDS = 8

# Shapes this kernel family is qualified for (per rank). Anything else raises.
GDP_SHAPES = {(18432, 96, 3072), (9216, 48, 3072)}
HEAD_SHAPES = {(262144, 3072), (131072, 3072)}

# Default verification-width switch from the lane order to the block order.
# Chosen from the CPU cost model; re-check on silicon (bench --sweep-order).
BLOCK_ORDER_MIN_M = 12


# ---------------------------------------------------------------------------
# Shared decode helpers
# ---------------------------------------------------------------------------


@triton.jit
def _e4m3_to_f32(q):
    """Exact OCP E4M3FN byte -> FP32 (finite codes; 0x7F/0xFF rejected at load)."""
    b = q.to(tl.uint16)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    return bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0


@triton.jit
def _e8m0_to_f32(s):
    """Exact E8M0 byte -> FP32 power of two (0 -> 2^-127 subnormal)."""
    si = s.to(tl.int32)
    bits = tl.where(si == 0, 0x00400000, si << 23)
    return bits.to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# lane order: VALU W8A16, one warp per output row (+ BF16 decay/beta rows)
# ---------------------------------------------------------------------------


@triton.jit
def _decode(q, HW_CVT: tl.constexpr):
    if HW_CVT:  # v_cvt_pk_f32_fp8 on gfx950 (OCP E4M3FN), exact
        return q.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return _e4m3_to_f32(q)


@triton.jit
def _dot2c(a, b, c):
    """Return c + a.lo*b.lo + a.hi*b.hi on packed BF16 pairs (v_dot2_f32_bf16)."""
    return tl.inline_asm_elementwise(
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        "=v,v,v,v",
        [a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fp8x4_to_bf16x2x2(q4, sc):
    """4 E4M3 bytes * scale -> two packed BF16 pairs (exact for BF16-normal
    results), v_cvt_scalef32_pk_bf16_fp8 on bytes 0-1 and 2-3."""
    return tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp8 $0, $2, $3\n"
        "v_cvt_scalef32_pk_bf16_fp8 $1, $2, $3 op_sel:[1,0,0]",
        "=&v,=&v,v,v",
        [q4, sc],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _split4(t):
    """[A, B, 4] -> four [A, B] slices in index order 0, 1, 2, 3."""
    a, b = tl.split(tl.reshape(t, (t.shape[0], t.shape[1], 2, 2)))
    t0, t2 = tl.split(a)
    t1, t3 = tl.split(b)
    return t0, t1, t2, t3


@triton.jit
def _lane_rows_hw(
    X,
    W,
    S,
    Out,
    row0,
    out_stride,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    JL: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
):
    # A row is split over JL lanes, each owning 16 consecutive K per step:
    # 4 words of E4M3 (or 8 of BF16 pairs). MXFP8 words become exact BF16
    # pairs with their E8M0 scale (v_cvt_scalef32_pk_bf16_fp8) and are chained
    # into one FP32 accumulator per (row, lane) with v_dot2_f32_bf16 in K
    # order. x is loaded once per lane and reused for every row it holds.
    rows = (row0 + tl.arange(0, R)).to(tl.int64)
    j = tl.arange(0, JL)
    X32 = X.to(tl.pointer_type(tl.int32), bitcast=True)
    W32 = W.to(tl.pointer_type(tl.int32), bitcast=True)
    wi = tl.arange(0, 4)
    pi = tl.arange(0, 8)
    acc = ()
    for _ in tl.static_range(M):
        acc += (tl.zeros((R, JL), dtype=tl.float32),)
    for t in range(K // (16 * JL)):
        kp = t * 8 * JL + j[None, :, None] * 8 + pi[None, None, :]  # BF16 pairs
        if BF16_WEIGHT:
            wp = tl.load(W32 + rows[:, None, None] * (K // 2) + kp)
            lo, hi = tl.split(tl.reshape(wp, (R, JL, 4, 2)))
        else:
            kw = t * 4 * JL + j[None, :, None] * 4 + wi[None, None, :]
            q4 = tl.load(W32 + rows[:, None, None] * (K // 4) + kw)
            blk = (t * 16 * JL + j * 16) // 32
            sp = S + rows[:, None, None] * (K // 32) + blk[None, :, None]
            sc = _e8m0_to_f32(tl.load(sp + 0 * wi[None, None, :]))
            lo, hi = _fp8x4_to_bf16x2x2(q4, sc)
        lo0, lo1, lo2, lo3 = _split4(lo)
        hi0, hi1, hi2, hi3 = _split4(hi)
        nxt = ()
        for i in tl.static_range(M):
            xp = tl.load(X32 + i * (K // 2) + kp)
            xlo, xhi = tl.split(tl.reshape(xp, (1, JL, 4, 2)))
            xl0, xl1, xl2, xl3 = _split4(xlo)
            xh0, xh1, xh2, xh3 = _split4(xhi)
            a = _dot2c(lo0, xl0, acc[i])
            a = _dot2c(hi0, xh0, a)
            a = _dot2c(lo1, xl1, a)
            a = _dot2c(hi1, xh1, a)
            a = _dot2c(lo2, xl2, a)
            a = _dot2c(hi2, xh2, a)
            a = _dot2c(lo3, xl3, a)
            a = _dot2c(hi3, xh3, a)
            nxt += (a,)
        acc = nxt
    for i in tl.static_range(M):
        y = tl.sum(acc[i], axis=1)
        if OUT_FP32:
            tl.store(Out + i * out_stride + rows, y)
        else:
            y = y.to(tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(Out + i * out_stride + rows, y)


@triton.jit
def _lane_rows_ref(
    X,
    W,
    S,
    Out,
    row0,
    out_stride,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
):
    """Portable FP32 version of the same blocking (Triton interpreter tests)."""
    rows = (row0 + tl.arange(0, R)).to(tl.int64)
    j = tl.arange(0, 64)
    e = tl.arange(0, 16)
    acc = ()
    for _ in tl.static_range(M):
        acc += (tl.zeros((R, 64), dtype=tl.float32),)
    for t in tl.static_range(K // 1024):
        k = t * 1024 + j[:, None] * 16 + e[None, :]
        ptr = W + rows[:, None, None] * K + k[None, :, :]
        if BF16_WEIGHT:
            w = tl.load(ptr).to(tl.float32)
        else:
            sp = S + rows[:, None, None] * (K // 32) + t * 32 + j[None, :, None] // 2
            w = _e4m3_to_f32(tl.load(ptr)) * _e8m0_to_f32(tl.load(sp))
        nxt = ()
        for i in tl.static_range(M):
            x = tl.load(X + i * K + k[None, :, :]).to(tl.float32)
            nxt += (acc[i] + tl.sum(w * x, axis=2),)
        acc = nxt
    for i in tl.static_range(M):
        y = tl.sum(acc[i], axis=1)
        if OUT_FP32:
            tl.store(Out + i * out_stride + rows, y)
        else:
            y = y.to(tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(Out + i * out_stride + rows, y)


@triton.jit
def _lane_rows(
    X,
    W,
    S,
    Out,
    row0,
    out_stride,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    JL: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
    HW: tl.constexpr,
):
    if HW:
        _lane_rows_hw(
            X, W, S, Out, row0, out_stride, M, K, R, JL, OUT_FP32, BF16_WEIGHT
        )
    else:
        _lane_rows_ref(X, W, S, Out, row0, out_stride, M, K, R, OUT_FP32, BF16_WEIGHT)


@triton.jit
def mx8_lane_kernel(
    X,
    W,
    S,
    Out,
    W2,
    Out2,
    M: tl.constexpr,
    N: tl.constexpr,
    N2: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    OUT_FP32: tl.constexpr,
    XCD: tl.constexpr,
    JL: tl.constexpr = 16,
    HW_CVT: tl.constexpr = True,
):
    """Programs [0, N/R) run MXFP8 rows; [N/R, N/R + N2/R) run BF16 rows of W2."""
    pid = tl.program_id(0)
    NB: tl.constexpr = N // R
    if pid < NB:
        if XCD > 1:
            pid = (pid % XCD) * (NB // XCD) + pid // XCD
        _lane_rows(X, W, S, Out, pid * R, N, M, K, R, JL, OUT_FP32, False, HW_CVT)
    else:
        _lane_rows(X, W2, S, Out2, (pid - NB) * R, N2, M, K, R, JL, False, True, HW_CVT)


# ---------------------------------------------------------------------------
# block order: MFMA W8A16 on exactly dequantized BF16 tiles, fixed K order
# ---------------------------------------------------------------------------


@triton.jit
def _block_tile(
    X,
    W,
    S,
    Out,
    M,
    pid_m,
    col0,
    out_stride,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
    F32_DOT: tl.constexpr,
    HW_CVT: tl.constexpr,
    ASM_CVT: tl.constexpr = False,
):
    rows = pid_m * BM + tl.arange(0, BM)
    cols = (col0 + tl.arange(0, BN)).to(tl.int64)
    rmask = rows < M
    BK: tl.constexpr = 32 * G
    g = tl.arange(0, G)
    e = tl.arange(0, 32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for step in range(K // BK):
        k0 = step * BK
        x = tl.load(
            X + rows[:, None].to(tl.int64) * K + k0 + tl.arange(0, BK)[None, :],
            mask=rmask[:, None],
            other=0.0,
        )
        if BF16_WEIGHT:
            w = tl.load(W + cols[:, None] * K + k0 + tl.arange(0, BK)[None, :])
        elif ASM_CVT:
            # 4 E4M3 bytes per int32 word -> two BF16 pairs scaled in one op each
            w8 = tl.arange(0, 8)
            kw = (k0 // 4) + g[:, None] * 8 + w8[None, :]
            q4 = tl.load(
                W.to(tl.pointer_type(tl.int32), bitcast=True)
                + cols[:, None, None] * (K // 4)
                + kw[None, :, :]
            )
            sc = _e8m0_to_f32(
                tl.load(
                    S + cols[:, None, None] * (K // 32) + step * G + g[None, :, None]
                )
            )
            lo, hi = _fp8x4_to_bf16x2x2(q4, tl.broadcast_to(sc, (BN, G, 8)))
            pr = tl.reshape(tl.join(lo, hi), (BN, BK // 2))  # int32 BF16 pairs
            e0 = (pr & 0xFFFF).to(tl.int16)
            e1 = (pr >> 16).to(tl.int16)
            w = tl.reshape(tl.join(e0, e1), (BN, BK)).to(tl.bfloat16, bitcast=True)
        else:
            kk = k0 + g[:, None] * 32 + e[None, :]
            q = tl.load(W + cols[:, None, None] * K + kk[None, :, :])
            sc = _e8m0_to_f32(tl.load(S + cols[:, None] * (K // 32) + step * G + g))
            w = tl.reshape(_decode(q, HW_CVT) * sc[:, :, None], (BN, BK))
            w = w.to(tl.bfloat16)  # exact: e4m3 * 2^k fits BF16
        if F32_DOT:  # Triton interpreter only: its BF16 dot is broken
            acc = tl.dot(x.to(tl.float32), tl.trans(w.to(tl.float32)), acc)
        else:
            acc = tl.dot(x, tl.trans(w), acc)
    ptrs = Out + rows[:, None].to(tl.int64) * out_stride + cols[None, :]
    if OUT_FP32:
        tl.store(ptrs, acc, mask=rmask[:, None])
    else:
        y = acc.to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(ptrs, y, mask=rmask[:, None])


@triton.jit(do_not_specialize=["M"])
def mx8_block_kernel(
    X,
    W,
    S,
    Out,
    W2,
    Out2,
    M,
    N: tl.constexpr,
    N2: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BN2: tl.constexpr,
    G: tl.constexpr,
    OUT_FP32: tl.constexpr,
    XCD: tl.constexpr,
    F32_DOT: tl.constexpr = False,
    HW_CVT: tl.constexpr = True,
    ASM_CVT: tl.constexpr = False,
):
    """N tiles [0, N/BN) are MXFP8; the next N2/BN2 tiles are BF16 rows of W2.
    Fixed K order, no split-K: deterministic, independent of the grid."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    NB: tl.constexpr = N // BN
    if pid_n < NB:
        if XCD > 1:
            pid_n = (pid_n % XCD) * (NB // XCD) + pid_n // XCD
        _block_tile(
            X,
            W,
            S,
            Out,
            M,
            pid_m,
            pid_n * BN,
            N,
            K,
            BM,
            BN,
            G,
            OUT_FP32,
            False,
            F32_DOT,
            HW_CVT,
            ASM_CVT,
        )
    else:
        _block_tile(
            X,
            W2,
            S,
            Out2,
            M,
            pid_m,
            (pid_n - NB) * BN2,
            N2,
            K,
            BM,
            BN2,
            G,
            False,
            True,
            F32_DOT,
            HW_CVT,
        )


# ---------------------------------------------------------------------------
# Launch configuration (never changes output bits)
# ---------------------------------------------------------------------------


def lane_config(m: int, n: int) -> dict:
    # Per shape, never per M: a row's bits must not depend on M (AR vs verify).
    if n >= 131072:
        return {"R": 8, "JL": 64, "num_warps": 1, "XCD": 1}
    return {"R": 4, "JL": 64, "num_warps": 1, "XCD": 1}


def flydsl_lane_config(n: int) -> dict:
    # Per shape, never per M (row invariance between AR and MTP verify).
    if n == 18432:
        return {"YT": 4, "NW": 2, "D": 2}
    if n == 9216:
        return {"YT": 4, "NW": 1, "D": 2}
    return {"YT": 8, "NW": 2, "D": 1}


def gdp_lds_config(m: int, n: int) -> dict:
    """GDP M >= 12: FlyDSL LDS-staged MFMA kernel (cold-graph sweep, MI355X)."""

    def c(ta, tn, mw, nw, d):
        return {"impl": "lds", "TA": ta, "TN": tn, "MW": mw, "NW": nw, "D": d}

    if n >= 18432:
        if m <= 16:
            return c(16, 96, 1, 2, 3)
        if m <= 32:
            return c(32, 96, 2, 2, 3)
        if m <= 64:
            return c(64, 96, 2, 2, 3)
        return c(128, 96, 2, 2, 3)
    if m <= 32:
        return c(32, 48, 2, 1, 3)
    if m <= 64:
        return c(32, 96, 2, 2, 4)
    return c(64, 96, 2, 2, 3)


def block_config(m: int, n: int) -> dict:
    """Cold-graph sweep on MI355X; every entry passed the 20-rerun check."""

    def c(bm, bn, g, w, st, asm=False):
        return {
            "BM": bm,
            "BN": bn,
            "G": g,
            "num_warps": w,
            "num_stages": st,
            "ASM": asm,
        }

    if n >= 131072:  # target head
        if m <= 16:
            return c(16, 128, 4, 4, 3)
        if m <= 32:
            return c(32, 128, 4, 4, 2)
        if m <= 64:
            return c(64, 128, 4, 4, 2)
        return c(128, 128, 4, 4, 2, True)
    if m <= 16:
        return c(16, 64, 8, 4, 2)
    if m <= 24:
        return c(32, 32, 8, 4, 2)
    if m <= 32:
        return c(32, 128, 8, 8, 2)
    if m <= 64:
        return c(64, 128, 4, 4, 3)
    return c(128, 128, 4, 4, 2, True)


_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_LANE_OPTS = {"HW_CVT": not _INTERPRET}
_BLOCK_OPTS = {
    "HW_CVT": not _INTERPRET,
    "F32_DOT": _INTERPRET,
    "matrix_instr_nonkdim": 16,
    "kpack": 1,
}


def _xcd(nblocks: int) -> int:
    return GFX950_XCDS if nblocks % GFX950_XCDS == 0 else 1


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _check_packed(w: torch.Tensor, s: torch.Tensor, n: int, k: int) -> None:
    if w.dtype not in (torch.uint8, torch.float8_e4m3fn) or tuple(w.shape) != (n, k):
        raise ValueError(f"packed MXFP8 weight must be [{n},{k}] e4m3fn/uint8")
    if s.dtype != torch.uint8 or tuple(s.shape) != (n, k // MX_BLOCK):
        raise ValueError(f"E8M0 scale must be uint8 [{n},{k // MX_BLOCK}]")
    if not (w.is_contiguous() and s.is_contiguous()):
        raise ValueError("packed MXFP8 weight and scale must be contiguous")


def validate_packed(w: torch.Tensor, s: torch.Tensor) -> None:
    """Load-time check (not on the hot path): no NaN codes, no E8M0 255."""
    wu = w.view(torch.uint8)
    if bool(((wu & 0x7F) == 0x7F).any()):
        raise ValueError("E4M3FN NaN code in packed weight")
    if bool((s == 255).any()):
        raise ValueError("reserved E8M0 byte 255 in scales")


def _select_order(m: int, order: str | None) -> str:
    if order is None:
        return "block" if m >= BLOCK_ORDER_MIN_M else "lane"
    if order not in ("lane", "block"):
        raise ValueError(order)
    return order


def _launch(x, w, s, out, w2, out2, n2, out_fp32, order, config):
    m, k = x.shape
    n = w.shape[0]
    if order == "lane" and not _INTERPRET and m <= 4:
        from vllm.model_executor.kernels.linear.mxfp8.gfx950_w8a16_flydsl import (
            mx8_wvsplitk,
        )

        cfg = {**flydsl_lane_config(n), **(config or {})}
        mx8_wvsplitk(
            x,
            w,
            s,
            out,
            w2 if n2 else None,
            out2 if n2 else None,
            ytile=cfg["YT"],
            n_waves=cfg["NW"],
            depth=cfg.get("D", 1),
        )
        return
    if order == "lane":
        if m > 16:
            raise ValueError("lane order is compiled for M <= 16")
        cfg = {**lane_config(m, n), **(config or {})}
        if cfg["JL"] != 64:  # JL=32 gave wrong, run-to-run varying output
            raise ValueError("lane kernel is validated for JL=64 only")
        if n % cfg["R"] or n2 % cfg["R"]:
            raise ValueError(f"N={n}/{n2} not a multiple of R")
        nb = n // cfg["R"]
        mx8_lane_kernel[(nb + n2 // cfg["R"],)](
            x,
            w,
            s,
            out,
            w2,
            out2,
            M=m,
            N=n,
            N2=n2,
            K=k,
            R=cfg["R"],
            JL=cfg["JL"],
            OUT_FP32=out_fp32,
            XCD=cfg.get("XCD", _xcd(nb)),
            num_warps=cfg["num_warps"],
            **_LANE_OPTS,
        )
        return
    if config is None and not _INTERPRET:
        if n < 131072:
            config = gdp_lds_config(m, n)
        elif m > 64:  # head at M=128
            config = {
                "impl": "lds",
                "TA": 128,
                "TN": 128,
                "MW": 4,
                "NW": 2,
                "D": 2,
                "KC": 64,
            }
    if (config or {}).get("impl") == "lds" and not _INTERPRET:
        from vllm.model_executor.kernels.linear.mxfp8.gfx950_w8a16_flydsl import (
            mx8_lds_gemm,
        )

        cfg = config
        mx8_lds_gemm(
            x,
            w,
            s,
            out,
            w2 if n2 else None,
            out2 if n2 else None,
            ta=cfg["TA"],
            tn=cfg["TN"],
            mw=cfg["MW"],
            nw=cfg["NW"],
            depth=cfg.get("D", 1),
            kc=cfg.get("KC", 128),
        )
        return
    if (config or {}).get("impl") == "mfma" and not _INTERPRET:
        from vllm.model_executor.kernels.linear.mxfp8.gfx950_w8a16_flydsl import (
            mx8_mfma,
        )

        cfg = config
        mx8_mfma(
            x,
            w,
            s,
            out,
            w2 if n2 else None,
            out2 if n2 else None,
            mf=cfg["MF"],
            nf=cfg["NF"],
            n_waves=cfg["NW"],
            depth=cfg.get("D", 2),
        )
        return
    cfg = {**block_config(m, n), **(config or {})}
    if n % cfg["BN"] or n2 % 16:
        raise ValueError(f"N={n}/{n2} not a multiple of the tile")
    nb = n // cfg["BN"]
    bn2 = 16
    mx8_block_kernel[(nb + n2 // bn2, triton.cdiv(m, cfg["BM"]))](
        x,
        w,
        s,
        out,
        w2,
        out2,
        m,
        N=n,
        N2=n2,
        K=k,
        BM=cfg["BM"],
        BN=cfg["BN"],
        BN2=bn2,
        ASM_CVT=bool(cfg.get("ASM", False)) and not _INTERPRET,
        G=cfg["G"],
        OUT_FP32=out_fp32,
        XCD=cfg.get("XCD", _xcd(nb)),
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        **_BLOCK_OPTS,
    )


def mx8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    *,
    out_fp32: bool,
    order: str | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """``config`` overrides launch parameters only (tiles, warps, stages)."""
    m, k = x.shape
    n = w.shape[0]
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or k != 3072:
        raise ValueError("x must be contiguous BF16 [M, 3072]")
    _check_packed(w, s, n, k)
    out = torch.empty(
        (m, n), dtype=torch.float32 if out_fp32 else torch.bfloat16, device=x.device
    )
    _launch(
        x,
        w.view(torch.uint8),
        s,
        out,
        x,
        out,
        0,
        out_fp32,
        _select_order(m, order),
        config,
    )
    return out


def mx8_lm_head(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, *, order: str | None = None
) -> torch.Tensor:
    """Target head: packed MXFP8 weight, BF16 input, FP32 logits for every row."""
    if (w.shape[0], w.shape[1]) not in HEAD_SHAPES:
        raise ValueError(f"unqualified head shape {tuple(w.shape)}")
    return mx8_linear(x, w, s, out_fp32=True, order=order)


def mx8_gdp_input(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    decay: torch.Tensor,
    *,
    order: str | None = None,
    config: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GDP input pair in one launch: MXFP8 ``wqkv_gate`` and BF16
    ``w_decay_beta``, both BF16 outputs."""
    m, k = x.shape
    n, n2 = w.shape[0], decay.shape[0]
    if (n, n2, k) not in GDP_SHAPES:
        raise ValueError(f"unqualified GDP shape {(n, n2, k)}")
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M, 3072]")
    if decay.dtype != torch.bfloat16 or not decay.is_contiguous():
        raise ValueError("decay/beta weight must be contiguous BF16")
    _check_packed(w, s, n, k)
    out1 = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((m, n2), dtype=torch.bfloat16, device=x.device)
    _launch(
        x,
        w.view(torch.uint8),
        s,
        out1,
        decay,
        out2,
        n2,
        False,
        _select_order(m, order),
        config,
    )
    return out1, out2
