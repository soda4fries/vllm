# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Triton MXFP8 W8A16 projection for packed Nano targets."""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def e4m3fn_to_f32(q_u8):
    """Bit-exact OCP E4M3FN uint8 -> FP32 (reused from `mxfp8/rdna.py`).

    Verified bit-exact across all 256 byte values (including -0.0 and NaN).
    Aligns E4M3FN mantissa and sign inside FP16, widens to FP32, and corrects
    the exponent bias (15 - 7 = 8 -> * 256.0), handling subnormals automatically.
    """
    b = q_u8.to(tl.uint16)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 127) == 127, float("nan"), f)


@triton.jit
def e8m0_to_f32(s_u8):
    """Exact E8M0 uint8 -> FP32 power-of-two scale (`0 -> 2^-127` subnormal)."""
    s = s_u8.to(tl.int32)
    bits = tl.where(s == 0, 0x00400000, s << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def expand_mxfp8_tile(q_u8, s_u8, CAST_BF16: tl.constexpr):
    """Dequantize MXFP8 tile `(q_u8, s_u8)` along contiguous 32-element K blocks."""
    f = e4m3fn_to_f32(q_u8)
    scale = e8m0_to_f32(s_u8)
    w = tl.reshape(f, (s_u8.numel, 32)) * tl.reshape(scale, (s_u8.numel, 1))
    w = tl.reshape(w, q_u8.shape)
    if CAST_BF16:
        return w.to(tl.bfloat16)
    else:
        return w


@triton.jit
def mxfp8_w8a16_gemv_kernel(
    X,
    W,
    S,
    Bias,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WIDTH: tl.constexpr,
    OUT_FP32: tl.constexpr,
    DEQUANT_BF16: tl.constexpr,
    STAGGER_K: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Small-M (`M = 1..8`) W8A16 MXFP8 GEMV with FP32 accumulation.

    One program computes one output row `n` across all `M` tokens (reusing the
    weight & scale stream `M` times in registers). Supports both BF16 output
    (GDP input / FFN / shared) and FP32 logits output (target `lm_head`).
    """
    pid = tl.program_id(0)
    if XCD_SWIZZLE > 1:
        # Balance 8 XCDs on CDNA4 (gfx950) across N
        per_xcd: tl.constexpr = N // XCD_SWIZZLE
        n = ((pid % XCD_SWIZZLE) * per_xcd + (pid // XCD_SWIZZLE)).to(tl.int64)
    else:
        n = pid.to(tl.int64)

    acc = ()
    for _ in tl.static_range(M):
        acc += (tl.zeros((BLOCK_K // WIDTH,), dtype=tl.float32),)

    STEPS: tl.constexpr = K // BLOCK_K
    for t in range(STEPS):
        if STAGGER_K:  # noqa: SIM108
            start = ((t + n) % STEPS) * BLOCK_K
        else:
            start = t * BLOCK_K
        k = start + tl.arange(0, BLOCK_K)
        ks = start // 32 + tl.arange(0, BLOCK_K // 32)
        w_q = tl.load(W + n * K + k)
        w_s = tl.load(S + n * (K // 32) + ks)
        weight = expand_mxfp8_tile(w_q, w_s, DEQUANT_BF16).to(tl.float32)

        next_acc = ()
        for i in tl.static_range(M):
            x = tl.load(X + i * K + k).to(tl.float32)
            prod = tl.reshape(x * weight, (BLOCK_K // WIDTH, WIDTH))
            next_acc += (acc[i] + tl.sum(prod, 1),)
        acc = next_acc

    for i in tl.static_range(M):
        y = tl.sum(acc[i], 0)
        if HAS_BIAS:
            y += tl.load(Bias + n).to(tl.float32)
        if OUT_FP32:
            tl.store(Out + i * N + n, y)
        else:
            tl.store(Out + i * N + n, y.to(tl.bfloat16))


@triton.jit
def mxfp8_w8a16_gdp_fused_gemv_kernel(
    X,
    W_qkv,
    S_qkv,
    W_db,
    Out_qkv,
    Out_db,
    M: tl.constexpr,
    N1: tl.constexpr,  # 18432 (TP1) or 9216 (TP2)
    N2: tl.constexpr,  # 96 (TP1) or 48 (TP2)
    K: tl.constexpr,  # 3072
    BLOCK_K: tl.constexpr,
    WIDTH: tl.constexpr,
    DEQUANT_BF16: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
):
    """Fused GDP GEMV with MXFP8 `wqkv_gate` + BF16 `w_decay_beta`.

    Preserves the single-launch fusion of MI355X's `flydsl_exact_bf16.try_gdp`
    while keeping `w_decay_beta` at exact BF16 precision (spec Section 1 & 7).
    Grid: `(N1 + N2,)` programs.
    """
    pid = tl.program_id(0)
    is_db = pid >= N1
    if is_db:
        n2 = (pid - N1).to(tl.int64)
        acc = ()
        for _ in tl.static_range(M):
            acc += (tl.zeros((BLOCK_K // WIDTH,), dtype=tl.float32),)
        for t in range(K // BLOCK_K):
            k = t * BLOCK_K + tl.arange(0, BLOCK_K)
            w_bf16 = tl.load(W_db + n2 * K + k).to(tl.float32)
            next_acc = ()
            for i in tl.static_range(M):
                x = tl.load(X + i * K + k).to(tl.float32)
                prod = tl.reshape(x * w_bf16, (BLOCK_K // WIDTH, WIDTH))
                next_acc += (acc[i] + tl.sum(prod, 1),)
            acc = next_acc
        for i in tl.static_range(M):
            y = tl.sum(acc[i], 0)
            tl.store(Out_db + i * N2 + n2, y.to(tl.bfloat16))
        return

    if XCD_SWIZZLE > 1:
        per_xcd: tl.constexpr = N1 // XCD_SWIZZLE
        n = ((pid % XCD_SWIZZLE) * per_xcd + (pid // XCD_SWIZZLE)).to(tl.int64)
    else:
        n = pid.to(tl.int64)

    acc = ()
    for _ in tl.static_range(M):
        acc += (tl.zeros((BLOCK_K // WIDTH,), dtype=tl.float32),)

    for t in range(K // BLOCK_K):
        k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        ks = (t * BLOCK_K) // 32 + tl.arange(0, BLOCK_K // 32)
        w_q = tl.load(W_qkv + n * K + k)
        w_s = tl.load(S_qkv + n * (K // 32) + ks)
        weight = expand_mxfp8_tile(w_q, w_s, DEQUANT_BF16).to(tl.float32)
        next_acc = ()
        for i in tl.static_range(M):
            x = tl.load(X + i * K + k).to(tl.float32)
            prod = tl.reshape(x * weight, (BLOCK_K // WIDTH, WIDTH))
            next_acc += (acc[i] + tl.sum(prod, 1),)
        acc = next_acc

    for i in tl.static_range(M):
        y = tl.sum(acc[i], 0)
        tl.store(Out_qkv + i * N1 + n, y.to(tl.bfloat16))


@triton.jit(do_not_specialize=["M"])
def mxfp8_w8a16_gemm_kernel(
    X,
    W,
    S,
    Bias,
    Out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    OUT_FP32: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SIM_FP32_DOT: tl.constexpr = False,
):
    """Tiled on-the-fly W8A16 MXFP8 GEMM for `M = 12, 16, 24, 32, 48, 64, 128`.

    Dequantizes `[BN, BK]` E4M3FN+E8M0 tiles directly in registers to BF16 and
    computes `tl.dot(x_bf16, tl.trans(w_bf16), acc)` on hardware matrix cores:
      - `gfx1151` / `gfx1201`: `v_wmma_f32_16x16x16_bf16`
      - `gfx950`:              `v_mfma_f32_16x16x32_bf16`
    Never materializes a full BF16 copy of `W` (crucial for 1.61 GB `lm_head` and
    113 MB GDP `wqkv_gate` at `M = 64, 128`).
    """
    pid_n_raw = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    NUM_N: tl.constexpr = (N + BN - 1) // BN
    if XCD_SWIZZLE > 1 and (NUM_N % XCD_SWIZZLE == 0):
        per_xcd: tl.constexpr = NUM_N // XCD_SWIZZLE
        pid_n = (pid_n_raw % XCD_SWIZZLE) * per_xcd + (pid_n_raw // XCD_SWIZZLE)
    else:
        pid_n = pid_n_raw

    rows = pid_m * BM + tl.arange(0, BM)
    cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < M
    col_mask = cols < N

    K_PER_SPLIT: tl.constexpr = K // SPLIT_K
    STEPS: tl.constexpr = K_PER_SPLIT // BK

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(STEPS):
        # Stagger starting K block across N tiles to reduce memory-channel aliasing
        step = (i + pid_n) % STEPS
        k_start = pid_k * K_PER_SPLIT + step * BK
        k_offs = k_start + tl.arange(0, BK)
        s_offs = k_start // 32 + tl.arange(0, BK // 32)

        x_tile = tl.load(
            X + rows[:, None].to(tl.int64) * K + k_offs[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        w_q = tl.load(
            W + cols[:, None] * K + k_offs[None, :],
            mask=col_mask[:, None],
            other=0,
        )
        w_s = tl.load(
            S + cols[:, None] * (K // 32) + s_offs[None, :],
            mask=col_mask[:, None],
            other=127,
        )
        w_bf16 = expand_mxfp8_tile(w_q, w_s, True)
        if SIM_FP32_DOT:
            acc = tl.dot(x_tile.to(tl.float32), tl.trans(w_bf16.to(tl.float32)), acc)
        else:
            acc = tl.dot(x_tile, tl.trans(w_bf16), acc)

    if SPLIT_K > 1:
        # Partial buffer is always FP32 with layout [SPLIT_K, M, N]
        out_base = Out + pid_k.to(tl.int64) * M * N
        tl.store(
            out_base + rows[:, None].to(tl.int64) * N + cols[None, :],
            acc,
            mask=row_mask[:, None] & col_mask[None, :],
        )
    else:
        if HAS_BIAS:
            b = tl.load(Bias + cols, mask=col_mask, other=0.0).to(tl.float32)
            acc += b[None, :]
        out_ptrs = Out + rows[:, None].to(tl.int64) * N + cols[None, :]
        if OUT_FP32:
            tl.store(out_ptrs, acc, mask=row_mask[:, None] & col_mask[None, :])
        else:
            tl.store(
                out_ptrs,
                acc.to(tl.bfloat16),
                mask=row_mask[:, None] & col_mask[None, :],
            )


@triton.jit(do_not_specialize=["M"])
def reduce_splitk_kernel(
    Partial,
    Bias,
    Out,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    OUT_FP32: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Reduce `[SPLIT_K, M, N]` FP32 partials into `[M, N]` BF16 or FP32."""
    total = M.to(tl.int64) * N
    idx = tl.program_id(0).to(tl.int64) * 256 + tl.arange(0, 256)
    mask = idx < total
    acc = tl.zeros((256,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(Partial + s * total + idx, mask=mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(Bias + (idx % N), mask=mask, other=0.0).to(tl.float32)
    if OUT_FP32:
        tl.store(Out + idx, acc, mask=mask)
    else:
        tl.store(Out + idx, acc.to(tl.bfloat16), mask=mask)


def select_mxfp8_w8a16_config(
    m: int,
    n: int,
    k: int,
    *,
    arch: str,
    out_fp32: bool = False,
) -> dict[str, int | bool | str]:
    """Select tile/launch configuration for `(m, n, k)` on `arch`."""
    xcd = 8 if (arch == "gfx950" and n % (8 * 64) == 0) else 1
    if m <= 4:
        block_k = 1024 if k % 1024 == 0 else 256
        if arch == "gfx950":
            warps, width = 4, 8
        elif arch == "gfx1201":
            warps, width = (4, 1) if n >= 1024 else (2, 8)
        else:  # gfx1151
            warps = 2 if (m <= 4 and block_k >= 1024) else 4
            width = 8 if k == 3072 else 16
        return {
            "kind": "gemv",
            "BLOCK_K": block_k,
            "WIDTH": width,
            "STAGGER_K": bool(k % 2048 == 0 and arch != "gfx950"),
            "XCD_SWIZZLE": 8 if (arch == "gfx950" and n % 8 == 0) else 1,
            "num_warps": warps,
            "num_stages": 2,
        }

    # Tiled WMMA/MFMA GEMM for M in {12, 16, 24, 32, 48, 64, 128}
    if arch == "gfx950":
        bm = 16 if m <= 16 else (32 if m <= 32 else 64)
        bn = 64 if (m <= 32 and n <= 18432) else 128
        bk = 64 if bm == 64 and bn == 128 else 128
        # Ensure K divisible by BK * split_k
        while k % bk != 0:
            bk //= 2
        split_k = (
            4
            if (m <= 16 and n <= 18432 and k % (bk * 4) == 0)
            else (2 if (m <= 32 and n <= 9216 and k % (bk * 2) == 0) else 1)
        )
        warps = 4 if (bm * bn <= 64 * 64) else 8
        stages = 2
    elif arch == "gfx1201":
        bm = 16 if m <= 16 else (32 if m <= 32 else 64)
        bn = 32 if m <= 16 else 64
        bk = 64
        split_k = 2 if (m <= 16 and n <= 9216 and k % (bk * 2) == 0) else 1
        warps = 4
        stages = 2
    else:  # gfx1151
        bm = 16 if m <= 16 else (32 if m <= 32 else 64)
        bn = 32 if m <= 32 else 64
        bk = 64
        split_k = 1
        warps = 4 if bn >= 64 else 2
        stages = 2

    return {
        "kind": "gemm",
        "BM": bm,
        "BN": bn,
        "BK": bk,
        "SPLIT_K": split_k,
        "XCD_SWIZZLE": xcd,
        "num_warps": warps,
        "num_stages": stages,
    }


def mxfp8_w8a16_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    arch: str | None = None,
    dequant_bf16_in_gemv: bool = False,
    sim_fp32_dot: bool = False,
) -> torch.Tensor:
    """Execute W8A16 MXFP8 linear projection (`out = x @ dequant(w_q, w_scale).T`).

    Use torch.float32 for FP32 target logits.
    """
    assert x.ndim == 2 and w_q.ndim == 2 and w_scale.ndim == 2
    m, k = x.shape
    n, kw = w_q.shape
    assert kw == k and w_scale.shape == (n, k // 32)
    if out_dtype is None:
        out_dtype = x.dtype
    assert out_dtype in (torch.bfloat16, torch.float32)
    out_fp32 = out_dtype == torch.float32

    assert arch in ("gfx1151", "gfx1201", "gfx950")
    arch_name = arch
    cfg = select_mxfp8_w8a16_config(m, n, k, arch=arch_name, out_fp32=out_fp32)
    w_u8 = w_q.view(torch.uint8).contiguous()
    s_u8 = w_scale.view(torch.uint8).contiguous()
    x_c = x.contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else x_c
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)

    if cfg["kind"] == "gemv":
        mxfp8_w8a16_gemv_kernel[(n,)](
            x_c,
            w_u8,
            s_u8,
            b_arg,
            out,
            M=m,
            N=n,
            K=k,
            BLOCK_K=int(cfg["BLOCK_K"]),
            WIDTH=int(cfg["WIDTH"]),
            OUT_FP32=out_fp32,
            DEQUANT_BF16=dequant_bf16_in_gemv,
            STAGGER_K=bool(cfg["STAGGER_K"]),
            XCD_SWIZZLE=int(cfg["XCD_SWIZZLE"]),
            HAS_BIAS=has_bias,
            num_warps=int(cfg["num_warps"]),
            num_stages=int(cfg["num_stages"]),
        )
        return out

    bm, bn, bk = int(cfg["BM"]), int(cfg["BN"]), int(cfg["BK"])
    split_k = int(cfg["SPLIT_K"])
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), split_k)
    if split_k > 1:
        partial = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
        mxfp8_w8a16_gemm_kernel[grid](
            x_c,
            w_u8,
            s_u8,
            b_arg,
            partial,
            m,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            SPLIT_K=split_k,
            OUT_FP32=True,
            XCD_SWIZZLE=int(cfg["XCD_SWIZZLE"]),
            HAS_BIAS=False,
            SIM_FP32_DOT=sim_fp32_dot,
            num_warps=int(cfg["num_warps"]),
            num_stages=int(cfg["num_stages"]),
        )
        reduce_splitk_kernel[(triton.cdiv(m * n, 256),)](
            partial,
            b_arg,
            out,
            m,
            N=n,
            SPLIT_K=split_k,
            OUT_FP32=out_fp32,
            HAS_BIAS=has_bias,
            num_warps=2,
        )
        return out

    mxfp8_w8a16_gemm_kernel[grid](
        x_c,
        w_u8,
        s_u8,
        b_arg,
        out,
        m,
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        SPLIT_K=1,
        OUT_FP32=out_fp32,
        XCD_SWIZZLE=int(cfg["XCD_SWIZZLE"]),
        HAS_BIAS=has_bias,
        SIM_FP32_DOT=sim_fp32_dot,
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg["num_stages"]),
    )
    return out


def mxfp8_w8a16_gdp_fused(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    s_qkv: torch.Tensor,
    w_decay_beta: torch.Tensor,
    *,
    arch: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GDP input pair `(wqkv_gate MXFP8, w_decay_beta BF16)`.

    Uses the single-launch mixed-precision fused GEMV for `M <= 4`, and dispatches
    to tiled W8A16 GEMM + plain BF16 linear for `M > 4`.
    """
    m, k = x.shape
    n1 = w_qkv.shape[0]
    n2 = w_decay_beta.shape[0]
    assert arch in ("gfx1151", "gfx1201", "gfx950")
    arch_name = arch
    if m <= 4:
        cfg = select_mxfp8_w8a16_config(m, n1, k, arch=arch_name, out_fp32=False)
        out1 = torch.empty((m, n1), dtype=torch.bfloat16, device=x.device)
        out2 = torch.empty((m, n2), dtype=torch.bfloat16, device=x.device)
        mxfp8_w8a16_gdp_fused_gemv_kernel[(n1 + n2,)](
            x.contiguous(),
            w_qkv.view(torch.uint8).contiguous(),
            s_qkv.view(torch.uint8).contiguous(),
            w_decay_beta.contiguous(),
            out1,
            out2,
            M=m,
            N1=n1,
            N2=n2,
            K=k,
            BLOCK_K=int(cfg["BLOCK_K"]),
            WIDTH=int(cfg["WIDTH"]),
            DEQUANT_BF16=False,
            XCD_SWIZZLE=int(cfg["XCD_SWIZZLE"]),
            num_warps=int(cfg["num_warps"]),
            num_stages=int(cfg["num_stages"]),
        )
        return out1, out2

    out1 = mxfp8_w8a16_linear(x, w_qkv, s_qkv, out_dtype=torch.bfloat16, arch=arch_name)
    out2 = torch.nn.functional.linear(x, w_decay_beta)
    return out1, out2
