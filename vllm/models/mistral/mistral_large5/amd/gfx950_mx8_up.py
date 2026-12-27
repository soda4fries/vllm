# SPDX-License-Identifier: Apache-2.0
"""TP1 shared expert W1 with the intermediate BF16 rounding and MXFP8 epilogue."""

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _activation_table(L):
    # All BF16 bit patterns. Preserve the original tanh implementation and
    # both BF16 rounding points. The shared expert does not round before squaring.
    bits = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    y = tl.maximum(16.0 * libdevice.tanh(x / 16.0), 0.0)
    tl.store(L + bits, (y * y).to(tl.bfloat16).to(tl.float32))


@functools.cache
def table(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm the MXFP8 up projection before capture")
    lut = torch.empty(65536, device=device, dtype=torch.float32)
    _activation_table[(256,)](lut, num_warps=1)
    return lut


@triton.jit
def _ml5_mx8_up(
    X,
    W,
    XS,
    WS,
    L,
    Q,
    S,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid % (M // BM)) * BM + tl.arange(0, BM)
    group = pid // (M // BM)
    col = group * 32 + tl.arange(0, 32)
    k = tl.arange(0, BK)
    sk = tl.arange(0, BK // 32)
    acc = tl.full((BM, 32), 0.0, tl.float32)
    for z in range(0, K // BK):
        x = tl.load(X + row[:, None] * K + z * BK + k[None, :])
        # W is AITER (16,16) preshuffled. Read a contiguous panel per
        # 16 columns, then transpose its innermost 16x16 blocks.
        wp = (group * 2 + tl.arange(0, 2)) * (K * 16) + z * (BK * 16)
        raw = tl.load(W + wp[:, None] + tl.arange(0, BK * 16)[None, :])
        w = tl.reshape(
            tl.permute(tl.reshape(raw, (2, BK // 16, 16, 16)), (0, 2, 1, 3)), (32, BK)
        )
        ks = z * (BK // 32) + sk
        a = tl.load(XS + row[:, None] * (K // 32) + ks[None, :])
        b = tl.load(WS + col[:, None] * (K // 32) + ks[None, :])
        acc = tl.dot_scaled(x, a, "e4m3", w.T, b, "e4m3", acc=acc)
    bits = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    y = tl.load(L + bits)
    amax = tl.maximum(tl.max(y, 1), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (y * tl.exp2(127.0 - sb)[:, None]).to(tl.float8e4nv)
    tl.store(Q + row[:, None] * N + col[None, :], q)
    tl.store(S + row * (N // 32) + group, sb.to(tl.uint8))


def run(backend, x, w, xs, ws):
    m, k = x.shape
    n = w.size(0)
    assert m in (32, 64, 128) and (n, k) == (4096, 3072)
    assert xs.shape == (m, 96) and ws.shape == (n, 96)
    assert x.dtype == w.dtype == torch.float8_e4m3fn
    assert all(v.is_contiguous() and v.element_size() == 1 for v in (x, w, xs, ws))
    q = x.new_empty((m, n))
    s = xs.new_empty((m, n // 32), dtype=torch.uint8)
    args = (x, w, xs.view(torch.uint8), ws.view(torch.uint8), table(x.device), q, s)
    if backend == "flydsl":
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from .gfx950_mx8_up_fly import build

        _run_compiled(
            build(),
            *(fx.Int64(v.data_ptr()) for v in args),
            fx.Int32(m),
            fx.Stream(torch.cuda.current_stream(x.device)),
        )
    elif backend == "triton":
        bm = 16 if m == 32 else 32
        _ml5_mx8_up[(m // bm * (n // 32),)](
            *args,
            m,
            k,
            n,
            bm,
            256,
            num_warps=bm // 8,
            matrix_instr_nonkdim=16,
            num_stages=2,
        )
    else:
        raise ValueError(backend)
    return q, s
