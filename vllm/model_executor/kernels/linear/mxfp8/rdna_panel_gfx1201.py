# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode copies of gfx1201 TP2 projections in the order the WMMA lanes read them.

The released kernels move each 16-row weight tile through shared memory and sum
split K in a second launch. A copy is laid out as [tile, K / 128, load, lane, 16
bytes], so every load is one contiguous 512-byte read and each lane gets its own
operands. The split sum happens in the same launch. Tiles, K order and FP32 sums
are those of `rdna_wmma`, `rdna_bf16_wmma` and `rdna_mx4_exact`, so the output has
the same bits.

A copy holds MXFP8 bytes (bits=8), or E2M3 (bits=6) or E2M1 (bits=4) codes with the
sign on top. The owner weight serves every other batch width.
"""

import functools
import weakref
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna_flydsl import _NT_LOAD_AUX, _load_elem, _raw_load_v4i32, _store
from .rdna_wmma import _cvt_f32_fp8, _wmma_bf16

# (N, K) -> K splits of the released kernel. Each split walks its K / 128 steps
# from step `tile % steps`.
SPLITS = {
    (2048, 3072): 3,
    (2560, 3072): 2,
    (3072, 2048): 1,
    (768, 3072): 6,
    (3072, 768): 1,
    (9216, 3072): 1,
}
MAX_ROWS = 16


def _bytes_e4m3(rec, bits: int):
    """One lane's 16 weights of a 32-column block as four E4M3FN words."""
    if const_expr(bits == 8):
        return rec
    out = []
    if const_expr(bits == 4):
        # The value of an E2M1 code is that of the E4M3FN byte s00eem00, times 2^6.
        for w in rec:
            out.append(((w & 0x07070707) << 2) | ((w & 0x08080808) << 4))
            out.append(((w >> 2) & 0x1C1C1C1C) | (w & (0x80808080 - (1 << 32))))
        return out
    for g in range_constexpr(4):
        low = rec[g // 2] if g % 2 == 0 else rec[g // 2] >> 4
        sign = (rec[2] << g) & (0x80808080 - (1 << 32))
        out.append((low & 0x0F0F0F0F) | sign | ((rec[2] << (g + 1)) & 0x10101010))
    return out


def _pairs(words, scale, bits: int):
    """Sixteen exact BF16 weights, two per dword, in K order."""

    def pair(w0, i0, w1, i1):
        lo = (_cvt_f32_fp8(w0, i0) * scale).bitcast(fx.Int32)
        hi = (_cvt_f32_fp8(w1, i1) * scale).bitcast(fx.Int32)
        return fx.rocdl.perm_b32(hi, lo, 0x07060302)

    if const_expr(bits == 8):
        return [
            pair(words[t // 2], t % 2 * 2, words[t // 2], t % 2 * 2 + 1)
            for t in range_constexpr(8)
        ]
    return [
        pair(words[t // 4 * 2], t % 4, words[t // 4 * 2 + 1], t % 4)
        for t in range_constexpr(8)
    ]


@functools.cache
def _build(M: int, N: int, K: int, SPLIT_K: int, BITS: int):
    STEPS = K // SPLIT_K // 128
    LOADS = BITS // 2
    REC = LOADS  # dwords per lane and 32-column block
    assert 1 <= M <= MAX_ROWS and STEPS * SPLIT_K * 128 == K and N % 16 == 0
    HALVES = 1 if M <= 8 else 2

    @flyc.kernel
    def panel_wmma(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor):
        xp, wp, sp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, s, y)
        ]
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16
        tile = fx.block_idx.x
        part = wk * STEPS
        first = tile % STEPS
        x_row = (cc % M) * K * 2 + half * 16

        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.fill(0)

        def step(ii):
            si = ii + first
            return part + (si >= STEPS).select(si - STEPS, si)

        def load_w(st):
            off = (tile * (K // 128) + st) * (LOADS * 512) + lane * 16
            regs = [
                _raw_load_v4i32(wp, off, g * 512, _NT_LOAD_AUX)
                for g in range_constexpr(LOADS)
            ]
            words = [regs[g][i] for g in range_constexpr(LOADS) for i in range(4)]
            sb = _load_elem(sp, (tile * (K // 128) + st) * 16 + cc, fx.Int32)
            return [*words, sb]

        def multiply(st, words):
            xs = [
                _raw_load_v4i32(xp, x_row + st * 256, j * 32, 0)
                for j in range_constexpr(8)
            ]
            fx.rocdl.sched_barrier(0)
            for b in range_constexpr(4):
                sb = (words[4 * LOADS] >> (8 * b)) & 255
                scale = ((sb + (0 if BITS == 8 else 6)) << 23).bitcast(fx.Float32)
                rec = [words[b * REC + i] for i in range_constexpr(REC)]
                v = _pairs(_bytes_e4m3(rec, BITS), scale, BITS)
                for h in range_constexpr(2):
                    bv = fx.Vector.from_elements(v[4 * h : 4 * h + 4], fx.Int32)
                    acc.store(_wmma_bf16(xs[2 * b + h], bv, acc.load()))

        for ii in range(STEPS):
            st = step(ii)
            multiply(st, load_w(st))

        if const_expr(SPLIT_K > 1):
            shared = fx.SharedAllocator()
            spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            size = SPLIT_K * HALVES * 128
            smem = (
                shared.allocate(fx.Array[fx.Float32, size, 16])
                .peek()
                .view(fx.make_layout((size,), (1,)))
            )
            slot = half * 128 + cc * 8
            if half < HALVES:
                for j in range_constexpr(min(M, 8)):
                    smem[wk * HALVES * 128 + slot + j] = acc[j]
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        for j in range_constexpr(min(M, 8)):
            row = half * 8 + j
            if (wk == 0) & (row < M):
                v = acc[j]
                if const_expr(SPLIT_K > 1):
                    for k in range_constexpr(1, SPLIT_K):
                        v = v + smem[k * HALVES * 128 + slot + j]
                _store(yp, row * N + tile * 16 + cc, v.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, s: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        panel_wmma(x, w, s, y).launch(
            grid=(N // 16,), block=(SPLIT_K * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def pack(
    codes: torch.Tensor, scales: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 codes [N, K] and E8M0 scales [N, K / 32] -> int32 panels."""
    n, k = codes.shape
    tiles, steps = n // 16, k // 128
    # tile, column, step, block of 32, k16, half, k8 -> lane = half * 16 + column.
    c = codes.view(tiles, 16, steps, 4, 2, 2, 8).permute(0, 2, 5, 1, 3, 4, 6)
    if bits == 8:
        words = c.contiguous().view(torch.int32)  # 2 dwords per k8
        lanes = words.reshape(tiles, steps, 32, 16)
    else:
        c = c.long()
        i = torch.arange(8, device=c.device)
        words = ((c & 15) << (4 * i)).sum(-1)
        if bits == 6:
            # Group g = 2 * k16 + odd, byte i // 2: sign at 7 - g, exponent at 3 - g.
            at = 8 * (i // 2) - (2 * torch.arange(2, device=c.device)[:, None] + i % 2)
            high = ((c >> 5) << (at + 7)) | (((c >> 4) & 1) << (at + 3))
            words = torch.cat((words, high.sum((-1, -2))[..., None]), -1)
        words = torch.where(words >= 1 << 31, words - (1 << 32), words).int()
        lanes = words.reshape(tiles, steps, 32, 2 * bits)
    panels = lanes.view(tiles, steps, 32, bits // 2, 4).transpose(2, 3)
    s = scales.reshape(tiles, 16, steps, 4).transpose(1, 2).contiguous()
    return panels.contiguous().view(-1), s.view(torch.int32).view(-1)


@dataclass
class Panel:
    codes: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, int]
    bits: int

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, k = self.shape
        y = x.new_empty((*x.shape[:-1], n))
        _build(x.numel() // k, n, k, SPLITS[self.shape], self.bits)(
            x.contiguous().view(-1).view(torch.int32),
            self.codes,
            self.scales,
            y.view(-1),
            torch.cuda.current_stream(),
        )
        return y


_PANELS: dict[int, tuple[weakref.ref, Panel]] = {}


def register(
    weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, bits: int
) -> Panel:
    """Attach a decode copy to its owner `weight`. `codes` is one uint8 per value."""
    shape = (codes.shape[0], codes.shape[1])
    if shape not in SPLITS:
        raise ValueError(f"No gfx1201 panel layout for {shape}")
    if bits == 8:
        # Outside this range the released decoder takes its slow path. The scale
        # of a block of zeros does not matter.
        blocks = (codes & 127).view(*scales.shape, 32)
        plain = (blocks != 127).all() & ((scales >= 10) | (blocks == 0).all(-1)).all()
        if not (plain & (scales <= 246).all()):
            raise ValueError("MXFP8 values outside the exact panel decoder")
    panel = Panel(*pack(codes, scales, bits), shape, bits)
    ptr = weight.data_ptr()

    def drop(ref: weakref.ref) -> None:
        if ptr in _PANELS and _PANELS[ptr][0] is ref:
            del _PANELS[ptr]

    _PANELS[ptr] = weakref.ref(weight, drop), panel
    return panel


def lookup(weight: torch.Tensor, m: int) -> Panel | None:
    if not _PANELS or (entry := _PANELS.get(weight.data_ptr())) is None:
        return None
    owner, panel = entry[0](), entry[1]
    if owner is None or owner.shape != weight.shape or owner.dtype != weight.dtype:
        return None
    return panel if 0 < m <= MAX_ROWS else None
