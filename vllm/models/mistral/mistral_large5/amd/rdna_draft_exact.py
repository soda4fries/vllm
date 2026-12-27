# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact fused replacements for the eager RDNA MTP draft (gfx1151).

The RDNA draft runs without Inductor, so every native RMSNorm is eight aten
launches (cast, pow, mean, add, rsqrt, mul, cast, mul) and the shared-expert
clamped ReLU^2 is seven. Inside the draft CUDA graphs each launch is a node
with a fixed dispatch cost. These kernels do the same arithmetic in one launch
and reproduce aten's results bit for bit:

* the mean follows aten's vectorized `reduce_kernel<512, 1>` order for a
  contiguous last-dim reduction (4 sequential per-lane accumulators per
  thread, lanes combined left to right, a halving shared-memory tree down to
  the wave, then the shuffle-down tree), with the block width aten picks
  from the row length and the number of rows;
* every elementwise step uses the same FP32 operation and BF16 rounding.

Default off: VLLM_ROCM_ML5_RDNA_DRAFT_EXACT=1.
"""

import torch
from triton.language.extra import libdevice

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_WARP = 32  # gfx11/gfx12 wave32: aten's at::cuda::warp_size()
_MAX_THREADS = 512  # reduce_kernel<512, 1>


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def aten_block_width(n: int, rows: int) -> int:
    """Block width of aten's mean over the contiguous last dim (vectorized)."""
    dim0 = n // 4
    dim0_pow2 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    dim1_pow2 = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    width = min(dim0_pow2, _WARP)
    height = min(dim1_pow2, _MAX_THREADS // width)
    width = min(dim0_pow2, _MAX_THREADS // height)
    vpt = -(-dim0 // width)
    if vpt >= height * 16 or vpt >= 256:
        raise NotImplementedError("aten splits this reduction across waves")
    return width


@triton.jit
def _tree(v, BW: tl.constexpr):
    # Shared-memory halving tree down to one wave, then the shuffle-down tree
    # (adjacent pairs) for the first lane.
    if BW >= 512:
        v = tl.sum(tl.reshape(v, (2, 256)), axis=0)
    if BW >= 256:
        v = tl.sum(tl.reshape(v, (2, 128)), axis=0)
    if BW >= 128:
        v = tl.sum(tl.reshape(v, (2, 64)), axis=0)
    if BW >= 64:
        v = tl.sum(tl.reshape(v, (2, 32)), axis=0)
    v = tl.sum(tl.reshape(v, (16, 2)), axis=1)
    v = tl.sum(tl.reshape(v, (8, 2)), axis=1)
    v = tl.sum(tl.reshape(v, (4, 2)), axis=1)
    v = tl.sum(tl.reshape(v, (2, 2)), axis=1)
    v = tl.sum(tl.reshape(v, (1, 2)), axis=1)
    return tl.sum(v, axis=0)


@triton.jit
def _mul(a, b):
    # A rounded FP32 product: the compiler must not contract it into an FMA
    # with the following add (aten rounds it in a separate kernel).
    return tl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _isnan(x):
    # Test the bits: the compiler may fold x != x.
    return (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _bf16(x):
    # aten keeps the sign and top payload bits of a NaN and sets the quiet bit.
    # Triton's cast would write 0x7FFF.
    nan = ((x.to(tl.int32, bitcast=True) >> 16) | 0x40).to(tl.int16)
    bits = x.to(tl.bfloat16).to(tl.int16, bitcast=True)
    return tl.where(_isnan(x), nan, bits).to(tl.bfloat16, bitcast=True)


@triton.jit
def _row_f32(x_ptr, r_ptr, offs, mask, HAS_RES: tl.constexpr):
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        x = x + tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    return x


@triton.jit
def _rms_exact_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    rout_ptr,
    eps,
    factor,
    N: tl.constexpr,
    BW: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr,
    W_F32: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_ptr += row * N
    r_ptr += row * N
    out_ptr += row * N
    rout_ptr += row * N
    NV: tl.constexpr = N // 4
    NIT: tl.constexpr = (NV + BW - 1) // BW
    t = tl.arange(0, BW)
    a0 = tl.zeros((BW,), tl.float32)
    a1 = tl.zeros((BW,), tl.float32)
    a2 = tl.zeros((BW,), tl.float32)
    a3 = tl.zeros((BW,), tl.float32)
    for j in tl.static_range(NIT):
        vec = j * BW + t
        m = vec < NV
        x0 = _row_f32(x_ptr, r_ptr, vec * 4 + 0, m, HAS_RES)
        x1 = _row_f32(x_ptr, r_ptr, vec * 4 + 1, m, HAS_RES)
        x2 = _row_f32(x_ptr, r_ptr, vec * 4 + 2, m, HAS_RES)
        x3 = _row_f32(x_ptr, r_ptr, vec * 4 + 3, m, HAS_RES)
        # A thread past the row end keeps its accumulator (adds +0 to a sum
        # of squares, which is the identity).
        a0 = tl.where(m, a0 + _mul(x0, x0), a0)
        a1 = tl.where(m, a1 + _mul(x1, x1), a1)
        a2 = tl.where(m, a2 + _mul(x2, x2), a2)
        a3 = tl.where(m, a3 + _mul(x3, x3), a3)
    v = ((a0 + a1) + a2) + a3
    s = _tree(v, BW)
    var = _mul(s, factor)
    # aten's FP32 rsqrt is correctly rounded on ROCm; FP64 then FP32 rounding
    # matches it for every normal input (checked exhaustively over [1, 4)).
    r = (1.0 / tl.sqrt((var + eps).to(tl.float64))).to(tl.float32)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = _row_f32(x_ptr, r_ptr, offs, m, HAS_RES)
    if HAS_RES:
        tl.store(rout_ptr + offs, _bf16(x), mask=m)
    y = x * r
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    if not W_F32:
        y = _bf16(y).to(tl.float32)
    out = _bf16(y * w.to(tl.float32))
    tl.store(out_ptr + offs, out, mask=m)


def supported(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and 0 < x.shape[0] <= 4
        and x.shape[1] in (768, 3072)
        and weight is not None
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.is_contiguous()
        and weight.shape == (x.shape[1],)
    )


def rms_norm_exact(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
):
    """== ir.ops.rms_norm / fused_add_rms_norm native, bit for bit."""
    m, n = x.shape
    out = torch.empty_like(x)
    rout = torch.empty_like(x) if residual is not None else out
    _rms_exact_kernel[(m,)](
        x,
        residual if residual is not None else x,
        weight,
        out,
        rout,
        eps,
        float(torch.tensor(1.0 / n, dtype=torch.float32, device="cpu")),
        N=n,
        BW=aten_block_width(n, m),
        BLOCK=triton.next_power_of_2(n),
        HAS_RES=residual is not None,
        W_F32=weight.dtype == torch.float32,
        num_warps=4,
    )
    if residual is None:
        return out
    return out, rout


@triton.jit
def _relu2_exact_kernel(x_ptr, y_ptr, n, inv, scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    t = scale * libdevice.tanh(x * inv)
    t = tl.where(_isnan(t), t, tl.maximum(t, 0.0))
    tl.store(y_ptr + offs, _bf16(t * t), mask=m)


def clamped_relu2_exact(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """== mlp.clamped_relu2(x, clamp_scale) (round_clamp=False), bit for bit.
    aten divides by a CPU scalar as a multiply by its FP32 reciprocal."""
    y = torch.empty_like(x)
    n = x.numel()
    one, clamp = torch.tensor([1.0, clamp_scale], dtype=torch.float32, device="cpu")
    inv = float(one / clamp)
    _relu2_exact_kernel[(triton.cdiv(n, 1024),)](
        x, y, n, inv, clamp_scale, BLOCK=1024, num_warps=4
    )
    return y


def _fits(x, weight, residual) -> bool:
    return supported(x, weight) and (
        residual is None
        or (
            residual.shape == x.shape
            and residual.dtype == x.dtype
            and residual.is_contiguous()
        )
    )


def _norm_forward(norm, native, x, residual=None):
    w = norm.weight.data
    if _fits(x, w, residual):
        return rms_norm_exact(x, w, norm.variance_epsilon, residual)
    return native(x, residual)


def _add_norm(x, residual, weight, eps):
    """Out-of-place fused_add_rms_norm: the caller keeps its residual."""
    from vllm import ir

    if _fits(x, weight, residual):
        return rms_norm_exact(x, weight, eps, residual)

    return ir.ops.fused_add_rms_norm(x, residual, weight, eps)


def install(draft: torch.nn.Module) -> None:
    """Route the eager RDNA draft's norms and shared-expert activation here."""
    from functools import partial

    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.amd.mlp import ClampedReLU2FeedForward

    norms = acts = 0
    for module in draft.modules():
        if (
            type(module) is RMSNorm
            and module.has_weight
            and module.variance_size_override is None
        ):
            module.forward = partial(_norm_forward, module, module.forward_native)
            module.exact_add = _add_norm
            norms += 1
        elif isinstance(module, ClampedReLU2FeedForward):
            module.draft_exact = True
            acts += 1
    logger.info_once("RDNA exact draft kernels: %d norms, %d activations", norms, acts)


def warmup(device: torch.device) -> None:
    """Prime the draft specializations without borrowing model or KV buffers."""
    for width in (768, 3072):
        x = torch.zeros((4, width), device=device, dtype=torch.bfloat16)
        for dtype in (torch.bfloat16, torch.float32):
            weight = torch.ones(width, device=device, dtype=dtype)
            for rows in range(1, 5):
                # The ATen reduction tree depends on both width and row count.
                rms_norm_exact(x[:rows], weight, 1e-5)
                rms_norm_exact(x[:rows], weight, 1e-5, x[:rows])
    # The activation length is a runtime argument, always divisible by 16.
    clamped_relu2_exact(x, 16.0)
    logger.info("Strix draft warm-up completed M1-4 and ReLU2")
