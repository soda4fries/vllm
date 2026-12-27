# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Certified greedy target projection for Nano TP2, gfx1201 decode M1-4.

Each rank keeps all local maxima including ties. The existing gather/argmax
therefore keeps the same global winner. No capacity, compaction or extra
collective: mark whole 16-row WMMA tiles and rescore in their original order.
The tile number determines the first of 24 cyclic BK=128 steps.

Adapted from the Strix certificate on exp/acceptance-gate. For exact row w
and proxy p, Cauchy-Schwarz gives a radius factor

    ||w-p|| + gamma * (||w|| + ||p||).

Multiply by an upper bound on ||x|| to cover quantization and FP32 error on
both reductions. Use two roundings per column plus headroom (also covers
truncation instead of nearest at one accumulation per column). The seed
score is exact in the deployed arithmetic. Only *strictly* lower upper bounds
can be discarded. Restrict nonzero inputs and weights to [2^-48, 2^32] in
magnitude, well inside the FP32 product and norm range.
"""

from contextvars import ContextVar
from typing import NamedTuple

import torch

from vllm.triton_utils import tl, triton

N = 131072
K = 3072


class GreedyRows(NamedTuple):
    """The runner reads nothing but the argmax of each row of this sample call."""

    # Grammar bits of this rank's half, [rows, N / 32] int32. None allows all.
    allowed: torch.Tensor | None


_GREEDY: ContextVar[GreedyRows | None] = ContextVar(
    "gfx1201_certified_greedy", default=None
)


# Triton twin of the signed INT5 proxy.
@triton.jit
def _proxy_gemv(
    x_ptr, codes_ptr, plane_ptr, scales_ptr, out_ptr, V: tl.constexpr,
    M: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rmask = rows < V
    cols = tl.arange(0, 128)
    rows64 = rows.to(tl.int64)
    # Elementwise accumulators; one cross-lane reduction at the end.
    acc0 = tl.zeros([BN, 128], tl.float32)
    acc1 = tl.zeros([BN, 128], tl.float32)
    acc2 = tl.zeros([BN, 128], tl.float32)
    acc3 = tl.zeros([BN, 128], tl.float32)
    for c in range(K // 256):
        b = tl.load(
            codes_ptr + rows64[:, None] * (K // 2) + c * 128 + cols[None, :],
            mask=rmask[:, None],
            other=136,
        ).to(tl.int32)
        sc = tl.load(
            scales_ptr + rows64[:, None] * (K // 32) + c * 8 + cols[None, :] // 16,
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        word = tl.load(
            plane_ptr + rows64[:, None] * (K // 32) + c * 8 + cols[None, :] // 16,
            mask=rmask[:, None],
            other=0,
        )
        hi = word >> (2 * (cols[None, :] % 16))
        w_lo = ((b & 15) + ((hi & 1) << 4) - 16).to(tl.float32) * sc
        w_hi = ((b >> 4) + ((hi & 2) << 3) - 16).to(tl.float32) * sc
        xo = c * 256 + 2 * cols
        x = tl.load(x_ptr + xo).to(tl.float32)
        xh = tl.load(x_ptr + xo + 1).to(tl.float32)
        acc0 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 1:
            x = tl.load(x_ptr + K + xo).to(tl.float32)
            xh = tl.load(x_ptr + K + xo + 1).to(tl.float32)
            acc1 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 2:
            x = tl.load(x_ptr + 2 * K + xo).to(tl.float32)
            xh = tl.load(x_ptr + 2 * K + xo + 1).to(tl.float32)
            acc2 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 3:
            x = tl.load(x_ptr + 3 * K + xo).to(tl.float32)
            xh = tl.load(x_ptr + 3 * K + xo + 1).to(tl.float32)
            acc3 += w_lo * x[None, :] + w_hi * xh[None, :]
    tl.store(out_ptr + rows, tl.sum(acc0, axis=1), mask=rmask)
    if M > 1:
        tl.store(out_ptr + V + rows, tl.sum(acc1, axis=1), mask=rmask)
    if M > 2:
        tl.store(out_ptr + 2 * V + rows, tl.sum(acc2, axis=1), mask=rmask)
    if M > 3:
        tl.store(out_ptr + 3 * V + rows, tl.sum(acc3, axis=1), mask=rmask)


@triton.jit
def _rescore(
    x,
    w,
    s,
    ids,
    out,
    M: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    MX8: tl.constexpr,
    SEED: tl.constexpr,
):
    pid = tl.program_id(0)
    key = tl.load(ids + pid)
    if SEED:
        tile = key // 16
        live = key >= 0
    else:
        tile = pid
        live = key != 0
    if live:
        i = tl.arange(0, 16)
        j = tile * 16 + tl.arange(0, 16)
        acc = tl.full((16, 16), 0, tl.float32)
        for step in range(24):
            cols = (step + tile % 24) % 24 * 128 + tl.arange(0, 128)
            a = tl.load(x + (i[:, None] % M) * D + cols[None, :])
            b = tl.load(w + j[:, None] * D + cols[None, :])
            if MX8:
                sb = tl.load(s + j[:, None] * (D // 32) + cols[None, :] // 32)
                # Align E4M3 bits as F16 (value / 256), including subnormals.
                # The rdna_exact scale check excludes NaNs and sb > 245.
                raw = b.to(tl.uint16)
                bits = ((raw & 127) << 7) | ((raw & 128) << 8)
                val = bits.to(tl.uint16).to(tl.float16, bitcast=True)
                sc = ((sb.to(tl.int32) + 8) << 23).to(tl.float32, bitcast=True)
                bf = (val.to(tl.float32) * sc).to(tl.bfloat16)
            else:
                bf = b
            acc = tl.dot(a, tl.trans(bf), acc)
        if SEED:
            mask = (i[:, None] == pid) & (j[None, :] == key)
            tl.store(out + i[:, None] * 0 + j[None, :] * 0 + pid, acc, mask)
        else:
            tl.store(out + i[:, None] * V + j[None, :], acc, i[:, None] < M)


@triton.jit
def _norm(x, xn):
    m = tl.program_id(0)
    ss = tl.full([1024], 0, tl.float32)
    bad = tl.full([1024], 0, tl.int1)
    for c in tl.static_range(3):
        b = tl.load(x + m * 3072 + c * 1024 + tl.arange(0, 1024))
        # Check raw BF16 bits so denormal flushing cannot hide a tiny input.
        bits = b.to(tl.int16, bitcast=True).to(tl.int32) & 32767
        bad = bad | ((bits != 0) & (bits < 10112)) | (bits > 20352)
        f = b.to(tl.float32)
        ss += f * f
    # 2^-9 dominates the sum/sqrt and subsequent radius multiply errors.
    norm = tl.sqrt(tl.sum(ss)) * (1.0 + 2.0**-9)
    tl.store(xn + m, tl.where(tl.max(bad.to(tl.int32)) != 0, -1.0, norm))


@triton.jit
def _select(a, radius, xn, seed, tiles, M: tl.constexpr, V: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * 1024 + tl.arange(0, 1024)
    rad = tl.load(radius + rows)
    keep = tl.full([1024], 0, tl.int1)
    for m in tl.static_range(M):
        norm = tl.load(xn + m)
        thr = tl.load(seed + m)
        hi = tl.load(a + m * V + rows) + norm * rad
        hi += tl.abs(hi) * 2.0**-22 + 1e-30
        keep = tl.where(
            (norm < 0) | (thr != thr), rows >= 0, keep | (hi >= thr) | (hi != hi)
        )
    mask = tl.max(tl.reshape(keep.to(tl.int32), (64, 16)), 1)
    tl.store(tiles + pid * 64 + tl.arange(0, 64), mask)


@triton.jit
def _mask_rows(Logits, Allowed, stride, words, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(Allowed + row * words + col // 32)
    x = Logits + row * stride + col
    tl.store(x, tl.where((word >> (col % 32)) & 1, tl.load(x), float("-inf")))


def mask_rows(logits: torch.Tensor, allowed: torch.Tensor | None) -> None:
    """Set the tokens a grammar forbids to -inf, in place."""
    if allowed is None:
        return
    rows, vocab = logits.shape
    _mask_rows[(rows, vocab // 2048)](
        logits, allowed, logits.stride(0), allowed.shape[1], 2048
    )


def build_proxy(w: torch.Tensor, scales=None, chunk_rows=512, out=None):
    """Build or refresh the rank-local proxy, including the MX8 rounding."""
    v, k = w.shape
    if out is None:
        out = (
            torch.empty((v, k // 2), device=w.device, dtype=torch.uint8),
            torch.empty((v, k // 32), device=w.device, dtype=torch.int32),
            torch.empty((v, k // 32), device=w.device, dtype=torch.bfloat16),
            torch.empty(v, device=w.device, dtype=torch.float32),
        )
    codes, plane, step, radius = out
    shifts = torch.arange(8, device=w.device, dtype=torch.uint8)
    if scales is not None:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
        )
    eps = (2 * k + 32) * 2.0**-24
    gamma = eps / (1 - eps)
    valid = torch.ones((), dtype=torch.bool, device=w.device)
    for start in range(0, v, chunk_rows):
        r = slice(start, start + chunk_rows)
        b = w[r] if scales is None else dequant_mxfp8_to_bf16(w[r], scales[r])
        bits = b.view(torch.int16) & 32767
        valid &= ((bits == 0) | ((bits >= 10112) & (bits <= 20352))).all()
        groups = b.float().view(-1, k // 32, 32)
        step[r] = torch.maximum(groups.amax(-1) / 15, -groups.amin(-1) / 16).bfloat16()
        sf = step[r].float().unsqueeze(-1)
        q = (groups / torch.where(sf > 0, sf, 1)).round().clamp(-16, 15)
        p = (q * sf).reshape(-1, k).double()
        u = (q + 16).to(torch.uint8)
        high = (u.reshape(-1, k // 8, 8) >> 4) << shifts
        plane[r] = high.sum(-1, dtype=torch.uint8).view(torch.int32)
        nib = u.reshape(-1, k // 2, 2) & 15
        codes[r] = nib[..., 0] | (nib[..., 1] << 4)
        d = b.double()
        norm = torch.linalg.vector_norm
        factor = norm(d - p, dim=-1) + gamma * (norm(d, dim=-1) + norm(p, dim=-1))
        # Exceeds FP64 norm and FP32 conversion roundoff.
        radius[r] = (factor * (1 + 2.0**-22)).float()
    if not valid.item():
        raise ValueError("Unsupported weight magnitude for certified head")
    return out


class CertifiedHead:
    """All scratch is per-call. No data-dependent launches or host readback."""

    def __init__(self, weight, scales=None, backend="flydsl"):
        mx8 = scales is not None
        if (
            weight.shape != (N, K)
            or not weight.is_contiguous()
            or weight.dtype != (torch.float8_e4m3fn if mx8 else torch.bfloat16)
            or backend not in ("flydsl", "triton")
        ):
            raise ValueError("Invalid gfx1201 head")
        if mx8 and (
            scales.dtype != torch.uint8
            or scales.shape != (N, K // 32)
            or scales.device != weight.device
            or not scales.is_contiguous()
        ):
            raise ValueError("Invalid gfx1201 MX8 scales")
        self.backend = backend
        self.w = weight
        self.mx8 = mx8
        self.s = scales if mx8 else weight.new_empty(1, dtype=torch.uint8)
        self.proxy = build_proxy(weight, scales)

    def approximate(self, x):
        m = x.shape[0]
        codes, plane, step, _ = self.proxy
        a = x.new_empty((m, N), dtype=torch.float32)
        if self.backend == "flydsl":
            from .gfx1201_certified_fly import build_int5_proxy_gemv

            build_int5_proxy_gemv(m, N, K)(
                x.view(-1).view(torch.int32),
                codes.view(-1).view(torch.int32),
                plane.view(-1),
                step.view(-1).view(torch.int16),
                a.view(-1),
                torch.cuda.current_stream(),
            )
        else:
            _proxy_gemv[(N // 8,)](
                x, codes, plane, step, a, N, m, K, 8, num_warps=8, num_stages=1
            )
        return a

    def rescore(self, x, ids, seed):
        m = x.shape[0]
        y = (
            x.new_empty(m, dtype=torch.float32)
            if seed
            else x.new_full((m, N), -float("inf"), dtype=torch.float32)
        )
        if self.backend == "flydsl":
            from .gfx1201_certified_fly import build_rescore

            build_rescore(m, N, K, self.mx8, seed)(
                x.view(-1).view(torch.int32),
                self.w.view(-1).view(torch.int32),
                self.s.view(-1),
                ids,
                y.view(-1),
                torch.cuda.current_stream(),
            )
        else:
            w = self.w.view(torch.uint8) if self.mx8 else self.w
            _rescore[(m if seed else N // 16,)](
                x,
                w,
                self.s,
                ids,
                y,
                m,
                N,
                K,
                self.mx8,
                seed,
                num_warps=1,
                num_stages=1,
            )
        return y

    def __call__(self, x, allowed=None):
        m = x.shape[0]
        assert 1 <= m <= 4 and x.shape == (m, K) and x.dtype == torch.bfloat16
        x = x.contiguous()
        a = self.approximate(x)
        mask_rows(a, allowed)
        ids = a.argmax(-1).int()
        seed = self.rescore(x, ids, True)
        norm = x.new_empty(m, dtype=torch.float32)
        tiles = x.new_empty(N // 16, dtype=torch.int32)
        _norm[(m,)](x, norm, num_warps=4, num_stages=1)
        _select[(N // 1024,)](
            a, self.proxy[3], norm, seed, tiles, m, N, num_warps=4, num_stages=1
        )
        return self.rescore(x, tiles, False)

    def dispatch(self, processor, x, bias):
        if (
            processor.scale != 1.0
            or processor.soft_cap is not None
            or processor.org_vocab_size != 2 * N
            or processor.head_dtype != torch.float32
            or bias is not None
        ):
            return None
        return self.greedy(x)

    def greedy(self, x):
        """Pruned local logits inside a greedy sample call at M1-4, else None."""
        rows = _GREEDY.get()
        if (
            rows is None
            or x.dtype != torch.bfloat16
            or x.device != self.w.device
            or x.shape[-1] != K
            or not 0 < x.numel() <= 4 * K
        ):
            return None
        from vllm.model_executor.kernels.linear.mxfp8.rdna import _use_decode_wmma

        flat = x.reshape(-1, K)
        if not _use_decode_wmma(flat.shape[0]):
            return None
        return self(flat, rows.allowed).view(*x.shape[:-1], N)


def _single_grammar(runner, batch, grammar):
    """The mask rows of a lone request, one per logits row, or None."""
    worker = runner.structured_outputs_worker
    rows = batch.logits_indices.numel()
    bits = grammar.grammar_bitmask
    if (
        worker is None
        or len(batch.req_ids) != 1
        or grammar.structured_output_request_ids != batch.req_ids
        or not 0 < rows <= worker.mask_stride
        or bits.shape != (worker.mask_stride, 2 * N // 32)
    ):
        return None
    return bits[:rows]


def sample_logits(runner, batch, grammar, x):
    """Scope eligibility to the unsharded sample call outside forward capture.
    Prompt scoring and draft proposals never inherit the permission.
    """
    import numpy as np

    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sampler = runner.sampler
    worker = runner.prompt_logprobs_worker
    idx = batch.idx_mapping_np
    bits = None if grammar is None else _single_grammar(runner, batch, grammar)
    ok = (
        type(sampler) is Sampler
        and (grammar is None) == (bits is None)
        and (bits is not None or not batch.has_structured_output_reqs)
        and runner.masked_token_ids is None
        and not runner.lora_config
        and not sampler.return_sampling_mask
        and sampler.trace_replay_state is None
        and np.all(sampler.sampling_states.temperature.np[idx] == 0)
        and not np.any(sampler.needs_logits_processing[idx])
        and sampler.get_logprobs_dims(idx) is None
        and (worker is None or not np.any(worker.uses_prompt_logprobs[idx]))
    )
    greedy = None
    if ok:
        allowed = None
        if bits is not None:
            start = get_tensor_model_parallel_rank() * N // 32
            half = bits[:, start : start + N // 32]
            allowed = async_tensor_h2d(half, device=x.device)
        greedy = GreedyRows(allowed)
    token = _GREEDY.set(greedy)
    try:
        return runner.model_state.compute_sample_logits(x)
    finally:
        _GREEDY.reset(token)


@torch.no_grad()
def register(layer, scales=None):
    """Only called after the packed head's own load-time validation."""
    import flydsl
    from packaging.version import Version

    from vllm import envs
    from vllm.logger import init_logger

    if Version(flydsl.__version__) < Version("0.4.1"):
        raise RuntimeError("gfx1201 certified head requires FlyDSL >= 0.4.1")
    if layer.tp_size != 2:
        return
    weight = layer.weight
    head = getattr(layer, "_gfx1201_certified", None)
    if head is not None and head.w is weight and (not head.mx8 or head.s is scales):
        build_proxy(weight, scales, out=head.proxy)
    else:
        head = CertifiedHead(weight, scales, envs.VLLM_ROCM_GFX1201_CERTIFIED_HEAD)
    # Compile every decode shape before serving and fail closed on any ABI,
    # stagger, decoder, or score mismatch.
    gen = torch.Generator(device=weight.device).manual_seed(972)
    xs = torch.randn((4, K), generator=gen, device=weight.device, dtype=torch.bfloat16)
    tiles = xs.new_ones(N // 16, dtype=torch.int32)
    for m in range(1, 5):
        x = xs[:m]
        if scales is None:
            from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_bf16_logits

            ref = rdna_bf16_logits(x, weight)
        else:
            ref = layer.quant_method.apply(layer, x)
        full = head.rescore(x, tiles, False)
        if ref is None or not torch.equal(
            ref.view(torch.int32), full.view(torch.int32)
        ):
            raise RuntimeError(f"gfx1201 certified rescore mismatch M={m}")
        ids = head.approximate(x).argmax(-1).int()
        seed = head.rescore(x, ids, True)
        expected = ref.gather(1, ids.long()[:, None]).flatten()
        if not torch.equal(seed.view(torch.int32), expected.view(torch.int32)):
            raise RuntimeError(f"gfx1201 certified seed mismatch M={m}")
        if not torch.equal(head(x).argmax(-1), ref.argmax(-1)):
            raise RuntimeError(f"gfx1201 certified winner mismatch M={m}")
    # Chat requests mask their logits outside of any capture.
    mask_rows(ref, xs.new_zeros((4, N // 32), dtype=torch.int32))
    layer._gfx1201_certified = head
    init_logger(__name__).info(
        "gfx1201 certified head verified M1-4, backend=%s MX8=%s proxy=%.1f MiB",
        head.backend,
        head.mx8,
        sum(t.nbytes for t in head.proxy) / 2**20,
    )


def register_packed(model):
    from vllm.model_executor.layers.lossless_pack.gfx1201_head import (
        _is_target_head_module,
        _lookup,
    )

    for layer in model.modules():
        if _is_target_head_module(layer):
            entry = _lookup(layer.weight)
            if entry is not None and entry.verified.issuperset((1, 2, 3, 4)):
                register(layer)
